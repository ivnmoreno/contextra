"""Operational rate limiting, retries, RFC 9110 Retry-After parsing, and atomic budgets."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import TYPE_CHECKING, Any

from .jsonio import OperationsError
from .providers import GenerationResponse, ProviderError, Usage

if TYPE_CHECKING:
    from .providers import GenerationRequest

RETRYABLE_CATEGORIES = frozenset({"rate_limit"})
FATAL_CATEGORIES = frozenset({"authentication", "access_denied"})
RATE_LIMIT_POLICY_MIN_INTER_START = "min-inter-start-ns-v1"
RETRY_POLICY_NONE = "none"
RETRY_POLICY_CAPPED_EXPONENTIAL = "capped-exponential-backoff-v1"
RETRY_POLICIES = frozenset({RETRY_POLICY_NONE, RETRY_POLICY_CAPPED_EXPONENTIAL})
RETRY_DECISIONS = frozenset(
    {
        "not_applicable",
        "retry_scheduled",
        "declined_not_retryable",
        "declined_exhausted",
        "declined_exceeds_cap",
        "declined_exceeds_deadline",
        "declined_stop_requested",
    }
)
MAX_PARSEABLE_RETRY_AFTER_SECONDS = 86_400
MAX_RETRY_AFTER_HEADER_LEN = 128
_NS_PER_SECOND = 1_000_000_000
_NS_PER_MILLISECOND = 1_000_000
_WAIT_SLICE_NS = 25_000_000


class OperationalStopSignal(Exception):
    """Internal control signal raised when stop or budget refusal fires before a slot."""

    def __init__(self, logical_status: str, logical_reason: str) -> None:
        self.logical_status = logical_status
        self.logical_reason = logical_reason
        super().__init__(f"{logical_status}:{logical_reason}")


def parse_retry_after(
    raw_value: str | None,
    *,
    now_utc: datetime | None = None,
    max_accepted_seconds: int = MAX_PARSEABLE_RETRY_AFTER_SECONDS,
) -> tuple[int | None, str]:
    """Parse an RFC 9110 Retry-After header without ever leaking raw header text.

    Supports non-negative ASCII delta-seconds (`1*DIGIT`) and timezone-aware UTC/offset
    HTTP-dates up to ``max_accepted_seconds``. Returns ``(retry_after_ns, status)`` where
    ``status`` is one of ``"absent"``, ``"valid_delta"``, ``"valid_http_date"``, or ``"invalid"``.
    """
    if raw_value is None:
        return None, "absent"
    if len(raw_value) > MAX_RETRY_AFTER_HEADER_LEN or any(
        ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw_value
    ):
        return None, "invalid"
    stripped = raw_value.strip()
    if not stripped:
        return None, "invalid"
    if stripped.isascii() and stripped.isdigit():
        # Guard against multi-digit integers larger than accepted ceiling before scaling.
        if len(stripped) > 10:
            return None, "invalid"
        seconds = int(stripped)
        if seconds > max_accepted_seconds:
            return None, "invalid"
        return seconds * _NS_PER_SECOND, "valid_delta"
    if stripped.startswith(("+", "-")) or not stripped.isascii() or stripped.count(",") > 1:
        return None, "invalid"
    try:
        parsed = parsedate_to_datetime(stripped)
    except (TypeError, ValueError, OverflowError):
        return None, "invalid"
    if parsed.tzinfo is None:
        return None, "invalid"
    reference_now = datetime.now(UTC) if now_utc is None else now_utc
    if reference_now.tzinfo is None:
        raise ValueError("now_utc must be timezone-aware")
    parsed_utc = parsed.astimezone(UTC)
    now_utc_norm = reference_now.astimezone(UTC)
    delta = parsed_utc - now_utc_norm
    if delta.days < 0:
        return 0, "valid_http_date"
    if delta.days > (max_accepted_seconds // 86_400) + 1:
        return None, "invalid"
    total_ns = (delta.days * 86_400 + delta.seconds) * _NS_PER_SECOND + delta.microseconds * 1_000
    if total_ns > max_accepted_seconds * _NS_PER_SECOND:
        return None, "invalid"
    return max(0, total_ns), "valid_http_date"


@dataclass(frozen=True, slots=True)
class RetryPolicyConfig:
    """Validated per-condition retry configuration."""

    policy: str = RETRY_POLICY_NONE
    max_attempts_per_slot: int = 1
    base_delay_ms: int = 0
    max_delay_ms: int = 0

    def __post_init__(self) -> None:
        if self.policy not in RETRY_POLICIES:
            raise ValueError(f"unsupported retry policy: {self.policy!r}")
        if (
            isinstance(self.max_attempts_per_slot, bool)
            or not isinstance(self.max_attempts_per_slot, int)
            or not (1 <= self.max_attempts_per_slot <= 3)
        ):
            raise ValueError("max_attempts_per_slot must be 1..3")
        if self.policy == RETRY_POLICY_NONE and self.max_attempts_per_slot != 1:
            raise ValueError("retry policy 'none' requires max_attempts_per_slot == 1")
        if (
            isinstance(self.base_delay_ms, bool)
            or not isinstance(self.base_delay_ms, int)
            or not (0 <= self.base_delay_ms <= 60_000)
        ):
            raise ValueError("base_delay_ms must be 0..60_000")
        if (
            isinstance(self.max_delay_ms, bool)
            or not isinstance(self.max_delay_ms, int)
            or not (self.base_delay_ms <= self.max_delay_ms <= 60_000)
        ):
            raise ValueError("max_delay_ms must be base_delay_ms..60_000")

    @property
    def base_delay_ns(self) -> int:
        return self.base_delay_ms * _NS_PER_MILLISECOND

    @property
    def max_delay_ns(self) -> int:
        return self.max_delay_ms * _NS_PER_MILLISECOND


@dataclass(frozen=True, slots=True)
class RetryDecision:
    """Pure deterministic outcome of evaluating whether to retry after a failed attempt."""

    decision: str
    planned_backoff_ns: int | None
    should_retry: bool

    def __post_init__(self) -> None:
        if self.decision not in RETRY_DECISIONS:
            raise ValueError(f"invalid retry decision: {self.decision!r}")


def decide_retry(
    config: RetryPolicyConfig,
    *,
    attempt_ordinal: int,
    failure_category: str,
    retry_after_ns: int | None,
    now_ns: int,
    deadline_ns: int | None,
    stop_requested: bool,
) -> RetryDecision:
    """Decide whether another physical attempt may be scheduled after a failed attempt."""
    if stop_requested:
        return RetryDecision("declined_stop_requested", None, False)
    if config.policy == RETRY_POLICY_NONE or failure_category in FATAL_CATEGORIES:
        return RetryDecision("declined_not_retryable", None, False)
    if failure_category not in RETRYABLE_CATEGORIES:
        return RetryDecision("declined_not_retryable", None, False)
    if attempt_ordinal >= config.max_attempts_per_slot:
        return RetryDecision("declined_exhausted", None, False)

    exponent = max(0, attempt_ordinal - 1)
    policy_backoff_ns = min(config.max_delay_ns, config.base_delay_ns * (1 << exponent))
    effective_delay_ns = max(policy_backoff_ns, 0 if retry_after_ns is None else retry_after_ns)
    if effective_delay_ns > config.max_delay_ns:
        # Refuse rather than clipping below server Retry-After minimum.
        return RetryDecision("declined_exceeds_cap", None, False)
    if deadline_ns is not None and (now_ns + effective_delay_ns) >= deadline_ns:
        return RetryDecision("declined_exceeds_deadline", None, False)
    return RetryDecision("retry_scheduled", effective_delay_ns, True)


class ProviderCooldownRegistry:
    """Thread-safe study-wide cooldown registry keyed by normalized endpoint scope."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cooldowns: dict[str, int] = {}

    def record_cooldown(self, endpoint_scope: str, until_ns: int) -> None:
        with self._lock:
            existing = self._cooldowns.get(endpoint_scope)
            if existing is None or until_ns > existing:
                self._cooldowns[endpoint_scope] = until_ns

    def get_cooldown_until(self, endpoint_scope: str) -> int:
        with self._lock:
            return self._cooldowns.get(endpoint_scope, 0)


class StudyBudgets:
    """Thread-safe study-wide permit coordinator and cooperative stop barrier."""

    def __init__(
        self,
        *,
        max_logical_slots: int,
        max_generation_attempts: int,
        deadline_ns: int | None,
        max_retained_child_bytes: int = 67_108_864,
        max_event_count: int = 100_000,
    ) -> None:
        self.max_logical_slots = max_logical_slots
        self.max_generation_attempts = max_generation_attempts
        self.deadline_ns = deadline_ns
        self.max_retained_child_bytes = max_retained_child_bytes
        self.max_event_count = max_event_count
        self.stop_event = threading.Event()
        self._lock = threading.Lock()
        self._admitted_slots = 0
        self._admitted_attempts = 0
        self._event_count = 0
        self._retained_child_bytes = 0
        self._stop_reason: str | None = None
        self._fatal_category: str | None = None
        self._slot_budget_exhausted = False
        self._attempt_budget_exhausted = False

    @property
    def admitted_slots(self) -> int:
        with self._lock:
            return self._admitted_slots

    @property
    def admitted_attempts(self) -> int:
        with self._lock:
            return self._admitted_attempts

    @property
    def retained_child_bytes(self) -> int:
        with self._lock:
            return self._retained_child_bytes

    def reserve_child_bytes(self, num_bytes: int) -> None:
        """Atomically enforce retained child byte budget during worker execution."""
        with self._lock:
            next_total = self._retained_child_bytes + num_bytes
            if next_total > self.max_retained_child_bytes:
                if self._stop_reason is None:
                    self._stop_reason = "fatal_abort"
                self.stop_event.set()
                raise OperationsError("retained child bundle bytes exceed 64 MiB limit")
            self._retained_child_bytes = next_total

    def try_admit_events(self, count: int = 1) -> tuple[bool, str]:
        with self._lock:
            if self._stop_reason is not None:
                return False, self._stop_reason
            if self._event_count + count > self.max_event_count:
                self._stop_reason = "fatal_abort"
                self.stop_event.set()
                return False, "fatal_abort"
            self._event_count += count
            return True, "ok"

    @property
    def stop_reason(self) -> str | None:
        with self._lock:
            return self._stop_reason

    @property
    def fatal_category(self) -> str | None:
        with self._lock:
            return self._fatal_category

    @property
    def slot_budget_exhausted(self) -> bool:
        with self._lock:
            return self._slot_budget_exhausted

    @property
    def attempt_budget_exhausted(self) -> bool:
        with self._lock:
            return self._attempt_budget_exhausted

    def is_stop_requested(self) -> bool:
        return self.stop_event.is_set()

    def trigger_stop(self, reason: str, *, fatal_category: str | None = None) -> None:
        with self._lock:
            if self._stop_reason is None:
                self._stop_reason = reason
                self._fatal_category = fatal_category
            elif reason == "fatal_abort" and self._stop_reason != "fatal_abort":
                self._fatal_category = fatal_category
            self.stop_event.set()

    def check_stop_or_deadline(self, now_ns: int) -> str | None:
        with self._lock:
            if self._stop_reason is not None:
                return self._stop_reason
            if self.deadline_ns is not None and now_ns >= self.deadline_ns:
                self._stop_reason = "deadline_exceeded"
                self.stop_event.set()
                return "deadline_exceeded"
            return None

    def try_admit_slot(self, now_ns: int) -> tuple[bool, str]:
        with self._lock:
            if self._stop_reason is not None:
                return False, self._stop_reason
            if self.deadline_ns is not None and now_ns >= self.deadline_ns:
                self._stop_reason = "deadline_exceeded"
                self.stop_event.set()
                return False, "deadline_exceeded"
            if self._event_count + 1 > self.max_event_count:
                self._stop_reason = "fatal_abort"
                self.stop_event.set()
                return False, "fatal_abort"
            if self._admitted_slots >= self.max_logical_slots:
                self._slot_budget_exhausted = True
                return False, "budget_refused"
            self._admitted_slots += 1
            self._event_count += 1
            return True, "ok"

    def try_admit_attempt(self, now_ns: int) -> tuple[bool, str]:
        with self._lock:
            if self._stop_reason is not None:
                return False, self._stop_reason
            if self.deadline_ns is not None and now_ns >= self.deadline_ns:
                self._stop_reason = "deadline_exceeded"
                self.stop_event.set()
                return False, "deadline_exceeded"
            if self._event_count + 1 > self.max_event_count:
                self._stop_reason = "fatal_abort"
                self.stop_event.set()
                return False, "fatal_abort"
            if self._admitted_attempts >= self.max_generation_attempts:
                self._attempt_budget_exhausted = True
                return False, "budget_refused"
            self._admitted_attempts += 1
            self._event_count += 1
            return True, "ok"

    def budgets_deadline_or_none(self) -> int:
        assert self.deadline_ns is not None
        return self.deadline_ns


def wait_until_ns(
    target_ns: int,
    *,
    clock: Callable[[], int],
    wait_fn: Callable[[int], None] | None,
    budgets: StudyBudgets,
) -> tuple[bool, str, int]:
    """Wait cooperatively until ``clock() >= target_ns`` or a stop/deadline triggers."""
    while True:
        now_ns = clock()
        stop_reason = budgets.check_stop_or_deadline(now_ns)
        if stop_reason is not None:
            return False, stop_reason, now_ns
        if budgets.deadline_ns is not None and target_ns >= budgets.deadline_ns:
            budgets.trigger_stop("deadline_exceeded")
            return False, "deadline_exceeded", now_ns
        remaining_ns = target_ns - now_ns
        if remaining_ns <= 0:
            return True, "ok", now_ns
        if wait_fn is not None:
            wait_fn(remaining_ns)
        else:
            slice_ns = min(remaining_ns, _WAIT_SLICE_NS)
            budgets.stop_event.wait(slice_ns / _NS_PER_SECOND)


class OperationalLimiter:
    """Condition-wide ``min-inter-start-ns-v1`` rate limiter sharing study cooldowns."""

    def __init__(
        self,
        *,
        min_inter_start_ns: int,
        clock: Callable[[], int],
        wait_fn: Callable[[int], None] | None,
        cooldowns: ProviderCooldownRegistry,
        endpoint_scope: str,
        budgets: StudyBudgets,
    ) -> None:
        if (
            isinstance(min_inter_start_ns, bool)
            or not isinstance(min_inter_start_ns, int)
            or not (0 <= min_inter_start_ns <= 60_000_000_000)
        ):
            raise ValueError("min_inter_start_ns must be 0..60_000_000_000")
        self.min_inter_start_ns = min_inter_start_ns
        self.clock = clock
        self.wait_fn = wait_fn
        self.cooldowns = cooldowns
        self.endpoint_scope = endpoint_scope
        self.budgets = budgets
        self._lock = threading.Lock()
        self._last_admitted_start_ns: int | None = None
        self._next_reserved_ns: int | None = None

    def acquire_start_slot(self) -> tuple[bool, str, int, int]:
        """Reserve, wait, and re-verify cooldown/spacing before actual start admission.

        Returns ``(admitted, reason, actual_start_or_stop_ns, waited_ns)``.
        """
        initial_now_ns: int | None = None
        while True:
            with self._lock:
                now_ns = self.clock()
                if initial_now_ns is None:
                    initial_now_ns = now_ns
                stop_reason = self.budgets.check_stop_or_deadline(now_ns)
                if stop_reason is not None:
                    return False, stop_reason, now_ns, max(0, now_ns - initial_now_ns)
                cooldown_ns = self.cooldowns.get_cooldown_until(self.endpoint_scope)
                observed_boundary = (
                    self._last_admitted_start_ns + self.min_inter_start_ns
                    if self._last_admitted_start_ns is not None
                    else now_ns
                )
                gate_ns = max(cooldown_ns, observed_boundary)
                if now_ns >= gate_ns:
                    self._last_admitted_start_ns = now_ns
                    min_next = now_ns + self.min_inter_start_ns
                    if self._next_reserved_ns is None or min_next > self._next_reserved_ns:
                        self._next_reserved_ns = min_next
                    return True, "ok", now_ns, max(0, now_ns - initial_now_ns)
                target_ns = gate_ns
                if self._next_reserved_ns is not None and self._next_reserved_ns > target_ns:
                    target_ns = self._next_reserved_ns
                if self.budgets.deadline_ns is not None and target_ns >= self.budgets.deadline_ns:
                    self.budgets.trigger_stop("deadline_exceeded")
                    return False, "deadline_exceeded", now_ns, max(0, now_ns - initial_now_ns)
                self._next_reserved_ns = target_ns + self.min_inter_start_ns

            ok, wait_reason, arrived_ns = wait_until_ns(
                target_ns,
                clock=self.clock,
                wait_fn=self.wait_fn,
                budgets=self.budgets,
            )
            if not ok:
                return False, wait_reason, arrived_ns, max(0, arrived_ns - initial_now_ns)


@dataclass(slots=True)
class AttemptCapture:
    """In-flight capture for one physical generation attempt in an isolated lane."""

    slot_ordinal: int
    attempt_ordinal: int
    attempt_origin: str
    permit_admitted_ns: int
    start_ns: int
    finish_ns: int
    transport_entered: bool
    requested_max_output_tokens: int
    status: str
    failure_category: str | None
    usage: Usage | None
    cache_usage: dict[str, int] | None
    retry_after_status: str | None
    retry_after_ns: int | None
    planned_backoff_ns: int | None
    observed_wait_ns: int
    retry_decision: str
    exhaustion_reason: str | None
    provider_invoked: bool = True


@dataclass(slots=True)
class SlotCapture:
    """In-flight capture for one logical slot inside a lane."""

    question_index: int
    question_id: str
    slot_ordinal: int
    admitted_ns: int | None = None
    first_start_ns: int | None = None
    finish_ns: int | None = None
    logical_status: str = "unstarted"
    logical_reason: str = "unstarted_after_stop"
    attempt_count: int = 0
    recovered_via_retry: bool = False
    attempts: list[AttemptCapture] = field(default_factory=list)


class OperationalAttemptHook:
    """Per-lane execution hook passed internally to ``runner.run_experiment``."""

    def __init__(
        self,
        *,
        limiter: OperationalLimiter,
        budgets: StudyBudgets,
        retry_config: RetryPolicyConfig,
        cooldowns: ProviderCooldownRegistry,
        endpoint_scope: str,
        attempt_origin_default: str,
        clock: Callable[[], int],
        wait_fn: Callable[[int], None] | None,
        slot_step_callback: Callable[[int], None] | None = None,
        persistent_simulator: Any = None,
        persistent_prefix_attempts: dict[str, int] | None = None,
        previous_generation_start_ns: int | None = None,
        cache_clock: Callable[[], int] | None = None,
        previous_cache_start_ns: int | None = None,
    ) -> None:
        self.limiter = limiter
        self.budgets = budgets
        self.retry_config = retry_config
        self.cooldowns = cooldowns
        self.endpoint_scope = endpoint_scope
        self.attempt_origin_default = attempt_origin_default
        self.clock = clock
        self.wait_fn = wait_fn
        self.slot_step_callback = slot_step_callback
        self.persistent_simulator = persistent_simulator
        self.persistent_prefix_attempts = persistent_prefix_attempts
        self.previous_generation_start_ns = previous_generation_start_ns
        self.cache_clock = cache_clock
        self.previous_cache_start_ns = previous_cache_start_ns
        self.prep_error_category: str | None = None
        self.prep_failed: bool = False
        self.slot_captures: dict[int, SlotCapture] = {}

    def check_before_prepare(self) -> None:
        stop_reason = self.budgets.check_stop_or_deadline(self.clock())
        if stop_reason is not None:
            status = "skipped" if stop_reason == "fatal_abort" else "interrupted"
            raise OperationalStopSignal(status, stop_reason)

    def record_prepare_failure(self, category: str) -> None:
        self.prep_failed = True
        self.prep_error_category = category
        if category in FATAL_CATEGORIES:
            self.budgets.trigger_stop("fatal_abort", fatal_category=category)

    def before_slot(self, question_index: int, question_id: str) -> SlotCapture:
        if self.slot_step_callback is not None:
            self.slot_step_callback(question_index)
        now_ns = self.clock()
        capture = SlotCapture(
            question_index=question_index,
            question_id=question_id,
            slot_ordinal=question_index + 1,
        )
        self.slot_captures[question_index] = capture
        if self.prep_failed:
            capture.logical_status = "skipped"
            capture.logical_reason = "rebuild_failed"
            capture.admitted_ns = now_ns
            capture.finish_ns = now_ns
            raise OperationalStopSignal("skipped", "rebuild_failed")
        stop_reason = self.budgets.check_stop_or_deadline(now_ns)
        if stop_reason is not None:
            capture.logical_status = "skipped" if stop_reason == "fatal_abort" else "interrupted"
            capture.logical_reason = stop_reason
            capture.finish_ns = now_ns
            raise OperationalStopSignal(capture.logical_status, stop_reason)
        ok, reason = self.budgets.try_admit_slot(now_ns)
        if not ok:
            if reason == "budget_refused":
                capture.logical_status = "failed"
                capture.logical_reason = "budget_refused"
            else:
                capture.logical_status = "skipped" if reason == "fatal_abort" else "interrupted"
                capture.logical_reason = reason
            capture.finish_ns = now_ns
            raise OperationalStopSignal(capture.logical_status, reason)
        capture.admitted_ns = now_ns
        return capture

    def record_non_executed_slot(
        self,
        question_index: int,
        question_id: str,
        *,
        logical_status: str,
        logical_reason: str,
    ) -> None:
        if question_index in self.slot_captures:
            return
        now_ns = self.clock()
        self.slot_captures[question_index] = SlotCapture(
            question_index=question_index,
            question_id=question_id,
            slot_ordinal=question_index + 1,
            admitted_ns=None,
            finish_ns=now_ns,
            logical_status=logical_status,
            logical_reason=logical_reason,
            attempt_count=0,
        )

    def record_terminal_usage(self, question_index: int, usage: Usage | None) -> None:
        capture = self.slot_captures.get(question_index)
        if capture is None:
            return
        invoked = [a for a in capture.attempts if a.provider_invoked]
        if not invoked:
            return
        terminal = invoked[-1]
        if usage is not None:
            terminal.usage = usage
            terminal.cache_usage = self._extract_cache_usage(usage)

    def last_attempt_duration_ns(self, question_index: int) -> int | None:
        capture = self.slot_captures.get(question_index)
        if capture is None:
            return None
        invoked = [a for a in capture.attempts if a.provider_invoked]
        if not invoked:
            return None
        last = invoked[-1]
        return max(0, last.finish_ns - last.start_ns)

    def last_attempt_start_ns(self, question_index: int) -> int | None:
        capture = self.slot_captures.get(question_index)
        if capture is None:
            return None
        invoked = [a for a in capture.attempts if a.provider_invoked]
        if not invoked:
            return None
        return invoked[-1].start_ns

    def last_attempt_failure_category(self, question_index: int) -> str | None:
        capture = self.slot_captures.get(question_index)
        if capture is None:
            return None
        invoked = [a for a in capture.attempts if a.provider_invoked]
        if not invoked:
            return None
        return invoked[-1].failure_category

    def mark_interrupted(self, question_index: int, question_id: str, reason: str) -> None:
        now_ns = self.clock()
        capture = self.slot_captures.get(question_index)
        if capture is None:
            self.record_non_executed_slot(
                question_index,
                question_id,
                logical_status="interrupted",
                logical_reason=reason,
            )
            return
        capture.logical_status = "interrupted"
        capture.logical_reason = reason
        capture.finish_ns = now_ns

    def record_incompatible_slot(self, question_index: int) -> None:
        now_ns = self.clock()
        capture = self.slot_captures[question_index]
        capture.logical_status = "incompatible"
        capture.logical_reason = "context_incompatible"
        capture.finish_ns = now_ns

    def execute_generation(
        self,
        question_index: int,
        request: GenerationRequest,
        generate_fn: Callable[[GenerationRequest], GenerationResponse],
    ) -> tuple[GenerationResponse, int, int]:
        """Run physical attempts + retries and return terminal response and timings."""
        capture = self.slot_captures[question_index]
        had_retryable_failure = False
        attempt_ordinal = 0

        while attempt_ordinal < self.retry_config.max_attempts_per_slot:
            attempt_ordinal += 1
            now_ns = self.clock()
            admitted, reason = self.budgets.try_admit_attempt(now_ns)
            if not admitted:
                capture.finish_ns = now_ns
                if reason == "budget_refused":
                    capture.logical_status = "failed"
                    capture.logical_reason = "budget_refused"
                    raise OperationalStopSignal("failed", "budget_refused")
                status = "skipped" if reason == "fatal_abort" else "interrupted"
                capture.logical_status = status
                capture.logical_reason = reason
                raise OperationalStopSignal(status, reason)

            permit_ns = now_ns
            paced, pace_reason, start_ready_ns, rate_wait_ns = self.limiter.acquire_start_slot()
            if not paced:
                end_ns = max(permit_ns, start_ready_ns)
                capture.attempt_count += 1
                capture.attempts.append(
                    AttemptCapture(
                        slot_ordinal=capture.slot_ordinal,
                        attempt_ordinal=attempt_ordinal,
                        attempt_origin="local_pre_send",
                        permit_admitted_ns=permit_ns,
                        start_ns=end_ns,
                        finish_ns=end_ns,
                        transport_entered=False,
                        requested_max_output_tokens=request.max_output_tokens,
                        status="failed" if pace_reason == "fatal_abort" else "interrupted",
                        failure_category=None,
                        usage=None,
                        cache_usage=None,
                        retry_after_status=None,
                        retry_after_ns=None,
                        planned_backoff_ns=None,
                        observed_wait_ns=rate_wait_ns,
                        retry_decision="declined_stop_requested",
                        exhaustion_reason="declined_stop_requested",
                        provider_invoked=False,
                    )
                )
                capture.finish_ns = end_ns
                status = "skipped" if pace_reason == "fatal_abort" else "interrupted"
                capture.logical_status = status
                capture.logical_reason = pace_reason
                raise OperationalStopSignal(status, pace_reason)

            start_ns = max(start_ready_ns, self.clock())
            if capture.first_start_ns is None:
                capture.first_start_ns = start_ns
            try:
                response = generate_fn(request)
                if (
                    not isinstance(response, GenerationResponse)
                    or not isinstance(response.text, str)
                    or (response.usage is not None and not isinstance(response.usage, Usage))
                ):
                    raise ProviderError(
                        "malformed_response",
                        transport_entered=(self.attempt_origin_default == "endpoint"),
                    )
                finish_ns = max(start_ns, self.clock())
                capture.attempt_count += 1
                attempt_record = AttemptCapture(
                    slot_ordinal=capture.slot_ordinal,
                    attempt_ordinal=attempt_ordinal,
                    attempt_origin=self._origin_for_success(),
                    permit_admitted_ns=permit_ns,
                    start_ns=start_ns,
                    finish_ns=finish_ns,
                    transport_entered=(self.attempt_origin_default == "endpoint"),
                    requested_max_output_tokens=request.max_output_tokens,
                    status="completed",
                    failure_category=None,
                    usage=response.usage,
                    cache_usage=self._extract_cache_usage(response.usage),
                    retry_after_status=None,
                    retry_after_ns=None,
                    planned_backoff_ns=None,
                    observed_wait_ns=rate_wait_ns,
                    retry_decision="not_applicable",
                    exhaustion_reason=None,
                    provider_invoked=True,
                )
                capture.attempts.append(attempt_record)
                capture.finish_ns = finish_ns
                capture.logical_status = "completed"
                capture.logical_reason = "ok"
                capture.recovered_via_retry = had_retryable_failure and attempt_ordinal > 1
                return response, max(0, finish_ns - start_ns), start_ns
            except KeyboardInterrupt:
                finish_ns = max(start_ns, self.clock())
                capture.attempt_count += 1
                self.budgets.trigger_stop("cooperative_interrupt")
                attempt_record = AttemptCapture(
                    slot_ordinal=capture.slot_ordinal,
                    attempt_ordinal=attempt_ordinal,
                    attempt_origin=self.attempt_origin_default,
                    permit_admitted_ns=permit_ns,
                    start_ns=start_ns,
                    finish_ns=finish_ns,
                    transport_entered=(self.attempt_origin_default == "endpoint"),
                    requested_max_output_tokens=request.max_output_tokens,
                    status="interrupted",
                    failure_category=None,
                    usage=None,
                    cache_usage=None,
                    retry_after_status=None,
                    retry_after_ns=None,
                    planned_backoff_ns=None,
                    observed_wait_ns=rate_wait_ns,
                    retry_decision="declined_stop_requested",
                    exhaustion_reason="declined_stop_requested",
                    provider_invoked=True,
                )
                capture.attempts.append(attempt_record)
                capture.finish_ns = finish_ns
                capture.logical_status = "interrupted"
                capture.logical_reason = "cooperative_interrupt"
                raise
            except ProviderError as err:
                finish_ns = max(start_ns, self.clock())
                capture.attempt_count += 1
                if err.category in FATAL_CATEGORIES:
                    self.budgets.trigger_stop("fatal_abort", fatal_category=err.category)
                if err.category == "rate_limit" and err.retry_after_ns is not None:
                    self.cooldowns.record_cooldown(
                        self.endpoint_scope, finish_ns + err.retry_after_ns
                    )
                decision = decide_retry(
                    self.retry_config,
                    attempt_ordinal=attempt_ordinal,
                    failure_category=err.category,
                    retry_after_ns=err.retry_after_ns,
                    now_ns=finish_ns,
                    deadline_ns=self.budgets.deadline_ns,
                    stop_requested=self.budgets.is_stop_requested(),
                )
                exhaustion_reason = (
                    decision.decision
                    if not decision.should_retry
                    and decision.decision
                    in (
                        "declined_exhausted",
                        "declined_exceeds_cap",
                        "declined_exceeds_deadline",
                        "declined_stop_requested",
                    )
                    else None
                )
                entered = self._transport_entered(err)
                origin = self._origin_for_error(err)
                err_usage = None if origin == "local_pre_send" else err.usage
                attempt_record = AttemptCapture(
                    slot_ordinal=capture.slot_ordinal,
                    attempt_ordinal=attempt_ordinal,
                    attempt_origin=origin,
                    permit_admitted_ns=permit_ns,
                    start_ns=start_ns,
                    finish_ns=finish_ns,
                    transport_entered=entered,
                    requested_max_output_tokens=request.max_output_tokens,
                    status="failed",
                    failure_category=err.category,
                    usage=err_usage,
                    cache_usage=self._extract_cache_usage(err_usage),
                    retry_after_status=err.retry_after_status,
                    retry_after_ns=err.retry_after_ns,
                    planned_backoff_ns=decision.planned_backoff_ns,
                    observed_wait_ns=rate_wait_ns,
                    retry_decision=decision.decision,
                    exhaustion_reason=exhaustion_reason,
                    provider_invoked=True,
                )
                capture.attempts.append(attempt_record)

                if not decision.should_retry:
                    capture.finish_ns = finish_ns
                    capture.logical_status = "failed"
                    capture.logical_reason = self._logical_failure_reason(
                        err.category, decision.decision
                    )
                    raise

                had_retryable_failure = True
                wait_ns = decision.planned_backoff_ns or 0
                ok_wait, wait_stop, waited_until_ns = wait_until_ns(
                    finish_ns + wait_ns,
                    clock=self.clock,
                    wait_fn=self.wait_fn,
                    budgets=self.budgets,
                )
                if not ok_wait:
                    capture.finish_ns = waited_until_ns
                    capture.logical_status = (
                        "failed" if wait_stop == "fatal_abort" else "interrupted"
                    )
                    capture.logical_reason = wait_stop
                    if wait_stop == "fatal_abort":
                        raise
                    raise OperationalStopSignal("interrupted", wait_stop) from None

        # Unreachable because loop returns or raises on final attempt.
        raise OperationalStopSignal("failed", "retry_exhausted")

    def _origin_for_success(self) -> str:
        return self.attempt_origin_default

    def _origin_for_error(self, err: ProviderError) -> str:
        if self.attempt_origin_default == "endpoint":
            return "endpoint" if err.transport_entered else "local_pre_send"
        return self.attempt_origin_default

    def _transport_entered(self, err: ProviderError) -> bool:
        if self.attempt_origin_default == "endpoint":
            return err.transport_entered
        return False

    @staticmethod
    def _logical_failure_reason(category: str, decision: str) -> str:
        if category in FATAL_CATEGORIES:
            return "fatal_abort"
        if category == "timeout":
            return "ambiguous_timeout"
        if category == "rate_limit" and decision in (
            "declined_exhausted",
            "declined_exceeds_cap",
            "declined_exceeds_deadline",
            "declined_stop_requested",
        ):
            return "retry_exhausted"
        return "provider_failure"

    @staticmethod
    def _extract_cache_usage(usage: Usage | None) -> dict[str, int] | None:
        if usage is None or usage.cache is None:
            return None
        cache_obj = usage.cache
        raw: dict[str, Any] = asdict(cache_obj) if is_dataclass(cache_obj) else {}
        out: dict[str, int] = {}
        for key, val in raw.items():
            if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                out[key] = val
        return out or None
