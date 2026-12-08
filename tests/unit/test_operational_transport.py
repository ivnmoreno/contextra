from __future__ import annotations

import threading
from datetime import UTC, datetime, timedelta

import pytest

from contextra.operational_transport import (
    OperationalLimiter,
    ProviderCooldownRegistry,
    RetryPolicyConfig,
    StudyBudgets,
    decide_retry,
    parse_retry_after,
)


def test_parse_retry_after_rfc9110_cases_and_safety() -> None:
    now = datetime(2026, 12, 8, 12, 0, 0, tzinfo=UTC)
    assert parse_retry_after(None, now_utc=now) == (None, "absent")
    assert parse_retry_after("0", now_utc=now) == (0, "valid_delta")
    assert parse_retry_after("  15  ", now_utc=now) == (15_000_000_000, "valid_delta")

    future_http_date = "Tue, 08 Dec 2026 12:00:12 GMT"
    assert parse_retry_after(future_http_date, now_utc=now) == (
        12_000_000_000,
        "valid_http_date",
    )
    past_http_date = "Tue, 08 Dec 2026 11:59:50 GMT"
    assert parse_retry_after(past_http_date, now_utc=now) == (0, "valid_http_date")

    bad_inputs = [
        "",
        "   ",
        "-5",
        "+5",
        "1.5",
        "not-a-date",
        "1, 2",
        "٥",
        "10\r\nInjected: CANARY",
        "999999999999",
        "200000",
        "Wed, 21 Oct 2099 07:28:00 GMT",
        "Tue, 08 Dec 2026 12:00:10",  # Missing timezone
        "x" * 200,
    ]
    for raw in bad_inputs:
        ns, status = parse_retry_after(raw, now_utc=now)
        assert ns is None
        assert status == "invalid"
        assert "CANARY" not in status

    with pytest.raises(ValueError):
        parse_retry_after(
            future_http_date, now_utc=(now - timedelta(seconds=1)).replace(tzinfo=None)
        )


def test_decide_retry_backoff_cap_deadline_and_categories() -> None:
    policy = RetryPolicyConfig(
        policy="capped-exponential-backoff-v1",
        max_attempts_per_slot=3,
        base_delay_ms=100,
        max_delay_ms=500,
    )
    d1 = decide_retry(
        policy,
        attempt_ordinal=1,
        failure_category="rate_limit",
        retry_after_ns=None,
        now_ns=1_000_000_000,
        deadline_ns=10_000_000_000,
        stop_requested=False,
    )
    assert d1.should_retry is True
    assert d1.decision == "retry_scheduled"
    assert d1.planned_backoff_ns == 100_000_000

    # Server Retry-After overrides smaller exponential backoff cleanly.
    d2 = decide_retry(
        policy,
        attempt_ordinal=2,
        failure_category="rate_limit",
        retry_after_ns=350_000_000,
        now_ns=1_000_000_000,
        deadline_ns=10_000_000_000,
        stop_requested=False,
    )
    assert d2.should_retry is True
    assert d2.planned_backoff_ns == 350_000_000

    # Never clip below server minimum when server Retry-After exceeds max_delay_ms.
    d_cap = decide_retry(
        policy,
        attempt_ordinal=1,
        failure_category="rate_limit",
        retry_after_ns=600_000_000,
        now_ns=1_000_000_000,
        deadline_ns=10_000_000_000,
        stop_requested=False,
    )
    assert d_cap.should_retry is False
    assert d_cap.decision == "declined_exceeds_cap"
    assert d_cap.planned_backoff_ns is None

    # Decline when effective delay reaches or passes admission deadline.
    d_dead = decide_retry(
        policy,
        attempt_ordinal=1,
        failure_category="rate_limit",
        retry_after_ns=300_000_000,
        now_ns=1_000_000_000,
        deadline_ns=1_300_000_000,
        stop_requested=False,
    )
    assert d_dead.should_retry is False
    assert d_dead.decision == "declined_exceeds_deadline"

    # Exhausted at max_attempts_per_slot.
    d_exh = decide_retry(
        policy,
        attempt_ordinal=3,
        failure_category="rate_limit",
        retry_after_ns=None,
        now_ns=1_000_000_000,
        deadline_ns=10_000_000_000,
        stop_requested=False,
    )
    assert d_exh.should_retry is False
    assert d_exh.decision == "declined_exhausted"

    for non_retryable in (
        "authentication",
        "access_denied",
        "timeout",
        "context_limit",
        "malformed_response",
        "provider_error",
    ):
        d_nr = decide_retry(
            policy,
            attempt_ordinal=1,
            failure_category=non_retryable,
            retry_after_ns=None,
            now_ns=1_000_000_000,
            deadline_ns=10_000_000_000,
            stop_requested=False,
        )
        assert d_nr.should_retry is False
        assert d_nr.decision == "declined_not_retryable"

    d_stop = decide_retry(
        policy,
        attempt_ordinal=1,
        failure_category="rate_limit",
        retry_after_ns=None,
        now_ns=1_000_000_000,
        deadline_ns=10_000_000_000,
        stop_requested=True,
    )
    assert d_stop.should_retry is False
    assert d_stop.decision == "declined_stop_requested"


def test_limiter_spacing_condition_reset_and_cooldown_persistence() -> None:
    now_ns = [1_000_000_000]
    clock_lock = threading.Lock()

    def clock() -> int:
        with clock_lock:
            return now_ns[0]

    def wait_fn(ns: int) -> None:
        with clock_lock:
            now_ns[0] += ns

    cooldowns = ProviderCooldownRegistry()
    budgets = StudyBudgets(
        max_logical_slots=100,
        max_generation_attempts=100,
        deadline_ns=100_000_000_000,
    )
    limiter1 = OperationalLimiter(
        min_inter_start_ns=50_000_000,
        clock=clock,
        wait_fn=wait_fn,
        cooldowns=cooldowns,
        endpoint_scope="openai_compatible:https://example.test",
        budgets=budgets,
    )
    _, _, s1, w1 = limiter1.acquire_start_slot()
    _, _, s2, w2 = limiter1.acquire_start_slot()
    _, _, s3, _ = limiter1.acquire_start_slot()
    assert s1 == 1_000_000_000 and w1 == 0
    assert s2 == 1_050_000_000 and w2 == 50_000_000
    assert s3 == 1_100_000_000

    # Simulate provider Retry-After cooldown recorded near end of Condition 1.
    cooldowns.record_cooldown("openai_compatible:https://example.test", 2_000_000_000)

    # Fresh limiter for Condition 2 resets spacing state, but honors study cooldown.
    limiter2 = OperationalLimiter(
        min_inter_start_ns=25_000_000,
        clock=clock,
        wait_fn=wait_fn,
        cooldowns=cooldowns,
        endpoint_scope="openai_compatible:https://example.test",
        budgets=budgets,
    )
    ok, reason, s4, _ = limiter2.acquire_start_slot()
    assert ok is True and reason == "ok"
    assert s4 >= 2_000_000_000
    ok5, _, s5, _ = limiter2.acquire_start_slot()
    assert ok5 is True
    assert s5 == s4 + 25_000_000


def test_study_budgets_atomic_concurrent_permit_race_and_fatal_stop() -> None:
    budgets = StudyBudgets(
        max_logical_slots=3,
        max_generation_attempts=2,
        deadline_ns=None,
    )
    barrier = threading.Barrier(8, timeout=2.0)
    results: list[tuple[bool, str]] = []
    res_lock = threading.Lock()

    def worker() -> None:
        barrier.wait()
        ok, reason = budgets.try_admit_attempt(100)
        with res_lock:
            results.append((ok, reason))

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=2.0)

    assert len(results) == 8
    assert sum(1 for ok, _ in results if ok) == 2
    assert sum(1 for ok, reason in results if not ok and reason == "budget_refused") == 6
    assert budgets.admitted_attempts == 2
    assert budgets.attempt_budget_exhausted is True

    budgets.trigger_stop("fatal_abort", fatal_category="authentication")
    assert budgets.try_admit_slot(100) == (False, "fatal_abort")
    assert budgets.stop_event.is_set() is True


def test_retry_after_bounds_and_decide_retry_all_branches() -> None:
    now = datetime(2026, 12, 8, 12, 0, 0, tzinfo=UTC)
    ns_cap, st_cap = parse_retry_after("86400", now_utc=now, max_accepted_seconds=30)
    assert ns_cap is None and st_cap == "invalid"
    ns_huge, st_huge = parse_retry_after("99999", now_utc=now, max_accepted_seconds=100_000)
    assert ns_huge == 99_999_000_000_000 and st_huge == "valid_delta"

    none_cfg = RetryPolicyConfig(
        policy="none", max_attempts_per_slot=1, base_delay_ms=1, max_delay_ms=10
    )
    d_none = decide_retry(
        none_cfg,
        attempt_ordinal=1,
        failure_category="rate_limit",
        retry_after_ns=None,
        now_ns=0,
        deadline_ns=None,
        stop_requested=False,
    )
    assert not d_none.should_retry and d_none.decision == "declined_not_retryable"

    exp_cfg = RetryPolicyConfig(
        policy="capped-exponential-backoff-v1",
        max_attempts_per_slot=3,
        base_delay_ms=1,
        max_delay_ms=5,
    )
    d_stop = decide_retry(
        exp_cfg,
        attempt_ordinal=1,
        failure_category="rate_limit",
        retry_after_ns=None,
        now_ns=10,
        deadline_ns=None,
        stop_requested=True,
    )
    assert not d_stop.should_retry and d_stop.decision == "declined_stop_requested"

    d_nonretry = decide_retry(
        exp_cfg,
        attempt_ordinal=1,
        failure_category="authentication",
        retry_after_ns=None,
        now_ns=10,
        deadline_ns=None,
        stop_requested=False,
    )
    assert not d_nonretry.should_retry and d_nonretry.decision == "declined_not_retryable"

    d_exhausted = decide_retry(
        exp_cfg,
        attempt_ordinal=3,
        failure_category="rate_limit",
        retry_after_ns=None,
        now_ns=10,
        deadline_ns=None,
        stop_requested=False,
    )
    assert not d_exhausted.should_retry and d_exhausted.decision == "declined_exhausted"

    d_exceeds_cap = decide_retry(
        exp_cfg,
        attempt_ordinal=1,
        failure_category="rate_limit",
        retry_after_ns=10_000_000,
        now_ns=10,
        deadline_ns=None,
        stop_requested=False,
    )
    assert not d_exceeds_cap.should_retry and d_exceeds_cap.decision == "declined_exceeds_cap"

    d_exceeds_deadline = decide_retry(
        exp_cfg,
        attempt_ordinal=1,
        failure_category="rate_limit",
        retry_after_ns=3_000_000,
        now_ns=1_000_000,
        deadline_ns=3_000_000,
        stop_requested=False,
    )
    assert (
        not d_exceeds_deadline.should_retry
        and d_exceeds_deadline.decision == "declined_exceeds_deadline"
    )

    d_floor = decide_retry(
        exp_cfg,
        attempt_ordinal=2,
        failure_category="rate_limit",
        retry_after_ns=4_000_000,
        now_ns=1_000_000,
        deadline_ns=20_000_000,
        stop_requested=False,
    )
    assert d_floor.should_retry and d_floor.planned_backoff_ns == 4_000_000
    assert d_floor.decision == "retry_scheduled"


def test_limiter_wait_interrupt_and_hook_edge_paths() -> None:
    from contextra.cache import CacheUsage
    from contextra.operational_transport import OperationalAttemptHook, OperationalStopSignal
    from contextra.providers import GenerationRequest, GenerationResponse, ProviderError, Usage

    now_ns = [1_000]

    def clock() -> int:
        return now_ns[0]

    budgets = StudyBudgets(
        max_logical_slots=5,
        max_generation_attempts=5,
        deadline_ns=50_000,
    )

    def stop_during_wait(ns: int) -> None:
        now_ns[0] += min(ns, 100)
        budgets.trigger_stop("cooperative_interrupt")

    cooldowns = ProviderCooldownRegistry()
    cooldowns.record_cooldown("ep", 10_000)
    limiter = OperationalLimiter(
        min_inter_start_ns=500,
        clock=clock,
        wait_fn=stop_during_wait,
        cooldowns=cooldowns,
        endpoint_scope="ep",
        budgets=budgets,
    )
    ok, reason, _, _ = limiter.acquire_start_slot()
    assert ok is False and reason == "cooperative_interrupt"

    now2 = [0]

    def clk2() -> int:
        now2[0] += 10
        return now2[0]

    budgets2 = StudyBudgets(max_logical_slots=2, max_generation_attempts=3, deadline_ns=10_000_000)
    cooldowns2 = ProviderCooldownRegistry()
    limiter2 = OperationalLimiter(
        min_inter_start_ns=0,
        clock=clk2,
        wait_fn=lambda ns: now2.__setitem__(0, now2[0] + ns),
        cooldowns=cooldowns2,
        endpoint_scope="openai_compatible:https://api.example.test",
        budgets=budgets2,
    )
    hook = OperationalAttemptHook(
        limiter=limiter2,
        budgets=budgets2,
        retry_config=RetryPolicyConfig("capped-exponential-backoff-v1", 2, 1, 10),
        cooldowns=cooldowns2,
        endpoint_scope="openai_compatible:https://api.example.test",
        attempt_origin_default="endpoint",
        clock=clk2,
        wait_fn=lambda ns: now2.__setitem__(0, now2[0] + ns),
    )
    hook.check_before_prepare()
    cap0 = hook.before_slot(0, "q1")
    assert cap0.admitted_ns is not None
    req = GenerationRequest(
        model="m",
        system="s",
        user="u",
        question_text="q1",
        temperature=0.0,
        max_output_tokens=16,
        seed=0,
        timeout_seconds=5.0,
    )

    calls = {"n": 0}

    def gen_retry_then_cache(_r: GenerationRequest) -> GenerationResponse:
        calls["n"] += 1
        if calls["n"] == 1:
            raise ProviderError(
                "rate_limit",
                retry_after_ns=15,
                retry_after_status="valid_delta",
                transport_entered=False,
            )
        return GenerationResponse(
            text="ok",
            usage=Usage(
                100,
                20,
                cache=CacheUsage(ordinary=50, write=30, read=20, output=20),
            ),
        )

    resp, dur_ns, start_ns = hook.execute_generation(0, req, gen_retry_then_cache)
    assert resp.text == "ok" and dur_ns >= 0 and start_ns > 0
    assert cap0.recovered_via_retry is True
    assert cap0.attempts[0].attempt_origin == "local_pre_send"
    assert cap0.attempts[0].transport_entered is False
    assert cap0.attempts[1].attempt_origin == "endpoint"
    assert cap0.attempts[1].cache_usage == {"ordinary": 50, "write": 30, "read": 20, "output": 20}
    assert hook.last_attempt_start_ns(0) == cap0.attempts[-1].start_ns
    assert hook.last_attempt_duration_ns(0) == dur_ns
    assert hook.last_attempt_failure_category(0) is None
    assert hook.last_attempt_duration_ns(999) is None
    assert hook.last_attempt_start_ns(999) is None
    assert hook.last_attempt_failure_category(999) is None

    hook.record_terminal_usage(0, Usage(111, 22))
    assert cap0.attempts[-1].usage == Usage(111, 22)
    hook.mark_interrupted(5, "q6", "cooperative_interrupt")
    assert hook.slot_captures[5].logical_status == "interrupted"
    hook.record_non_executed_slot(5, "q6", logical_status="skipped", logical_reason="ignored")
    assert hook.slot_captures[5].logical_status == "interrupted"

    cap1 = hook.before_slot(1, "q2")
    with pytest.raises(ProviderError):
        hook.execute_generation(1, req, lambda _r: "not-a-response")  # type: ignore[arg-type, return-value]
    assert cap1.logical_reason == "provider_failure"

    with pytest.raises(OperationalStopSignal) as exc_info:
        hook.before_slot(2, "q3")
    assert exc_info.value.logical_reason == "budget_refused"

    hook.record_prepare_failure("authentication")
    with pytest.raises(OperationalStopSignal) as prep_exc:
        hook.before_slot(3, "q4")
    assert prep_exc.value.logical_reason == "rebuild_failed"
    with pytest.raises(OperationalStopSignal) as prep_chk:
        hook.check_before_prepare()
    assert prep_chk.value.logical_reason == "fatal_abort"


def test_limiter_waiter_rechecks_new_cooldown_after_wakeup_and_pre_send_aborts() -> None:
    from contextra.jsonio import OperationsError
    from contextra.operational_transport import OperationalAttemptHook, OperationalStopSignal
    from contextra.providers import GenerationRequest, Usage

    now_ns = {"t": 1_000}
    clock_lock = threading.Lock()
    entered_wait = threading.Event()
    release_wait = threading.Event()
    cooldown_recorded = False

    def clock() -> int:
        with clock_lock:
            return now_ns["t"]

    def wait_fn(delta_ns: int) -> None:
        nonlocal cooldown_recorded
        if not entered_wait.is_set():
            entered_wait.set()
            assert release_wait.wait(timeout=2.0)
        with clock_lock:
            now_ns["t"] += max(0, delta_ns)
            if not cooldown_recorded:
                cooldown_recorded = True

    cooldowns = ProviderCooldownRegistry()
    budgets = StudyBudgets(
        max_logical_slots=10,
        max_generation_attempts=10,
        deadline_ns=100_000,
        max_retained_child_bytes=64,
    )
    limiter = OperationalLimiter(
        min_inter_start_ns=100,
        clock=clock,
        wait_fn=wait_fn,
        cooldowns=cooldowns,
        endpoint_scope="openai_compatible:http://127.0.0.1:9",
        budgets=budgets,
    )

    # First slot starts immediately at t=1_000, advancing next reservation to t=1_100.
    ok0, _, s0, w0 = limiter.acquire_start_slot()
    assert ok0 and s0 == 1_000 and w0 == 0

    results: list[tuple[bool, str, int, int]] = []

    def waiter_worker() -> None:
        results.append(limiter.acquire_start_slot())

    t_worker = threading.Thread(target=waiter_worker)
    t_worker.start()
    assert entered_wait.wait(timeout=2.0)
    # Impose a new cooldown to t=1_500 while waiter sleeps for spacing until t=1_100.
    cooldowns.record_cooldown("openai_compatible:http://127.0.0.1:9", 1_500)
    release_wait.set()
    t_worker.join(timeout=2.0)
    assert not t_worker.is_alive()
    ok1, r1, s1, _ = results[0]
    assert ok1 and r1 == "ok" and s1 >= 1_500

    # Waiting pre-send abort records non-invoked no-send ignored by last_attempt_*.
    abort_budgets = StudyBudgets(
        max_logical_slots=5,
        max_generation_attempts=5,
        deadline_ns=None,
        max_retained_child_bytes=64,
    )
    abort_cooldowns = ProviderCooldownRegistry()
    abort_cooldowns.record_cooldown("offline:extractive-v1", 5_000)

    def stop_on_wait(_delta_ns: int) -> None:
        abort_budgets.trigger_stop("cooperative_interrupt")

    abort_limiter = OperationalLimiter(
        min_inter_start_ns=100,
        clock=lambda: 1_000,
        wait_fn=stop_on_wait,
        cooldowns=abort_cooldowns,
        endpoint_scope="offline:extractive-v1",
        budgets=abort_budgets,
    )
    hook = OperationalAttemptHook(
        limiter=abort_limiter,
        budgets=abort_budgets,
        retry_config=RetryPolicyConfig("none", 1, 0, 0),
        cooldowns=abort_cooldowns,
        endpoint_scope="offline:extractive-v1",
        attempt_origin_default="offline_fixture",
        clock=lambda: 1_000,
        wait_fn=stop_on_wait,
    )
    cap = hook.before_slot(0, "q01")
    req = GenerationRequest(
        "extractive-v1", "sys", "usr", "q", 0.0, 16, None, 1000, None, "not_requested"
    )
    with pytest.raises(OperationalStopSignal, match="cooperative_interrupt"):
        hook.execute_generation(0, req, lambda _r: AssertionError("provider must not run"))  # type: ignore[arg-type, return-value]
    assert len(cap.attempts) == 1
    assert cap.attempts[0].provider_invoked is False
    assert cap.attempts[0].attempt_origin == "local_pre_send"
    assert cap.attempts[0].transport_entered is False
    assert hook.last_attempt_start_ns(0) is None
    hook.record_terminal_usage(0, Usage(10, 5))
    assert cap.attempts[0].usage is None

    # Runtime child byte reserve triggers fatal stop immediately upon exceeding ceiling.
    with pytest.raises(OperationsError, match="retained child bundle bytes"):
        budgets.reserve_child_bytes(100)
    assert budgets.stop_reason == "fatal_abort"
    assert budgets.is_stop_requested() is True
