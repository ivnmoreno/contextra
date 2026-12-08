"""Strict closed schemas, preflight matrix/ceilings, snapshot diffing, and study validation."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import PurePosixPath
from urllib.parse import urlsplit

from .config import ConfigError, ExperimentConfig
from .dataset import BUILTIN_DATASETS, Dataset
from .jsonio import (
    MAX_JSON_DEPTH,
    FrozenJson,
    Json,
    OperationsError,
    ScenarioError,
    _loads_bounded_strict_json,
    as_array,
    as_object,
    canonical,
    fields,
    fingerprint,
    freeze_json,
    thaw_json,
)
from .operational_metrics import (
    AttemptMetricInput,
    LaneMetricInput,
    SlotMetricInput,
    _divide_scaled_24_to_decimal_str,
    compute_condition_metrics,
    is_quality_success,
)
from .operational_transport import (
    FATAL_CATEGORIES,
    RATE_LIMIT_POLICY_MIN_INTER_START,
    RETRY_DECISIONS,
    RETRY_POLICIES,
    RETRY_POLICY_NONE,
    RETRYABLE_CATEGORIES,
    RetryPolicyConfig,
)
from .pricing import PricingModel
from .providers import (
    CATEGORIES as PROVIDER_FAILURE_CATEGORIES,
)
from .providers import (
    RETRY_AFTER_STATUSES,
    AuthorizationError,
    Usage,
)
from .scenarios import get_scenario

OPERATIONAL_PLAN_SCHEMA = "contextra.operational-plan/1"
OPERATIONAL_STUDY_SCHEMA = "contextra.operational-study/1"
OPERATIONAL_WORKLOAD_MODEL = "closed_finite_isolated_lanes_v1"
REBUILD_POLICY_ID = "rebuild-v1"

MAX_PLAN_BYTES = 1_048_576
MAX_STUDY_BYTES = 67_108_864
MAX_RETAINED_CHILD_BYTES = 67_108_864
MAX_ADMITTED_SOURCE_BYTES = 268_435_456
MAX_PROFILE_REFS = 16
MAX_SNAPSHOTS = 32
MAX_CONDITIONS = 64
MAX_EPOCHS_PER_CONDITION = 16
MAX_LANES_PER_CONDITION = 128
MAX_ACTIVE_LANES = 16
MAX_REPETITIONS_PER_LANE = 64
MAX_SCHEDULE_LEN = 500
MAX_LOGICAL_SLOTS = 10_000
MAX_GENERATION_ATTEMPTS = 30_000
MAX_ATTEMPTS_PER_SLOT = 3
MAX_STUDY_DEADLINE_SECONDS = 3_600.0
MAX_PENDING_EVENTS = 100_000
MAX_EVENT_COUNT = 100_000
MAX_INSTANTIATED_LANE_STATE = 10_000
MAX_RATE_LIMIT_NS = 60_000_000_000
MAX_RETRY_DELAY_MS = 60_000

OPERATIONAL_STRATEGIES = frozenset({"full_context", "lexical_rag", "dense_rag", "hybrid", "cag"})
OPERATIONAL_PHASES = frozenset(
    {"snapshot_update", "cache_regime", "concurrency_batch", "reliability_recovery"}
)
OPERATIONAL_EVALUATORS = frozenset({"eval-v1", "eval-v2", "code-exact-v1", "none"})
CACHE_REGIME_MODES = frozenset(
    {"no_cache", "cold_session", "warm_within_ttl", "ttl_expiry_boundary", "prefix_invalidation"}
)
BUDGET_ENFORCEMENT_MODES = frozenset({"preflight_and_admission", "runtime_admission"})
SNAPSHOT_SOURCE_KINDS = frozenset({"builtin", "directory"})
PUBLICATION_STATES = frozenset({"complete", "valid_partial"})
SOURCE_BINDING_TIERS = frozenset({"verified_original_sources", "schema_digest_only_unverified"})
LOGICAL_STATUSES = frozenset(
    {"completed", "failed", "incompatible", "skipped", "interrupted", "unstarted"}
)
LOGICAL_REASONS = frozenset(
    {
        "ok",
        "budget_refused",
        "fatal_abort",
        "retry_exhausted",
        "no_send",
        "ambiguous_timeout",
        "context_incompatible",
        "rebuild_failed",
        "cooperative_interrupt",
        "deadline_exceeded",
        "provider_failure",
        "unstarted_after_stop",
    }
)
EVALUATION_STATUSES = frozenset({"evaluated", "unavailable", "not_evaluated"})
ATTEMPT_ORIGINS = frozenset(
    {"endpoint", "simulated_transport", "offline_fixture", "local_pre_send"}
)
ATTEMPT_STATUSES = frozenset({"completed", "failed", "interrupted"})
PREP_STATUSES = frozenset(
    {"completed", "failed", "not_applicable", "interrupted", "skipped", "unstarted"}
)
PREP_ORIGINS = frozenset({"measured", "not_applicable", "unavailable"})
LANE_STATUSES = frozenset({"completed", "failed", "interrupted", "skipped", "unstarted"})
CLOCK_KINDS = frozenset({"monotonic_ns", "injected_synthetic_clock"})
CACHE_CLOCK_KINDS = frozenset({"monotonic_ns", "injected_synthetic_clock", "virtual_step_clock"})
CACHE_POLICIES = frozenset({"not_requested", "explicit_prefix"})
CACHE_SOURCES = frozenset({"simulated_prefix", "simulated_transport", "endpoint"})
CACHE_ACTIVITIES = frozenset({"read", "write", "mixed", "no_activity", "unknown"})
PROVENANCE_KEYS = frozenset({"endpoint", "simulated_transport", "offline_fixture", "estimated"})
STOP_REASONS = frozenset(
    {"fatal_abort", "deadline_exceeded", "cooperative_interrupt", "budget_refused"}
)
FAILURE_CATEGORIES = frozenset(PROVIDER_FAILURE_CATEGORIES)
EXHAUSTION_REASONS = frozenset(
    {
        "declined_exhausted",
        "declined_exceeds_cap",
        "declined_exceeds_deadline",
        "declined_stop_requested",
    }
)
PLATFORM_SYSTEMS = frozenset(
    {"Linux", "Darwin", "Windows", "FreeBSD", "OpenBSD", "NetBSD", "SunOS", "AIX", "Java"}
)
EVAL_OUTCOMES_BY_EVALUATOR: dict[str, frozenset[str]] = {
    "eval-v1": frozenset(
        {"correct", "incorrect", "justified_abstention", "unjustified_abstention"}
    ),
    "eval-v2": frozenset(
        {
            "strict_component_match",
            "incomplete_component_match",
            "no_component_match",
            "justified_abstention",
            "unjustified_abstention",
            "non_abstention_on_unanswerable",
        }
    ),
    "code-exact-v1": frozenset(
        {
            "exact_match",
            "exact_mismatch",
            "invalid_format",
            "justified_abstention",
            "unjustified_abstention",
            "non_abstention_on_unanswerable",
        }
    ),
}
_PARTIAL_LOGICAL_REASONS = frozenset(
    {
        "budget_refused",
        "fatal_abort",
        "rebuild_failed",
        "cooperative_interrupt",
        "deadline_exceeded",
        "unstarted_after_stop",
    }
)
_ENV_VERSION_RE = re.compile(r"^[0-9]+(?:\.[0-9]+){1,2}(?:[A-Za-z0-9.+-]{0,24})?$")
_SNAP_ALIAS_RE = re.compile(r"^snap-([0-9]{3,})$")
_LIN_ALIAS_RE = re.compile(r"^lin-([0-9]{3,})$")
_COND_ALIAS_RE = re.compile(r"^cond-([0-9]{3,})$")
_EP_ALIAS_RE = re.compile(r"^ep-([0-9]{3,})$")
_Q_ALIAS_RE = re.compile(r"^q-([0-9]{3,})$")
_MONEY_DEC_RE = re.compile(r"^(?:0|[1-9][0-9]*)(?:\.[0-9]{1,24})?$")
FORBIDDEN_SECRET_KEYS = frozenset(
    {"api_key", "secret", "password", "bearer_token", "authorization", "credentials"}
)

MANDATORY_STUDY_LIMITATIONS = (
    "Closed-loop finite isolated lanes execute bounded batches only; open-loop arrivals, "
    "streaming/TTFT, distributed execution, and crash resume are out of scope.",
    "Measured latency/concurrency/economics depend on execution environment; concurrent/retried "
    "CAG and native Anthropic caching remain excluded in operational plan v1.",
    "Offline fixtures and simulated transports provide deterministic control verification only and "
    "do not establish external model accuracy, latency, cache billing, or independence across "
    "repeated-query or concurrent observations.",
)


def _strict_int(value: Json, label: str, *, minimum: int, maximum: int) -> int:
    if type(value) is not int:
        raise OperationsError(f"{label}: expected integer (booleans rejected)")
    if value < minimum or value > maximum:
        raise OperationsError(f"{label}: integer {value} out of range [{minimum}, {maximum}]")
    return value


def _strict_bool(value: Json, label: str) -> bool:
    if type(value) is not bool:
        raise OperationsError(f"{label}: expected boolean")
    return value


def _strict_finite_number(
    value: Json,
    label: str,
    *,
    minimum: float,
    maximum: float,
    allow_zero: bool = True,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise OperationsError(f"{label}: expected finite numeric value (booleans rejected)")
    num = float(value)
    if not math.isfinite(num):
        raise OperationsError(f"{label}: non-finite number rejected")
    if num < minimum or num > maximum or (not allow_zero and num == 0.0):
        raise OperationsError(f"{label}: value {num} out of allowed bounds")
    return num


def _strict_id(value: Json, label: str, *, max_len: int = 128) -> str:
    if type(value) is not str:
        raise OperationsError(f"{label}: expected string")
    if not value or len(value) > max_len or not value.strip() or value != value.strip():
        raise OperationsError(f"{label}: invalid identifier length or whitespace")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        raise OperationsError(f"{label}: control characters rejected")
    return value


def _strict_hex_sha256(value: Json, label: str) -> str:
    text = _strict_id(value, label, max_len=64)
    if len(text) != 64 or any(ch not in "0123456789abcdef" for ch in text):
        raise OperationsError(f"{label}: expected 64-char lowercase hex sha256")
    return text


def safe_relative_posix_path(value: Json, label: str) -> str:
    """Validate a strict relative POSIX path contained under its root (no symlinks/..)."""
    raw = _strict_id(value, label, max_len=256)
    if raw.startswith("/") or "\\" in raw or ":" in raw or "//" in raw:
        raise OperationsError(f"{label}: unsafe relative path")
    posix = PurePosixPath(raw)
    if posix.is_absolute() or not posix.parts:
        raise OperationsError(f"{label}: expected relative POSIX path")
    if any(part in ("", ".", "..") for part in posix.parts):
        raise OperationsError(f"{label}: path traversal segments rejected")
    return raw


def _reject_secret_keys_recursive(value: Json, label: str) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            if k.lower() in FORBIDDEN_SECRET_KEYS:
                raise OperationsError(f"{label}: forbidden secret key {k!r} in declarative config")
            _reject_secret_keys_recursive(v, label)
    elif isinstance(value, list):
        for item in value:
            _reject_secret_keys_recursive(item, label)


@dataclass(frozen=True, slots=True)
class ProfileRef:
    scenario_id: str
    catalogue_ref: str

    def to_dict(self) -> dict[str, Json]:
        return {"scenario_id": self.scenario_id, "catalogue_ref": self.catalogue_ref}


@dataclass(frozen=True, slots=True)
class SnapshotSpec:
    snapshot_id: str
    lineage_id: str
    epoch: int
    source_kind: str
    builtin: str | None
    path: str | None
    reference_profile_builtin: str | None
    reference_profile_path: str | None
    code_profile_builtin: str | None
    code_profile_path: str | None
    expected_dataset_fingerprint: str | None

    def to_dict(self) -> dict[str, Json]:
        out: dict[str, Json] = {
            "snapshot_id": self.snapshot_id,
            "lineage_id": self.lineage_id,
            "epoch": self.epoch,
            "source_kind": self.source_kind,
        }
        if self.builtin is not None:
            out["builtin"] = self.builtin
        if self.path is not None:
            out["path"] = self.path
        if self.reference_profile_builtin is not None:
            out["reference_profile_builtin"] = self.reference_profile_builtin
        if self.reference_profile_path is not None:
            out["reference_profile_path"] = self.reference_profile_path
        if self.code_profile_builtin is not None:
            out["code_profile_builtin"] = self.code_profile_builtin
        if self.code_profile_path is not None:
            out["code_profile_path"] = self.code_profile_path
        if self.expected_dataset_fingerprint is not None:
            out["expected_dataset_fingerprint"] = self.expected_dataset_fingerprint
        return out


@dataclass(frozen=True, slots=True)
class StudyBudgetsSpec:
    max_logical_slots: int
    max_generation_attempts: int
    max_study_deadline_seconds: float
    max_admitted_source_bytes: int
    enforcement: str = "preflight_and_admission"

    def to_dict(self) -> dict[str, Json]:
        return {
            "max_logical_slots": self.max_logical_slots,
            "max_generation_attempts": self.max_generation_attempts,
            "max_study_deadline_seconds": self.max_study_deadline_seconds,
            "max_admitted_source_bytes": self.max_admitted_source_bytes,
            "enforcement": self.enforcement,
        }


@dataclass(frozen=True, slots=True)
class EpochStepSpec:
    epoch_id: str
    snapshot_id: str
    is_stale_control: bool = False
    eval_snapshot_id: str | None = None

    def to_dict(self) -> dict[str, Json]:
        out: dict[str, Json] = {
            "epoch_id": self.epoch_id,
            "snapshot_id": self.snapshot_id,
            "is_stale_control": self.is_stale_control,
        }
        if self.eval_snapshot_id is not None:
            out["eval_snapshot_id"] = self.eval_snapshot_id
        return out


@dataclass(frozen=True, slots=True)
class CacheRegimeSpec:
    mode: str
    inter_slot_step_seconds: tuple[float, ...] | None = None
    split_sessions_on_epoch: bool = True

    def to_dict(self) -> dict[str, Json]:
        out: dict[str, Json] = {
            "mode": self.mode,
            "split_sessions_on_epoch": self.split_sessions_on_epoch,
        }
        if self.inter_slot_step_seconds is not None:
            out["inter_slot_step_seconds"] = list(self.inter_slot_step_seconds)
        return out


@dataclass(frozen=True, slots=True)
class RateLimitSpec:
    policy: str
    min_inter_start_ns: int

    def to_dict(self) -> dict[str, Json]:
        return {"policy": self.policy, "min_inter_start_ns": self.min_inter_start_ns}


@dataclass(frozen=True, slots=True)
class RetryPolicySpec:
    policy: str = RETRY_POLICY_NONE
    max_attempts_per_slot: int = 1
    base_delay_ms: int = 0
    max_delay_ms: int = 0

    def to_transport_config(self) -> RetryPolicyConfig:
        return RetryPolicyConfig(
            policy=self.policy,
            max_attempts_per_slot=self.max_attempts_per_slot,
            base_delay_ms=self.base_delay_ms,
            max_delay_ms=self.max_delay_ms,
        )

    def to_dict(self) -> dict[str, Json]:
        return {
            "policy": self.policy,
            "max_attempts_per_slot": self.max_attempts_per_slot,
            "base_delay_ms": self.base_delay_ms,
            "max_delay_ms": self.max_delay_ms,
        }


@dataclass(frozen=True, slots=True)
class ExternalDisclosureSpec:
    authorize_external_requests: bool = False
    authorize_corpus_transmission: bool = False
    authorize_repeated_sends: bool = False
    authorize_loopback_http: bool = False

    def to_dict(self) -> dict[str, Json]:
        return {
            "authorize_external_requests": self.authorize_external_requests,
            "authorize_corpus_transmission": self.authorize_corpus_transmission,
            "authorize_repeated_sends": self.authorize_repeated_sends,
            "authorize_loopback_http": self.authorize_loopback_http,
        }


@dataclass(frozen=True, slots=True)
class ConditionSpec:
    condition_id: str
    phase: str
    strategy: str
    config: Mapping[str, FrozenJson]
    epochs: tuple[EpochStepSpec, ...]
    lanes: int
    max_active_lanes: int
    repetitions: int
    query_schedule: str | tuple[str, ...]
    evaluator: str
    cache_regime: CacheRegimeSpec | None
    rate_limit: RateLimitSpec
    retry: RetryPolicySpec
    external_disclosure: ExternalDisclosureSpec

    def to_dict(self) -> dict[str, Json]:
        out: dict[str, Json] = {
            "condition_id": self.condition_id,
            "phase": self.phase,
            "strategy": self.strategy,
            "config": thaw_json(self.config),
            "epochs": [e.to_dict() for e in self.epochs],
            "lanes": self.lanes,
            "max_active_lanes": self.max_active_lanes,
            "repetitions": self.repetitions,
            "query_schedule": (
                self.query_schedule
                if isinstance(self.query_schedule, str)
                else list(self.query_schedule)
            ),
            "evaluator": self.evaluator,
            "rate_limit": self.rate_limit.to_dict(),
            "retry": self.retry.to_dict(),
            "external_disclosure": self.external_disclosure.to_dict(),
        }
        if self.cache_regime is not None:
            out["cache_regime"] = self.cache_regime.to_dict()
        return out


@dataclass(frozen=True, slots=True)
class ParsedOperationalPlan:
    schema: str
    workload_id: str
    profile_refs: tuple[ProfileRef, ...]
    snapshots: tuple[SnapshotSpec, ...]
    pricing_path: str | None
    budgets: StudyBudgetsSpec
    conditions: tuple[ConditionSpec, ...]
    raw_canonical: str
    plan_semantic_digest: str

    def to_dict(self) -> dict[str, Json]:
        out: dict[str, Json] = {
            "schema": self.schema,
            "workload_id": self.workload_id,
            "profile_refs": [p.to_dict() for p in self.profile_refs],
            "snapshots": [s.to_dict() for s in self.snapshots],
            "budgets": self.budgets.to_dict(),
            "conditions": [c.to_dict() for c in self.conditions],
        }
        if self.pricing_path is not None:
            out["pricing_path"] = self.pricing_path
        return out


def _as_strict_object(value: Json, label: str) -> dict[str, Json]:
    if not isinstance(value, dict):
        raise OperationsError(f"{label}: expected JSON object")
    return as_object(value)


def _as_strict_array(value: Json, label: str, *, min_len: int, max_len: int) -> list[Json]:
    if not isinstance(value, list):
        raise OperationsError(f"{label}: expected JSON array")
    items = as_array(value)
    if len(items) < min_len or len(items) > max_len:
        raise OperationsError(f"{label}: array length {len(items)} outside [{min_len}, {max_len}]")
    return items


def _check_fields(
    obj: Mapping[str, Json], required: set[str], optional: set[str], label: str
) -> None:
    try:
        fields(obj, required, optional)
    except (TypeError, ValueError) as exc:
        raise OperationsError(f"{label}: {exc}") from None


def parse_operational_plan_text(raw_text: str) -> ParsedOperationalPlan:
    """Parse strict UTF-8 JSON into a closed, validated ``ParsedOperationalPlan``."""
    try:
        raw_bytes = raw_text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise OperationsError(f"plan UTF-8 invalid: {exc}") from None
    loaded = _loads_bounded_strict_json(
        raw_bytes,
        "plan",
        max_bytes=MAX_PLAN_BYTES,
        max_depth=MAX_JSON_DEPTH,
        error_cls=OperationsError,
    )
    return parse_operational_plan_mapping(_as_strict_object(loaded, "plan"))


def parse_operational_plan_mapping(obj: Mapping[str, Json]) -> ParsedOperationalPlan:
    """Parse and validate a closed ``contextra.operational-plan/1`` mapping."""
    _check_fields(
        obj,
        {"schema", "workload_id", "profile_refs", "snapshots", "budgets", "conditions"},
        {"pricing_path"},
        "plan",
    )
    schema = _strict_id(obj["schema"], "plan.schema")
    if schema != OPERATIONAL_PLAN_SCHEMA:
        raise OperationsError(f"plan.schema: expected {OPERATIONAL_PLAN_SCHEMA!r}")
    workload_id = _strict_id(obj["workload_id"], "plan.workload_id", max_len=128)

    profile_refs_raw = _as_strict_array(
        obj["profile_refs"], "plan.profile_refs", min_len=1, max_len=MAX_PROFILE_REFS
    )
    profile_refs: list[ProfileRef] = []
    for idx, item in enumerate(profile_refs_raw):
        pobj = _as_strict_object(item, f"profile_refs[{idx}]")
        _check_fields(pobj, {"scenario_id", "catalogue_ref"}, set(), f"profile_refs[{idx}]")
        scenario_id = _strict_id(pobj["scenario_id"], f"profile_refs[{idx}].scenario_id")
        try:
            get_scenario(scenario_id)
        except ScenarioError as exc:
            raise OperationsError(f"profile_refs[{idx}]: {exc}") from None
        cat_ref = _strict_id(
            pobj["catalogue_ref"], f"profile_refs[{idx}].catalogue_ref", max_len=32
        )
        profile_refs.append(ProfileRef(scenario_id=scenario_id, catalogue_ref=cat_ref))

    snapshots_raw = _as_strict_array(
        obj["snapshots"], "plan.snapshots", min_len=1, max_len=MAX_SNAPSHOTS
    )
    snapshots: list[SnapshotSpec] = []
    seen_snapshot_ids: set[str] = set()
    for idx, item in enumerate(snapshots_raw):
        snap = _parse_snapshot_spec(_as_strict_object(item, f"snapshots[{idx}]"), idx)
        if snap.snapshot_id in seen_snapshot_ids:
            raise OperationsError(f"duplicate snapshot_id {snap.snapshot_id!r}")
        seen_snapshot_ids.add(snap.snapshot_id)
        snapshots.append(snap)
    snap_by_id = {s.snapshot_id: s for s in snapshots}

    pricing_path: str | None = None
    if obj.get("pricing_path") is not None:
        pricing_path = safe_relative_posix_path(obj["pricing_path"], "plan.pricing_path")

    budgets = _parse_budgets_spec(_as_strict_object(obj["budgets"], "plan.budgets"))

    conditions_raw = _as_strict_array(
        obj["conditions"], "plan.conditions", min_len=1, max_len=MAX_CONDITIONS
    )
    conditions: list[ConditionSpec] = []
    seen_condition_ids: set[str] = set()
    for idx, item in enumerate(conditions_raw):
        cond = _parse_condition_spec(_as_strict_object(item, f"conditions[{idx}]"), idx, snap_by_id)
        if cond.condition_id in seen_condition_ids:
            raise OperationsError(f"duplicate condition_id {cond.condition_id!r}")
        seen_condition_ids.add(cond.condition_id)
        conditions.append(cond)

    parsed_without_digest = ParsedOperationalPlan(
        schema=schema,
        workload_id=workload_id,
        profile_refs=tuple(profile_refs),
        snapshots=tuple(snapshots),
        pricing_path=pricing_path,
        budgets=budgets,
        conditions=tuple(conditions),
        raw_canonical="",
        plan_semantic_digest="",
    )
    canonical_str = canonical(parsed_without_digest.to_dict())
    digest = fingerprint(parsed_without_digest.to_dict())
    plan = ParsedOperationalPlan(
        schema=schema,
        workload_id=workload_id,
        profile_refs=tuple(profile_refs),
        snapshots=tuple(snapshots),
        pricing_path=pricing_path,
        budgets=budgets,
        conditions=tuple(conditions),
        raw_canonical=canonical_str,
        plan_semantic_digest=digest,
    )
    _validate_plan_ceilings_and_matrix(plan, snap_by_id)
    return plan


def _parse_snapshot_spec(obj: Mapping[str, Json], idx: int) -> SnapshotSpec:
    label = f"snapshots[{idx}]"
    _check_fields(
        obj,
        {"snapshot_id", "lineage_id", "epoch", "source_kind"},
        {
            "builtin",
            "path",
            "reference_profile_builtin",
            "reference_profile_path",
            "code_profile_builtin",
            "code_profile_path",
            "expected_dataset_fingerprint",
        },
        label,
    )
    snapshot_id = _strict_id(obj["snapshot_id"], f"{label}.snapshot_id", max_len=128)
    lineage_id = _strict_id(obj["lineage_id"], f"{label}.lineage_id", max_len=128)
    epoch = _strict_int(obj["epoch"], f"{label}.epoch", minimum=1, maximum=100_000)
    source_kind = _strict_id(obj["source_kind"], f"{label}.source_kind")
    if source_kind not in SNAPSHOT_SOURCE_KINDS:
        raise OperationsError(f"{label}.source_kind: unsupported kind {source_kind!r}")

    builtin: str | None = None
    path: str | None = None
    if source_kind == "builtin":
        if obj.get("path") is not None:
            raise OperationsError(f"{label}: builtin snapshot must not set path")
        raw_builtin = obj.get("builtin")
        builtin = _strict_id(raw_builtin, f"{label}.builtin", max_len=128)
        if builtin not in BUILTIN_DATASETS:
            raise OperationsError(f"{label}.builtin: unknown builtin dataset {builtin!r}")
    else:
        if obj.get("builtin") is not None:
            raise OperationsError(f"{label}: directory snapshot must not set builtin")
        path = safe_relative_posix_path(obj.get("path"), f"{label}.path")

    rp_builtin: str | None = None
    rp_path: str | None = None
    if obj.get("reference_profile_builtin") is not None:
        rp_builtin = _strict_id(
            obj["reference_profile_builtin"], f"{label}.reference_profile_builtin", max_len=128
        )
    if obj.get("reference_profile_path") is not None:
        rp_path = safe_relative_posix_path(
            obj["reference_profile_path"], f"{label}.reference_profile_path"
        )
    if rp_builtin is not None and rp_path is not None:
        raise OperationsError(
            f"{label}: specify either reference_profile_builtin or path, not both"
        )

    cp_builtin: str | None = None
    cp_path: str | None = None
    if obj.get("code_profile_builtin") is not None:
        cp_builtin = _strict_id(
            obj["code_profile_builtin"], f"{label}.code_profile_builtin", max_len=128
        )
    if obj.get("code_profile_path") is not None:
        cp_path = safe_relative_posix_path(obj["code_profile_path"], f"{label}.code_profile_path")
    if cp_builtin is not None and cp_path is not None:
        raise OperationsError(f"{label}: specify either code_profile_builtin or path, not both")

    expected_fp: str | None = None
    if obj.get("expected_dataset_fingerprint") is not None:
        expected_fp = _strict_hex_sha256(
            obj["expected_dataset_fingerprint"], f"{label}.expected_dataset_fingerprint"
        )

    return SnapshotSpec(
        snapshot_id=snapshot_id,
        lineage_id=lineage_id,
        epoch=epoch,
        source_kind=source_kind,
        builtin=builtin,
        path=path,
        reference_profile_builtin=rp_builtin,
        reference_profile_path=rp_path,
        code_profile_builtin=cp_builtin,
        code_profile_path=cp_path,
        expected_dataset_fingerprint=expected_fp,
    )


def _parse_budgets_spec(obj: Mapping[str, Json]) -> StudyBudgetsSpec:
    _check_fields(
        obj,
        {
            "max_logical_slots",
            "max_generation_attempts",
            "max_study_deadline_seconds",
            "max_admitted_source_bytes",
        },
        {"enforcement"},
        "plan.budgets",
    )
    max_slots = _strict_int(
        obj["max_logical_slots"], "budgets.max_logical_slots", minimum=1, maximum=MAX_LOGICAL_SLOTS
    )
    max_attempts = _strict_int(
        obj["max_generation_attempts"],
        "budgets.max_generation_attempts",
        minimum=1,
        maximum=MAX_GENERATION_ATTEMPTS,
    )
    deadline_s = _strict_finite_number(
        obj["max_study_deadline_seconds"],
        "budgets.max_study_deadline_seconds",
        minimum=0.0,
        maximum=MAX_STUDY_DEADLINE_SECONDS,
        allow_zero=False,
    )
    max_bytes = _strict_int(
        obj["max_admitted_source_bytes"],
        "budgets.max_admitted_source_bytes",
        minimum=1,
        maximum=MAX_ADMITTED_SOURCE_BYTES,
    )
    enforcement = "preflight_and_admission"
    if obj.get("enforcement") is not None:
        enforcement = _strict_id(obj["enforcement"], "budgets.enforcement")
        if enforcement not in BUDGET_ENFORCEMENT_MODES:
            raise OperationsError(f"budgets.enforcement: unsupported {enforcement!r}")
    return StudyBudgetsSpec(
        max_logical_slots=max_slots,
        max_generation_attempts=max_attempts,
        max_study_deadline_seconds=deadline_s,
        max_admitted_source_bytes=max_bytes,
        enforcement=enforcement,
    )


def _parse_condition_spec(
    obj: Mapping[str, Json], idx: int, snap_by_id: Mapping[str, SnapshotSpec]
) -> ConditionSpec:
    label = f"conditions[{idx}]"
    _check_fields(
        obj,
        {
            "condition_id",
            "phase",
            "strategy",
            "config",
            "epochs",
            "lanes",
            "max_active_lanes",
            "repetitions",
            "query_schedule",
            "evaluator",
            "rate_limit",
            "retry",
        },
        {"cache_regime", "external_disclosure"},
        label,
    )
    condition_id = _strict_id(obj["condition_id"], f"{label}.condition_id", max_len=128)
    phase = _strict_id(obj["phase"], f"{label}.phase")
    if phase not in OPERATIONAL_PHASES:
        raise OperationsError(f"{label}.phase: unsupported phase {phase!r}")
    strategy = _strict_id(obj["strategy"], f"{label}.strategy")
    if strategy not in OPERATIONAL_STRATEGIES:
        raise OperationsError(f"{label}.strategy: unsupported strategy {strategy!r}")

    cfg_raw = _as_strict_object(obj["config"], f"{label}.config")
    _reject_secret_keys_recursive(cfg_raw, f"{label}.config")
    if cfg_raw.get("schema_version") == 2:
        raise OperationsError(
            f"{label}: ExperimentConfig schema_version 2 (contextra.result/5) is rejected "
            "in operational plans v1"
        )
    frozen_cfg = freeze_json(cfg_raw)

    epochs_raw = _as_strict_array(
        obj["epochs"], f"{label}.epochs", min_len=1, max_len=MAX_EPOCHS_PER_CONDITION
    )
    epochs: list[EpochStepSpec] = []
    seen_epoch_ids: set[str] = set()
    for eidx, eitem in enumerate(epochs_raw):
        eobj = _as_strict_object(eitem, f"{label}.epochs[{eidx}]")
        _check_fields(
            eobj,
            {"epoch_id", "snapshot_id"},
            {"is_stale_control", "eval_snapshot_id"},
            f"{label}.epochs[{eidx}]",
        )
        epoch_id = _strict_id(eobj["epoch_id"], f"{label}.epochs[{eidx}].epoch_id", max_len=64)
        if epoch_id in seen_epoch_ids:
            raise OperationsError(f"{label}: duplicate epoch_id {epoch_id!r}")
        seen_epoch_ids.add(epoch_id)
        snap_id = _strict_id(eobj["snapshot_id"], f"{label}.epochs[{eidx}].snapshot_id")
        if snap_id not in snap_by_id:
            raise OperationsError(f"{label}.epochs[{eidx}]: unknown snapshot_id {snap_id!r}")
        is_stale = _strict_bool(
            eobj.get("is_stale_control", False), f"{label}.epochs[{eidx}].is_stale_control"
        )
        eval_snap_id: str | None = None
        if eobj.get("eval_snapshot_id") is not None:
            eval_snap_id = _strict_id(
                eobj["eval_snapshot_id"], f"{label}.epochs[{eidx}].eval_snapshot_id"
            )
            if eval_snap_id not in snap_by_id:
                raise OperationsError(
                    f"{label}.epochs[{eidx}]: unknown eval_snapshot_id {eval_snap_id!r}"
                )
        epochs.append(
            EpochStepSpec(
                epoch_id=epoch_id,
                snapshot_id=snap_id,
                is_stale_control=is_stale,
                eval_snapshot_id=eval_snap_id,
            )
        )

    lanes = _strict_int(obj["lanes"], f"{label}.lanes", minimum=1, maximum=MAX_LANES_PER_CONDITION)
    max_active_lanes = _strict_int(
        obj["max_active_lanes"],
        f"{label}.max_active_lanes",
        minimum=1,
        maximum=min(lanes, MAX_ACTIVE_LANES),
    )
    repetitions = _strict_int(
        obj["repetitions"], f"{label}.repetitions", minimum=1, maximum=MAX_REPETITIONS_PER_LANE
    )

    raw_sched = obj["query_schedule"]
    if isinstance(raw_sched, str):
        if raw_sched != "dataset_order":
            raise OperationsError(f"{label}.query_schedule: expected 'dataset_order' or list")
        query_schedule: str | tuple[str, ...] = "dataset_order"
    else:
        sched_items = _as_strict_array(
            raw_sched, f"{label}.query_schedule", min_len=1, max_len=MAX_SCHEDULE_LEN
        )
        query_schedule = tuple(
            _strict_id(item, f"{label}.query_schedule[{qidx}]", max_len=128)
            for qidx, item in enumerate(sched_items)
        )

    evaluator = _strict_id(obj["evaluator"], f"{label}.evaluator")
    if evaluator not in OPERATIONAL_EVALUATORS:
        raise OperationsError(f"{label}.evaluator: unsupported evaluator {evaluator!r}")

    cache_regime: CacheRegimeSpec | None = None
    if obj.get("cache_regime") is not None:
        cobj = _as_strict_object(obj["cache_regime"], f"{label}.cache_regime")
        _check_fields(
            cobj,
            {"mode"},
            {"inter_slot_step_seconds", "split_sessions_on_epoch"},
            f"{label}.cache_regime",
        )
        mode = _strict_id(cobj["mode"], f"{label}.cache_regime.mode")
        if mode not in CACHE_REGIME_MODES:
            raise OperationsError(f"{label}.cache_regime.mode: unsupported mode {mode!r}")
        steps: tuple[float, ...] | None = None
        if cobj.get("inter_slot_step_seconds") is not None:
            raw_steps = _as_strict_array(
                cobj["inter_slot_step_seconds"],
                f"{label}.cache_regime.inter_slot_step_seconds",
                min_len=1,
                max_len=MAX_SCHEDULE_LEN,
            )
            steps = tuple(
                _strict_finite_number(
                    v,
                    f"{label}.cache_regime.inter_slot_step_seconds[{si}]",
                    minimum=0.0,
                    maximum=MAX_STUDY_DEADLINE_SECONDS,
                )
                for si, v in enumerate(raw_steps)
            )
        split_sess = _strict_bool(
            cobj.get("split_sessions_on_epoch", True),
            f"{label}.cache_regime.split_sessions_on_epoch",
        )
        cache_regime = CacheRegimeSpec(
            mode=mode, inter_slot_step_seconds=steps, split_sessions_on_epoch=split_sess
        )

    rl_obj = _as_strict_object(obj["rate_limit"], f"{label}.rate_limit")
    _check_fields(rl_obj, {"policy", "min_inter_start_ns"}, set(), f"{label}.rate_limit")
    rl_policy = _strict_id(rl_obj["policy"], f"{label}.rate_limit.policy")
    if rl_policy != RATE_LIMIT_POLICY_MIN_INTER_START:
        raise OperationsError(f"{label}.rate_limit.policy: unsupported {rl_policy!r}")
    min_spacing = _strict_int(
        rl_obj["min_inter_start_ns"],
        f"{label}.rate_limit.min_inter_start_ns",
        minimum=0,
        maximum=MAX_RATE_LIMIT_NS,
    )
    rate_limit = RateLimitSpec(policy=rl_policy, min_inter_start_ns=min_spacing)

    rt_obj = _as_strict_object(obj["retry"], f"{label}.retry")
    _check_fields(
        rt_obj,
        {"policy", "max_attempts_per_slot", "base_delay_ms", "max_delay_ms"},
        set(),
        f"{label}.retry",
    )
    rt_policy = _strict_id(rt_obj["policy"], f"{label}.retry.policy")
    if rt_policy not in RETRY_POLICIES:
        raise OperationsError(f"{label}.retry.policy: unsupported {rt_policy!r}")
    max_att = _strict_int(
        rt_obj["max_attempts_per_slot"],
        f"{label}.retry.max_attempts_per_slot",
        minimum=1,
        maximum=MAX_ATTEMPTS_PER_SLOT,
    )
    base_ms = _strict_int(
        rt_obj["base_delay_ms"],
        f"{label}.retry.base_delay_ms",
        minimum=0,
        maximum=MAX_RETRY_DELAY_MS,
    )
    max_ms = _strict_int(
        rt_obj["max_delay_ms"],
        f"{label}.retry.max_delay_ms",
        minimum=base_ms,
        maximum=MAX_RETRY_DELAY_MS,
    )
    try:
        retry = RetryPolicySpec(
            policy=rt_policy,
            max_attempts_per_slot=max_att,
            base_delay_ms=base_ms,
            max_delay_ms=max_ms,
        )
        retry.to_transport_config()
    except ValueError as exc:
        raise OperationsError(f"{label}.retry: {exc}") from None

    ext_disclosure = ExternalDisclosureSpec()
    if obj.get("external_disclosure") is not None:
        ed_obj = _as_strict_object(obj["external_disclosure"], f"{label}.external_disclosure")
        _check_fields(
            ed_obj,
            set(),
            {
                "authorize_external_requests",
                "authorize_corpus_transmission",
                "authorize_repeated_sends",
                "authorize_loopback_http",
            },
            f"{label}.external_disclosure",
        )
        ext_disclosure = ExternalDisclosureSpec(
            authorize_external_requests=_strict_bool(
                ed_obj.get("authorize_external_requests", False),
                f"{label}.external_disclosure.authorize_external_requests",
            ),
            authorize_corpus_transmission=_strict_bool(
                ed_obj.get("authorize_corpus_transmission", False),
                f"{label}.external_disclosure.authorize_corpus_transmission",
            ),
            authorize_repeated_sends=_strict_bool(
                ed_obj.get("authorize_repeated_sends", False),
                f"{label}.external_disclosure.authorize_repeated_sends",
            ),
            authorize_loopback_http=_strict_bool(
                ed_obj.get("authorize_loopback_http", False),
                f"{label}.external_disclosure.authorize_loopback_http",
            ),
        )

    assert isinstance(frozen_cfg, Mapping)
    return ConditionSpec(
        condition_id=condition_id,
        phase=phase,
        strategy=strategy,
        config=frozen_cfg,
        epochs=tuple(epochs),
        lanes=lanes,
        max_active_lanes=max_active_lanes,
        repetitions=repetitions,
        query_schedule=query_schedule,
        evaluator=evaluator,
        cache_regime=cache_regime,
        rate_limit=rate_limit,
        retry=retry,
        external_disclosure=ext_disclosure,
    )


def build_epoch_experiment_config(
    condition: ConditionSpec, snapshot: SnapshotSpec, resolved_dataset_dir: str | None = None
) -> ExperimentConfig:
    """Construct validated single-strategy schema-1 ExperimentConfig for a condition/epoch."""
    raw: dict[str, Json] = thaw_json(condition.config)  # type: ignore[assignment]
    if snapshot.source_kind == "builtin":
        assert snapshot.builtin is not None
        raw["dataset"] = {"builtin": snapshot.builtin}
    else:
        if resolved_dataset_dir is None:
            raw["dataset"] = {"builtin": "reference-v1"}
        else:
            raw["dataset"] = {"path": resolved_dataset_dir}
    raw["strategies"] = {"enabled": [condition.strategy]}
    try:
        cfg = ExperimentConfig.from_dict(raw)
    except ConfigError as exc:
        raise OperationsError(
            f"condition {condition.condition_id!r} invalid ExperimentConfig: {exc}"
        ) from None
    if cfg.schema_version != 1 or cfg.strategies != (condition.strategy,):
        raise OperationsError(
            f"condition {condition.condition_id!r}: requires schema_version 1 and single strategy"
        )
    return cfg


def _validate_plan_ceilings_and_matrix(
    plan: ParsedOperationalPlan, snap_by_id: Mapping[str, SnapshotSpec]
) -> None:
    total_lane_epochs = 0
    explicit_slots_bound = 0
    worst_case_attempts_bound = 0

    for cond in plan.conditions:
        raw_prov = cond.config.get("provider")
        if isinstance(raw_prov, Mapping) and raw_prov.get("kind") == "anthropic":
            raise OperationsError(
                f"condition {cond.condition_id!r}: provider 'anthropic' excluded in operational v1"
            )
        raw_emb = cond.config.get("embedding")
        if (
            cond.strategy == "dense_rag"
            and isinstance(raw_emb, Mapping)
            and raw_emb.get("kind") not in (None, "offline")
        ):
            raise OperationsError(
                f"condition {cond.condition_id!r}: remote embeddings are excluded in operational v1"
            )
        # Preflight compatibility matrix independent of runtime files.
        cfg = build_epoch_experiment_config(cond, snap_by_id[cond.epochs[0].snapshot_id])
        if cfg.provider_identity.kind == "anthropic":
            raise OperationsError(
                f"condition {cond.condition_id!r}: provider 'anthropic' excluded in operational v1"
            )
        if cond.strategy == "cag":
            if cond.lanes > 1 or cond.max_active_lanes > 1:
                raise OperationsError(
                    f"condition {cond.condition_id!r}: concurrent CAG excluded in operational v1"
                )
            if cond.retry.max_attempts_per_slot > 1 or cond.retry.policy != RETRY_POLICY_NONE:
                raise OperationsError(
                    f"condition {cond.condition_id!r}: retry CAG is excluded in operational v1"
                )
            if cfg.provider_identity.kind == "openai_compatible":
                raise OperationsError(
                    f"condition {cond.condition_id!r}: openai_compatible CAG excluded in v1"
                )
        if cond.strategy == "dense_rag" and cfg.embedding_identity.kind != "offline":
            raise OperationsError(
                f"condition {cond.condition_id!r}: remote embeddings are excluded in operational v1"
            )
        # Three-layer external authorization is verified at execution preflight in operations.py
        # (ExperimentConfig + ExternalDisclosureSpec + runtime OperationalAuthorization).

        # Verify epoch snapshot progression & evaluator profile references.
        prev_snap: SnapshotSpec | None = None
        for ep in cond.epochs:
            curr_snap = snap_by_id[ep.snapshot_id]
            eval_snap = snap_by_id[ep.eval_snapshot_id or ep.snapshot_id]
            if cond.evaluator == "eval-v2" and (
                eval_snap.reference_profile_builtin is None
                and eval_snap.reference_profile_path is None
            ):
                raise OperationsError(
                    f"condition {cond.condition_id!r}: eval-v2 requires reference_profile on "
                    f"snapshot {eval_snap.snapshot_id!r}"
                )
            if cond.evaluator == "code-exact-v1":
                if (
                    eval_snap.reference_profile_builtin is None
                    and eval_snap.reference_profile_path is None
                ) or (
                    eval_snap.code_profile_builtin is None and eval_snap.code_profile_path is None
                ):
                    raise OperationsError(
                        f"condition {cond.condition_id!r}: code-exact-v1 requires "
                        "reference and code profiles"
                    )
            if prev_snap is not None and not ep.is_stale_control:
                if curr_snap.lineage_id != prev_snap.lineage_id:
                    raise OperationsError(
                        f"condition {cond.condition_id!r}: cross-lineage epoch transition without "
                        "is_stale_control"
                    )
                if curr_snap.epoch < prev_snap.epoch:
                    raise OperationsError(
                        f"condition {cond.condition_id!r}: snapshot epoch regressed from "
                        f"{prev_snap.epoch} to {curr_snap.epoch} without is_stale_control"
                    )
            prev_snap = curr_snap

        lane_epochs = cond.lanes * len(cond.epochs)
        total_lane_epochs += lane_epochs
        if total_lane_epochs > MAX_INSTANTIATED_LANE_STATE:
            raise OperationsError("cumulative instantiated lane state exceeds preflight ceiling")

        if isinstance(cond.query_schedule, tuple):
            sched_len = len(cond.query_schedule)
            cond_slots = lane_epochs * cond.repetitions * sched_len
            explicit_slots_bound += cond_slots
            worst_case_attempts_bound += cond_slots * cond.retry.max_attempts_per_slot

    if explicit_slots_bound > MAX_LOGICAL_SLOTS:
        raise OperationsError("scheduled logical slots exceed global ceiling 10,000")
    if worst_case_attempts_bound > MAX_GENERATION_ATTEMPTS:
        raise OperationsError("worst-case generation attempts exceed global ceiling 30,000")
    if plan.budgets.enforcement == "preflight_and_admission":
        if explicit_slots_bound > plan.budgets.max_logical_slots:
            raise OperationsError("scheduled logical slots exceed plan.budgets.max_logical_slots")
        if worst_case_attempts_bound > plan.budgets.max_generation_attempts:
            raise OperationsError(
                "worst-case generation attempts exceed plan.budgets.max_generation_attempts"
            )


def _is_loopback_http_url(base_url: str) -> bool:
    parts = urlsplit(base_url)
    return parts.scheme.lower() == "http" and (parts.hostname or "").lower() in (
        "127.0.0.1",
        "localhost",
        "::1",
    )


def validate_external_authorizations(
    plan: ParsedOperationalPlan,
    *,
    authorize_external_requests: bool,
    authorize_corpus_transmission: bool,
    authorize_repeated_sends: bool,
    authorize_loopback_http: bool,
    authorize_injected_provider: bool,
    has_provider_factory: bool,
    has_embedding_factory: bool,
) -> None:
    """Enforce three-layer external/injected authorization prior to worker allocation."""
    snap_by_id = {s.snapshot_id: s for s in plan.snapshots}
    for cond in plan.conditions:
        cfg = build_epoch_experiment_config(cond, snap_by_id[cond.epochs[0].snapshot_id])
        settings = cfg.provider_settings
        if (has_provider_factory or has_embedding_factory) and not authorize_injected_provider:
            raise AuthorizationError(
                f"condition {cond.condition_id!r}: injected factory requires "
                "authorize_injected_provider=True"
            )
        if has_provider_factory and not cfg.table("provider").get(
            "authorize_injected_provider", False
        ):
            raise AuthorizationError(
                f"condition {cond.condition_id!r}: injected provider requires config "
                "provider.authorize_injected_provider=True"
            )
        if cond.strategy == "dense_rag" and has_embedding_factory:
            if not cfg.table("embedding").get("authorize_injected_provider", False):
                raise AuthorizationError(
                    f"condition {cond.condition_id!r}: injected embedding requires config "
                    "embedding.authorize_injected_provider=True"
                )
        if cfg.provider_identity.kind != "openai_compatible":
            continue

        ed = cond.external_disclosure
        if (
            not settings.get("authorize_external_requests", False)
            or not ed.authorize_external_requests
            or not authorize_external_requests
        ):
            raise AuthorizationError(
                f"condition {cond.condition_id!r}: external requests require three-layer "
                "authorize_external_requests consent"
            )
        if not ed.authorize_corpus_transmission or not authorize_corpus_transmission:
            raise AuthorizationError(
                f"condition {cond.condition_id!r}: external corpus transmission requires "
                "external_disclosure and runtime authorize_corpus_transmission=True"
            )
        if cond.retry.max_attempts_per_slot > 1 and (
            not ed.authorize_repeated_sends or not authorize_repeated_sends
        ):
            raise AuthorizationError(
                f"condition {cond.condition_id!r}: external retries require "
                "external_disclosure and runtime authorize_repeated_sends=True"
            )
        base_url = str(settings.get("base_url", ""))
        if _is_loopback_http_url(base_url) and (
            not settings.get("authorize_loopback_http", False)
            or not ed.authorize_loopback_http
            or not authorize_loopback_http
        ):
            raise AuthorizationError(
                f"condition {cond.condition_id!r}: loopback HTTP requires three-layer "
                "authorize_loopback_http consent"
            )


def validate_loaded_plan_datasets_and_budgets(
    plan: ParsedOperationalPlan,
    datasets_by_snapshot: Mapping[str, Dataset],
) -> None:
    """Validate dataset-dependent preflight checks once all snapshots are safely loaded."""
    snap_by_id = {s.snapshot_id: s for s in plan.snapshots}
    total_slots = 0
    total_worst_attempts = 0
    max_pending_events = 0
    total_events = 0

    for snap_spec in plan.snapshots:
        ds = datasets_by_snapshot[snap_spec.snapshot_id]
        if (
            snap_spec.expected_dataset_fingerprint is not None
            and ds.fingerprint != snap_spec.expected_dataset_fingerprint
        ):
            raise OperationsError(
                f"snapshot {snap_spec.snapshot_id!r}: dataset fingerprint mismatch"
            )

    for cond in plan.conditions:
        q_count = len(datasets_by_snapshot[cond.epochs[0].snapshot_id].questions)
        for ep in cond.epochs:
            ds = datasets_by_snapshot[ep.snapshot_id]
            if len(ds.questions) > MAX_SCHEDULE_LEN:
                raise OperationsError(
                    f"snapshot {ep.snapshot_id!r}: question count exceeds {MAX_SCHEDULE_LEN}"
                )
            q_ids = {q.id for q in ds.questions}
            if isinstance(cond.query_schedule, tuple):
                missing_ids = [qid for qid in cond.query_schedule if qid not in q_ids]
                if missing_ids:
                    raise OperationsError(
                        f"condition {cond.condition_id!r}: unknown question_id in schedule: "
                        f"{missing_ids[0]!r}"
                    )
            else:
                q_count = len(ds.questions)

        sched_len = len(cond.query_schedule) if isinstance(cond.query_schedule, tuple) else q_count
        per_lane_slots = len(cond.epochs) * cond.repetitions * sched_len
        if cond.cache_regime is not None and cond.cache_regime.inter_slot_step_seconds is not None:
            step_len = len(cond.cache_regime.inter_slot_step_seconds)
            if step_len not in (1, sched_len, cond.repetitions * sched_len, per_lane_slots):
                raise OperationsError(
                    f"condition {cond.condition_id!r}: inter_slot_step_seconds length {step_len} "
                    "does not align with schedule"
                )

        # Verify question population alignment across epochs unless stale control.
        ep0_qids = [q.id for q in datasets_by_snapshot[cond.epochs[0].snapshot_id].questions]
        if isinstance(cond.query_schedule, str):
            for ep in cond.epochs[1:]:
                cur_qids = [q.id for q in datasets_by_snapshot[ep.snapshot_id].questions]
                if cur_qids != ep0_qids and not ep.is_stale_control:
                    raise OperationsError(
                        f"condition {cond.condition_id!r}: question IDs/order changed under "
                        "'dataset_order' without explicit query_schedule"
                    )

        cond_slots = cond.lanes * per_lane_slots
        cond_attempts = cond_slots * cond.retry.max_attempts_per_slot
        total_slots += cond_slots
        total_worst_attempts += cond_attempts

        cond_pending = cond.max_active_lanes * cond_attempts + cond.max_active_lanes * len(
            cond.epochs
        )
        if cond_pending > max_pending_events:
            max_pending_events = cond_pending
        total_events += cond_slots + cond_attempts + cond.lanes * len(cond.epochs)

    if total_slots > MAX_LOGICAL_SLOTS:
        raise OperationsError("total scheduled logical slots exceed 10,000 hard limit")
    if total_worst_attempts > MAX_GENERATION_ATTEMPTS:
        raise OperationsError("total worst-case generation attempts exceed 30,000 hard limit")
    if max_pending_events > MAX_PENDING_EVENTS:
        raise OperationsError("peak pending events exceed 100,000 hard limit")
    if total_events > MAX_EVENT_COUNT:
        raise OperationsError("cumulative event count exceeds 100,000 hard limit")

    if plan.budgets.enforcement == "preflight_and_admission":
        if total_slots > plan.budgets.max_logical_slots:
            raise OperationsError("total scheduled slots exceed plan.budgets.max_logical_slots")
        if total_worst_attempts > plan.budgets.max_generation_attempts:
            raise OperationsError(
                "total worst-case generation attempts exceed plan.budgets.max_generation_attempts"
            )
    _ = snap_by_id


def _doc_content_digest(text: str, title: str | None) -> str:
    return fingerprint({"text": text, "title": title})


def _dataset_corpus_digest(ds: Dataset) -> str:
    rows = [
        {
            "id": d.id,
            "title": d.title,
            "text": d.text,
            "metadata_json": d.metadata_json,
            "metadata_supplied": d._metadata_supplied,
        }
        for d in ds.corpus
    ]
    return fingerprint({"corpus": rows})


def _dataset_annotations_digest(ds: Dataset) -> str:
    rows = [
        {
            "question_id": a.question_id,
            "answerable": a.answerable,
            "expected_answers": list(a.expected_answers),
            "evidence": [e.to_dict() for e in a.evidence],
            "category": a.category,
        }
        for a in ds.annotations
    ]
    return fingerprint({"annotations": rows})


def _dataset_questions_digest(ds: Dataset) -> str:
    return fingerprint({"questions": [{"id": q.id, "text": q.text} for q in ds.questions]})


def compute_snapshot_diff(
    prev_ds: Dataset,
    curr_ds: Dataset,
    *,
    prev_alias: str,
    curr_alias: str,
    condition_alias: str,
    prev_epoch_alias: str,
    curr_epoch_alias: str,
) -> dict[str, Json]:
    """Deterministically compare two immutable Dataset snapshots across corpus and annotations."""
    prev_docs = {d.id: d for d in prev_ds.corpus}
    curr_docs = {d.id: d for d in curr_ds.corpus}
    prev_order = [d.id for d in prev_ds.corpus]
    curr_order = [d.id for d in curr_ds.corpus]

    added = sum(1 for did in curr_docs if did not in prev_docs)
    removed = sum(1 for did in prev_docs if did not in curr_docs)
    changed_content = 0
    changed_metadata_only = 0
    unchanged = 0

    for did, prev_doc in prev_docs.items():
        curr_doc = curr_docs.get(did)
        if curr_doc is None:
            continue
        if _doc_content_digest(prev_doc.text, prev_doc.title) != _doc_content_digest(
            curr_doc.text, curr_doc.title
        ):
            changed_content += 1
        elif (prev_doc.metadata_json, prev_doc._metadata_supplied) != (
            curr_doc.metadata_json,
            curr_doc._metadata_supplied,
        ):
            changed_metadata_only += 1
        else:
            unchanged += 1

    corpus_content_changed = added > 0 or removed > 0 or changed_content > 0
    corpus_order_changed = prev_order != curr_order
    corpus_metadata_changed = changed_metadata_only > 0
    questions_changed = _dataset_questions_digest(prev_ds) != _dataset_questions_digest(curr_ds)
    annotations_changed = _dataset_annotations_digest(prev_ds) != _dataset_annotations_digest(
        curr_ds
    )
    annotations_only_changed = (
        not corpus_content_changed
        and not corpus_order_changed
        and not corpus_metadata_changed
        and not questions_changed
        and annotations_changed
    )

    return {
        "condition_alias": condition_alias,
        "from_epoch_alias": prev_epoch_alias,
        "to_epoch_alias": curr_epoch_alias,
        "from_snapshot_alias": prev_alias,
        "to_snapshot_alias": curr_alias,
        "added_doc_count": added,
        "removed_doc_count": removed,
        "changed_content_doc_count": changed_content,
        "changed_metadata_only_doc_count": changed_metadata_only,
        "unchanged_doc_count": unchanged,
        "corpus_content_changed": corpus_content_changed,
        "corpus_order_changed": corpus_order_changed,
        "corpus_metadata_changed": corpus_metadata_changed,
        "annotations_only_changed": annotations_only_changed,
    }


def _strict_opt_int(value: Json, label: str, *, minimum: int, maximum: int) -> int | None:
    if value is None:
        return None
    return _strict_int(value, label, minimum=minimum, maximum=maximum)


def _strict_decimal_str(value: Json, label: str) -> str:
    if type(value) is not str or len(value) > 64 or _MONEY_DEC_RE.fullmatch(value) is None:
        raise OperationsError(f"{label}: expected canonical non-negative decimal string")
    try:
        Decimal(value)
    except InvalidOperation:
        raise OperationsError(f"{label}: invalid decimal value") from None
    return value


def _validate_closed_economics_summary(
    econ_obj: Mapping[str, Json],
    counts_obj: Mapping[str, Json],
    evaluator: str,
    label: str,
) -> None:
    _check_fields(
        econ_obj,
        {
            "state",
            "reason",
            "currency",
            "pricing_id",
            "pricing_version",
            "complete_total",
            "known_subtotal",
            "missing_usage_attempts",
            "incomplete_reasons",
            "components",
            "provenance_totals",
            "cost_per_success",
            "cost_per_attempt",
        },
        set(),
        label,
    )
    state = _strict_id(econ_obj["state"], f"{label}.state", max_len=32)
    if state not in ("complete", "partial", "unavailable"):
        raise OperationsError(f"{label}.state: invalid economics state")
    missing_usage = _strict_int(
        econ_obj["missing_usage_attempts"],
        f"{label}.missing_usage_attempts",
        minimum=0,
        maximum=MAX_GENERATION_ATTEMPTS,
    )
    reasons_raw = _as_strict_array(
        econ_obj["incomplete_reasons"], f"{label}.incomplete_reasons", min_len=0, max_len=32
    )
    reasons = [
        _strict_id(r, f"{label}.incomplete_reasons[{i}]", max_len=64)
        for i, r in enumerate(reasons_raw)
    ]

    pricing_id = econ_obj["pricing_id"]
    pricing_ver = econ_obj["pricing_version"]
    currency = econ_obj["currency"]
    if pricing_id is None and pricing_ver is None:
        if currency is not None:
            raise OperationsError(f"{label}.currency: must be null without pricing")
    elif pricing_id is not None and pricing_ver is not None:
        _strict_id(pricing_id, f"{label}.pricing_id", max_len=128)
        _strict_id(pricing_ver, f"{label}.pricing_version", max_len=64)
        _strict_id(currency, f"{label}.currency", max_len=16)
    else:
        raise OperationsError(f"{label}: pricing_id and pricing_version must agree on nullability")

    if state == "complete":
        if econ_obj["reason"] is not None or reasons:
            raise OperationsError(f"{label}: complete economics cannot carry incomplete_reasons")
        if missing_usage != 0 or pricing_id is None:
            raise OperationsError(f"{label}: complete economics invalid without pricing/usage")
        subtotal = _strict_decimal_str(econ_obj["known_subtotal"], f"{label}.known_subtotal")
        comp_total = _strict_decimal_str(econ_obj["complete_total"], f"{label}.complete_total")
        if comp_total != subtotal:
            raise OperationsError(f"{label}: complete_total disagrees with known_subtotal")
    else:
        if econ_obj["complete_total"] is not None:
            raise OperationsError(
                f"{label}: incomplete/unavailable economics cannot report complete_total"
            )
        reason = _strict_id(econ_obj["reason"], f"{label}.reason", max_len=64)
        if not reasons or reasons[0] != reason:
            raise OperationsError(f"{label}: reason must lead incomplete_reasons")

    comp_obj = _as_strict_object(econ_obj["components"], f"{label}.components")
    prov_obj = _as_strict_object(econ_obj["provenance_totals"], f"{label}.provenance_totals")
    expected_comp_keys = {
        "preparation",
        "query_embedding",
        "generation_ordinary",
        "cache_write",
        "cache_read",
        "fixed_infrastructure",
    }
    if state == "unavailable" and econ_obj["known_subtotal"] is None:
        if comp_obj or prov_obj:
            raise OperationsError(
                f"{label}: unavailable economics cannot carry component breakdown"
            )
    else:
        subtotal_str = _strict_decimal_str(econ_obj["known_subtotal"], f"{label}.known_subtotal")
        _check_fields(comp_obj, expected_comp_keys, set(), f"{label}.components")
        comp_sum = Decimal(0)
        for ck in expected_comp_keys:
            comp_sum += Decimal(_strict_decimal_str(comp_obj[ck], f"{label}.components.{ck}"))
        if comp_sum != Decimal(subtotal_str):
            raise OperationsError(
                f"{label}: economics components sum disagrees with known_subtotal"
            )
        prov_sum = Decimal(0)
        for pk, pv in prov_obj.items():
            if pk not in PROVENANCE_KEYS:
                raise OperationsError(f"{label}.provenance_totals: invalid origin key")
            prov_sum += Decimal(_strict_decimal_str(pv, f"{label}.provenance_totals.{pk}"))
        if prov_sum != Decimal(subtotal_str):
            raise OperationsError(f"{label}: provenance_totals sum disagrees with known_subtotal")

    for unit_key in ("cost_per_success", "cost_per_attempt"):
        uobj = _as_strict_object(econ_obj[unit_key], f"{label}.{unit_key}")
        _check_fields(uobj, {"state", "currency", "value", "reason"}, set(), f"{label}.{unit_key}")
        ust = _strict_id(uobj["state"], f"{label}.{unit_key}.state", max_len=32)
        if ust not in ("known", "undefined", "unavailable"):
            raise OperationsError(f"{label}.{unit_key}.state: invalid unit cost state")
        if uobj["currency"] != currency:
            raise OperationsError(f"{label}.{unit_key}.currency: mismatch against outer currency")
        if ust == "known":
            if state != "complete" or uobj["reason"] is not None:
                raise OperationsError(
                    f"{label}.{unit_key}: known requires complete state and null reason"
                )
            _strict_decimal_str(uobj["value"], f"{label}.{unit_key}.value")
        else:
            if uobj["value"] is not None:
                raise OperationsError(
                    f"{label}.{unit_key}: undefined/unavailable requires null value"
                )
            _strict_id(uobj["reason"], f"{label}.{unit_key}.reason", max_len=64)

    cps = _as_strict_object(econ_obj["cost_per_success"], f"{label}.cost_per_success")
    cpa = _as_strict_object(econ_obj["cost_per_attempt"], f"{label}.cost_per_attempt")
    if state != "complete":
        if cps["state"] != "unavailable" or cpa["state"] != "unavailable":
            raise OperationsError(f"{label}: unit economics must be unavailable when incomplete")
    else:
        scaled_total = int(Decimal(str(econ_obj["complete_total"])) * Decimal(10**24))
        q_succ = int(counts_obj["quality_success_count"])  # type: ignore[arg-type]
        p_att = int(counts_obj["total_physical_attempts"])  # type: ignore[arg-type]
        if evaluator == "none" or int(counts_obj["evaluation_unavailable_slots"]) > 0:  # type: ignore[arg-type]
            if cps["state"] != "unavailable":
                raise OperationsError(
                    f"{label}.cost_per_success: must be unavailable without evaluation"
                )
        elif q_succ <= 0:
            if cps["state"] != "undefined":
                raise OperationsError(
                    f"{label}.cost_per_success: must be undefined at zero successes"
                )
        elif cps["state"] != "known" or cps["value"] != _divide_scaled_24_to_decimal_str(
            scaled_total, q_succ
        ):
            raise OperationsError(
                f"{label}.cost_per_success: value disagrees with complete_total / quality_success"
            )
        if p_att <= 0:
            if cpa["state"] != "undefined":
                raise OperationsError(
                    f"{label}.cost_per_attempt: must be undefined at zero attempts"
                )
        elif cpa["state"] != "known" or cpa["value"] != _divide_scaled_24_to_decimal_str(
            scaled_total, p_att
        ):
            raise OperationsError(
                f"{label}.cost_per_attempt: value disagrees with complete_total / attempts"
            )


def recompute_condition_summary_from_ledgers(
    *,
    condition_alias: str,
    strategy: str,
    evaluator: str,
    lanes_rows: Sequence[Mapping[str, Json]],
    slot_rows: Sequence[Mapping[str, Json]],
    attempt_rows: Sequence[Mapping[str, Json]],
    pricing: PricingModel | None,
    provider_identity: tuple[str, str] | None,
    embedding_identity: tuple[str, str] | None,
) -> dict[str, Json]:
    """Purely derive one ConditionSummary from normalized ledger records."""
    attempts_by_slot: dict[tuple[int, int, int, int], list[AttemptMetricInput]] = {}
    for row in attempt_rows:
        if row["condition_alias"] != condition_alias:
            continue
        key = (
            _strict_int(row["epoch_idx"], "epoch_idx", minimum=0, maximum=MAX_EPOCHS_PER_CONDITION),
            _strict_int(
                row["lane_index"], "lane_index", minimum=0, maximum=MAX_LANES_PER_CONDITION
            ),
            _strict_int(
                row["repetition_index"],
                "repetition_index",
                minimum=0,
                maximum=MAX_REPETITIONS_PER_LANE,
            ),
            _strict_int(row["slot_ordinal"], "slot_ordinal", minimum=1, maximum=MAX_LOGICAL_SLOTS),
        )
        raw_usage = row.get("usage")
        usage_obj: Usage | None = None
        if raw_usage is not None:
            u = _as_strict_object(raw_usage, "attempt.usage")
            _check_fields(u, {"input_tokens", "output_tokens"}, set(), "attempt.usage")
            in_tok = _strict_opt_int(
                u["input_tokens"], "attempt.usage.input_tokens", minimum=0, maximum=10**18
            )
            out_tok = _strict_opt_int(
                u["output_tokens"], "attempt.usage.output_tokens", minimum=0, maximum=10**18
            )
            usage_obj = Usage(input_tokens=in_tok, output_tokens=out_tok)
        raw_cu = row.get("cache_usage")
        cu_dict: dict[str, int] | None = None
        if raw_cu is not None:
            cu_obj = _as_strict_object(raw_cu, "attempt.cache_usage")
            _check_fields(
                cu_obj, set(), {"ordinary", "write", "read", "output"}, "attempt.cache_usage"
            )
            cu_dict = {
                k: _strict_int(v, f"attempt.cache_usage.{k}", minimum=0, maximum=10**18)
                for k, v in cu_obj.items()
            }
        raw_te = row.get("transport_entered")
        te_flag = _strict_bool(raw_te, "attempt.transport_entered") if raw_te is not None else None
        raw_pi = row.get("provider_invoked")
        pi_flag = _strict_bool(raw_pi, "attempt.provider_invoked") if raw_pi is not None else True
        attempts_by_slot.setdefault(key, []).append(
            AttemptMetricInput(
                attempt_ordinal=int(row["attempt_ordinal"]),  # type: ignore[arg-type]
                attempt_origin=str(row["attempt_origin"]),
                permit_admitted_ns=int(row["permit_admitted_ns"]),  # type: ignore[arg-type]
                start_ns=int(row["start_ns"]),  # type: ignore[arg-type]
                finish_ns=int(row["finish_ns"]),  # type: ignore[arg-type]
                status=str(row["status"]),
                failure_category=(
                    str(row["failure_category"]) if row["failure_category"] is not None else None
                ),
                usage=usage_obj,
                cache_usage=cu_dict,
                transport_entered=te_flag,
                provider_invoked=pi_flag,
            )
        )

    lane_inputs: list[LaneMetricInput] = []
    for row in lanes_rows:
        if row["condition_alias"] != condition_alias:
            continue
        raw_prep_ms = row["prep_ms"]
        prep_ms = float(raw_prep_ms) if raw_prep_ms is not None else None  # type: ignore[arg-type]
        raw_emb_toks = row.get("corpus_embedding_tokens")
        raw_samples = row.get("preparation_ms_samples")
        samples_tuple: tuple[float, ...] = ()
        if isinstance(raw_samples, list):
            samples_tuple = tuple(float(v) for v in raw_samples)  # type: ignore[arg-type]
        raw_pruns = row.get("preparation_runs")
        raw_pcomp = row.get("preparations_completed")
        raw_pfail = row.get("preparations_failed", 0)
        raw_pint = row.get("preparations_interrupted", 0)
        raw_pna = row.get("preparations_not_applicable", 0)
        lane_inputs.append(
            LaneMetricInput(
                prep_status=str(row["prep_status"]),
                prep_ms=prep_ms,
                admitted_ns=int(row["admitted_ns"]),  # type: ignore[arg-type]
                finish_ns=int(row["finish_ns"]),  # type: ignore[arg-type]
                corpus_embedding_tokens=(int(raw_emb_toks) if type(raw_emb_toks) is int else None),
                corpus_embedding_cost_unknown=bool(row.get("corpus_embedding_cost_unknown", False)),
                preparation_runs=(int(raw_pruns) if type(raw_pruns) is int else None),
                preparation_ms_samples=samples_tuple,
                preparations_completed=(int(raw_pcomp) if type(raw_pcomp) is int else None),
                preparations_failed=(int(raw_pfail) if type(raw_pfail) is int else 0),
                preparations_interrupted=(int(raw_pint) if type(raw_pint) is int else 0),
                preparations_not_applicable=(int(raw_pna) if type(raw_pna) is int else 0),
            )
        )

    slot_inputs: list[SlotMetricInput] = []
    cache_writes = 0
    cache_reads = 0
    cache_ordinary = 0
    cache_output = 0
    cache_hits = 0
    cache_misses = 0
    cache_session_resets = 0

    for row in slot_rows:
        if row["condition_alias"] != condition_alias:
            continue
        key = (
            int(row["epoch_idx"]),  # type: ignore[arg-type]
            int(row["lane_index"]),  # type: ignore[arg-type]
            int(row["repetition_index"]),  # type: ignore[arg-type]
            int(row["slot_ordinal"]),  # type: ignore[arg-type]
        )
        slot_attempts = tuple(
            sorted(attempts_by_slot.get(key, ()), key=lambda a: a.attempt_ordinal)
        )
        raw_qemb = row.get("query_embedding_tokens")
        slot_inputs.append(
            SlotMetricInput(
                logical_status=str(row["logical_status"]),
                logical_reason=str(row["logical_reason"]),
                evaluation_status=str(row["evaluation_status"]),
                quality_success=(
                    bool(row["quality_success"]) if row["quality_success"] is not None else None
                ),
                attempt_count=int(row["attempt_count"]),  # type: ignore[arg-type]
                recovered_via_retry=bool(row["recovered_via_retry"]),
                admitted_ns=(
                    int(row["admitted_ns"]) if row.get("admitted_ns") is not None else None  # type: ignore[arg-type]
                ),
                first_start_ns=(
                    int(row["first_start_ns"]) if row.get("first_start_ns") is not None else None  # type: ignore[arg-type]
                ),
                finish_ns=(
                    int(row["finish_ns"]) if row.get("finish_ns") is not None else None  # type: ignore[arg-type]
                ),
                logical_service_ns=(
                    int(row["logical_service_ns"])  # type: ignore[arg-type]
                    if row.get("logical_service_ns") is not None
                    else None
                ),
                attempts=slot_attempts,
                query_embedding_tokens=(int(raw_qemb) if type(raw_qemb) is int else None),
                query_embedding_cost_unknown=bool(row.get("query_embedding_cost_unknown", False)),
                evaluation_outcome=str(row["evaluation_outcome"]),
            )
        )
        raw_cache = row.get("cache")
        if isinstance(raw_cache, Mapping):
            cu = raw_cache.get("usage")
            if isinstance(cu, Mapping):
                cache_ordinary += int(cu.get("ordinary") or 0)  # type: ignore[arg-type]
                cache_writes += int(cu.get("write") or 0)  # type: ignore[arg-type]
                cache_reads += int(cu.get("read") or 0)  # type: ignore[arg-type]
                cache_output += int(cu.get("output") or 0)  # type: ignore[arg-type]
            activity = raw_cache.get("activity")
            if activity == "read":
                cache_hits += 1
            elif activity in ("write", "miss"):
                cache_misses += 1
            if raw_cache.get("session_reset") is True:
                cache_session_resets += 1

    metrics = compute_condition_metrics(
        strategy=strategy,
        evaluator=evaluator,
        pricing=pricing,
        provider_identity=provider_identity,
        embedding_identity=embedding_identity,
        lanes=lane_inputs,
        slots=slot_inputs,
    )
    metrics["condition_alias"] = condition_alias
    metrics["cache"] = {
        "cache_hits": cache_hits,
        "cache_misses_or_writes": cache_misses,
        "session_resets": cache_session_resets,
        "ordinary_tokens": cache_ordinary,
        "cache_write_tokens": cache_writes,
        "cache_read_tokens": cache_reads,
        "output_tokens": cache_output,
    }
    return metrics


def derive_study_totals(
    conditions: Sequence[Mapping[str, Json]],
    *,
    lanes: Sequence[Mapping[str, Json]] = (),
    budget_slot_exhausted: bool,
    budget_attempt_exhausted: bool,
    stop_reason: str | None,
    max_logical_slots: int,
    max_generation_attempts: int,
    max_study_deadline_seconds: float,
) -> dict[str, Json]:
    """Recompute reconciled global slot, attempt, and deadline overshoot totals."""
    keys = (
        "scheduled_slots",
        "admitted_slots",
        "attempted_slots",
        "completed_slots",
        "failed_slots",
        "incompatible_slots",
        "skipped_slots",
        "interrupted_slots",
        "unstarted_slots",
        "evaluated_slots",
        "quality_success_count",
        "consumed_attempt_permits",
        "provider_invocations",
        "observed_transport_entries",
        "simulated_starts",
        "no_send_attempts",
        "total_physical_attempts",
        "completed_attempts",
        "failed_attempts",
        "terminal_attempts",
        "interrupted_attempts",
        "retry_attempts",
        "recovered_via_retry_slots",
    )
    totals: dict[str, Json] = {k: 0 for k in keys}
    for cond in conditions:
        counts = _as_strict_object(cond["counts"], "condition.counts")
        for k in keys:
            totals[k] = int(totals[k]) + int(counts[k])  # type: ignore[arg-type]

    admitted_slots = int(totals["admitted_slots"])  # type: ignore[arg-type]
    consumed_permits = int(totals["consumed_attempt_permits"])  # type: ignore[arg-type]
    if lanes:
        min_adm = min(int(ln["admitted_ns"]) for ln in lanes)  # type: ignore[arg-type]
        max_fin = max(int(ln["finish_ns"]) for ln in lanes)  # type: ignore[arg-type]
        study_elapsed_ns = max(0, max_fin - min_adm)
    else:
        study_elapsed_ns = 0
    deadline_span_ns = int(round(max_study_deadline_seconds * 1_000_000_000))
    deadline_overshoot_ns = max(0, study_elapsed_ns - deadline_span_ns)
    totals["budget_slot_exhausted"] = budget_slot_exhausted
    totals["budget_attempt_exhausted"] = budget_attempt_exhausted
    totals["stop_reason"] = stop_reason
    totals["max_logical_slots"] = max_logical_slots
    totals["max_generation_attempts"] = max_generation_attempts
    totals["max_study_deadline_seconds"] = max_study_deadline_seconds
    totals["study_elapsed_ns"] = study_elapsed_ns
    totals["deadline_overshoot_ns"] = deadline_overshoot_ns
    totals["deadline_overshoot_s"] = deadline_overshoot_ns / 1_000_000_000
    totals["slot_overshoot"] = max(0, admitted_slots - max_logical_slots)
    totals["attempt_overshoot"] = max(0, consumed_permits - max_generation_attempts)
    return totals


def _validate_slot_cache_obj(raw_cache: Json, label: str) -> None:
    co = _as_strict_object(raw_cache, label)
    _check_fields(
        co,
        {"policy", "source", "prefix_sha256", "attempt", "activity", "usage", "session_reset"},
        set(),
        label,
    )
    policy = _strict_id(co["policy"], f"{label}.policy", max_len=32)
    if policy not in CACHE_POLICIES:
        raise OperationsError(f"{label}.policy: unsupported value")
    source = _strict_id(co["source"], f"{label}.source", max_len=32)
    if source not in CACHE_SOURCES:
        raise OperationsError(f"{label}.source: unsupported value")
    if co["prefix_sha256"] is not None:
        _strict_hex_sha256(co["prefix_sha256"], f"{label}.prefix_sha256")
    if co["attempt"] is not None:
        _strict_int(co["attempt"], f"{label}.attempt", minimum=1, maximum=MAX_LOGICAL_SLOTS)
    if co["activity"] is not None:
        act = _strict_id(co["activity"], f"{label}.activity", max_len=32)
        if act not in CACHE_ACTIVITIES:
            raise OperationsError(f"{label}.activity: unsupported value")
    _strict_bool(co["session_reset"], f"{label}.session_reset")
    if co["usage"] is not None:
        uo = _as_strict_object(co["usage"], f"{label}.usage")
        _check_fields(uo, {"ordinary", "write", "read", "output"}, set(), f"{label}.usage")
        for ck in ("ordinary", "write", "read", "output"):
            _strict_opt_int(uo[ck], f"{label}.usage.{ck}", minimum=0, maximum=10**18)


def validate_operational_study_payload(
    data: Mapping[str, Json],
    *,
    pricing: PricingModel | None = None,
    check_economics_when_pricing_absent: bool = False,
) -> dict[str, Json]:
    """Validate closed schema, digest, referential integrity, intervals, and recomputation."""
    _check_fields(
        data,
        {
            "schema",
            "study_id",
            "plan_semantic_digest",
            "workload_model",
            "publication_state",
            "source_binding_tier",
            "environment",
            "snapshots",
            "epoch_diffs",
            "lanes",
            "slot_ledger",
            "attempt_ledger",
            "conditions",
            "study_totals",
            "child_bundle_bindings",
            "limitations",
            "content_sha256",
        },
        set(),
        "study",
    )
    if _strict_id(data["schema"], "study.schema") != OPERATIONAL_STUDY_SCHEMA:
        raise OperationsError(f"study.schema: expected {OPERATIONAL_STUDY_SCHEMA!r}")
    _strict_id(data["study_id"], "study.study_id", max_len=64)
    _strict_hex_sha256(data["plan_semantic_digest"], "study.plan_semantic_digest")
    if _strict_id(data["workload_model"], "study.workload_model") != OPERATIONAL_WORKLOAD_MODEL:
        raise OperationsError("study.workload_model invalid")
    pub_state = _strict_id(data["publication_state"], "study.publication_state")
    if pub_state not in PUBLICATION_STATES:
        raise OperationsError(f"study.publication_state invalid: {pub_state!r}")
    tier = _strict_id(data["source_binding_tier"], "study.source_binding_tier")
    if tier not in SOURCE_BINDING_TIERS:
        raise OperationsError(f"study.source_binding_tier invalid: {tier!r}")
    recorded_sha = _strict_hex_sha256(data["content_sha256"], "study.content_sha256")
    expected_sha = fingerprint(
        {k: v for k, v in data.items() if k not in ("content_sha256", "source_binding_tier")}
    )
    if recorded_sha != expected_sha:
        raise OperationsError("study.content_sha256 mismatch")

    env = _as_strict_object(data["environment"], "study.environment")
    _check_fields(
        env,
        {
            "python_version",
            "platform",
            "contextra_version",
            "clock_kind",
            "cache_clock_kind",
            "limits",
        },
        set(),
        "study.environment",
    )
    py_ver = _strict_id(env["python_version"], "study.environment.python_version", max_len=64)
    if _ENV_VERSION_RE.fullmatch(py_ver) is None:
        raise OperationsError("study.environment.python_version invalid")
    plat = _strict_id(env["platform"], "study.environment.platform", max_len=64)
    if plat not in PLATFORM_SYSTEMS:
        raise OperationsError("study.environment.platform invalid")
    ctx_ver = _strict_id(
        env["contextra_version"], "study.environment.contextra_version", max_len=64
    )
    if _ENV_VERSION_RE.fullmatch(ctx_ver) is None:
        raise OperationsError("study.environment.contextra_version invalid")
    if _strict_id(env["clock_kind"], "study.environment.clock_kind", max_len=64) not in CLOCK_KINDS:
        raise OperationsError("study.environment.clock_kind invalid")
    if (
        _strict_id(env["cache_clock_kind"], "study.environment.cache_clock_kind", max_len=64)
        not in CACHE_CLOCK_KINDS
    ):
        raise OperationsError("study.environment.cache_clock_kind invalid")
    limits_obj = _as_strict_object(env["limits"], "study.environment.limits")
    _check_fields(
        limits_obj,
        {
            "max_active_lanes",
            "max_conditions",
            "max_lanes_per_condition",
            "max_logical_slots",
            "max_generation_attempts",
            "max_attempts_per_slot",
            "max_study_deadline_seconds",
            "max_admitted_source_bytes",
        },
        set(),
        "study.environment.limits",
    )
    _strict_int(
        limits_obj["max_active_lanes"],
        "limits.max_active_lanes",
        minimum=1,
        maximum=MAX_ACTIVE_LANES,
    )
    _strict_int(
        limits_obj["max_conditions"], "limits.max_conditions", minimum=1, maximum=MAX_CONDITIONS
    )
    _strict_int(
        limits_obj["max_lanes_per_condition"],
        "limits.max_lanes_per_condition",
        minimum=1,
        maximum=MAX_LANES_PER_CONDITION,
    )
    _strict_int(
        limits_obj["max_logical_slots"],
        "limits.max_logical_slots",
        minimum=1,
        maximum=MAX_LOGICAL_SLOTS,
    )
    _strict_int(
        limits_obj["max_generation_attempts"],
        "limits.max_generation_attempts",
        minimum=1,
        maximum=MAX_GENERATION_ATTEMPTS,
    )
    _strict_int(
        limits_obj["max_attempts_per_slot"],
        "limits.max_attempts_per_slot",
        minimum=1,
        maximum=MAX_ATTEMPTS_PER_SLOT,
    )
    _strict_finite_number(
        limits_obj["max_study_deadline_seconds"],
        "limits.max_study_deadline_seconds",
        minimum=0.0,
        maximum=MAX_STUDY_DEADLINE_SECONDS,
        allow_zero=False,
    )
    _strict_int(
        limits_obj["max_admitted_source_bytes"],
        "limits.max_admitted_source_bytes",
        minimum=1,
        maximum=MAX_ADMITTED_SOURCE_BYTES,
    )

    snapshots = _as_strict_array(
        data["snapshots"], "study.snapshots", min_len=1, max_len=MAX_SNAPSHOTS
    )
    snap_map: dict[str, dict[str, Json]] = {}
    seen_lineages: dict[str, int] = {}
    total_snapshot_questions = 0
    for idx, s in enumerate(snapshots):
        so = _as_strict_object(s, f"snapshots[{idx}]")
        _check_fields(
            so,
            {
                "snapshot_alias",
                "lineage_alias",
                "epoch",
                "corpus_sha256",
                "questions_sha256",
                "annotations_sha256",
                "dataset_sha256",
                "schema_version",
                "document_count",
                "question_count",
            },
            {"reference_profile_sha256", "code_profile_sha256"},
            f"snapshots[{idx}]",
        )
        salias = _strict_id(so["snapshot_alias"], f"snapshots[{idx}].snapshot_alias", max_len=32)
        if salias != f"snap-{idx + 1:03d}" or _SNAP_ALIAS_RE.fullmatch(salias) is None:
            raise OperationsError(f"snapshots[{idx}]: non-canonical snapshot_alias")
        lalias = _strict_id(so["lineage_alias"], f"snapshots[{idx}].lineage_alias", max_len=32)
        lm = _LIN_ALIAS_RE.fullmatch(lalias)
        if lm is None:
            raise OperationsError(f"snapshots[{idx}]: invalid lineage_alias")
        if lalias not in seen_lineages:
            expected_l_ord = len(seen_lineages) + 1
            if int(lm.group(1)) != expected_l_ord:
                raise OperationsError(f"snapshots[{idx}]: non-canonical lineage_alias order")
            seen_lineages[lalias] = expected_l_ord
        _strict_int(so["epoch"], f"snapshots[{idx}].epoch", minimum=1, maximum=1_000)
        _strict_int(so["schema_version"], f"snapshots[{idx}].schema_version", minimum=1, maximum=3)
        _strict_int(
            so["document_count"], f"snapshots[{idx}].document_count", minimum=1, maximum=500_000
        )
        qc = _strict_int(
            so["question_count"],
            f"snapshots[{idx}].question_count",
            minimum=1,
            maximum=MAX_SCHEDULE_LEN,
        )
        total_snapshot_questions += qc
        _strict_hex_sha256(so["corpus_sha256"], f"snapshots[{idx}].corpus_sha256")
        _strict_hex_sha256(so["questions_sha256"], f"snapshots[{idx}].questions_sha256")
        _strict_hex_sha256(so["annotations_sha256"], f"snapshots[{idx}].annotations_sha256")
        _strict_hex_sha256(so["dataset_sha256"], f"snapshots[{idx}].dataset_sha256")
        if "reference_profile_sha256" in so:
            _strict_hex_sha256(
                so["reference_profile_sha256"], f"snapshots[{idx}].reference_profile_sha256"
            )
        if "code_profile_sha256" in so:
            _strict_hex_sha256(so["code_profile_sha256"], f"snapshots[{idx}].code_profile_sha256")
        snap_map[salias] = so

    conditions = _as_strict_array(
        data["conditions"], "study.conditions", min_len=1, max_len=MAX_CONDITIONS
    )
    cond_list: list[dict[str, Json]] = []
    cond_by_alias: dict[str, tuple[int, dict[str, Json]]] = {}
    for idx, c in enumerate(conditions):
        co = _as_strict_object(c, f"conditions[{idx}]")
        _check_fields(
            co,
            {
                "condition_alias",
                "phase",
                "strategy",
                "evaluator",
                "lanes",
                "max_active_lanes",
                "repetitions",
                "cache_regime_mode",
                "counts",
                "timing",
                "concurrency",
                "preparation",
                "distributions",
                "economics",
                "cache",
            },
            set(),
            f"conditions[{idx}]",
        )
        calias = _strict_id(co["condition_alias"], f"conditions[{idx}].condition_alias", max_len=32)
        if calias != f"cond-{idx + 1:03d}" or _COND_ALIAS_RE.fullmatch(calias) is None:
            raise OperationsError(f"conditions[{idx}]: non-canonical condition_alias")
        phase = _strict_id(co["phase"], f"conditions[{idx}].phase", max_len=64)
        if phase not in OPERATIONAL_PHASES:
            raise OperationsError(f"conditions[{idx}].phase invalid")
        strat = _strict_id(co["strategy"], f"conditions[{idx}].strategy", max_len=64)
        if strat not in OPERATIONAL_STRATEGIES:
            raise OperationsError(f"conditions[{idx}].strategy invalid")
        ev = _strict_id(co["evaluator"], f"conditions[{idx}].evaluator", max_len=64)
        if ev not in OPERATIONAL_EVALUATORS:
            raise OperationsError(f"conditions[{idx}].evaluator invalid")
        cmode = _strict_id(
            co["cache_regime_mode"], f"conditions[{idx}].cache_regime_mode", max_len=64
        )
        if cmode not in CACHE_REGIME_MODES:
            raise OperationsError(f"conditions[{idx}].cache_regime_mode invalid")
        lanes_n = _strict_int(
            co["lanes"], f"conditions[{idx}].lanes", minimum=1, maximum=MAX_LANES_PER_CONDITION
        )
        max_active = _strict_int(
            co["max_active_lanes"],
            f"conditions[{idx}].max_active_lanes",
            minimum=1,
            maximum=min(lanes_n, MAX_ACTIVE_LANES),
        )
        _strict_int(
            co["repetitions"],
            f"conditions[{idx}].repetitions",
            minimum=1,
            maximum=MAX_REPETITIONS_PER_LANE,
        )
        if strat == "cag" and (lanes_n != 1 or max_active != 1):
            raise OperationsError(f"conditions[{idx}]: concurrent CAG violates matrix")
        cond_list.append(co)
        cond_by_alias[calias] = (idx, co)

    diffs = _as_strict_array(data["epoch_diffs"], "study.epoch_diffs", min_len=0, max_len=2_048)
    for idx, d in enumerate(diffs):
        do = _as_strict_object(d, f"epoch_diffs[{idx}]")
        _check_fields(
            do,
            {
                "condition_alias",
                "from_epoch_alias",
                "to_epoch_alias",
                "from_snapshot_alias",
                "to_snapshot_alias",
                "added_doc_count",
                "removed_doc_count",
                "changed_content_doc_count",
                "changed_metadata_only_doc_count",
                "unchanged_doc_count",
                "corpus_content_changed",
                "corpus_order_changed",
                "corpus_metadata_changed",
                "annotations_only_changed",
            },
            set(),
            f"epoch_diffs[{idx}]",
        )
        d_calias = _strict_id(
            do["condition_alias"], f"epoch_diffs[{idx}].condition_alias", max_len=32
        )
        if d_calias not in cond_by_alias:
            raise OperationsError(f"epoch_diffs[{idx}]: unknown condition_alias")
        f_ep = _strict_id(
            do["from_epoch_alias"], f"epoch_diffs[{idx}].from_epoch_alias", max_len=32
        )
        t_ep = _strict_id(do["to_epoch_alias"], f"epoch_diffs[{idx}].to_epoch_alias", max_len=32)
        f_m = _EP_ALIAS_RE.fullmatch(f_ep)
        t_m = _EP_ALIAS_RE.fullmatch(t_ep)
        if f_m is None or t_m is None or int(t_m.group(1)) != int(f_m.group(1)) + 1:
            raise OperationsError(f"epoch_diffs[{idx}]: invalid epoch transition aliases")
        f_snap = _strict_id(
            do["from_snapshot_alias"], f"epoch_diffs[{idx}].from_snapshot_alias", max_len=32
        )
        t_snap = _strict_id(
            do["to_snapshot_alias"], f"epoch_diffs[{idx}].to_snapshot_alias", max_len=32
        )
        if f_snap not in snap_map or t_snap not in snap_map:
            raise OperationsError(f"epoch_diffs[{idx}]: unknown snapshot alias")
        added = _strict_int(
            do["added_doc_count"], f"epoch_diffs[{idx}].added_doc_count", minimum=0, maximum=500_000
        )
        removed = _strict_int(
            do["removed_doc_count"],
            f"epoch_diffs[{idx}].removed_doc_count",
            minimum=0,
            maximum=500_000,
        )
        changed_c = _strict_int(
            do["changed_content_doc_count"],
            f"epoch_diffs[{idx}].changed_content_doc_count",
            minimum=0,
            maximum=500_000,
        )
        changed_m = _strict_int(
            do["changed_metadata_only_doc_count"],
            f"epoch_diffs[{idx}].changed_metadata_only_doc_count",
            minimum=0,
            maximum=500_000,
        )
        unchanged = _strict_int(
            do["unchanged_doc_count"],
            f"epoch_diffs[{idx}].unchanged_doc_count",
            minimum=0,
            maximum=500_000,
        )
        c_chg = _strict_bool(
            do["corpus_content_changed"], f"epoch_diffs[{idx}].corpus_content_changed"
        )
        o_chg = _strict_bool(do["corpus_order_changed"], f"epoch_diffs[{idx}].corpus_order_changed")
        m_chg = _strict_bool(
            do["corpus_metadata_changed"], f"epoch_diffs[{idx}].corpus_metadata_changed"
        )
        a_only = _strict_bool(
            do["annotations_only_changed"], f"epoch_diffs[{idx}].annotations_only_changed"
        )
        if c_chg != (added > 0 or removed > 0 or changed_c > 0):
            raise OperationsError(
                f"epoch_diffs[{idx}]: corpus_content_changed disagrees with counts"
            )
        if m_chg != (changed_m > 0):
            raise OperationsError(
                f"epoch_diffs[{idx}]: corpus_metadata_changed disagrees with counts"
            )
        if a_only and (c_chg or o_chg or m_chg):
            raise OperationsError(
                f"epoch_diffs[{idx}]: annotations_only_changed contradicts corpus flag"
            )
        kept = changed_c + changed_m + unchanged
        if (
            kept + removed != int(snap_map[f_snap]["document_count"])  # type: ignore[arg-type]
            or kept + added != int(snap_map[t_snap]["document_count"])  # type: ignore[arg-type]
        ):
            raise OperationsError(f"epoch_diffs[{idx}]: document counts disagree with snapshots")

    lanes = _as_strict_array(
        data["lanes"], "study.lanes", min_len=0, max_len=MAX_INSTANTIATED_LANE_STATE
    )
    lane_list: list[dict[str, Json]] = []
    lane_by_key: dict[tuple[str, str, int], dict[str, Json]] = {}
    prev_lane_order: tuple[str, str, int] | None = None
    for idx, litem in enumerate(lanes):
        lo = _as_strict_object(litem, f"lanes[{idx}]")
        _check_fields(
            lo,
            {
                "condition_alias",
                "epoch_alias",
                "lane_index",
                "child_run_id",
                "child_relpath",
                "child_sha256",
                "prep_status",
                "prep_ms",
                "prep_origin",
                "status",
                "admitted_ns",
                "finish_ns",
            },
            {
                "corpus_embedding_tokens",
                "corpus_embedding_cost_unknown",
                "preparation_runs",
                "preparation_ms_samples",
                "preparations_completed",
                "preparations_failed",
                "preparations_interrupted",
                "preparations_not_applicable",
            },
            f"lanes[{idx}]",
        )
        calias = _strict_id(lo["condition_alias"], f"lanes[{idx}].condition_alias", max_len=32)
        if calias not in cond_by_alias:
            raise OperationsError(f"lanes[{idx}]: unknown condition_alias")
        _, cond_obj = cond_by_alias[calias]
        ealias = _strict_id(lo["epoch_alias"], f"lanes[{idx}].epoch_alias", max_len=32)
        em = _EP_ALIAS_RE.fullmatch(ealias)
        if em is None or not (1 <= int(em.group(1)) <= MAX_EPOCHS_PER_CONDITION):
            raise OperationsError(f"lanes[{idx}]: invalid epoch_alias")
        l_idx = _strict_int(
            lo["lane_index"],
            f"lanes[{idx}].lane_index",
            minimum=0,
            maximum=int(cond_obj["lanes"]) - 1,  # type: ignore[arg-type]
        )
        l_order = (calias, ealias, l_idx)
        if prev_lane_order is not None and l_order <= prev_lane_order:
            raise OperationsError(f"lanes[{idx}]: non-canonical order or duplicate lane key")
        prev_lane_order = l_order

        pstatus = _strict_id(lo["prep_status"], f"lanes[{idx}].prep_status", max_len=32)
        if pstatus not in PREP_STATUSES:
            raise OperationsError(f"lanes[{idx}]: invalid prep_status")
        porigin = _strict_id(lo["prep_origin"], f"lanes[{idx}].prep_origin", max_len=32)
        if porigin not in PREP_ORIGINS:
            raise OperationsError(f"lanes[{idx}]: invalid prep_origin")
        lstatus = _strict_id(lo["status"], f"lanes[{idx}].status", max_len=32)
        if lstatus not in LANE_STATUSES:
            raise OperationsError(f"lanes[{idx}]: invalid status")
        if lo["prep_ms"] is not None:
            _strict_finite_number(lo["prep_ms"], f"lanes[{idx}].prep_ms", minimum=0.0, maximum=1e12)
        if pstatus == "not_applicable" and lo["prep_ms"] is not None:
            raise OperationsError(f"lanes[{idx}]: not_applicable preparation cannot carry prep_ms")

        adm_ns = _strict_int(
            lo["admitted_ns"], f"lanes[{idx}].admitted_ns", minimum=0, maximum=10**18
        )
        fin_ns = _strict_int(lo["finish_ns"], f"lanes[{idx}].finish_ns", minimum=0, maximum=10**18)
        if fin_ns < adm_ns:
            raise OperationsError(f"lanes[{idx}]: finish_ns < admitted_ns")
        if (lo["child_run_id"] is None) != (lo["child_relpath"] is None) or (
            lo["child_relpath"] is None
        ) != (lo["child_sha256"] is None):
            raise OperationsError(f"lanes[{idx}]: incomplete child reference fields")
        if lo["child_relpath"] is not None:
            _strict_id(lo["child_run_id"], f"lanes[{idx}].child_run_id", max_len=64)
            safe_relative_posix_path(lo["child_relpath"], f"lanes[{idx}].child_relpath")
            _strict_hex_sha256(lo["child_sha256"], f"lanes[{idx}].child_sha256")
        if "corpus_embedding_tokens" in lo and lo["corpus_embedding_tokens"] is not None:
            _strict_int(
                lo["corpus_embedding_tokens"],
                f"lanes[{idx}].corpus_embedding_tokens",
                minimum=0,
                maximum=10**18,
            )
        if "corpus_embedding_cost_unknown" in lo:
            _strict_bool(
                lo["corpus_embedding_cost_unknown"], f"lanes[{idx}].corpus_embedding_cost_unknown"
            )
        if "preparation_ms_samples" in lo:
            samples = _as_strict_array(
                lo["preparation_ms_samples"],
                f"lanes[{idx}].preparation_ms_samples",
                min_len=0,
                max_len=MAX_REPETITIONS_PER_LANE * MAX_SCHEDULE_LEN,
            )
            for s_idx, sv in enumerate(samples):
                _strict_finite_number(
                    sv, f"lanes[{idx}].preparation_ms_samples[{s_idx}]", minimum=0.0, maximum=1e12
                )
        for pcount_key in (
            "preparation_runs",
            "preparations_completed",
            "preparations_failed",
            "preparations_interrupted",
            "preparations_not_applicable",
        ):
            if pcount_key in lo and lo[pcount_key] is not None:
                _strict_int(
                    lo[pcount_key], f"lanes[{idx}].{pcount_key}", minimum=0, maximum=100_000
                )

        lane_list.append(lo)
        lane_by_key[l_order] = lo

    bindings = _as_strict_array(
        data["child_bundle_bindings"],
        "study.child_bundle_bindings",
        min_len=0,
        max_len=MAX_INSTANTIATED_LANE_STATE * MAX_REPETITIONS_PER_LANE * 4,
    )
    binding_by_key: dict[tuple[str, str, int, int, int], dict[str, Json]] = {}
    seen_child_relpaths: set[str] = set()
    seen_child_run_ids: set[str] = set()
    prev_bind_order: tuple[str, str, int, int, int] | None = None
    for idx, bitem in enumerate(bindings):
        bo = _as_strict_object(bitem, f"child_bundle_bindings[{idx}]")
        _check_fields(
            bo,
            {
                "condition_alias",
                "epoch_alias",
                "lane_index",
                "child_run_id",
                "child_relpath",
                "child_sha256",
            },
            {
                "repetition_index",
                "batch_index",
                "prep_status",
                "prep_ms",
                "prep_origin",
                "corpus_embedding_tokens",
                "corpus_embedding_cost_unknown",
            },
            f"child_bundle_bindings[{idx}]",
        )
        calias = _strict_id(bo["condition_alias"], f"bindings[{idx}].condition_alias", max_len=32)
        if calias not in cond_by_alias:
            raise OperationsError(f"bindings[{idx}]: unknown condition_alias")
        _, cond_obj = cond_by_alias[calias]
        ealias = _strict_id(bo["epoch_alias"], f"bindings[{idx}].epoch_alias", max_len=32)
        l_idx = _strict_int(
            bo["lane_index"],
            f"bindings[{idx}].lane_index",
            minimum=0,
            maximum=int(cond_obj["lanes"]) - 1,  # type: ignore[arg-type]
        )
        if (calias, ealias, l_idx) not in lane_by_key:
            raise OperationsError(f"bindings[{idx}]: references missing lane record")
        rep_i = _strict_int(
            bo.get("repetition_index", 0),
            f"bindings[{idx}].repetition_index",
            minimum=0,
            maximum=int(cond_obj["repetitions"]) - 1,  # type: ignore[arg-type]
        )
        batch_i = _strict_int(
            bo.get("batch_index", 0),
            f"bindings[{idx}].batch_index",
            minimum=0,
            maximum=MAX_SCHEDULE_LEN,
        )
        bkey = (calias, ealias, l_idx, rep_i, batch_i)
        if prev_bind_order is not None and bkey <= prev_bind_order:
            raise OperationsError(f"bindings[{idx}]: duplicate or non-canonical binding key")
        prev_bind_order = bkey
        binding_by_key[bkey] = bo

        rid = _strict_id(bo["child_run_id"], f"bindings[{idx}].child_run_id", max_len=64)
        relp = safe_relative_posix_path(bo["child_relpath"], f"bindings[{idx}].child_relpath")
        _strict_hex_sha256(bo["child_sha256"], f"bindings[{idx}].child_sha256")
        if rid in seen_child_run_ids or relp in seen_child_relpaths:
            raise OperationsError(f"bindings[{idx}]: duplicate child_run_id or child_relpath")
        seen_child_run_ids.add(rid)
        seen_child_relpaths.add(relp)
        if "prep_status" in bo:
            if (
                _strict_id(bo["prep_status"], f"bindings[{idx}].prep_status", max_len=32)
                not in PREP_STATUSES
            ):
                raise OperationsError(f"bindings[{idx}]: invalid prep_status")
        if "prep_origin" in bo:
            if (
                _strict_id(bo["prep_origin"], f"bindings[{idx}].prep_origin", max_len=32)
                not in PREP_ORIGINS
            ):
                raise OperationsError(f"bindings[{idx}]: invalid prep_origin")
        if "prep_ms" in bo and bo["prep_ms"] is not None:
            _strict_finite_number(
                bo["prep_ms"], f"bindings[{idx}].prep_ms", minimum=0.0, maximum=1e12
            )
        if "corpus_embedding_tokens" in bo and bo["corpus_embedding_tokens"] is not None:
            _strict_int(
                bo["corpus_embedding_tokens"],
                f"bindings[{idx}].corpus_embedding_tokens",
                minimum=0,
                maximum=10**18,
            )
        if "corpus_embedding_cost_unknown" in bo:
            _strict_bool(
                bo["corpus_embedding_cost_unknown"],
                f"bindings[{idx}].corpus_embedding_cost_unknown",
            )

    for lo in lane_by_key.values():
        if lo["child_relpath"] is not None and str(lo["child_relpath"]) not in seen_child_relpaths:
            raise OperationsError("lane child_relpath missing from child_bundle_bindings")

    slots = _as_strict_array(
        data["slot_ledger"], "study.slot_ledger", min_len=0, max_len=MAX_LOGICAL_SLOTS
    )
    slot_list: list[dict[str, Json]] = []
    slot_by_key: dict[tuple[str, int, int, int, int], dict[str, Json]] = {}
    prev_slot_key: tuple[int, int, int, int, int] | None = None
    max_ordinal_per_lane_ep: dict[tuple[int, int, int], int] = {}
    qalias_by_pos: dict[tuple[int, int, int, int], str] = {}
    pos_in_rep_counter: dict[tuple[int, int, int, int], int] = {}

    for idx, sitem in enumerate(slots):
        so = _as_strict_object(sitem, f"slot_ledger[{idx}]")
        _check_fields(
            so,
            {
                "condition_idx",
                "condition_alias",
                "epoch_idx",
                "epoch_alias",
                "lane_index",
                "repetition_index",
                "slot_ordinal",
                "question_alias",
                "strategy",
                "logical_status",
                "logical_reason",
                "evaluation_status",
                "quality_success",
                "evaluation_outcome",
                "attempt_count",
                "recovered_via_retry",
                "admitted_ns",
                "first_start_ns",
                "finish_ns",
                "logical_service_ns",
            },
            {"cache", "query_embedding_tokens", "query_embedding_cost_unknown"},
            f"slot_ledger[{idx}]",
        )
        c_idx = _strict_int(
            so["condition_idx"], "slot.condition_idx", minimum=0, maximum=len(cond_list) - 1
        )
        expected_calias = str(cond_list[c_idx]["condition_alias"])
        calias = _strict_id(
            so["condition_alias"], f"slot_ledger[{idx}].condition_alias", max_len=32
        )
        if calias != expected_calias:
            raise OperationsError(f"slot_ledger[{idx}]: condition_idx/condition_alias mismatch")
        cond_obj = cond_list[c_idx]
        e_idx = _strict_int(
            so["epoch_idx"], "slot.epoch_idx", minimum=0, maximum=MAX_EPOCHS_PER_CONDITION - 1
        )
        ealias = _strict_id(so["epoch_alias"], f"slot_ledger[{idx}].epoch_alias", max_len=32)
        if ealias != f"ep-{e_idx + 1:03d}":
            raise OperationsError(f"slot_ledger[{idx}]: epoch_idx/epoch_alias mismatch")
        l_idx = _strict_int(
            so["lane_index"],
            "slot.lane_index",
            minimum=0,
            maximum=int(cond_obj["lanes"]) - 1,  # type: ignore[arg-type]
        )
        if (calias, ealias, l_idx) not in lane_by_key:
            raise OperationsError(f"slot_ledger[{idx}]: references missing lane record")
        lane_obj = lane_by_key[(calias, ealias, l_idx)]
        rep_i = _strict_int(
            so["repetition_index"],
            "slot.repetition_index",
            minimum=0,
            maximum=int(cond_obj["repetitions"]) - 1,  # type: ignore[arg-type]
        )
        slot_ord = _strict_int(
            so["slot_ordinal"], "slot.slot_ordinal", minimum=1, maximum=MAX_LOGICAL_SLOTS
        )
        key = (c_idx, e_idx, l_idx, rep_i, slot_ord)
        if prev_slot_key is not None and key <= prev_slot_key:
            raise OperationsError(f"slot_ledger[{idx}]: duplicate or non-canonical slot key")
        prev_slot_key = key

        prev_ord = max_ordinal_per_lane_ep.get((c_idx, e_idx, l_idx), 0)
        if slot_ord != prev_ord + 1:
            raise OperationsError(f"slot_ledger[{idx}]: non-contiguous slot_ordinal")
        max_ordinal_per_lane_ep[(c_idx, e_idx, l_idx)] = slot_ord

        qalias = _strict_id(so["question_alias"], f"slot_ledger[{idx}].question_alias", max_len=32)
        qm = _Q_ALIAS_RE.fullmatch(qalias)
        if qm is None or not (1 <= int(qm.group(1)) <= total_snapshot_questions):
            raise OperationsError(f"slot_ledger[{idx}]: invalid or unknown question_alias")
        pos_in_rep = pos_in_rep_counter.get((c_idx, e_idx, l_idx, rep_i), 0)
        pos_in_rep_counter[(c_idx, e_idx, l_idx, rep_i)] = pos_in_rep + 1
        sched_pos_key = (c_idx, e_idx, rep_i, pos_in_rep)
        if sched_pos_key in qalias_by_pos and qalias_by_pos[sched_pos_key] != qalias:
            raise OperationsError(
                f"slot_ledger[{idx}]: cross-lane schedule question_alias mismatch"
            )
        qalias_by_pos[sched_pos_key] = qalias

        if (
            _strict_id(so["strategy"], f"slot_ledger[{idx}].strategy", max_len=64)
            != cond_obj["strategy"]
        ):
            raise OperationsError(f"slot_ledger[{idx}]: slot strategy disagrees with condition")
        lstatus = _strict_id(so["logical_status"], f"slot_ledger[{idx}].logical_status", max_len=32)
        lreason = _strict_id(so["logical_reason"], f"slot_ledger[{idx}].logical_reason", max_len=64)
        estatus = _strict_id(
            so["evaluation_status"], f"slot_ledger[{idx}].evaluation_status", max_len=32
        )
        if (
            lstatus not in LOGICAL_STATUSES
            or lreason not in LOGICAL_REASONS
            or estatus not in EVALUATION_STATUSES
        ):
            raise OperationsError(f"slot_ledger[{idx}]: invalid status/reason enum")
        eoutcome = _strict_id(
            so["evaluation_outcome"], f"slot_ledger[{idx}].evaluation_outcome", max_len=64
        )
        q_ok = so["quality_success"]
        if estatus == "evaluated":
            q_bool = _strict_bool(q_ok, f"slot_ledger[{idx}].quality_success")
            eval_name = str(cond_obj["evaluator"])
            valid_outcomes = EVAL_OUTCOMES_BY_EVALUATOR.get(eval_name)
            expected_q = is_quality_success(eval_name, eoutcome)
            if (
                valid_outcomes is None
                or eoutcome not in valid_outcomes
                or expected_q is None
                or q_bool != expected_q
            ):
                raise OperationsError(
                    f"slot_ledger[{idx}]: quality_success contradicts evaluator outcome"
                )
        else:
            if q_ok is not None or eoutcome != estatus:
                raise OperationsError(
                    f"slot_ledger[{idx}]: non-evaluated slot must have null quality_success"
                )

        att_cnt = _strict_int(
            so["attempt_count"],
            f"slot_ledger[{idx}].attempt_count",
            minimum=0,
            maximum=MAX_ATTEMPTS_PER_SLOT,
        )
        recov = _strict_bool(so["recovered_via_retry"], f"slot_ledger[{idx}].recovered_via_retry")
        if recov and (lstatus != "completed" or att_cnt < 2):
            raise OperationsError(f"slot_ledger[{idx}]: recovered_via_retry inconsistent")

        s_adm = _strict_opt_int(
            so["admitted_ns"], f"slot_ledger[{idx}].admitted_ns", minimum=0, maximum=10**18
        )
        s_start = _strict_opt_int(
            so["first_start_ns"], f"slot_ledger[{idx}].first_start_ns", minimum=0, maximum=10**18
        )
        s_fin = _strict_opt_int(
            so["finish_ns"], f"slot_ledger[{idx}].finish_ns", minimum=0, maximum=10**18
        )
        s_svc = _strict_opt_int(
            so["logical_service_ns"],
            f"slot_ledger[{idx}].logical_service_ns",
            minimum=0,
            maximum=10**18,
        )
        lane_adm = int(lane_obj["admitted_ns"])  # type: ignore[arg-type]
        lane_fin = int(lane_obj["finish_ns"])  # type: ignore[arg-type]
        for ts_val in (s_adm, s_start, s_fin):
            if ts_val is not None and not (lane_adm <= ts_val <= lane_fin):
                raise OperationsError(f"slot_ledger[{idx}]: timestamp outside lane interval")
        if lstatus == "unstarted":
            if any(v is not None for v in (s_adm, s_start, s_fin, s_svc)) or att_cnt != 0:
                raise OperationsError(
                    f"slot_ledger[{idx}]: unstarted slot carries execution timestamps"
                )
        if lstatus == "completed":
            if s_adm is None or s_start is None or s_fin is None or s_svc is None or att_cnt < 1:
                raise OperationsError(
                    f"slot_ledger[{idx}]: completed slot missing timings or attempts"
                )
            if not (s_adm <= s_start <= s_fin) or s_svc != (s_fin - s_start):
                raise OperationsError(f"slot_ledger[{idx}]: invalid completed slot timing interval")
        elif s_svc is not None:
            raise OperationsError(
                f"slot_ledger[{idx}]: non-completed slot cannot carry logical_service_ns"
            )
        if lstatus == "incompatible":
            if (
                lreason != "context_incompatible"
                or att_cnt != 0
                or s_adm is None
                or s_start is not None
                or s_fin is None
                or s_adm > s_fin
            ):
                raise OperationsError(f"slot_ledger[{idx}]: invalid incompatible slot state")

        if "cache" in so and so["cache"] is not None:
            _validate_slot_cache_obj(so["cache"], f"slot_ledger[{idx}].cache")
        if "query_embedding_tokens" in so and so["query_embedding_tokens"] is not None:
            _strict_int(
                so["query_embedding_tokens"],
                f"slot_ledger[{idx}].query_embedding_tokens",
                minimum=0,
                maximum=10**18,
            )
        if "query_embedding_cost_unknown" in so:
            _strict_bool(
                so["query_embedding_cost_unknown"],
                f"slot_ledger[{idx}].query_embedding_cost_unknown",
            )

        slot_list.append(so)
        slot_by_key[(calias, e_idx, l_idx, rep_i, slot_ord)] = so

    attempts = _as_strict_array(
        data["attempt_ledger"], "study.attempt_ledger", min_len=0, max_len=MAX_GENERATION_ATTEMPTS
    )
    attempt_list: list[dict[str, Json]] = []
    attempts_by_slot: dict[tuple[str, int, int, int, int], list[dict[str, Json]]] = {}
    prev_att_key: tuple[int, int, int, int, int, int] | None = None
    for idx, aitem in enumerate(attempts):
        ao = _as_strict_object(aitem, f"attempt_ledger[{idx}]")
        _check_fields(
            ao,
            {
                "condition_alias",
                "epoch_idx",
                "lane_index",
                "repetition_index",
                "slot_ordinal",
                "attempt_ordinal",
                "attempt_origin",
                "permit_admitted_ns",
                "start_ns",
                "finish_ns",
                "transport_entered",
                "requested_max_output_tokens",
                "status",
                "failure_category",
                "usage",
                "cache_usage",
                "retry_after_status",
                "retry_after_ns",
                "planned_backoff_ns",
                "observed_wait_ns",
                "retry_decision",
                "exhaustion_reason",
            },
            {"provider_invoked"},
            f"attempt_ledger[{idx}]",
        )
        calias = _strict_id(
            ao["condition_alias"], f"attempt_ledger[{idx}].condition_alias", max_len=32
        )
        if calias not in cond_by_alias:
            raise OperationsError(f"attempt_ledger[{idx}]: unknown condition_alias")
        c_idx, _ = cond_by_alias[calias]
        e_idx = _strict_int(
            ao["epoch_idx"],
            f"attempt_ledger[{idx}].epoch_idx",
            minimum=0,
            maximum=MAX_EPOCHS_PER_CONDITION - 1,
        )
        l_idx = _strict_int(
            ao["lane_index"],
            f"attempt_ledger[{idx}].lane_index",
            minimum=0,
            maximum=MAX_LANES_PER_CONDITION - 1,
        )
        rep_i = _strict_int(
            ao["repetition_index"],
            f"attempt_ledger[{idx}].repetition_index",
            minimum=0,
            maximum=MAX_REPETITIONS_PER_LANE - 1,
        )
        slot_ord = _strict_int(
            ao["slot_ordinal"],
            f"attempt_ledger[{idx}].slot_ordinal",
            minimum=1,
            maximum=MAX_LOGICAL_SLOTS,
        )
        att_ord = _strict_int(
            ao["attempt_ordinal"],
            f"attempt_ledger[{idx}].attempt_ordinal",
            minimum=1,
            maximum=MAX_ATTEMPTS_PER_SLOT,
        )

        skey = (calias, e_idx, l_idx, rep_i, slot_ord)
        if skey not in slot_by_key:
            raise OperationsError(f"attempt_ledger[{idx}]: orphan attempt references missing slot")
        parent_slot = slot_by_key[skey]
        parent_lane = lane_by_key[(calias, str(parent_slot["epoch_alias"]), l_idx)]

        full_att_key = (c_idx, e_idx, l_idx, rep_i, slot_ord, att_ord)
        if prev_att_key is not None and full_att_key <= prev_att_key:
            raise OperationsError(
                f"attempt_ledger[{idx}]: duplicate or non-canonical attempt order"
            )
        prev_att_key = full_att_key

        origin = _strict_id(
            ao["attempt_origin"], f"attempt_ledger[{idx}].attempt_origin", max_len=32
        )
        astatus = _strict_id(ao["status"], f"attempt_ledger[{idx}].status", max_len=32)
        if origin not in ATTEMPT_ORIGINS or astatus not in ATTEMPT_STATUSES:
            raise OperationsError(f"attempt_ledger[{idx}]: invalid origin or status")
        t_entered = _strict_bool(
            ao["transport_entered"], f"attempt_ledger[{idx}].transport_entered"
        )
        p_invoked = (
            _strict_bool(ao["provider_invoked"], f"attempt_ledger[{idx}].provider_invoked")
            if "provider_invoked" in ao
            else True
        )
        if origin == "local_pre_send" and (
            t_entered or ao["usage"] is not None or ao["cache_usage"] is not None
        ):
            raise OperationsError(
                f"attempt_ledger[{idx}]: local_pre_send cannot enter transport or carry usage"
            )
        if t_entered != (origin == "endpoint"):
            raise OperationsError(
                f"attempt_ledger[{idx}]: transport_entered disagrees with attempt_origin"
            )
        if not p_invoked and (origin != "local_pre_send" or astatus == "completed"):
            raise OperationsError(
                f"attempt_ledger[{idx}]: non-invoked attempt invalid origin or status"
            )
        if p_invoked and astatus in ("completed", "interrupted") and origin == "local_pre_send":
            raise OperationsError(
                f"attempt_ledger[{idx}]: {astatus} invoked attempt cannot have local_pre_send"
            )
        if origin in ("offline_fixture", "simulated_transport") and t_entered:
            raise OperationsError(
                f"attempt_ledger[{idx}]: offline/simulated attempt cannot set transport_entered"
            )
        if ao["cache_usage"] is not None and ao["usage"] is None:
            raise OperationsError(f"attempt_ledger[{idx}]: cache_usage requires usage")
        if ao["usage"] is not None:
            uobj = _as_strict_object(ao["usage"], f"attempt_ledger[{idx}].usage")
            _check_fields(
                uobj, {"input_tokens", "output_tokens"}, set(), f"attempt_ledger[{idx}].usage"
            )
            _strict_int(
                uobj["input_tokens"],
                f"attempt_ledger[{idx}].usage.input_tokens",
                minimum=0,
                maximum=10**18,
            )
            _strict_int(
                uobj["output_tokens"],
                f"attempt_ledger[{idx}].usage.output_tokens",
                minimum=0,
                maximum=10**18,
            )
        if ao["cache_usage"] is not None:
            cuobj = _as_strict_object(ao["cache_usage"], f"attempt_ledger[{idx}].cache_usage")
            if not cuobj:
                raise OperationsError(f"attempt_ledger[{idx}].cache_usage cannot be empty")
            _check_fields(
                cuobj,
                set(),
                {"ordinary", "write", "read", "output"},
                f"attempt_ledger[{idx}].cache_usage",
            )
            for ck, cv in cuobj.items():
                _strict_int(
                    cv, f"attempt_ledger[{idx}].cache_usage.{ck}", minimum=0, maximum=10**18
                )

        p_adm = _strict_int(
            ao["permit_admitted_ns"],
            f"attempt_ledger[{idx}].permit_admitted_ns",
            minimum=0,
            maximum=10**18,
        )
        a_start = _strict_int(
            ao["start_ns"], f"attempt_ledger[{idx}].start_ns", minimum=0, maximum=10**18
        )
        a_fin = _strict_int(
            ao["finish_ns"], f"attempt_ledger[{idx}].finish_ns", minimum=0, maximum=10**18
        )
        _strict_int(
            ao["observed_wait_ns"],
            f"attempt_ledger[{idx}].observed_wait_ns",
            minimum=0,
            maximum=10**18,
        )
        _strict_int(
            ao["requested_max_output_tokens"],
            f"attempt_ledger[{idx}].requested_max_output_tokens",
            minimum=1,
            maximum=10**9,
        )
        lane_adm = int(parent_lane["admitted_ns"])  # type: ignore[arg-type]
        lane_fin = int(parent_lane["finish_ns"])  # type: ignore[arg-type]
        if not (lane_adm <= p_adm <= a_start <= a_fin <= lane_fin):
            raise OperationsError(
                f"attempt_ledger[{idx}]: timestamps outside lane interval or inverted"
            )
        if parent_slot["logical_status"] == "completed" and p_invoked:
            if a_fin > int(parent_slot["finish_ns"]):  # type: ignore[arg-type]
                raise OperationsError(
                    f"attempt_ledger[{idx}]: attempt exceeds parent slot finish_ns"
                )

        fcat: str | None = None
        if ao["failure_category"] is not None:
            fcat = _strict_id(
                ao["failure_category"], f"attempt_ledger[{idx}].failure_category", max_len=64
            )
            if fcat not in FAILURE_CATEGORIES:
                raise OperationsError(f"attempt_ledger[{idx}]: invalid failure_category")
        ra_status: str | None = None
        if ao["retry_after_status"] is not None:
            ra_status = _strict_id(
                ao["retry_after_status"],
                f"attempt_ledger[{idx}].retry_after_status",
                max_len=32,
            )
            if ra_status not in RETRY_AFTER_STATUSES:
                raise OperationsError(f"attempt_ledger[{idx}]: invalid retry_after_status")
        ra_ns = _strict_opt_int(
            ao["retry_after_ns"], f"attempt_ledger[{idx}].retry_after_ns", minimum=0, maximum=10**15
        )
        backoff_ns = _strict_opt_int(
            ao["planned_backoff_ns"],
            f"attempt_ledger[{idx}].planned_backoff_ns",
            minimum=0,
            maximum=10**15,
        )
        rdecision = _strict_id(
            ao["retry_decision"], f"attempt_ledger[{idx}].retry_decision", max_len=32
        )
        if rdecision not in RETRY_DECISIONS:
            raise OperationsError(f"attempt_ledger[{idx}]: invalid retry_decision")
        ex_reason: str | None = None
        if ao["exhaustion_reason"] is not None:
            ex_reason = _strict_id(
                ao["exhaustion_reason"], f"attempt_ledger[{idx}].exhaustion_reason", max_len=64
            )
            if ex_reason not in EXHAUSTION_REASONS:
                raise OperationsError(f"attempt_ledger[{idx}]: invalid exhaustion_reason")

        if astatus == "completed":
            if (
                fcat is not None
                or ra_status is not None
                or ra_ns is not None
                or backoff_ns is not None
                or rdecision != "not_applicable"
                or ex_reason is not None
            ):
                raise OperationsError(
                    f"attempt_ledger[{idx}]: completed attempt cannot carry "
                    "failure or retry metadata"
                )
        elif astatus == "interrupted" or not p_invoked:
            if (
                fcat is not None
                or ao["usage"] is not None
                or ao["cache_usage"] is not None
                or ra_status is not None
                or ra_ns is not None
                or backoff_ns is not None
                or rdecision != "declined_stop_requested"
                or ex_reason != "declined_stop_requested"
            ):
                raise OperationsError(
                    f"attempt_ledger[{idx}]: interrupted or non-invoked attempt invalid metadata"
                )
        else:
            # status == "failed" with provider_invoked == True
            if fcat is None:
                raise OperationsError(
                    f"attempt_ledger[{idx}]: failed invoked attempt requires failure_category"
                )
            if fcat != "rate_limit" and (ra_status is not None or ra_ns is not None):
                raise OperationsError(
                    f"attempt_ledger[{idx}]: non-rate-limit failure cannot carry retry_after"
                )
            if ra_status in ("valid_delta", "valid_http_date"):
                if ra_ns is None:
                    raise OperationsError(
                        f"attempt_ledger[{idx}]: {ra_status} requires retry_after_ns"
                    )
            elif ra_ns is not None:
                raise OperationsError(
                    f"attempt_ledger[{idx}]: retry_after_ns invalid for status {ra_status!r}"
                )
            if rdecision == "not_applicable":
                raise OperationsError(
                    f"attempt_ledger[{idx}]: failed invoked attempt cannot use 'not_applicable'"
                )
            if rdecision == "retry_scheduled":
                if (
                    fcat not in RETRYABLE_CATEGORIES
                    or backoff_ns is None
                    or ex_reason is not None
                    or (ra_ns is not None and backoff_ns < ra_ns)
                ):
                    raise OperationsError(
                        f"attempt_ledger[{idx}]: retry_scheduled inconsistent with failure/backoff"
                    )
            else:
                expected_ex = rdecision if rdecision in EXHAUSTION_REASONS else None
                if backoff_ns is not None or ex_reason != expected_ex:
                    raise OperationsError(
                        f"attempt_ledger[{idx}]: declined retry decision invalid "
                        "backoff or exhaustion_reason"
                    )
                if (
                    rdecision
                    in ("declined_exhausted", "declined_exceeds_cap", "declined_exceeds_deadline")
                    and fcat not in RETRYABLE_CATEGORIES
                ):
                    raise OperationsError(
                        f"attempt_ledger[{idx}]: {rdecision} requires retryable failure_category"
                    )

        attempt_list.append(ao)
        attempts_by_slot.setdefault(skey, []).append(ao)

    for skey, so in slot_by_key.items():
        slot_atts = attempts_by_slot.get(skey, [])
        ords = [int(a["attempt_ordinal"]) for a in slot_atts]  # type: ignore[arg-type]
        expected_cnt = int(so["attempt_count"])  # type: ignore[arg-type]
        if ords != list(range(1, expected_cnt + 1)):
            raise OperationsError(
                "attempt_ledger ordinals non-contiguous or disagree with slot attempt_count"
            )
        lstatus = str(so["logical_status"])
        lreason = str(so["logical_reason"])
        slot_adm = so["admitted_ns"]
        slot_start = so["first_start_ns"]
        slot_fin = so["finish_ns"]
        invoked_atts = [a for a in slot_atts if a.get("provider_invoked", True) is True]
        if slot_atts:
            if slot_adm is None or int(slot_adm) > int(slot_atts[0]["permit_admitted_ns"]):  # type: ignore[arg-type]
                raise OperationsError("slot admitted_ns missing or after first attempt permit")
            if invoked_atts:
                if slot_start != int(invoked_atts[0]["start_ns"]):  # type: ignore[arg-type]
                    raise OperationsError(
                        "slot first_start_ns disagrees with first invoked attempt"
                    )
            elif slot_start is not None:
                raise OperationsError("slot first_start_ns set without invoked attempts")
            for idx_att in range(len(slot_atts) - 1):
                prev_a = slot_atts[idx_att]
                next_a = slot_atts[idx_att + 1]
                if (
                    prev_a["status"] != "failed"
                    or prev_a.get("provider_invoked", True) is not True
                    or prev_a["retry_decision"] != "retry_scheduled"
                ):
                    raise OperationsError("non-terminal attempt must be failed retry_scheduled")
                if int(next_a["permit_admitted_ns"]) < (  # type: ignore[arg-type]
                    int(prev_a["finish_ns"]) + int(prev_a["planned_backoff_ns"])  # type: ignore[arg-type]
                ):
                    raise OperationsError(
                        "retry attempt admitted before planned_backoff_ns elapsed"
                    )

        if lstatus == "completed":
            if (
                lreason != "ok"
                or not slot_atts
                or slot_atts[-1]["status"] != "completed"
                or slot_atts[-1].get("provider_invoked", True) is not True
                or slot_fin != int(slot_atts[-1]["finish_ns"])  # type: ignore[arg-type]
            ):
                raise OperationsError("completed slot disagrees with terminal attempt state")
        elif lstatus == "unstarted":
            if lreason != "unstarted_after_stop":
                raise OperationsError("unstarted slot must carry unstarted_after_stop reason")
        elif lstatus == "skipped":
            if lreason not in ("fatal_abort", "rebuild_failed"):
                raise OperationsError("skipped slot invalid logical_reason")
            if slot_atts and (
                lreason != "fatal_abort"
                or slot_atts[-1].get("provider_invoked", True) is not False
                or slot_atts[-1]["status"] != "failed"
            ):
                raise OperationsError("skipped slot incompatible with attempt ledger")
        elif lstatus == "interrupted":
            if lreason not in ("cooperative_interrupt", "deadline_exceeded"):
                raise OperationsError("interrupted slot invalid logical_reason")
            if slot_atts:
                term_a = slot_atts[-1]
                interrupted_during_backoff = (
                    term_a["status"] == "failed"
                    and term_a.get("provider_invoked", True) is True
                    and term_a["retry_decision"] == "retry_scheduled"
                )
                if term_a["status"] != "interrupted" and not interrupted_during_backoff:
                    raise OperationsError("interrupted slot incompatible with terminal attempt")
        elif lstatus == "failed":
            if lreason not in (
                "budget_refused",
                "fatal_abort",
                "retry_exhausted",
                "no_send",
                "ambiguous_timeout",
                "provider_failure",
            ):
                raise OperationsError("failed slot invalid logical_reason")
            if lreason == "budget_refused":
                if slot_atts and not (
                    slot_atts[-1]["status"] == "failed"
                    and slot_atts[-1].get("provider_invoked", True) is True
                    and slot_atts[-1]["retry_decision"] == "retry_scheduled"
                ):
                    raise OperationsError("budget_refused slot incompatible with attempt ledger")
            else:
                if (
                    not slot_atts
                    or slot_atts[-1]["status"] != "failed"
                    or slot_atts[-1].get("provider_invoked", True) is not True
                ):
                    raise OperationsError("failed slot missing failed invoked terminal attempt")
                term_a = slot_atts[-1]
                term_fc = term_a["failure_category"]
                term_dec = term_a["retry_decision"]
                if lreason == "ambiguous_timeout" and term_fc != "timeout":
                    raise OperationsError(
                        "ambiguous_timeout slot requires timeout failure_category"
                    )
                if lreason == "retry_exhausted" and (
                    term_fc != "rate_limit" or term_dec not in EXHAUSTION_REASONS
                ):
                    raise OperationsError("retry_exhausted slot disagrees with terminal attempt")
                if (
                    lreason == "fatal_abort"
                    and term_fc not in FATAL_CATEGORIES
                    and term_dec != "retry_scheduled"
                ):
                    raise OperationsError("fatal_abort slot disagrees with terminal attempt")
                if lreason == "provider_failure" and (
                    term_fc in FATAL_CATEGORIES or term_fc == "timeout"
                ):
                    raise OperationsError("provider_failure slot disagrees with terminal attempt")

    limitations = _as_strict_array(data["limitations"], "study.limitations", min_len=1, max_len=32)
    for idx, litem in enumerate(limitations):
        _strict_id(litem, f"study.limitations[{idx}]", max_len=512)
    if tuple(limitations) != MANDATORY_STUDY_LIMITATIONS:
        raise OperationsError("study.limitations must match mandatory publication limitations")

    for cond_obj in cond_list:
        calias = str(cond_obj["condition_alias"])
        c_slots = [s for s in slot_list if s["condition_alias"] == calias]
        c_lanes = [ln for ln in lane_list if ln["condition_alias"] == calias]
        c_atts = [a for a in attempt_list if a["condition_alias"] == calias]
        recomputed = recompute_condition_summary_from_ledgers(
            condition_alias=calias,
            strategy=str(cond_obj["strategy"]),
            evaluator=str(cond_obj["evaluator"]),
            lanes_rows=c_lanes,
            slot_rows=c_slots,
            attempt_rows=c_atts,
            pricing=pricing,
            provider_identity=None,
            embedding_identity=None,
        )
        max_active = int(cond_obj["max_active_lanes"])  # type: ignore[arg-type]
        obs_conc = _as_strict_object(recomputed["concurrency"], f"condition {calias}.concurrency")
        if int(obs_conc["peak_active_lanes"]) > max_active:  # type: ignore[arg-type]
            raise OperationsError(
                f"condition {calias}: observed peak_active_lanes exceeds max_active_lanes"
            )
        if int(obs_conc["peak_active_attempts"]) > max_active:  # type: ignore[arg-type]
            raise OperationsError(
                f"condition {calias}: observed peak_active_attempts exceeds max_active_lanes"
            )
        for sec in ("counts", "timing", "concurrency", "preparation", "distributions", "cache"):
            if canonical(cond_obj[sec]) != canonical(recomputed[sec]):
                raise OperationsError(
                    f"condition {calias}.{sec} disagrees with ledger recomputation"
                )
        econ_obj = _as_strict_object(cond_obj["economics"], f"condition {calias}.economics")
        _validate_closed_economics_summary(
            econ_obj,
            _as_strict_object(recomputed["counts"], f"condition {calias}.counts"),
            str(cond_obj["evaluator"]),
            f"condition {calias}.economics",
        )
        if pricing is not None or check_economics_when_pricing_absent:
            if canonical(econ_obj) != canonical(recomputed["economics"]):
                raise OperationsError(
                    f"condition {calias}.economics disagrees with pricing recomputation"
                )

    totals_obj = _as_strict_object(data["study_totals"], "study.study_totals")
    stop_val = totals_obj.get("stop_reason")
    if stop_val is not None:
        stop_str = _strict_id(stop_val, "study_totals.stop_reason", max_len=64)
        if stop_str not in STOP_REASONS:
            raise OperationsError("study_totals.stop_reason invalid")
    else:
        stop_str = None
    b_slot_ex = _strict_bool(
        totals_obj.get("budget_slot_exhausted", False), "study_totals.budget_slot_exhausted"
    )
    b_att_ex = _strict_bool(
        totals_obj.get("budget_attempt_exhausted", False),
        "study_totals.budget_attempt_exhausted",
    )
    t_max_slots = _strict_int(
        totals_obj["max_logical_slots"],
        "study_totals.max_logical_slots",
        minimum=1,
        maximum=MAX_LOGICAL_SLOTS,
    )
    t_max_atts = _strict_int(
        totals_obj["max_generation_attempts"],
        "study_totals.max_generation_attempts",
        minimum=1,
        maximum=MAX_GENERATION_ATTEMPTS,
    )
    t_max_deadline = _strict_finite_number(
        totals_obj["max_study_deadline_seconds"],
        "study_totals.max_study_deadline_seconds",
        minimum=0.0,
        maximum=MAX_STUDY_DEADLINE_SECONDS,
        allow_zero=False,
    )
    if (
        t_max_slots > int(limits_obj["max_logical_slots"])  # type: ignore[arg-type]
        or t_max_atts > int(limits_obj["max_generation_attempts"])  # type: ignore[arg-type]
        or t_max_deadline > float(limits_obj["max_study_deadline_seconds"])  # type: ignore[arg-type]
    ):
        raise OperationsError("study_totals ceilings exceed study.environment.limits")
    recomputed_totals = derive_study_totals(
        cond_list,
        lanes=lane_list,
        budget_slot_exhausted=b_slot_ex,
        budget_attempt_exhausted=b_att_ex,
        stop_reason=stop_str,
        max_logical_slots=t_max_slots,
        max_generation_attempts=t_max_atts,
        max_study_deadline_seconds=t_max_deadline,
    )
    if canonical(totals_obj) != canonical(recomputed_totals):
        raise OperationsError("study.study_totals disagrees with condition summaries")
    if int(recomputed_totals["slot_overshoot"]) != 0:  # type: ignore[arg-type]
        raise OperationsError("study.study_totals: hard logical slot budget overshoot")
    if int(recomputed_totals["attempt_overshoot"]) != 0:  # type: ignore[arg-type]
        raise OperationsError("study.study_totals: hard generation attempt budget overshoot")
    if b_slot_ex and int(recomputed_totals["admitted_slots"]) != t_max_slots:  # type: ignore[arg-type]
        raise OperationsError("budget_slot_exhausted inconsistent with admitted_slots")
    if b_att_ex and int(recomputed_totals["consumed_attempt_permits"]) != t_max_atts:  # type: ignore[arg-type]
        raise OperationsError("budget_attempt_exhausted inconsistent with consumed_attempt_permits")
    if (
        any(s["logical_reason"] == "budget_refused" for s in slot_list)
        and not b_slot_ex
        and not b_att_ex
        and stop_str != "budget_refused"
    ):
        raise OperationsError("budget_refused slots require budget exhaustion flag or stop_reason")
    if stop_str == "fatal_abort":
        has_fatal_evidence = (
            any(a.get("failure_category") in FATAL_CATEGORIES for a in attempt_list)
            or any(s["logical_reason"] in ("fatal_abort", "rebuild_failed") for s in slot_list)
            or any(ln["prep_status"] == "failed" for ln in lane_list)
        )
        if not has_fatal_evidence:
            raise OperationsError("fatal_abort stop_reason lacks corresponding failure evidence")

    has_retry_abort_terminal = any(
        slot_atts[-1]["status"] == "failed" and slot_atts[-1]["retry_decision"] == "retry_scheduled"
        for slot_atts in attempts_by_slot.values()
        if slot_atts
    )
    if has_retry_abort_terminal and not (
        stop_str in ("fatal_abort", "cooperative_interrupt", "deadline_exceeded")
        or any(s["logical_reason"] == "budget_refused" for s in slot_list)
    ):
        raise OperationsError("terminal retry_scheduled attempt requires stop or budget refusal")

    has_partial_cause = (
        stop_str is not None
        or b_slot_ex
        or b_att_ex
        or any(
            s["logical_status"] in ("skipped", "interrupted", "unstarted")
            or s["logical_reason"] in _PARTIAL_LOGICAL_REASONS
            for s in slot_list
        )
        or any(
            ln["status"] in ("interrupted", "skipped", "unstarted")
            or ln["prep_status"] in ("failed", "interrupted", "skipped", "unstarted")
            for ln in lane_list
        )
        or any(
            a["status"] == "interrupted" or not a.get("provider_invoked", True)
            for a in attempt_list
        )
    )
    if has_partial_cause and pub_state != "valid_partial":
        raise OperationsError(
            "study.publication_state cannot be 'complete' with stop, "
            "exhaustion, or incomplete state"
        )
    if not has_partial_cause and pub_state != "complete":
        raise OperationsError(
            "study.publication_state cannot be 'valid_partial' without stop, "
            "exhaustion, or incomplete state"
        )

    return dict(data)
