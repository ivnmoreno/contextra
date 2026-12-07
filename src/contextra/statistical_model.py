"""Pure Feature 013 plan validation, admission, comparability, eligibility, and payload model.

Reuses existing bounded readers, replay validation, evaluation, economics, code-report,
retrieval-study, aliasing, and Markdown-escaping boundaries without introducing runtime
dependencies or circular imports.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType

from .cache import CACHE_SCHEMA, CACHE_SOURCES
from .code_report import CodeProfile, derive_code_report, load_builtin_code_profile
from .code_report import _parse_code_profile as _parse_code_profile_payload
from .code_workload import CODE_DATASETS
from .dataset import BUILTIN_DATASETS, Dataset, _read_bounded_builtin_dataset
from .dataset import _read_bounded_dataset as _read_bounded_dataset_dir
from .economics import derive_economics, load_economics
from .economics_model import CACHE_ECONOMICS_SCHEMA, ECONOMICS_SCHEMA
from .jsonio import (
    MAX_JSON_DEPTH,
    MAX_PROFILE_BYTES,
    MAX_SCENARIO_BYTES,
    ContextraError,
    Json,
    StatisticsError,
    _loads_bounded_strict_json,
    _open_directory,
    _read_bounded_bytes,
    as_array,
    as_number,
    as_object,
    as_string,
    canonical,
    fingerprint,
)
from .multilingual import CONDITIONS
from .pricing import PricingModel, _parse_pricing
from .reference_profile import (
    PROFILE_SCHEMA_V2,
    ReferenceProfile,
    _bounded_reference_profile_bytes,
    load_builtin_reference_profile,
)
from .replay import EvaluationArtifact, _evaluate_replay, load_evaluation
from .replay_source import ReplaySource, _read_replay_with_data
from .reporting_model import (
    AliasRegistry,
    _cache_execution_mode,
    _execution_mode,
    domain_digest,
)
from .retrieval_study import (
    derive_retrieval_study,
    expected_retrieval_matrix,
    verify_retrieval_study,
)
from .retrieval_treatments import MAX_V5_ARTIFACT_BYTES, RESULT_V5_SCHEMA
from .scenarios import parse_scenario_instance_json
from .statistical_methods import (
    BOOTSTRAP_METHOD,
    BREAK_EVEN_METHOD,
    DEFAULT_ALPHA,
    DEFAULT_CONFIDENCE,
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    HOLM_METHOD,
    MAX_BREAK_EVEN_HORIZON,
    MAX_CONFIDENCE,
    MAX_EXACT_PERMUTATION_UNITS,
    MAX_MCNEMAR_EXACT_M,
    MAX_RESAMPLES,
    MAX_SEED,
    MAX_TOTAL_RESAMPLE_WORK,
    MAX_UNITS_PER_CONTRAST,
    MCNEMAR_METHOD,
    MIN_BOOTSTRAP_UNITS,
    MIN_CONFIDENCE,
    MIN_RESAMPLES,
    PARETO_METHOD,
    PERMUTATION_METHOD,
    QUANTILE_METHOD,
    RNG_ALGORITHM,
    UNIT_WEIGHTING_METHOD,
    HypothesisInput,
    PairedBlockObservation,
    ParetoArmPoint,
    _fraction_to_decimal_str,
    _fraction_to_finite_float,
    _require_finite_num,
    binary_sensitivity_bounds,
    conditional_point_pareto,
    holm_step_down,
    linear_scoped_cost_breakeven,
    mcnemar_exact_conditional,
    paired_effect_summary,
    paired_percentile_bootstrap,
    paired_sign_flip_permutation,
    reduce_unit_clusters,
    safe_mean,
    summarize_distribution,
)
from .suites import get_suite

ANALYSIS_PLAN_SCHEMA = "contextra.analysis-plan/1"
STATISTICAL_ANALYSIS_SCHEMA = "contextra.statistical-analysis/1"

MAX_PLAN_BYTES = 1_048_576
MAX_STAT_SOURCE_BYTES = 67_108_864
MAX_CUMULATIVE_INPUT_BYTES = 268_435_456
MAX_STAT_JSON_DEPTH = MAX_JSON_DEPTH
MAX_SOURCES = 128
MAX_ARMS = 64
MAX_CONTRASTS = 128
MAX_HYPOTHESES = 128
MAX_NORMALIZED_ROWS = 100_000
MAX_STAT_OUTPUT_BYTES = 33_554_432

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,255}$")
_SUITE_IDS = frozenset({"retrieval", "smoke", "core", "cache", "multilingual", "code"})
_STRATEGY_IDS = frozenset(
    {"full_context", "lexical_rag", "dense_rag", "hybrid", "cag", "fusion_rag"}
)
_EFFECTIVE_ROUTES = frozenset({"full_context", "lexical_rag"})
_EVALUATORS = frozenset({"eval-v1", "eval-v2"})
_POPULATIONS = frozenset(
    {
        "scheduled",
        "completed",
        "answerable",
        "completed_answerable",
        "unanswerable",
        "completed_unanswerable",
        "applicable",
    }
)
_UNIT_POLICIES = frozenset({"question", "cluster", "run_block", "case_id", "repository_family"})
_TARGET_SCOPES = frozenset({"finite_workload", "conditional_inference"})
_SAMPLING_DECLARATIONS = frozenset(
    {
        "unknown",
        "fixed_benchmark",
        "randomized_allocation",
        "independent_unit_sampling",
        "sequential_dependent",
    }
)
_MISSINGNESS_POLICIES = frozenset({"strict_complete_pairs", "descriptive_complete_case"})
_UNIT_PROVENANCES = frozenset(
    {
        "dataset_question_id",
        "builtin_ref004_case",
        "builtin_ref007_revision",
        "declared_cluster_map",
        "run_block",
    }
)
_KNOWN_DEPENDENCE_CODES = frozenset(
    {
        "repeated_runs_fixed_workload",
        "shared_templates",
        "related_revisions",
        "cache_prefix_sequence",
        "clustered_cases",
        "crossed_corpus_run",
        "none_declared",
    }
)
_DESIGN_EVIDENCE_CODES = frozenset(
    {
        "declared_external_protocol",
        "source_verified_case_scope",
        "verified_block_assignment",
        "none",
    }
)
_ALLOWED_INTERVENTIONS = frozenset(
    {
        "strategy",
        "retrieval_treatment",
        "top_k",
        "segmentation",
        "chunk_size",
        "chunk_overlap",
        "lexical_analyzer",
        "candidate_depth",
        "reranker",
        "embedding",
        "prompt_cache",
        "language_condition",
        "dataset_revision",
        "generation_model",
        "prompt",
        "pricing",
        "provider",
        "effective_route",
    }
)
_CLAIM_MODES = frozenset({"exploratory", "predeclared"})
_CONTRAST_METHODS = frozenset({"descriptive", BOOTSTRAP_METHOD, MCNEMAR_METHOD, PERMUTATION_METHOD})
_FAMILY_METHODS = frozenset({MCNEMAR_METHOD, PERMUTATION_METHOD})
_STRATUM_KEYS = frozenset(
    {"answerable", "category", "cache_stratum", "language_relation", "effective_route"}
)
_PAIR_INCOMPATIBLE_BLOCKERS = frozenset(
    {
        "different_dataset_identity",
        "different_evaluator_version",
        "different_reference_profile",
        "mixed_measurement_origins",
        "mixed_currencies",
        "incompatible_ranking_cutoffs",
        "incompatible_pricing_scope",
        "mixed_execution_mode",
        "different_generation_or_budget_settings",
        "missing_arm_source_in_block",
        "crossed_non_nested_clustering",
        "incomplete_ref004_case_alignment",
        "cross_language_unverified_or_external_case_scope",
        "different_snapshot_no_verified_case_mapping",
        "different_dataset_no_verified_case_mapping",
    }
)

_EVAL_V1_SUCCESS = frozenset({"correct", "justified_abstention"})
_EVAL_V2_SUCCESS = frozenset({"strict_component_match", "justified_abstention"})
_CODE_EXACT_SUCCESS = frozenset({"exact_match", "justified_abstention"})


@dataclass(frozen=True, slots=True)
class MetricDefinition:
    metric_id: str
    kind: str  # binary | proportion | continuous | monetary | ratio
    direction: str  # higher_better | lower_better
    unit: str
    is_binary: bool
    is_proportion: bool
    is_ratio_scale: bool
    supports_inference: bool
    zero_on_unexecuted: bool


METRIC_REGISTRY: Mapping[str, MetricDefinition] = MappingProxyType(
    {
        "completed_outcome_success": MetricDefinition(
            "completed_outcome_success",
            "binary",
            "higher_better",
            "proportion",
            True,
            True,
            True,
            True,
            False,
        ),
        "scheduled_success": MetricDefinition(
            "scheduled_success",
            "binary",
            "higher_better",
            "proportion",
            True,
            True,
            True,
            True,
            True,
        ),
        "completion_rate": MetricDefinition(
            "completion_rate", "binary", "higher_better", "proportion", True, True, True, True, True
        ),
        "attempt_rate": MetricDefinition(
            "attempt_rate", "binary", "higher_better", "proportion", True, True, True, True, True
        ),
        "failed_rate": MetricDefinition(
            "failed_rate", "binary", "lower_better", "proportion", True, True, True, True, True
        ),
        "incompatible_rate": MetricDefinition(
            "incompatible_rate",
            "binary",
            "lower_better",
            "proportion",
            True,
            True,
            True,
            True,
            True,
        ),
        "code_exact": MetricDefinition(
            "code_exact", "binary", "higher_better", "proportion", True, True, True, True, False
        ),
        "component_coverage": MetricDefinition(
            "component_coverage",
            "continuous",
            "higher_better",
            "score",
            False,
            True,
            True,
            True,
            False,
        ),
        "document_coverage": MetricDefinition(
            "document_coverage",
            "continuous",
            "higher_better",
            "score",
            False,
            True,
            True,
            True,
            False,
        ),
        "passage_coverage": MetricDefinition(
            "passage_coverage",
            "continuous",
            "higher_better",
            "score",
            False,
            True,
            True,
            True,
            False,
        ),
        "span_coverage": MetricDefinition(
            "span_coverage", "continuous", "higher_better", "score", False, True, True, True, False
        ),
        "sufficiency": MetricDefinition(
            "sufficiency", "binary", "higher_better", "proportion", True, True, True, True, False
        ),
        "ranking_recall_at_k": MetricDefinition(
            "ranking_recall_at_k",
            "continuous",
            "higher_better",
            "score",
            False,
            True,
            True,
            True,
            False,
        ),
        "ranking_precision_at_k": MetricDefinition(
            "ranking_precision_at_k",
            "continuous",
            "higher_better",
            "score",
            False,
            True,
            True,
            True,
            False,
        ),
        "ranking_mrr": MetricDefinition(
            "ranking_mrr", "continuous", "higher_better", "score", False, True, True, True, False
        ),
        "latency_end_to_end_ms": MetricDefinition(
            "latency_end_to_end_ms",
            "continuous",
            "lower_better",
            "ms",
            False,
            False,
            True,
            True,
            False,
        ),
        "latency_attempted_ms": MetricDefinition(
            "latency_attempted_ms",
            "continuous",
            "lower_better",
            "ms",
            False,
            False,
            True,
            True,
            False,
        ),
        "latency_generation_ms": MetricDefinition(
            "latency_generation_ms",
            "continuous",
            "lower_better",
            "ms",
            False,
            False,
            True,
            True,
            False,
        ),
        "latency_retrieval_ms": MetricDefinition(
            "latency_retrieval_ms",
            "continuous",
            "lower_better",
            "ms",
            False,
            False,
            True,
            True,
            False,
        ),
        "latency_query_embedding_ms": MetricDefinition(
            "latency_query_embedding_ms",
            "continuous",
            "lower_better",
            "ms",
            False,
            False,
            True,
            True,
            False,
        ),
        "tokens_prompt": MetricDefinition(
            "tokens_prompt", "continuous", "lower_better", "tokens", False, False, True, True, False
        ),
        "tokens_completion": MetricDefinition(
            "tokens_completion",
            "continuous",
            "lower_better",
            "tokens",
            False,
            False,
            True,
            True,
            False,
        ),
        "tokens_context": MetricDefinition(
            "tokens_context",
            "continuous",
            "lower_better",
            "tokens",
            False,
            False,
            True,
            True,
            False,
        ),
        "tokens_query_embedding": MetricDefinition(
            "tokens_query_embedding",
            "continuous",
            "lower_better",
            "tokens",
            False,
            False,
            True,
            True,
            False,
        ),
        "tokens_cache_logical_input": MetricDefinition(
            "tokens_cache_logical_input",
            "continuous",
            "lower_better",
            "tokens",
            False,
            False,
            True,
            True,
            False,
        ),
        "observation_cost": MetricDefinition(
            "observation_cost",
            "monetary",
            "lower_better",
            "currency",
            False,
            False,
            True,
            True,
            False,
        ),
        "cost_per_success": MetricDefinition(
            "cost_per_success",
            "ratio",
            "lower_better",
            "currency_per_success",
            False,
            False,
            True,
            False,
            False,
        ),
    }
)

_CANONICAL_LIMITATIONS: Mapping[str, str] = MappingProxyType(
    {
        "descriptive_default_not_causal_proof": (
            "Descriptive finite-workload summaries and matched contrasts reflect evaluated "
            "configurations only and do not establish causal or universal architecture superiority."
        ),
        "match_digests_linkage_disclosure": (
            "Safe aliases replace raw identifiers; domain-separated match_digests allow equality "
            "linkage across runs and are not cryptographic anonymization or full DLP."
        ),
        "conditional_inference_assumptions_not_verified": (
            "When conditional inference is computed, p-values and intervals depend on "
            "user-declared sampling/exchangeability assumptions not authenticated by software."
        ),
        "provisional_ref004_ref007_review_pending": (
            "REF-004 multilingual and REF-007 code datasets/profiles carry provisional review "
            "status pending qualified independent human scientific review."
        ),
        "offline_and_synthetic_not_live_model_evidence": (
            "Deterministic offline fixtures, simulated transports, and synthetic generated "
            "workloads verify software and analytical mechanics only, not live model performance."
        ),
        "result5_monetary_economics_unavailable": (
            "Monetary break-even and observation-level cost inference are unavailable for "
            "contextra.result/5 in M10; generic economics rejects result/5."
        ),
        "point_pareto_not_uncertainty_aware": (
            "Observed point Pareto frontiers reflect finite common-support means only and do not "
            "constitute uncertainty-aware dominance or global cross-workload ranking."
        ),
    }
)


_ECON_CELL_REASON_CODES = frozenset(
    {
        "excluded_by_pricing_model",
        "preparation_not_started",
        "workload_not_configured",
        "query_embedding_not_attempted",
        "query_not_started",
        "no_generation_attempt",
        "no_embedding_request_attempted",
        "unknown_event_occurrence",
        "missing_quantity",
        "missing_rate",
        "partial_embedding_tokens",
        "incomplete_workload_cost",
        "all_categories_excluded",
        "no_applicable_consumption_in_modeled_scope",
        "unmodeled",
        "unavailable",
        "partial",
        "unavailable_pricing_component",
    }
)


def _normalize_econ_reason(raw_reason: Json, fallback_state: str) -> str:
    if isinstance(raw_reason, str) and raw_reason in _ECON_CELL_REASON_CODES:
        return raw_reason
    if fallback_state in _ECON_CELL_REASON_CODES:
        return fallback_state
    return "unavailable_pricing_component"


def _check_id(value: Json, label: str, *, max_len: int = 128) -> str:
    if not isinstance(value, str) or not value or len(value) > max_len:
        raise StatisticsError(f"{label}: invalid identifier")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise StatisticsError(f"{label}: invalid UTF-8 identifier") from None
    if not _SAFE_ID_RE.fullmatch(value):
        raise StatisticsError(f"{label}: identifier contains unsafe or whitespace characters")
    return value


def _check_hex64(value: Json, label: str) -> str:
    s = as_string(value) if isinstance(value, str) else ""
    if not _HEX64_RE.fullmatch(s):
        raise StatisticsError(f"{label}: expected 64-char lowercase hex SHA-256")
    return s


def _check_rel_path(value: Json, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 512:
        raise StatisticsError(f"{label}: expected non-empty bounded relative path")
    if "\x00" in value or "\\" in value or any(ch in value for ch in "*?[]"):
        raise StatisticsError(f"{label}: unsafe path characters or wildcard")
    p = Path(value)
    if p.is_absolute() or value.startswith("/") or ".." in p.parts or not p.parts:
        raise StatisticsError(f"{label}: path must be strictly relative inside source_root")
    if any(part in ("", ".", "..") for part in p.parts):
        raise StatisticsError(f"{label}: normalized relative path segments required")
    return value


def _check_bool(value: Json, label: str) -> bool:
    if type(value) is not bool:
        raise StatisticsError(f"{label}: expected strict boolean")
    return value


def _check_int_range(value: Json, label: str, *, lo: int, hi: int) -> int:
    if type(value) is not int or not (lo <= value <= hi):
        raise StatisticsError(f"{label}: expected integer in [{lo}, {hi}]")
    return value


def _check_fields(
    record: Mapping[str, object],
    required: AbstractSet[str],
    optional: AbstractSet[str] = frozenset(),
    *,
    label: str = "record",
) -> None:
    """Validate closed field sets without leaking unknown field names in errors."""
    absent = sorted(required - record.keys())
    unknown_count = len(record.keys() - required - optional)
    if absent or unknown_count:
        parts: list[str] = []
        if absent:
            parts.append(f"missing fields: {', '.join(absent)}")
        if unknown_count:
            parts.append(f"unexpected fields ({unknown_count})")
        raise StatisticsError(f"{label}: {'; '.join(parts)}")


def _parse_selector(raw: Json, label: str, *, is_dir: bool = False) -> dict[str, str]:
    obj = as_object(raw)
    if set(obj) == {"builtin"}:
        name = _check_id(obj["builtin"], f"{label}.builtin", max_len=256)
        return {"builtin": name}
    if set(obj) == {"path"}:
        rel = _check_rel_path(obj["path"], f"{label}.path")
        return {"path": rel}
    raise StatisticsError(f"{label}: expected exact {{'builtin': ...}} or {{'path': ...}}")


# ---------------------------------------------------------------------------
# Immutable Plan Dataclasses (contextra.analysis-plan/1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PlanSourceSpec:
    source_id: str
    result_path: str | None
    result_sha256: str | None
    unexecuted: bool
    dataset: Mapping[str, str]
    evaluator: str
    reference_profile: Mapping[str, str] | None
    evaluation_path: str | None
    evaluation_sha256: str | None
    code_profile: Mapping[str, str] | None
    pricing_path: str | None
    pricing_sha256: str | None
    economics_path: str | None
    economics_sha256: str | None
    scenario_instance_path: str | None
    scenario_instance_fingerprint: str | None


@dataclass(frozen=True, slots=True)
class PlanSuiteSpec:
    suite_id: str
    suite_dir: str
    suite_summary_sha256: str | None
    retrieval_study_sha256: str | None
    entries: tuple[str, ...] | None
    allow_incomplete: bool


@dataclass(frozen=True, slots=True)
class PlanArmSpec:
    arm_id: str
    strategy_id: str
    source_ids: tuple[str, ...]
    effective_route: str | None


@dataclass(frozen=True, slots=True)
class PlanBlockSpec:
    block_id: str
    workload_id: str
    arm_sources: Mapping[str, str | None]


@dataclass(frozen=True, slots=True)
class PlanContrastSpec:
    contrast_id: str
    arm_a: str
    arm_b: str
    metric: str
    population: str
    methods: tuple[str, ...]
    unit_policy: str
    allowed_interventions: tuple[str, ...]
    workloads: tuple[str, ...] | None
    stratum: Mapping[str, Json] | None
    practical_threshold: float | None
    include_dz: bool


@dataclass(frozen=True, slots=True)
class PlanDesignSpec:
    target_scope: str
    sampling_declaration: str
    missingness_policy: str
    unit_mapping_provenance: str
    cluster_map_path: str | None
    cluster_map_sha256: str | None
    known_dependence: tuple[str, ...]
    exchangeability_justified: bool
    interference_absent: bool
    design_evidence: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PlanHypothesisSpec:
    hypothesis_id: str
    contrast_id: str
    method_id: str


@dataclass(frozen=True, slots=True)
class PlanFamilySpec:
    family_id: str
    claim_mode: str
    alpha: float
    hypotheses: tuple[PlanHypothesisSpec, ...]
    predeclaration_evidence: Mapping[str, str] | None


@dataclass(frozen=True, slots=True)
class PlanBreakEvenSpec:
    pair_id: str
    arm_a: str
    arm_b: str
    source_a: str | None
    source_b: str | None
    horizons: tuple[int, ...]
    quality_metric: str | None
    quality_floor: float | None
    allow_cag_what_if: bool
    allow_configured_fixed: bool
    stationary_marginal_assumed: bool


@dataclass(frozen=True, slots=True)
class PlanParetoSpec:
    pareto_id: str
    arm_ids: tuple[str, ...]
    workloads: tuple[str, ...] | None
    objectives: Mapping[str, str]
    quality_constraints: tuple[tuple[str, float | None, float | None], ...]


@dataclass(frozen=True, slots=True)
class PlanResamplingSpec:
    seed: int
    confidence: float
    iterations: int


@dataclass(frozen=True, slots=True)
class ParsedAnalysisPlan:
    raw_canonical: str
    semantic_digest: str
    sources: tuple[PlanSourceSpec, ...] | None
    suite: PlanSuiteSpec | None
    arms: tuple[PlanArmSpec, ...]
    blocks: tuple[PlanBlockSpec, ...]
    contrasts: tuple[PlanContrastSpec, ...]
    design: PlanDesignSpec
    families: tuple[PlanFamilySpec, ...]
    break_even_pairs: tuple[PlanBreakEvenSpec, ...]
    pareto_specs: tuple[PlanParetoSpec, ...]
    resampling: PlanResamplingSpec


def parse_analysis_plan(raw_json: Json) -> ParsedAnalysisPlan:
    """Strictly parse and validate a ``contextra.analysis-plan/1`` document."""
    try:
        return _parse_analysis_plan_impl(raw_json)
    except StatisticsError:
        raise
    except (ValueError, KeyError, TypeError):
        raise StatisticsError("plan: invalid input structure or value") from None


def _parse_analysis_plan_impl(raw_json: Json) -> ParsedAnalysisPlan:
    doc = as_object(raw_json)
    _check_fields(
        doc,
        {"schema", "arms", "contrasts", "design"},
        {"sources", "suite", "blocks", "families", "economics", "resampling", "pareto"},
        label="plan",
    )

    if doc["schema"] != ANALYSIS_PLAN_SCHEMA:
        raise StatisticsError("plan: unsupported schema (expected contextra.analysis-plan/1)")
    has_sources = "sources" in doc
    has_suite = "suite" in doc
    if has_sources == has_suite:
        raise StatisticsError("plan: provide exactly one of 'sources' or 'suite'")

    known_source_ids: set[str] = set()
    parsed_sources: tuple[PlanSourceSpec, ...] | None = None
    parsed_suite: PlanSuiteSpec | None = None

    if has_sources:
        raw_sources = as_array(doc["sources"])
        if not (1 <= len(raw_sources) <= MAX_SOURCES):
            raise StatisticsError(f"plan.sources: count must be in [1, {MAX_SOURCES}]")
        src_list: list[PlanSourceSpec] = []
        for idx, item in enumerate(raw_sources):
            s_obj = as_object(item)
            _check_fields(
                s_obj,
                {"source_id", "dataset", "evaluator"},
                {
                    "result_path",
                    "result_sha256",
                    "unexecuted",
                    "reference_profile",
                    "evaluation_path",
                    "evaluation_sha256",
                    "code_profile",
                    "pricing_path",
                    "pricing_sha256",
                    "economics_path",
                    "economics_sha256",
                    "scenario_instance_path",
                    "scenario_instance_fingerprint",
                },
                label=f"plan.sources[{idx}]",
            )
            sid = _check_id(s_obj["source_id"], f"plan.sources[{idx}].source_id")
            if sid in known_source_ids:
                raise StatisticsError("plan.sources: duplicate source_id")
            known_source_ids.add(sid)
            unexec = (
                _check_bool(s_obj["unexecuted"], f"plan.sources[{idx}].unexecuted")
                if "unexecuted" in s_obj
                else False
            )
            r_path_raw = s_obj.get("result_path")
            r_sha_raw = s_obj.get("result_sha256")
            if unexec:
                if r_path_raw is not None or r_sha_raw is not None:
                    raise StatisticsError(
                        f"plan.sources[{idx}]: unexecuted source forbids result_path/result_sha256"
                    )
                r_path = None
                r_sha = None
            else:
                if r_path_raw is None or r_sha_raw is None:
                    raise StatisticsError(
                        f"plan.sources[{idx}]: executed source requires result_path/sha256"
                    )
                r_path = _check_rel_path(r_path_raw, f"plan.sources[{idx}].result_path")
                r_sha = _check_hex64(r_sha_raw, f"plan.sources[{idx}].result_sha256")

            ds_sel = _parse_selector(s_obj["dataset"], f"plan.sources[{idx}].dataset", is_dir=True)
            if "builtin" in ds_sel and ds_sel["builtin"] not in BUILTIN_DATASETS:
                raise StatisticsError(f"plan.sources[{idx}]: unknown builtin dataset")
            ev = as_string(s_obj["evaluator"])
            if ev not in ("eval-v1", "eval-v2"):
                raise StatisticsError(f"plan.sources[{idx}].evaluator must be eval-v1 or eval-v2")
            ref_prof = (
                _parse_selector(
                    s_obj["reference_profile"], f"plan.sources[{idx}].reference_profile"
                )
                if "reference_profile" in s_obj and s_obj["reference_profile"] is not None
                else None
            )
            if ev == "eval-v2" and ref_prof is None:
                raise StatisticsError(
                    f"plan.sources[{idx}]: eval-v2 requires reference_profile selector"
                )
            ev_path = (
                _check_rel_path(s_obj["evaluation_path"], f"plan.sources[{idx}].evaluation_path")
                if s_obj.get("evaluation_path") is not None
                else None
            )
            ev_sha = (
                _check_hex64(s_obj["evaluation_sha256"], f"plan.sources[{idx}].evaluation_sha256")
                if s_obj.get("evaluation_sha256") is not None
                else None
            )
            if ev_sha is not None and ev_path is None:
                raise StatisticsError(
                    f"plan.sources[{idx}]: evaluation_sha256 requires evaluation_path"
                )
            if ev_path is not None and ev != "eval-v2":
                raise StatisticsError(
                    f"plan.sources[{idx}]: evaluation_path requires evaluator eval-v2"
                )
            code_prof = (
                _parse_selector(s_obj["code_profile"], f"plan.sources[{idx}].code_profile")
                if s_obj.get("code_profile") is not None
                else None
            )
            pr_path = (
                _check_rel_path(s_obj["pricing_path"], f"plan.sources[{idx}].pricing_path")
                if s_obj.get("pricing_path") is not None
                else None
            )
            pr_sha = (
                _check_hex64(s_obj["pricing_sha256"], f"plan.sources[{idx}].pricing_sha256")
                if s_obj.get("pricing_sha256") is not None
                else None
            )
            if pr_sha is not None and pr_path is None:
                raise StatisticsError(f"plan.sources[{idx}]: pricing_sha256 requires pricing_path")
            ec_path = (
                _check_rel_path(s_obj["economics_path"], f"plan.sources[{idx}].economics_path")
                if s_obj.get("economics_path") is not None
                else None
            )
            ec_sha = (
                _check_hex64(s_obj["economics_sha256"], f"plan.sources[{idx}].economics_sha256")
                if s_obj.get("economics_sha256") is not None
                else None
            )
            if ec_sha is not None and ec_path is None:
                raise StatisticsError(
                    f"plan.sources[{idx}]: economics_sha256 requires economics_path"
                )
            if ec_path is not None and pr_path is None:
                raise StatisticsError(f"plan.sources[{idx}]: economics_path requires pricing_path")
            sc_path = (
                _check_rel_path(
                    s_obj["scenario_instance_path"], f"plan.sources[{idx}].scenario_instance_path"
                )
                if s_obj.get("scenario_instance_path") is not None
                else None
            )
            sc_fp = (
                _check_hex64(
                    s_obj["scenario_instance_fingerprint"],
                    f"plan.sources[{idx}].scenario_instance_fingerprint",
                )
                if s_obj.get("scenario_instance_fingerprint") is not None
                else None
            )
            src_list.append(
                PlanSourceSpec(
                    source_id=sid,
                    result_path=r_path,
                    result_sha256=r_sha,
                    unexecuted=unexec,
                    dataset=MappingProxyType(ds_sel),
                    evaluator=ev,
                    reference_profile=MappingProxyType(ref_prof) if ref_prof is not None else None,
                    evaluation_path=ev_path,
                    evaluation_sha256=ev_sha,
                    code_profile=MappingProxyType(code_prof) if code_prof is not None else None,
                    pricing_path=pr_path,
                    pricing_sha256=pr_sha,
                    economics_path=ec_path,
                    economics_sha256=ec_sha,
                    scenario_instance_path=sc_path,
                    scenario_instance_fingerprint=sc_fp,
                )
            )
        parsed_sources = tuple(src_list)
    else:
        st_obj = as_object(doc["suite"])
        _check_fields(
            st_obj,
            {"suite_id", "suite_dir"},
            {"suite_summary_sha256", "retrieval_study_sha256", "entries", "allow_incomplete"},
            label="plan.suite",
        )
        suite_id = as_string(st_obj["suite_id"])
        if suite_id not in _SUITE_IDS:
            raise StatisticsError("plan.suite: unsupported suite_id")
        suite_dir = _check_rel_path(st_obj["suite_dir"], "plan.suite.suite_dir")
        sum_sha = (
            _check_hex64(st_obj["suite_summary_sha256"], "plan.suite.suite_summary_sha256")
            if st_obj.get("suite_summary_sha256") is not None
            else None
        )
        study_sha = (
            _check_hex64(st_obj["retrieval_study_sha256"], "plan.suite.retrieval_study_sha256")
            if st_obj.get("retrieval_study_sha256") is not None
            else None
        )
        if study_sha is not None and suite_id != "retrieval":
            raise StatisticsError("plan.suite: retrieval_study_sha256 valid only for retrieval")
        suite_def = get_suite(suite_id)
        valid_entries = {e.entry_id for e in suite_def.entries}
        entries: tuple[str, ...] | None = None
        if st_obj.get("entries") is not None:
            raw_entries = [_check_id(e, "plan.suite.entries") for e in as_array(st_obj["entries"])]
            if not raw_entries or len(set(raw_entries)) != len(raw_entries):
                raise StatisticsError("plan.suite.entries: must be non-empty unique entry IDs")
            if not set(raw_entries).issubset(valid_entries):
                raise StatisticsError("plan.suite.entries: unknown entry_id for suite")
            entries = tuple(raw_entries)
            known_source_ids = set(raw_entries)
        else:
            known_source_ids = valid_entries
        if len(known_source_ids) > MAX_SOURCES:
            raise StatisticsError("plan.suite: entry count exceeds MAX_SOURCES")
        allow_inc = (
            _check_bool(st_obj["allow_incomplete"], "plan.suite.allow_incomplete")
            if "allow_incomplete" in st_obj
            else False
        )
        parsed_suite = PlanSuiteSpec(
            suite_id=suite_id,
            suite_dir=suite_dir,
            suite_summary_sha256=sum_sha,
            retrieval_study_sha256=study_sha,
            entries=entries,
            allow_incomplete=allow_inc,
        )

    raw_arms = as_array(doc["arms"])
    if not (1 <= len(raw_arms) <= MAX_ARMS):
        raise StatisticsError(f"plan.arms: count must be in [1, {MAX_ARMS}]")
    arm_ids: set[str] = set()
    arm_by_id: dict[str, PlanArmSpec] = {}
    arm_list: list[PlanArmSpec] = []
    for idx, item in enumerate(raw_arms):
        a_obj = as_object(item)
        _check_fields(
            a_obj,
            {"arm_id", "strategy_id", "source_ids"},
            {"effective_route"},
            label=f"plan.arms[{idx}]",
        )
        aid = _check_id(a_obj["arm_id"], f"plan.arms[{idx}].arm_id")
        if aid in arm_ids:
            raise StatisticsError("plan.arms: duplicate arm_id")
        arm_ids.add(aid)
        strat = as_string(a_obj["strategy_id"])
        if strat not in _STRATEGY_IDS:
            raise StatisticsError(f"plan.arms[{idx}].strategy_id unsupported")
        sids = [
            _check_id(s, f"plan.arms[{idx}].source_ids", max_len=256)
            for s in as_array(a_obj["source_ids"])
        ]
        if not sids or len(set(sids)) != len(sids):
            raise StatisticsError(f"plan.arms[{idx}].source_ids must be non-empty unique")
        if not set(sids).issubset(known_source_ids):
            raise StatisticsError(f"plan.arms[{idx}].source_ids references unknown source/entry")
        eff_route = (
            as_string(a_obj["effective_route"])
            if a_obj.get("effective_route") is not None
            else None
        )
        if eff_route is not None:
            if strat != "hybrid" or eff_route not in _EFFECTIVE_ROUTES:
                raise StatisticsError(
                    f"plan.arms[{idx}].effective_route valid only for hybrid "
                    "(full_context|lexical_rag)"
                )
        spec_arm = PlanArmSpec(aid, strat, tuple(sids), eff_route)
        arm_by_id[aid] = spec_arm
        arm_list.append(spec_arm)

    block_list: list[PlanBlockSpec] = []
    block_ids: set[str] = set()
    seen_arm_source_membership: set[tuple[str, str]] = set()
    for idx, item in enumerate(as_array(doc.get("blocks", []))):
        b_obj = as_object(item)
        _check_fields(
            b_obj, {"block_id", "workload_id", "arm_sources"}, label=f"plan.blocks[{idx}]"
        )
        bid = _check_id(b_obj["block_id"], f"plan.blocks[{idx}].block_id")
        if bid in block_ids:
            raise StatisticsError("plan.blocks: duplicate block_id")
        block_ids.add(bid)
        wid = _check_id(b_obj["workload_id"], f"plan.blocks[{idx}].workload_id")
        raw_map = as_object(b_obj["arm_sources"])
        if not raw_map:
            raise StatisticsError(f"plan.blocks[{idx}].arm_sources cannot be empty")
        mapped: dict[str, str | None] = {}
        for aid_raw, sid_raw in sorted(raw_map.items()):
            aid = _check_id(aid_raw, f"plan.blocks[{idx}].arm_sources key")
            if aid not in arm_by_id:
                raise StatisticsError(f"plan.blocks[{idx}]: unknown arm_id reference")
            if sid_raw is None:
                mapped[aid] = None
            else:
                sid = _check_id(sid_raw, f"plan.blocks[{idx}].arm_sources value", max_len=256)
                if sid not in arm_by_id[aid].source_ids:
                    raise StatisticsError(
                        f"plan.blocks[{idx}]: source not declared on referenced arm"
                    )
                if (aid, sid) in seen_arm_source_membership:
                    raise StatisticsError(
                        "plan.blocks: duplicate membership of source on referenced arm"
                    )
                seen_arm_source_membership.add((aid, sid))
                mapped[aid] = sid
        block_list.append(PlanBlockSpec(bid, wid, MappingProxyType(mapped)))

    if block_list:
        for arm_spec in arm_list:
            for sid in arm_spec.source_ids:
                if (arm_spec.arm_id, sid) not in seen_arm_source_membership:
                    raise StatisticsError(
                        "plan.blocks: source declared on arm is missing from explicit block "
                        "assignments"
                    )

    raw_contrasts = as_array(doc["contrasts"])
    if not (1 <= len(raw_contrasts) <= MAX_CONTRASTS):
        raise StatisticsError(f"plan.contrasts: count must be in [1, {MAX_CONTRASTS}]")
    contrast_ids: set[str] = set()
    contrast_by_id: dict[str, PlanContrastSpec] = {}
    contrast_list: list[PlanContrastSpec] = []
    for idx, item in enumerate(raw_contrasts):
        c_obj = as_object(item)
        _check_fields(
            c_obj,
            {"contrast_id", "arm_a", "arm_b", "metric", "population", "methods"},
            {
                "unit_policy",
                "allowed_interventions",
                "workloads",
                "stratum",
                "practical_threshold",
                "include_dz",
            },
            label=f"plan.contrasts[{idx}]",
        )
        cid = _check_id(c_obj["contrast_id"], f"plan.contrasts[{idx}].contrast_id")
        if cid in contrast_ids:
            raise StatisticsError("plan.contrasts: duplicate contrast_id")
        contrast_ids.add(cid)
        arm_a = _check_id(c_obj["arm_a"], f"plan.contrasts[{idx}].arm_a")
        arm_b = _check_id(c_obj["arm_b"], f"plan.contrasts[{idx}].arm_b")
        if arm_a not in arm_by_id or arm_b not in arm_by_id or arm_a == arm_b:
            raise StatisticsError(f"plan.contrasts[{idx}]: invalid or identical arm_a/arm_b")
        metric = as_string(c_obj["metric"])
        if metric not in METRIC_REGISTRY:
            raise StatisticsError(f"plan.contrasts[{idx}].metric unsupported")
        pop = as_string(c_obj["population"])
        if pop not in _POPULATIONS:
            raise StatisticsError(f"plan.contrasts[{idx}].population unsupported")
        methods = [as_string(m) for m in as_array(c_obj["methods"])]
        if (
            not methods
            or len(set(methods)) != len(methods)
            or not set(methods).issubset(_CONTRAST_METHODS)
        ):
            raise StatisticsError(f"plan.contrasts[{idx}].methods invalid or duplicated")
        unit_policy = as_string(c_obj["unit_policy"]) if "unit_policy" in c_obj else "question"
        if unit_policy not in _UNIT_POLICIES:
            raise StatisticsError(f"plan.contrasts[{idx}].unit_policy invalid")
        interventions = [as_string(x) for x in as_array(c_obj.get("allowed_interventions", []))]
        if len(set(interventions)) != len(interventions) or not set(interventions).issubset(
            _ALLOWED_INTERVENTIONS
        ):
            raise StatisticsError(f"plan.contrasts[{idx}].allowed_interventions invalid")
        workloads_f: tuple[str, ...] | None = None
        if c_obj.get("workloads") is not None:
            w_items = [
                _check_id(w, f"plan.contrasts[{idx}].workloads", max_len=256)
                for w in as_array(c_obj["workloads"])
            ]
            if not w_items or len(set(w_items)) != len(w_items):
                raise StatisticsError(f"plan.contrasts[{idx}].workloads must be non-empty unique")
            workloads_f = tuple(w_items)
        stratum_f: Mapping[str, Json] | None = None
        if c_obj.get("stratum") is not None:
            st_raw = as_object(c_obj["stratum"])
            if not st_raw or not set(st_raw).issubset(_STRATUM_KEYS):
                raise StatisticsError(f"plan.contrasts[{idx}].stratum has invalid keys")
            if "answerable" in st_raw:
                _check_bool(st_raw["answerable"], f"plan.contrasts[{idx}].stratum.answerable")
            for sk in ("category", "cache_stratum", "language_relation", "effective_route"):
                if sk in st_raw:
                    _check_id(st_raw[sk], f"plan.contrasts[{idx}].stratum.{sk}")
            if "cache_stratum" in st_raw and st_raw["cache_stratum"] not in ("first", "subsequent"):
                raise StatisticsError(
                    f"plan.contrasts[{idx}].stratum.cache_stratum must be 'first' or 'subsequent'"
                )
            stratum_f = MappingProxyType(dict(st_raw))
        thresh = (
            _require_finite_num(
                c_obj["practical_threshold"], f"plan.contrasts[{idx}].practical_threshold"
            )
            if c_obj.get("practical_threshold") is not None
            else None
        )
        inc_dz = (
            _check_bool(c_obj["include_dz"], f"plan.contrasts[{idx}].include_dz")
            if "include_dz" in c_obj
            else False
        )
        c_spec = PlanContrastSpec(
            contrast_id=cid,
            arm_a=arm_a,
            arm_b=arm_b,
            metric=metric,
            population=pop,
            methods=tuple(methods),
            unit_policy=unit_policy,
            allowed_interventions=tuple(sorted(interventions)),
            workloads=workloads_f,
            stratum=stratum_f,
            practical_threshold=thresh,
            include_dz=inc_dz,
        )
        contrast_by_id[cid] = c_spec
        contrast_list.append(c_spec)

    d_obj = as_object(doc["design"])
    _check_fields(
        d_obj,
        {"target_scope", "sampling_declaration", "missingness_policy"},
        {
            "unit_mapping_provenance",
            "cluster_map_path",
            "cluster_map_sha256",
            "known_dependence",
            "exchangeability_justified",
            "interference_absent",
            "design_evidence",
        },
        label="plan.design",
    )
    target_scope = as_string(d_obj["target_scope"])
    if target_scope not in _TARGET_SCOPES:
        raise StatisticsError("plan.design.target_scope invalid")
    sampling_decl = as_string(d_obj["sampling_declaration"])
    if sampling_decl not in _SAMPLING_DECLARATIONS:
        raise StatisticsError("plan.design.sampling_declaration invalid")
    missing_policy = as_string(d_obj["missingness_policy"])
    if missing_policy not in _MISSINGNESS_POLICIES:
        raise StatisticsError("plan.design.missingness_policy invalid")
    unit_prov = as_string(d_obj.get("unit_mapping_provenance", "dataset_question_id"))
    if unit_prov not in _UNIT_PROVENANCES:
        raise StatisticsError("plan.design.unit_mapping_provenance invalid")
    cmap_path = (
        _check_rel_path(d_obj["cluster_map_path"], "plan.design.cluster_map_path")
        if d_obj.get("cluster_map_path") is not None
        else None
    )
    cmap_sha = (
        _check_hex64(d_obj["cluster_map_sha256"], "plan.design.cluster_map_sha256")
        if d_obj.get("cluster_map_sha256") is not None
        else None
    )
    if cmap_sha is not None and cmap_path is None:
        raise StatisticsError("plan.design: cluster_map_sha256 requires cluster_map_path")
    if unit_prov == "declared_cluster_map" and cmap_path is None:
        raise StatisticsError(
            "plan.design: declared_cluster_map provenance requires cluster_map_path"
        )
    known_dep = [as_string(k) for k in as_array(d_obj.get("known_dependence", []))]
    if len(set(known_dep)) != len(known_dep) or not set(known_dep).issubset(
        _KNOWN_DEPENDENCE_CODES
    ):
        raise StatisticsError("plan.design.known_dependence invalid")
    if "none_declared" in known_dep and len(known_dep) > 1:
        raise StatisticsError(
            "plan.design.known_dependence: 'none_declared' cannot be combined with other codes"
        )
    exch_just = (
        _check_bool(d_obj["exchangeability_justified"], "plan.design.exchangeability_justified")
        if "exchangeability_justified" in d_obj
        else False
    )
    interf_abs = (
        _check_bool(d_obj["interference_absent"], "plan.design.interference_absent")
        if "interference_absent" in d_obj
        else False
    )
    design_ev = [as_string(e) for e in as_array(d_obj.get("design_evidence", []))]
    if len(set(design_ev)) != len(design_ev) or not set(design_ev).issubset(_DESIGN_EVIDENCE_CODES):
        raise StatisticsError("plan.design.design_evidence invalid")
    design_spec = PlanDesignSpec(
        target_scope=target_scope,
        sampling_declaration=sampling_decl,
        missingness_policy=missing_policy,
        unit_mapping_provenance=unit_prov,
        cluster_map_path=cmap_path,
        cluster_map_sha256=cmap_sha,
        known_dependence=tuple(sorted(known_dep)),
        exchangeability_justified=exch_just,
        interference_absent=interf_abs,
        design_evidence=tuple(sorted(design_ev)),
    )

    family_list: list[PlanFamilySpec] = []
    family_ids: set[str] = set()
    hypothesis_ids: set[str] = set()
    total_hyps = 0
    for idx, item in enumerate(as_array(doc.get("families", []))):
        f_obj = as_object(item)
        _check_fields(
            f_obj,
            {"family_id", "claim_mode", "hypotheses"},
            {"alpha", "predeclaration_evidence"},
            label=f"plan.families[{idx}]",
        )
        fid = _check_id(f_obj["family_id"], f"plan.families[{idx}].family_id")
        if fid in family_ids:
            raise StatisticsError("plan.families: duplicate family_id")
        family_ids.add(fid)
        cmode = as_string(f_obj["claim_mode"])
        if cmode not in _CLAIM_MODES:
            raise StatisticsError(f"plan.families[{idx}].claim_mode invalid")
        alpha = (
            _require_finite_num(f_obj["alpha"], f"plan.families[{idx}].alpha")
            if "alpha" in f_obj
            else DEFAULT_ALPHA
        )
        if not (0.0 < alpha < 1.0):
            raise StatisticsError(f"plan.families[{idx}].alpha must satisfy 0 < alpha < 1")
        pre_ev: dict[str, str] | None = None
        if f_obj.get("predeclaration_evidence") is not None:
            pe_obj = as_object(f_obj["predeclaration_evidence"])
            _check_fields(
                pe_obj,
                {"protocol_digest", "declaration_note"},
                label=f"plan.families[{idx}].predeclaration_evidence",
            )
            p_dig = _check_hex64(
                pe_obj["protocol_digest"],
                f"plan.families[{idx}].predeclaration_evidence.protocol_digest",
            )
            d_note = as_string(pe_obj["declaration_note"])
            if d_note != "user_declared_pre_outcome":
                raise StatisticsError(
                    f"plan.families[{idx}]: declaration_note must be 'user_declared_pre_outcome'"
                )
            pre_ev = {"protocol_digest": p_dig, "declaration_note": d_note}
        if cmode == "predeclared" and pre_ev is None:
            raise StatisticsError(
                f"plan.families[{idx}]: predeclared claim_mode requires predeclaration_evidence"
            )
        hyps: list[PlanHypothesisSpec] = []
        raw_hyps = as_array(f_obj["hypotheses"])
        if not raw_hyps:
            raise StatisticsError(f"plan.families[{idx}].hypotheses cannot be empty")
        for h_idx, h_raw in enumerate(raw_hyps):
            h_obj = as_object(h_raw)
            _check_fields(
                h_obj,
                {"hypothesis_id", "contrast_id", "method_id"},
                label=f"plan.families[{idx}].hypotheses[{h_idx}]",
            )
            hid = _check_id(h_obj["hypothesis_id"], f"plan.families[{idx}].hypotheses[{h_idx}]")
            if hid in hypothesis_ids:
                raise StatisticsError(f"plan.families[{idx}]: duplicate hypothesis_id")
            hypothesis_ids.add(hid)
            cid = _check_id(
                h_obj["contrast_id"], f"plan.families[{idx}].hypotheses[{h_idx}].contrast_id"
            )
            mid = as_string(h_obj["method_id"])
            if cid not in contrast_by_id:
                raise StatisticsError(f"plan.families[{idx}]: unknown contrast_id reference")
            if mid not in _FAMILY_METHODS or mid not in contrast_by_id[cid].methods:
                raise StatisticsError(
                    f"plan.families[{idx}]: hypothesis method not requested on referenced contrast"
                )
            hyps.append(PlanHypothesisSpec(hid, cid, mid))
            total_hyps += 1
        if total_hyps > MAX_HYPOTHESES:
            raise StatisticsError(f"plan.families: total hypotheses exceeds {MAX_HYPOTHESES}")
        family_list.append(
            PlanFamilySpec(
                family_id=fid,
                claim_mode=cmode,
                alpha=alpha,
                hypotheses=tuple(hyps),
                predeclaration_evidence=MappingProxyType(pre_ev) if pre_ev is not None else None,
            )
        )

    be_list: list[PlanBreakEvenSpec] = []
    be_ids: set[str] = set()
    if doc.get("economics") is not None:
        ec_obj = as_object(doc["economics"])
        _check_fields(ec_obj, frozenset(), {"break_even_pairs"}, label="plan.economics")
        for idx, b_raw in enumerate(as_array(ec_obj.get("break_even_pairs", []))):
            b_obj = as_object(b_raw)
            _check_fields(
                b_obj,
                {"pair_id", "arm_a", "arm_b", "horizons"},
                {
                    "source_a",
                    "source_b",
                    "quality_metric",
                    "quality_floor",
                    "allow_cag_what_if",
                    "allow_configured_fixed",
                    "stationary_marginal_assumed",
                },
                label=f"plan.economics.break_even_pairs[{idx}]",
            )
            pid = _check_id(b_obj["pair_id"], f"plan.economics.break_even_pairs[{idx}].pair_id")
            if pid in be_ids:
                raise StatisticsError("plan.economics: duplicate pair_id")
            be_ids.add(pid)
            aa = _check_id(b_obj["arm_a"], f"plan.economics.break_even_pairs[{idx}].arm_a")
            ab = _check_id(b_obj["arm_b"], f"plan.economics.break_even_pairs[{idx}].arm_b")
            if aa not in arm_by_id or ab not in arm_by_id or aa == ab:
                raise StatisticsError(f"plan.economics.break_even_pairs[{idx}]: invalid arms")
            sa = (
                _check_id(b_obj["source_a"], f"plan.economics[{idx}].source_a", max_len=256)
                if b_obj.get("source_a") is not None
                else None
            )
            sb = (
                _check_id(b_obj["source_b"], f"plan.economics[{idx}].source_b", max_len=256)
                if b_obj.get("source_b") is not None
                else None
            )
            if sa is not None and sa not in arm_by_id[aa].source_ids:
                raise StatisticsError(f"plan.economics[{idx}]: source_a not in arm_a")
            if sb is not None and sb not in arm_by_id[ab].source_ids:
                raise StatisticsError(f"plan.economics[{idx}]: source_b not in arm_b")
            horizons = tuple(
                _check_int_range(
                    h, f"plan.economics[{idx}].horizons", lo=0, hi=MAX_BREAK_EVEN_HORIZON
                )
                for h in as_array(b_obj["horizons"])
            )
            qm = (
                as_string(b_obj["quality_metric"])
                if b_obj.get("quality_metric") is not None
                else None
            )
            if qm is not None and qm not in METRIC_REGISTRY:
                raise StatisticsError(f"plan.economics[{idx}].quality_metric unsupported")
            qf = (
                _require_finite_num(b_obj["quality_floor"], f"plan.economics[{idx}].quality_floor")
                if b_obj.get("quality_floor") is not None
                else None
            )
            if (qm is None) != (qf is None):
                raise StatisticsError(
                    f"plan.economics[{idx}]: quality_metric and quality_floor must appear together"
                )
            be_list.append(
                PlanBreakEvenSpec(
                    pair_id=pid,
                    arm_a=aa,
                    arm_b=ab,
                    source_a=sa,
                    source_b=sb,
                    horizons=horizons,
                    quality_metric=qm,
                    quality_floor=qf,
                    allow_cag_what_if=(
                        _check_bool(b_obj["allow_cag_what_if"], "allow_cag_what_if")
                        if "allow_cag_what_if" in b_obj
                        else False
                    ),
                    allow_configured_fixed=(
                        _check_bool(b_obj["allow_configured_fixed"], "allow_configured_fixed")
                        if "allow_configured_fixed" in b_obj
                        else False
                    ),
                    stationary_marginal_assumed=(
                        _check_bool(
                            b_obj["stationary_marginal_assumed"], "stationary_marginal_assumed"
                        )
                        if "stationary_marginal_assumed" in b_obj
                        else False
                    ),
                )
            )

    pareto_list: list[PlanParetoSpec] = []
    pareto_ids: set[str] = set()
    for idx, p_raw in enumerate(as_array(doc.get("pareto", []))):
        p_obj = as_object(p_raw)
        _check_fields(
            p_obj,
            {"pareto_id", "arm_ids", "objectives"},
            {"workloads", "quality_constraints"},
            label=f"plan.pareto[{idx}]",
        )
        pid = _check_id(p_obj["pareto_id"], f"plan.pareto[{idx}].pareto_id")
        if pid in pareto_ids:
            raise StatisticsError("plan.pareto: duplicate pareto_id")
        pareto_ids.add(pid)
        aids = [_check_id(a, f"plan.pareto[{idx}].arm_ids") for a in as_array(p_obj["arm_ids"])]
        if len(aids) < 2 or len(set(aids)) != len(aids) or not set(aids).issubset(arm_by_id):
            raise StatisticsError(f"plan.pareto[{idx}].arm_ids requires >= 2 unique valid arms")
        w_filter: tuple[str, ...] | None = None
        if p_obj.get("workloads") is not None:
            w_items = [
                _check_id(w, f"plan.pareto[{idx}].workloads", max_len=256)
                for w in as_array(p_obj["workloads"])
            ]
            if not w_items or len(set(w_items)) != len(w_items):
                raise StatisticsError(f"plan.pareto[{idx}].workloads must be non-empty unique")
            w_filter = tuple(w_items)
        objs_map: dict[str, str] = {}
        raw_objs = as_array(p_obj["objectives"])
        if not raw_objs:
            raise StatisticsError(f"plan.pareto[{idx}].objectives cannot be empty")
        for o_raw in raw_objs:
            o_obj = as_object(o_raw)
            _check_fields(
                o_obj,
                {"metric", "direction"},
                label=f"plan.pareto[{idx}].objectives entry",
            )
            m_name = as_string(o_obj["metric"])
            if m_name not in METRIC_REGISTRY:
                raise StatisticsError(f"plan.pareto[{idx}]: unknown objective metric")
            direction = as_string(o_obj["direction"])
            if direction not in ("maximize", "minimize"):
                raise StatisticsError(f"plan.pareto[{idx}]: invalid direction")
            expected_dir = (
                "maximize" if METRIC_REGISTRY[m_name].direction == "higher_better" else "minimize"
            )
            if direction != expected_dir:
                raise StatisticsError(
                    f"plan.pareto[{idx}]: direction conflicts with metric ({expected_dir})"
                )
            if m_name in objs_map:
                raise StatisticsError(f"plan.pareto[{idx}]: duplicate objective metric")
            objs_map[m_name] = direction
        q_cons: list[tuple[str, float | None, float | None]] = []
        for qc_raw in as_array(p_obj.get("quality_constraints", [])):
            qc_obj = as_object(qc_raw)
            _check_fields(
                qc_obj,
                {"metric"},
                {"min_value", "max_value"},
                label=f"plan.pareto[{idx}].quality_constraint",
            )
            qm = as_string(qc_obj["metric"])
            if qm not in METRIC_REGISTRY:
                raise StatisticsError(f"plan.pareto[{idx}]: unknown constraint metric")
            min_v = (
                _require_finite_num(qc_obj["min_value"], "min_value")
                if qc_obj.get("min_value") is not None
                else None
            )
            max_v = (
                _require_finite_num(qc_obj["max_value"], "max_value")
                if qc_obj.get("max_value") is not None
                else None
            )
            if min_v is None and max_v is None:
                raise StatisticsError(f"plan.pareto[{idx}]: quality_constraint needs min or max")
            if min_v is not None and max_v is not None and min_v > max_v:
                raise StatisticsError(f"plan.pareto[{idx}]: min_value exceeds max_value")
            q_cons.append((qm, min_v, max_v))
        pareto_list.append(
            PlanParetoSpec(
                pareto_id=pid,
                arm_ids=tuple(aids),
                workloads=w_filter,
                objectives=MappingProxyType(objs_map),
                quality_constraints=tuple(q_cons),
            )
        )

    res_obj = as_object(doc["resampling"]) if "resampling" in doc else {}
    if res_obj:
        _check_fields(
            res_obj, frozenset(), {"seed", "confidence", "iterations"}, label="plan.resampling"
        )
    seed = (
        _check_int_range(res_obj["seed"], "plan.resampling.seed", lo=0, hi=MAX_SEED)
        if "seed" in res_obj
        else DEFAULT_SEED
    )
    confidence = (
        _require_finite_num(res_obj["confidence"], "plan.resampling.confidence")
        if "confidence" in res_obj
        else DEFAULT_CONFIDENCE
    )
    if not (MIN_CONFIDENCE <= confidence <= MAX_CONFIDENCE):
        raise StatisticsError("plan.resampling.confidence out of [0.90, 0.99]")
    iterations = (
        _check_int_range(
            res_obj["iterations"],
            "plan.resampling.iterations",
            lo=MIN_RESAMPLES,
            hi=MAX_RESAMPLES,
        )
        if "iterations" in res_obj
        else DEFAULT_RESAMPLES
    )
    resampling = PlanResamplingSpec(seed=seed, confidence=confidence, iterations=iterations)

    raw_canon = canonical(doc)
    return ParsedAnalysisPlan(
        raw_canonical=raw_canon,
        semantic_digest=hashlib.sha256(raw_canon.encode("utf-8")).hexdigest(),
        sources=parsed_sources,
        suite=parsed_suite,
        arms=tuple(arm_list),
        blocks=tuple(block_list),
        contrasts=tuple(contrast_list),
        design=design_spec,
        families=tuple(family_list),
        break_even_pairs=tuple(be_list),
        pareto_specs=tuple(pareto_list),
        resampling=resampling,
    )


# ---------------------------------------------------------------------------
# Bounded Source Reading & Admission under source_root
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _InputBudget:
    remaining: int = MAX_CUMULATIVE_INPUT_BYTES

    def consume(self, size: int, stage: str) -> None:
        if size < 0 or size > self.remaining:
            raise StatisticsError(f"{stage}: cumulative input byte limit exceeded")
        self.remaining -= size


def _read_root_rel_bytes(
    source_root: Path,
    rel_path: str,
    stage: str,
    *,
    max_bytes: int,
    budget: _InputBudget,
) -> tuple[bytes, str]:
    rel = Path(rel_path)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise StatisticsError(f"{stage}: unsafe relative path")
    try:
        with _open_directory(source_root, stage, StatisticsError) as root_fd:
            if rel.parent.parts:
                with _open_directory(
                    rel.parent, stage, StatisticsError, dir_fd=root_fd
                ) as parent_fd:
                    raw = _read_bounded_bytes(
                        rel.name, stage, max_bytes, StatisticsError, dir_fd=parent_fd
                    )
            else:
                raw = _read_bounded_bytes(
                    rel.name, stage, max_bytes, StatisticsError, dir_fd=root_fd
                )
    except StatisticsError:
        raise
    except (OSError, ValueError):
        raise StatisticsError(f"{stage}: cannot read regular input file") from None
    budget.consume(len(raw), stage)
    return raw, hashlib.sha256(raw).hexdigest()


def _read_root_dataset_dir(
    source_root: Path,
    rel_dir: str,
    stage: str,
    *,
    budget: _InputBudget,
) -> Dataset:
    rel = Path(rel_dir)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise StatisticsError(f"{stage}: unsafe relative dataset directory")
    try:
        with _open_directory(source_root, stage, StatisticsError) as root_fd:
            with _open_directory(rel, stage, StatisticsError, dir_fd=root_fd) as ds_fd:
                manifest_raw = _read_bounded_bytes(
                    "manifest.json", stage, MAX_PLAN_BYTES, StatisticsError, dir_fd=ds_fd
                )
                budget.consume(len(manifest_raw), stage)
        dataset = _read_bounded_dataset_dir(source_root / rel, allow_directory_symlinks=False)
        payload_bytes = sum(len(d.text.encode("utf-8")) for d in dataset.corpus) + sum(
            len(q.text.encode("utf-8")) for q in dataset.questions
        )
        budget.consume(payload_bytes, stage)
    except StatisticsError:
        raise
    except (ContextraError, OSError, ValueError, TypeError, RecursionError, OverflowError):
        raise StatisticsError(f"{stage}: invalid dataset directory") from None
    return dataset


def _write_temp_file(directory: Path, name: str, data: bytes) -> Path:
    path = directory / name
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        view = memoryview(data)
        sent = 0
        while sent < len(view):
            sent += os.write(fd, view[sent:])
    finally:
        os.close(fd)
    return path


class _StatAliases:
    """Report-local opaque alias table built atop reporting_model.AliasRegistry."""

    def __init__(self) -> None:
        self._core = AliasRegistry()
        self._buckets: dict[str, dict[str, str]] = {
            "source": {},
            "arm": {},
            "contrast": {},
            "family": {},
            "hypothesis": {},
            "breakeven": {},
            "pareto": {},
        }
        self._prefixes = {
            "source": "src",
            "arm": "arm",
            "contrast": "cnt",
            "family": "fam",
            "hypothesis": "hyp",
            "breakeven": "brk",
            "pareto": "par",
        }

    def alias_dataset(self, descriptor: Mapping[str, Json]) -> str:
        return self._core.alias_dataset(descriptor)

    def alias_run(self, run_digest: str) -> str:
        return self._core.alias_run(run_digest)

    def alias(self, domain: str, digest_hex: str) -> str:
        bucket = self._buckets[domain]
        existing = bucket.get(digest_hex)
        if existing is not None:
            return existing
        out = f"{self._prefixes[domain]}-{len(bucket) + 1:03d}"
        bucket[digest_hex] = out
        return out


@dataclass(frozen=True, slots=True)
class AdmittedSourceRecord:
    source_id: str
    unexecuted: bool
    result_schema: str | None
    run_id: str | None
    result_sha256: str | None
    deterministic_content_sha256: str | None
    dataset: Dataset
    dataset_kind: str  # builtin | synthetic_generated | external
    dataset_fingerprint: str
    dataset_id: str
    evaluator: str
    profile: ReferenceProfile | None
    code_profile: CodeProfile | None
    execution_mode: str | None
    review_status: str  # provisional | synthetic_controlled | external_unreviewed | verified_none
    is_cag: bool
    is_m9_suite: bool
    strategies: tuple[str, ...]
    question_ids: tuple[str, ...]
    raw_result: Mapping[str, Json] | None
    replay: ReplaySource | None
    eval_rows_by_pair: Mapping[tuple[str, str], Mapping[str, Json]]
    code_rows_by_pair: Mapping[tuple[str, str], Mapping[str, Json]]
    economics_payload: Mapping[str, Json] | None
    pricing_model: PricingModel | None
    ref004_condition: str | None
    ref004_case_scope: str | None
    ref004_case_by_question: Mapping[str, str]
    ref004_relation_by_question: Mapping[str, str]
    ref007_repository_id: str | None
    ref007_revision: str | None
    nonintervention_signature: str | None
    scenario_provenance: Mapping[str, Json] | None = None
    unexecuted_status: str = "unstarted"


def _classify_dataset_origin(dataset: Dataset) -> tuple[str, str]:
    manifest = dataset.manifest.to_dict()
    ds_id = as_string(manifest["dataset_id"])
    prov = str(manifest.get("provenance", ""))
    if ds_id in CODE_DATASETS and ds_id in BUILTIN_DATASETS:
        if dataset.fingerprint == _read_bounded_builtin_dataset(ds_id).fingerprint:
            return "builtin", "provisional"
    if ds_id in CONDITIONS and ds_id in BUILTIN_DATASETS:
        if dataset.fingerprint == _read_bounded_builtin_dataset(ds_id).fingerprint:
            return "builtin", "provisional"
    if ds_id in BUILTIN_DATASETS:
        if dataset.fingerprint == _read_bounded_builtin_dataset(ds_id).fingerprint:
            return "builtin", "synthetic_controlled"
    if prov.startswith("Synthetic offline generator for "):
        return "synthetic_generated", "synthetic_controlled"
    if ds_id in CODE_DATASETS or manifest.get("schema_version") == 3:
        return "external", "provisional"
    return "external", "external_unreviewed"


def _compute_execution_mode(raw_result: Mapping[str, Json]) -> str:
    schema = as_string(raw_result["schema"])
    provider = as_object(raw_result["provider"])
    embedding = {} if schema == "contextra.result/1" else as_object(raw_result["embedding"])
    emb_kind = embedding.get("kind")
    if schema == CACHE_SCHEMA:
        return _cache_execution_mode(
            raw_result.get("generation_execution_source"),
            emb_kind,
            embedding.get("simulated"),
        )
    if schema == RESULT_V5_SCHEMA:
        gen_src = raw_result.get("generation_execution_source")
        emb_src = embedding.get("execution_source") if emb_kind is not None else None
        if gen_src in ("injected_provider", "simulated_transport") or emb_src in (
            "injected_provider",
            "simulated_transport",
        ):
            return "mixed_or_unknown"
        if gen_src == "offline_fixture" and emb_src in (None, "offline_fixture"):
            return "offline_fixture"
        if gen_src == "endpoint" and emb_src in (None, "endpoint"):
            return "live_endpoint"
        return "mixed_or_unknown"
    rows = [as_object(r) for r in as_array(raw_result["observations"])]
    return _execution_mode(
        provider,
        rows if emb_kind is not None else [{"tokens": r["tokens"]} for r in rows],
        embedding,
        raw_result.get("embedding_preparation") if emb_kind is not None else None,
    )


def _extract_nonintervention_sig(
    raw_result: Mapping[str, Json],
    dataset: Dataset,
    profile: ReferenceProfile | None,
    evaluator: str,
) -> str:
    exp = as_object(raw_result["experiment"])
    eff = as_object(exp["effective_config"])
    return fingerprint(
        {
            "dataset_fingerprint": dataset.fingerprint,
            "question_ids": [q.id for q in dataset.questions],
            "evaluator": evaluator,
            "profile_fingerprint": profile.fingerprint if profile is not None else None,
            "provider": raw_result["provider"],
            "prompt": eff["prompt"],
            "generation": eff["generation"],
            "budget": eff["budget"],
            "retention": raw_result["retention"],
        }
    )


def _admit_single_source(
    src_spec: PlanSourceSpec,
    *,
    source_root: Path,
    budget: _InputBudget,
    is_m9_suite: bool = False,
    unexecuted_status: str = "unstarted",
) -> AdmittedSourceRecord:
    if "builtin" in src_spec.dataset:
        try:
            dataset = _read_bounded_builtin_dataset(src_spec.dataset["builtin"])
        except (ContextraError, ValueError, OSError):
            raise StatisticsError("source: invalid builtin dataset") from None
    else:
        dataset = _read_root_dataset_dir(
            source_root,
            src_spec.dataset["path"],
            "source",
            budget=budget,
        )

    ds_kind, review_status = _classify_dataset_origin(dataset)
    ds_manifest = dataset.manifest.to_dict()
    ds_id = as_string(ds_manifest["dataset_id"])

    profile: ReferenceProfile | None = None
    if src_spec.reference_profile is not None:
        try:
            if "builtin" in src_spec.reference_profile:
                profile = load_builtin_reference_profile(
                    src_spec.reference_profile["builtin"], dataset=dataset
                )
            else:
                prof_raw, _ = _read_root_rel_bytes(
                    source_root,
                    src_spec.reference_profile["path"],
                    "source profile",
                    max_bytes=MAX_PROFILE_BYTES,
                    budget=budget,
                )
                profile = _bounded_reference_profile_bytes(prof_raw, dataset=dataset)
        except StatisticsError:
            raise
        except (ContextraError, ValueError, TypeError, RecursionError, OverflowError):
            raise StatisticsError("source: invalid reference profile") from None

    code_profile: CodeProfile | None = None
    if src_spec.code_profile is not None:
        if profile is None:
            raise StatisticsError("source: code_profile requires reference_profile")
        try:
            if "builtin" in src_spec.code_profile:
                code_profile = load_builtin_code_profile(
                    src_spec.code_profile["builtin"], dataset=dataset, reference_profile=profile
                )
            else:
                cp_raw, _ = _read_root_rel_bytes(
                    source_root,
                    src_spec.code_profile["path"],
                    "source code_profile",
                    max_bytes=MAX_PROFILE_BYTES,
                    budget=budget,
                )
                cp_json = _loads_bounded_strict_json(
                    cp_raw,
                    "code_profile",
                    max_bytes=MAX_PROFILE_BYTES,
                    max_depth=MAX_STAT_JSON_DEPTH,
                    error_cls=StatisticsError,
                )
                code_profile, _ = _parse_code_profile_payload(
                    cp_json, dataset=dataset, reference_profile=profile
                )
        except StatisticsError:
            raise
        except (ContextraError, ValueError, TypeError, RecursionError, OverflowError):
            raise StatisticsError("source: invalid code_profile") from None
        if code_profile.review_status == "provisional":
            review_status = "provisional"

    # Extract REF-004 case metadata if schema-3 dataset
    ref004_cond: str | None = None
    ref004_scope: str | None = None
    ref004_cases: dict[str, str] = {}
    ref004_rels: dict[str, str] = {}
    if ds_manifest.get("schema_version") == 3:
        lang_prof = dataset.language_profile
        assert lang_prof is not None
        if ds_id in CONDITIONS and ds_kind == "builtin":
            ref004_cond = ds_id
            ref004_scope = "tidal-workshop-v1"
        else:
            ref004_scope = domain_digest(
                "dataset",
                {
                    "dataset_id": ds_id,
                    "version": ds_manifest["version"],
                    "fingerprint": dataset.fingerprint,
                },
            )
        ref004_cases = dict(lang_prof.case_ids)
        if profile is not None and profile.schema == PROFILE_SCHEMA_V2:
            from .multilingual import evidence_relation

            ans_set = {a.question_id for a in dataset.annotations if a.answerable}
            routes_by_q = {q.question_id: q.sufficient_routes for q in profile.questions}
            for q in dataset.questions:
                rel_obj = evidence_relation(
                    lang_prof, routes_by_q[q.id], answerable=q.id in ans_set
                )
                ref004_rels[q.id] = rel_obj.relation

    ref007_repo: str | None = None
    ref007_rev: str | None = None
    if code_profile is not None:
        ref007_repo = code_profile.repository_id
        ref007_rev = code_profile.repository_revision

    scenario_provenance: Mapping[str, Json] | None = None
    if src_spec.scenario_instance_path is not None:
        sc_raw, sc_sha = _read_root_rel_bytes(
            source_root,
            src_spec.scenario_instance_path,
            "source scenario_instance",
            max_bytes=MAX_SCENARIO_BYTES,
            budget=budget,
        )
        sc_obj = _loads_bounded_strict_json(
            sc_raw,
            "scenario_instance",
            max_bytes=MAX_SCENARIO_BYTES,
            max_depth=MAX_STAT_JSON_DEPTH,
            error_cls=StatisticsError,
        )
        try:
            sc_inst = parse_scenario_instance_json(sc_obj)
        except ContextraError:
            raise StatisticsError("source: invalid scenario_instance") from None
        if sc_inst.dataset.fingerprint != dataset.fingerprint:
            raise StatisticsError("source: scenario_instance dataset fingerprint mismatch")
        manifest_dict = dataset.manifest.to_dict()
        if (
            sc_inst.dataset.dataset_id != ds_id
            or sc_inst.dataset.version != manifest_dict["version"]
        ):
            raise StatisticsError("source: scenario_instance dataset identity mismatch")
        qset_fp = fingerprint([{"id": q.id, "text": q.text} for q in dataset.questions])
        if sc_inst.question_set_fingerprint != qset_fp:
            raise StatisticsError("source: scenario_instance question_set_fingerprint mismatch")
        exp_ans = sum(1 for a in dataset.annotations if a.answerable)
        exp_unans = len(dataset.annotations) - exp_ans
        mw = sc_inst.measured_workload
        if (
            mw.document_count != len(dataset.corpus)
            or mw.question_count != len(dataset.questions)
            or mw.answerable_count != exp_ans
            or mw.unanswerable_count != exp_unans
            or mw.dataset_schema_version != manifest_dict["schema_version"]
        ):
            raise StatisticsError("source: scenario_instance measured_workload mismatch")
        if sc_inst.reference_profile is not None:
            if profile is None or (
                sc_inst.reference_profile.get("fingerprint") != profile.fingerprint
                or sc_inst.reference_profile.get("profile_id") != profile.profile_id
                or sc_inst.reference_profile.get("revision") != profile.revision
                or sc_inst.reference_profile.get("schema") != profile.schema
            ):
                raise StatisticsError("source: scenario_instance reference_profile mismatch")
        if (
            src_spec.scenario_instance_fingerprint is not None
            and sc_inst.fingerprint != src_spec.scenario_instance_fingerprint
        ):
            raise StatisticsError("source: scenario_instance_fingerprint mismatch")
        scenario_provenance = MappingProxyType(
            {
                "scenario_id": sc_inst.scenario_id,
                "scenario_version": sc_inst.scenario_version,
                "definition_fingerprint": sc_inst.definition_fingerprint,
                "instance_fingerprint": sc_inst.fingerprint,
                "content_sha256": sc_sha,
                "dataset_fingerprint": sc_inst.dataset.fingerprint,
                "question_set_fingerprint": sc_inst.question_set_fingerprint,
            }
        )

    if src_spec.unexecuted:
        return AdmittedSourceRecord(
            source_id=src_spec.source_id,
            unexecuted=True,
            result_schema=None,
            run_id=None,
            result_sha256=None,
            deterministic_content_sha256=None,
            dataset=dataset,
            dataset_kind=ds_kind,
            dataset_fingerprint=dataset.fingerprint,
            dataset_id=ds_id,
            evaluator=src_spec.evaluator,
            profile=profile,
            code_profile=code_profile,
            execution_mode=None,
            review_status=review_status,
            is_cag=False,
            is_m9_suite=is_m9_suite,
            strategies=(),
            question_ids=tuple(q.id for q in dataset.questions),
            raw_result=None,
            replay=None,
            eval_rows_by_pair=MappingProxyType({}),
            code_rows_by_pair=MappingProxyType({}),
            economics_payload=None,
            pricing_model=None,
            ref004_condition=ref004_cond,
            ref004_case_scope=ref004_scope,
            ref004_case_by_question=MappingProxyType(ref004_cases),
            ref004_relation_by_question=MappingProxyType(ref004_rels),
            ref007_repository_id=ref007_repo,
            ref007_revision=ref007_rev,
            nonintervention_signature=None,
            scenario_provenance=scenario_provenance,
            unexecuted_status=unexecuted_status,
        )

    assert src_spec.result_path is not None and src_spec.result_sha256 is not None
    raw_res, res_sha = _read_root_rel_bytes(
        source_root,
        src_spec.result_path,
        "source result",
        max_bytes=MAX_STAT_SOURCE_BYTES,
        budget=budget,
    )
    if res_sha != src_spec.result_sha256:
        raise StatisticsError("source: result_sha256 mismatch against admitted bytes")
    try:
        replay, raw_dict = _read_replay_with_data(
            raw_res,
            dataset,
            economics_mode=True,
            allow_v5=True,
            max_depth=MAX_STAT_JSON_DEPTH,
            max_entries=MAX_NORMALIZED_ROWS,
        )
    except (ContextraError, ValueError, TypeError, RecursionError, OverflowError):
        raise StatisticsError("source: replay verification failed") from None

    eval_rows: dict[tuple[str, str], Mapping[str, Json]] = {}
    eval_artifact: EvaluationArtifact | None = None
    if src_spec.evaluator == "eval-v2":
        assert profile is not None
        try:
            eval_artifact = _evaluate_replay(replay, dataset, profile, "eval-v2")
        except (ContextraError, ValueError, TypeError):
            raise StatisticsError("source: eval-v2 verification failed") from None
        if src_spec.evaluation_path is not None:
            ev_raw, ev_sha = _read_root_rel_bytes(
                source_root,
                src_spec.evaluation_path,
                "source evaluation",
                max_bytes=MAX_STAT_SOURCE_BYTES,
                budget=budget,
            )
            if src_spec.evaluation_sha256 is not None and ev_sha != src_spec.evaluation_sha256:
                raise StatisticsError("source: evaluation_sha256 mismatch")
            with tempfile.TemporaryDirectory() as td:
                tp = Path(td)
                s_tmp = _write_temp_file(tp, "result.json", raw_res)
                e_tmp = _write_temp_file(tp, "eval.json", ev_raw)
                try:
                    loaded_ev = load_evaluation(
                        e_tmp, source=s_tmp, dataset=dataset, profile=profile, evaluator="eval-v2"
                    )
                except (ContextraError, ValueError, TypeError):
                    raise StatisticsError("source: evaluation verification failed") from None
            if canonical(loaded_ev.to_dict()) != canonical(eval_artifact.to_dict()):
                raise StatisticsError("source: evaluation artifact disagrees with replay")
        for r_raw in as_array(eval_artifact.to_dict()["rows"]):
            ro = as_object(r_raw)
            eval_rows[(as_string(ro["question_id"]), as_string(ro["strategy_id"]))] = ro

    code_rows: dict[tuple[str, str], Mapping[str, Json]] = {}
    if code_profile is not None:
        assert profile is not None
        with tempfile.TemporaryDirectory() as td:
            s_tmp = _write_temp_file(Path(td), "result.json", raw_res)
            try:
                c_rep = derive_code_report(
                    s_tmp, dataset=dataset, reference_profile=profile, code_profile=code_profile
                )
            except (ContextraError, ValueError, TypeError):
                raise StatisticsError("source: code_report verification failed") from None
        c_dict = c_rep.to_dict()
        # Reindex rows back to raw question_id by position (c_rep rows follow replay.observations)
        for obs, crow_raw in zip(replay.observations, as_array(c_dict["rows"]), strict=True):
            code_rows[obs.key] = as_object(crow_raw)

    pricing_model: PricingModel | None = None
    economics_payload: Mapping[str, Json] | None = None
    if src_spec.pricing_path is not None:
        pr_raw, pr_sha = _read_root_rel_bytes(
            source_root,
            src_spec.pricing_path,
            "source pricing",
            max_bytes=MAX_PLAN_BYTES,
            budget=budget,
        )
        if src_spec.pricing_sha256 is not None and pr_sha != src_spec.pricing_sha256:
            raise StatisticsError("source: pricing_sha256 mismatch")
        try:
            pr_json = _loads_bounded_strict_json(
                pr_raw, "pricing", max_bytes=MAX_PLAN_BYTES, error_cls=StatisticsError
            )
            pricing_model = _parse_pricing(pr_json)
        except StatisticsError:
            raise
        except (ContextraError, ValueError, TypeError):
            raise StatisticsError("source: pricing model invalid") from None

        if replay.identity.schema == RESULT_V5_SCHEMA:
            raise StatisticsError("source: pricing/economics unsupported on contextra.result/5")
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            s_tmp = _write_temp_file(tp, "result.json", raw_res)
            try:
                if src_spec.economics_path is not None:
                    ec_raw, ec_sha = _read_root_rel_bytes(
                        source_root,
                        src_spec.economics_path,
                        "source economics",
                        max_bytes=MAX_STAT_SOURCE_BYTES,
                        budget=budget,
                    )
                    if (
                        src_spec.economics_sha256 is not None
                        and ec_sha != src_spec.economics_sha256
                    ):
                        raise StatisticsError("source: economics_sha256 mismatch")
                    ec_tmp = _write_temp_file(tp, "economics.json", ec_raw)
                    econ_art = load_economics(
                        ec_tmp,
                        source=s_tmp,
                        dataset=dataset,
                        pricing=pricing_model,
                        evaluator=src_spec.evaluator,
                        profile=profile,
                        evaluation=eval_artifact,
                    )
                else:
                    econ_art = derive_economics(
                        s_tmp,
                        dataset=dataset,
                        pricing=pricing_model,
                        evaluator=src_spec.evaluator,
                        profile=profile,
                        evaluation=eval_artifact,
                    )
                economics_payload = MappingProxyType(econ_art.to_dict())
            except StatisticsError:
                raise
            except (ContextraError, ValueError, TypeError):
                raise StatisticsError("source: economics verification failed") from None

    exec_mode = _compute_execution_mode(raw_dict)
    is_cag = replay.identity.schema == CACHE_SCHEMA and (
        "cag" in replay.strategies or as_object(raw_dict["provider"]).get("kind") == "anthropic"
    )
    noninv = _extract_nonintervention_sig(raw_dict, dataset, profile, src_spec.evaluator)

    return AdmittedSourceRecord(
        source_id=src_spec.source_id,
        unexecuted=False,
        result_schema=replay.identity.schema,
        run_id=replay.identity.run_id,
        result_sha256=replay.identity.sha256,
        deterministic_content_sha256=replay.identity.deterministic_content_sha256,
        dataset=dataset,
        dataset_kind=ds_kind,
        dataset_fingerprint=dataset.fingerprint,
        dataset_id=ds_id,
        evaluator=src_spec.evaluator,
        profile=profile,
        code_profile=code_profile,
        execution_mode=exec_mode,
        review_status=review_status,
        is_cag=is_cag,
        is_m9_suite=is_m9_suite,
        strategies=replay.strategies,
        question_ids=tuple(q.id for q in dataset.questions),
        raw_result=MappingProxyType(raw_dict),
        replay=replay,
        eval_rows_by_pair=MappingProxyType(eval_rows),
        code_rows_by_pair=MappingProxyType(code_rows),
        economics_payload=economics_payload,
        pricing_model=pricing_model,
        ref004_condition=ref004_cond,
        ref004_case_scope=ref004_scope,
        ref004_case_by_question=MappingProxyType(ref004_cases),
        ref004_relation_by_question=MappingProxyType(ref004_rels),
        ref007_repository_id=ref007_repo,
        ref007_revision=ref007_rev,
        nonintervention_signature=noninv,
        scenario_provenance=scenario_provenance,
        unexecuted_status="unstarted",
    )


def _admit_suite_sources(
    suite_spec: PlanSuiteSpec,
    *,
    source_root: Path,
    budget: _InputBudget,
) -> dict[str, AdmittedSourceRecord]:
    suite_dir_rel = suite_spec.suite_dir
    suite_dir = source_root / suite_dir_rel
    sum_raw, sum_sha = _read_root_rel_bytes(
        source_root,
        f"{suite_dir_rel}/suite_summary.json",
        "suite summary",
        max_bytes=MAX_V5_ARTIFACT_BYTES,
        budget=budget,
    )
    if suite_spec.suite_summary_sha256 is not None and sum_sha != suite_spec.suite_summary_sha256:
        raise StatisticsError("suite: suite_summary_sha256 mismatch")
    summary_obj = as_object(
        _loads_bounded_strict_json(
            sum_raw,
            "suite_summary",
            max_bytes=MAX_V5_ARTIFACT_BYTES,
            max_depth=MAX_STAT_JSON_DEPTH,
            error_cls=StatisticsError,
        )
    )
    if (
        summary_obj.get("schema") != "contextra.suite-summary/1"
        or summary_obj.get("suite_id") != suite_spec.suite_id
        or summary_obj.get("content_sha256")
        != fingerprint({k: v for k, v in summary_obj.items() if k != "content_sha256"})
    ):
        raise StatisticsError("suite: invalid suite_summary.json header or digest")

    selected = set(suite_spec.entries) if suite_spec.entries is not None else None
    is_m9 = suite_spec.suite_id == "retrieval"

    if is_m9:
        try:
            if (
                suite_dir / "retrieval_study.json"
            ).exists() or suite_spec.retrieval_study_sha256 is not None:
                _, study_sha = _read_root_rel_bytes(
                    source_root,
                    f"{suite_dir_rel}/retrieval_study.json",
                    "retrieval_study",
                    max_bytes=MAX_V5_ARTIFACT_BYTES,
                    budget=budget,
                )
                if (
                    suite_spec.retrieval_study_sha256 is not None
                    and study_sha != suite_spec.retrieval_study_sha256
                ):
                    raise StatisticsError("suite: retrieval_study_sha256 mismatch")
                study = verify_retrieval_study(suite_dir / "retrieval_study.json", suite_dir)
            else:
                study = derive_retrieval_study(suite_dir)
        except StatisticsError:
            raise
        except (ContextraError, OSError, ValueError, TypeError):
            raise StatisticsError("suite retrieval verification failed") from None

        study_dict = study.to_dict()
        if not suite_spec.allow_incomplete and study_dict["study_status"] != "complete":
            raise StatisticsError(
                "suite: incomplete/interrupted suite rejected (allow_incomplete=false)"
            )

        admitted: dict[str, AdmittedSourceRecord] = {}
        entry_map = {
            as_string(as_object(e)["entry_id"]): as_object(e)
            for e in as_array(summary_obj["entries"])
        }
        for eid, workload, cell in expected_retrieval_matrix():
            if selected is not None and eid not in selected:
                continue
            e_obj = entry_map.get(eid)
            if e_obj is None:
                raise StatisticsError("suite: missing expected matrix entry")
            res_rel_raw = e_obj.get("result_path")
            unexec = res_rel_raw is None
            if unexec and not suite_spec.allow_incomplete:
                raise StatisticsError("suite: unexecuted entry not allowed")
            interrupted_obs = e_obj.get("interrupted_observations", 0)
            unexec_status = (
                "interrupted"
                if (
                    e_obj.get("execution_status") == "interrupted"
                    or e_obj.get("evaluation_status") == "interrupted"
                    or (type(interrupted_obs) is int and interrupted_obs > 0)
                )
                else "unstarted"
            )

            ds_selector: dict[str, str]
            if workload.source_kind == "builtin":
                ds_selector = {"builtin": workload.source_spec}
                prof_selector: dict[str, str] | None = {"builtin": workload.source_spec}
                code_selector: dict[str, str] | None = (
                    {"builtin": workload.source_spec} if workload.is_code else None
                )
            else:
                # Generated workload dataset resides in suite_dir/<eid>/dataset unless unstarted
                ds_rel = f"{suite_dir_rel}/{eid}/dataset"
                if (source_root / ds_rel / "manifest.json").exists():
                    ds_selector = {"path": ds_rel}
                    prof_selector = {"path": f"{ds_rel}/reference_profile.json"}
                else:
                    # Unstarted/interrupted pre-write generated cell: regenerate deterministically
                    from .generators import generate_scenario_dataset

                    gen_wl = generate_scenario_dataset(
                        workload.scenario_id,
                        seed=workload.seed or 0,
                        split=workload.split,
                        dimensions=dict(workload.dimensions),
                    )
                    gen_inst = gen_wl.scenario_instance
                    admitted[eid] = AdmittedSourceRecord(
                        source_id=eid,
                        unexecuted=True,
                        result_schema=None,
                        run_id=None,
                        result_sha256=None,
                        deterministic_content_sha256=None,
                        dataset=gen_wl.dataset,
                        dataset_kind="synthetic_generated",
                        dataset_fingerprint=gen_wl.dataset.fingerprint,
                        dataset_id=as_string(gen_wl.dataset.manifest.to_dict()["dataset_id"]),
                        evaluator="eval-v2",
                        profile=gen_wl.reference_profile,
                        code_profile=None,
                        execution_mode=None,
                        review_status="synthetic_controlled",
                        is_cag=False,
                        is_m9_suite=True,
                        strategies=cell.strategies,
                        question_ids=tuple(q.id for q in gen_wl.dataset.questions),
                        raw_result=None,
                        replay=None,
                        eval_rows_by_pair=MappingProxyType({}),
                        code_rows_by_pair=MappingProxyType({}),
                        economics_payload=None,
                        pricing_model=None,
                        ref004_condition=None,
                        ref004_case_scope=None,
                        ref004_case_by_question=MappingProxyType({}),
                        ref004_relation_by_question=MappingProxyType({}),
                        ref007_repository_id=None,
                        ref007_revision=None,
                        nonintervention_signature=None,
                        scenario_provenance=MappingProxyType(
                            {
                                "scenario_id": gen_inst.scenario_id,
                                "scenario_version": gen_inst.scenario_version,
                                "definition_fingerprint": gen_inst.definition_fingerprint,
                                "instance_fingerprint": gen_inst.fingerprint,
                                "content_sha256": as_string(gen_inst.to_dict()["content_sha256"]),
                                "dataset_fingerprint": gen_inst.dataset.fingerprint,
                                "question_set_fingerprint": gen_inst.question_set_fingerprint,
                            }
                        ),
                        unexecuted_status=unexec_status,
                    )
                    continue
                code_selector = None

            res_full_rel = f"{suite_dir_rel}/{as_string(res_rel_raw)}" if not unexec else None
            res_sha = None
            if res_full_rel is not None:
                _, res_sha = _read_root_rel_bytes(
                    source_root,
                    res_full_rel,
                    f"suite {eid} digest",
                    max_bytes=MAX_V5_ARTIFACT_BYTES,
                    budget=budget,
                )
            ev_rel_raw = e_obj.get("evaluation_path")
            ev_full_rel = (
                f"{suite_dir_rel}/{as_string(ev_rel_raw)}" if ev_rel_raw is not None else None
            )

            src_spec = PlanSourceSpec(
                source_id=eid,
                result_path=res_full_rel,
                result_sha256=res_sha,
                unexecuted=unexec,
                dataset=MappingProxyType(ds_selector),
                evaluator="eval-v2",
                reference_profile=MappingProxyType(prof_selector) if prof_selector else None,
                evaluation_path=ev_full_rel,
                evaluation_sha256=None,
                code_profile=MappingProxyType(code_selector) if code_selector else None,
                pricing_path=None,
                pricing_sha256=None,
                economics_path=None,
                economics_sha256=None,
                scenario_instance_path=None,
                scenario_instance_fingerprint=None,
            )
            admitted[eid] = _admit_single_source(
                src_spec,
                source_root=source_root,
                budget=budget,
                is_m9_suite=True,
                unexecuted_status=unexec_status,
            )
        return admitted

    # Non-M9 built-in suite admission
    suite_def = get_suite(suite_spec.suite_id)
    entry_map = {
        as_string(as_object(e)["entry_id"]): as_object(e) for e in as_array(summary_obj["entries"])
    }
    admitted = {}
    for s_entry in suite_def.entries:
        eid = s_entry.entry_id
        if selected is not None and eid not in selected:
            continue
        e_obj = entry_map.get(eid)
        if e_obj is None:
            raise StatisticsError("suite: missing expected entry")
        res_rel_raw = e_obj.get("result_path")
        unexec = res_rel_raw is None
        if unexec and not suite_spec.allow_incomplete:
            raise StatisticsError("suite: unexecuted entry not allowed")
        interrupted_obs = e_obj.get("interrupted_observations", 0)
        unexec_status = (
            "interrupted"
            if (
                e_obj.get("execution_status") == "interrupted"
                or e_obj.get("evaluation_status") == "interrupted"
                or (type(interrupted_obs) is int and interrupted_obs > 0)
            )
            else "unstarted"
        )
        if s_entry.source_kind == "builtin":
            ds_sel = {"builtin": s_entry.source_spec}
            has_prof = s_entry.source_spec in CONDITIONS or s_entry.source_spec in CODE_DATASETS
            prof_sel: dict[str, str] | None = {"builtin": s_entry.source_spec} if has_prof else None
            code_sel: dict[str, str] | None = (
                {"builtin": s_entry.source_spec} if s_entry.source_spec in CODE_DATASETS else None
            )
            ev_mode = "eval-v2" if prof_sel is not None else "eval-v1"
        else:
            ds_rel = f"{suite_dir_rel}/{eid}/dataset"
            ds_sel = {"path": ds_rel}
            prof_sel = {"path": f"{ds_rel}/reference_profile.json"}
            code_sel = None
            ev_mode = "eval-v2"

        res_full_rel = f"{suite_dir_rel}/{as_string(res_rel_raw)}" if not unexec else None
        res_sha = None
        if res_full_rel is not None:
            _, res_sha = _read_root_rel_bytes(
                source_root,
                res_full_rel,
                f"suite {eid} digest",
                max_bytes=MAX_STAT_SOURCE_BYTES,
                budget=budget,
            )
        src_spec = PlanSourceSpec(
            source_id=eid,
            result_path=res_full_rel,
            result_sha256=res_sha,
            unexecuted=unexec,
            dataset=MappingProxyType(ds_sel),
            evaluator=ev_mode,
            reference_profile=MappingProxyType(prof_sel) if prof_sel else None,
            evaluation_path=None,
            evaluation_sha256=None,
            code_profile=MappingProxyType(code_sel) if code_sel else None,
            pricing_path=None,
            pricing_sha256=None,
            economics_path=None,
            economics_sha256=None,
            scenario_instance_path=None,
            scenario_instance_fingerprint=None,
        )
        admitted[eid] = _admit_single_source(
            src_spec,
            source_root=source_root,
            budget=budget,
            is_m9_suite=False,
            unexecuted_status=unexec_status,
        )
    return admitted


# ---------------------------------------------------------------------------
# Metric Extraction, Reconciliation & Comparability
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ExtractedCell:
    status: str  # completed | failed | incompatible | skipped | interrupted | unstarted
    attempted: bool
    applicable: bool
    known: bool
    value: float | None
    binary_value: int | None
    reason: str
    origin: str | None
    currency: str | None = None
    metric_cutoff_k: int | None = None
    cache_stratum: str | None = None
    language_relation: str | None = None
    category: str | None = None
    effective_route: str | None = None
    answerable: bool | None = None


def _resolve_metric_cell(
    src: AdmittedSourceRecord,
    qid: str,
    strategy_id: str,
    metric_id: str,
    *,
    population_filter: str,
    expected_route: str | None,
) -> ExtractedCell:
    q_ann = next(a for a in src.dataset.annotations if a.question_id == qid)
    ans = q_ann.answerable
    category = q_ann.category
    lang_rel = src.ref004_relation_by_question.get(qid)

    if src.unexecuted or src.raw_result is None or src.replay is None:
        return _resolve_unexecuted_cell(
            metric_id=metric_id,
            ans=ans,
            category=category,
            lang_rel=lang_rel,
            population_filter=population_filter,
        )

    obs_map = {obs.key: obs for obs in src.replay.observations}
    obs = obs_map.get((qid, strategy_id))
    if obs is None:
        raise StatisticsError("source: missing required observation")

    raw_rows = {
        (as_string(r["question_id"]), as_string(r["strategy_id"])): r
        for r in map(as_object, as_array(src.raw_result["observations"]))
    }
    raw_row = raw_rows[(qid, strategy_id)]
    status = obs.status
    attempted = obs.request_attempted
    route = obs.effective_route

    cache_stratum: str | None = None
    if src.result_schema == CACHE_SCHEMA and "cache" in raw_row:
        attempt_n = as_object(raw_row["cache"]).get("attempt")
        if attempt_n == 1:
            cache_stratum = "first"
        elif isinstance(attempt_n, int) and attempt_n > 1:
            cache_stratum = "subsequent"

    # Population / route applicability check
    if expected_route is not None and route != expected_route:
        return ExtractedCell(
            status=status,
            attempted=attempted,
            applicable=False,
            known=False,
            value=None,
            binary_value=None,
            reason="outside_selected_route",
            origin=None,
            cache_stratum=cache_stratum,
            language_relation=lang_rel,
            category=category,
            effective_route=route,
            answerable=ans,
        )
    if population_filter in ("answerable", "completed_answerable") and not ans:
        return ExtractedCell(
            status=status,
            attempted=attempted,
            applicable=False,
            known=False,
            value=None,
            binary_value=None,
            reason="unanswerable_outside_population",
            origin=None,
            cache_stratum=cache_stratum,
            language_relation=lang_rel,
            category=category,
            effective_route=route,
            answerable=ans,
        )
    if population_filter in ("unanswerable", "completed_unanswerable") and ans:
        return ExtractedCell(
            status=status,
            attempted=attempted,
            applicable=False,
            known=False,
            value=None,
            binary_value=None,
            reason="answerable_outside_population",
            origin=None,
            cache_stratum=cache_stratum,
            language_relation=lang_rel,
            category=category,
            effective_route=route,
            answerable=ans,
        )
    if (
        population_filter in ("completed", "completed_answerable", "completed_unanswerable")
        and status != "completed"
    ):
        return ExtractedCell(
            status=status,
            attempted=attempted,
            applicable=True,
            known=False,
            value=None,
            binary_value=None,
            reason=f"status_{status}",
            origin=None,
            cache_stratum=cache_stratum,
            language_relation=lang_rel,
            category=category,
            effective_route=route,
            answerable=ans,
        )

    def _cell(
        *,
        applicable: bool,
        known: bool,
        value: float | None,
        binary_value: int | None,
        reason: str,
        origin: str | None,
        currency: str | None = None,
        cutoff_k: int | None = None,
    ) -> ExtractedCell:
        return ExtractedCell(
            status=status,
            attempted=attempted,
            applicable=applicable,
            known=known,
            value=value,
            binary_value=binary_value,
            reason=reason,
            origin=origin,
            currency=currency,
            metric_cutoff_k=cutoff_k,
            cache_stratum=cache_stratum,
            language_relation=lang_rel,
            category=category,
            effective_route=route,
            answerable=ans,
        )

    # Scheduled operational binary metrics
    if metric_id == "completion_rate":
        v = 1 if status == "completed" else 0
        return _cell(
            applicable=True,
            known=True,
            value=float(v),
            binary_value=v,
            reason="measured",
            origin="calculated",
        )
    if metric_id == "attempt_rate":
        v = 1 if attempted else 0
        return _cell(
            applicable=True,
            known=True,
            value=float(v),
            binary_value=v,
            reason="measured",
            origin="calculated",
        )
    if metric_id == "failed_rate":
        v = 1 if status == "failed" else 0
        return _cell(
            applicable=True,
            known=True,
            value=float(v),
            binary_value=v,
            reason="measured",
            origin="calculated",
        )
    if metric_id == "incompatible_rate":
        v = 1 if status == "incompatible" else 0
        return _cell(
            applicable=True,
            known=True,
            value=float(v),
            binary_value=v,
            reason="measured",
            origin="calculated",
        )

    # Outcome success metrics
    if metric_id in ("completed_outcome_success", "scheduled_success"):
        is_sched = metric_id == "scheduled_success"
        if status != "completed":
            if is_sched:
                return _cell(
                    applicable=True,
                    known=True,
                    value=0.0,
                    binary_value=0,
                    reason=f"scheduled_operational_zero_{status}",
                    origin="operational_composite",
                )
            return _cell(
                applicable=True,
                known=False,
                value=None,
                binary_value=None,
                reason=f"status_{status}",
                origin=None,
            )
        if src.evaluator == "eval-v2":
            ev_row = src.eval_rows_by_pair.get((qid, strategy_id))
            if ev_row is None:
                return _cell(
                    applicable=True,
                    known=False,
                    value=None,
                    binary_value=None,
                    reason="evaluator_absent",
                    origin=None,
                )
            ok = as_string(ev_row["outcome"]) in _EVAL_V2_SUCCESS
        else:
            ok = obs.legacy_outcome in _EVAL_V1_SUCCESS
        v = 1 if ok else 0
        return _cell(
            applicable=True,
            known=True,
            value=float(v),
            binary_value=v,
            reason="measured",
            origin=src.evaluator,
        )

    if metric_id == "code_exact":
        if not src.code_rows_by_pair:
            return _cell(
                applicable=True,
                known=False,
                value=None,
                binary_value=None,
                reason="code_profile_absent",
                origin=None,
            )
        if status != "completed":
            return _cell(
                applicable=True,
                known=False,
                value=None,
                binary_value=None,
                reason=f"status_{status}",
                origin=None,
            )
        crow = src.code_rows_by_pair[(qid, strategy_id)]
        ok = as_string(crow["code_outcome"]) in _CODE_EXACT_SUCCESS
        v = 1 if ok else 0
        return _cell(
            applicable=True,
            known=True,
            value=float(v),
            binary_value=v,
            reason="measured",
            origin="code-exact-v1",
        )

    # Eval-v2 component, ranking, coverage, sufficiency
    if metric_id == "component_coverage":
        if src.evaluator != "eval-v2":
            return _cell(
                applicable=False,
                known=False,
                value=None,
                binary_value=None,
                reason="requires_eval_v2",
                origin=None,
            )
        ev_row = src.eval_rows_by_pair[(qid, strategy_id)]
        comp = as_object(ev_row["component"])
        if comp["state"] == "measured":
            return _cell(
                applicable=True,
                known=True,
                value=float(as_number(comp["coverage"])),
                binary_value=None,
                reason="measured",
                origin="eval-v2",
            )
        st_str = as_string(comp["state"])
        return _cell(
            applicable=(st_str != "not_applicable"),
            known=False,
            value=None,
            binary_value=None,
            reason=as_string(comp["reason"]),
            origin=None,
        )

    if metric_id in ("document_coverage", "passage_coverage", "span_coverage"):
        key_map = {
            "document_coverage": "document",
            "passage_coverage": "passage",
            "span_coverage": "span",
        }
        if src.evaluator == "eval-v2":
            ev_row = src.eval_rows_by_pair[(qid, strategy_id)]
            node = as_object(as_object(ev_row["evidence"])[key_map[metric_id]])
            if node["state"] == "measured":
                return _cell(
                    applicable=True,
                    known=True,
                    value=float(as_number(node["value"])),
                    binary_value=None,
                    reason="measured",
                    origin="eval-v2",
                )
            st_str = as_string(node["state"])
            return _cell(
                applicable=(st_str != "not_applicable"),
                known=False,
                value=None,
                binary_value=None,
                reason=as_string(node["reason"]),
                origin=None,
            )
        raw_eval = next(
            as_object(e)
            for e in as_array(src.raw_result["evaluation"])
            if (as_string(as_object(e)["question_id"]), as_string(as_object(e)["strategy_id"]))
            == (qid, strategy_id)
        )
        ev_field = "evidence" if metric_id == "span_coverage" else metric_id
        if ev_field not in raw_eval:
            return _cell(
                applicable=False,
                known=False,
                value=None,
                binary_value=None,
                reason="legacy_metric_not_defined",
                origin=None,
            )
        node = as_object(raw_eval[ev_field])
        val_key = "coverage" if metric_id == "span_coverage" else "value"
        if val_key in node:
            return _cell(
                applicable=True,
                known=True,
                value=float(as_number(node[val_key])),
                binary_value=None,
                reason="measured",
                origin="eval-v1",
            )
        orig = as_string(node["origin"])
        return _cell(
            applicable=(orig != "not_applicable"),
            known=False,
            value=None,
            binary_value=None,
            reason=(
                "legacy_evidence_not_applicable"
                if orig == "not_applicable"
                else "legacy_evidence_unavailable"
            ),
            origin=None,
        )

    if metric_id == "sufficiency":
        if (
            src.evaluator != "eval-v2"
            or src.profile is None
            or src.profile.schema != PROFILE_SCHEMA_V2
        ):
            return _cell(
                applicable=False,
                known=False,
                value=None,
                binary_value=None,
                reason="requires_reference_profile_v2",
                origin=None,
            )
        ev_row = src.eval_rows_by_pair[(qid, strategy_id)]
        suf = as_object(ev_row["sufficiency"])
        if suf["state"] == "measured":
            v = 1 if suf["sufficient"] is True else 0
            return _cell(
                applicable=True,
                known=True,
                value=float(v),
                binary_value=v,
                reason="measured",
                origin="delivered-span-sufficiency-v1",
            )
        st_str = as_string(suf["state"])
        return _cell(
            applicable=(st_str != "not_applicable"),
            known=False,
            value=None,
            binary_value=None,
            reason=as_string(suf["reason"]),
            origin=None,
        )

    if metric_id in ("ranking_recall_at_k", "ranking_precision_at_k", "ranking_mrr"):
        if src.evaluator != "eval-v2":
            return _cell(
                applicable=False,
                known=False,
                value=None,
                binary_value=None,
                reason="requires_eval_v2",
                origin=None,
            )
        ev_row = src.eval_rows_by_pair[(qid, strategy_id)]
        rnk = as_object(ev_row["ranking"])
        if rnk["state"] == "measured":
            field_map = {
                "ranking_recall_at_k": "recall",
                "ranking_precision_at_k": "precision_fixed_k",
                "ranking_mrr": "reciprocal_rank",
            }
            cutoff = int(as_number(rnk["k"]))
            return _cell(
                applicable=True,
                known=True,
                value=float(as_number(rnk[field_map[metric_id]])),
                binary_value=None,
                reason="measured",
                origin="annotated-passage-ranking-v1",
                cutoff_k=cutoff,
            )
        st_str = as_string(rnk["state"])
        return _cell(
            applicable=(st_str != "not_applicable"),
            known=False,
            value=None,
            binary_value=None,
            reason=as_string(rnk["reason"]),
            origin=None,
        )

    # Latency metrics
    if metric_id.startswith("latency_"):
        timings = as_object(raw_row["timings"])
        if metric_id == "latency_end_to_end_ms":
            if status != "completed":
                return _cell(
                    applicable=True,
                    known=False,
                    value=None,
                    binary_value=None,
                    reason=f"status_{status}",
                    origin=None,
                )
            t_node = as_object(timings["end_to_end_ms"])
        elif metric_id == "latency_attempted_ms":
            if not attempted:
                return _cell(
                    applicable=False,
                    known=False,
                    value=None,
                    binary_value=None,
                    reason="not_attempted",
                    origin=None,
                )
            t_node = as_object(timings["end_to_end_ms"])
        elif metric_id == "latency_generation_ms":
            if status != "completed":
                return _cell(
                    applicable=True,
                    known=False,
                    value=None,
                    binary_value=None,
                    reason=f"status_{status}",
                    origin=None,
                )
            t_node = as_object(timings["generation_ms"])
        elif metric_id == "latency_retrieval_ms":
            t_node = as_object(timings["retrieval_ms"])
        else:
            if "query_embedding_ms" not in timings:
                return _cell(
                    applicable=False,
                    known=False,
                    value=None,
                    binary_value=None,
                    reason="strategy_not_dense",
                    origin=None,
                )
            t_node = as_object(timings["query_embedding_ms"])
        if "value" in t_node and t_node.get("origin") == "measured":
            return _cell(
                applicable=True,
                known=True,
                value=float(as_number(t_node["value"])),
                binary_value=None,
                reason="measured",
                origin="measured",
            )
        orig = as_string(t_node.get("origin", "unavailable"))
        return _cell(
            applicable=(orig != "not_applicable"),
            known=False,
            value=None,
            binary_value=None,
            reason="timing_not_applicable" if orig == "not_applicable" else "timing_unavailable",
            origin=None,
        )

    # Token metrics
    if metric_id.startswith("tokens_"):
        tokens = as_object(raw_row["tokens"])
        if metric_id == "tokens_cache_logical_input":
            if src.result_schema != CACHE_SCHEMA or "cache" not in raw_row:
                return _cell(
                    applicable=False,
                    known=False,
                    value=None,
                    binary_value=None,
                    reason="requires_result_v4_cache",
                    origin=None,
                )
            c_obj = as_object(raw_row["cache"])
            usage = as_object(c_obj["usage"])
            o, w, r = usage["ordinary"], usage["write"], usage["read"]
            if type(o) is int and type(w) is int and type(r) is int:
                return _cell(
                    applicable=True,
                    known=True,
                    value=float(o + w + r),
                    binary_value=None,
                    reason="measured",
                    origin=as_string(c_obj["source"]),
                )
            return _cell(
                applicable=attempted,
                known=False,
                value=None,
                binary_value=None,
                reason="cache_usage_unavailable",
                origin=None,
            )
        if metric_id == "tokens_query_embedding":
            emb_row = as_object(raw_row.get("embedding", {}))
            if "tokens" not in emb_row:
                return _cell(
                    applicable=False,
                    known=False,
                    value=None,
                    binary_value=None,
                    reason="strategy_not_dense",
                    origin=None,
                )
            tk_node = as_object(emb_row["tokens"])
        else:
            sub_key = metric_id.removeprefix("tokens_")
            tk_node = as_object(tokens[sub_key])
        if "value" in tk_node:
            orig_str = as_string(tk_node["origin"])
            if "source" in tk_node and isinstance(tk_node["source"], str):
                orig_str = f"{orig_str}:{tk_node['source']}"
            return _cell(
                applicable=True,
                known=True,
                value=float(as_number(tk_node["value"])),
                binary_value=None,
                reason="measured",
                origin=orig_str,
            )
        orig = as_string(tk_node.get("origin", "unavailable"))
        return _cell(
            applicable=(orig != "not_applicable"),
            known=False,
            value=None,
            binary_value=None,
            reason="token_not_applicable" if orig == "not_applicable" else "token_unavailable",
            origin=None,
        )

    # Monetary observation cost (economics/1 or economics/2 only)
    if metric_id == "observation_cost":
        if src.result_schema == RESULT_V5_SCHEMA:
            return _cell(
                applicable=False,
                known=False,
                value=None,
                binary_value=None,
                reason="result5_monetary_unavailable",
                origin=None,
            )
        if src.economics_payload is None:
            return _cell(
                applicable=True,
                known=False,
                value=None,
                binary_value=None,
                reason="no_verified_economics",
                origin=None,
            )
        ec_rows = {
            (as_string(r["question_id"]), as_string(r["strategy_id"])): r
            for r in map(as_object, as_array(src.economics_payload["rows"]))
        }
        ec_row = ec_rows[(qid, strategy_id)]
        cost_obj = as_object(ec_row["cost"])
        st_str = as_string(cost_obj["state"])
        curr = as_string(cost_obj["currency"])
        if st_str in ("known", "not_applicable") and cost_obj["complete_total"] is not None:
            frac = Fraction(as_string(cost_obj["complete_total"]))
            val_f = (
                float(frac.numerator / frac.denominator)
                if frac.denominator <= 10**30
                else float(frac)
            )
            return _cell(
                applicable=True,
                known=True,
                value=val_f,
                binary_value=None,
                reason="measured" if st_str == "known" else "not_applicable_zero",
                origin=as_string(src.economics_payload["schema"]),
                currency=curr,
            )
        return _cell(
            applicable=(st_str != "unmodeled"),
            known=False,
            value=None,
            binary_value=None,
            reason=_normalize_econ_reason(cost_obj.get("reason"), st_str),
            origin=None,
            currency=curr,
        )

    if metric_id == "cost_per_success":
        if src.result_schema == RESULT_V5_SCHEMA:
            return _cell(
                applicable=False,
                known=False,
                value=None,
                binary_value=None,
                reason="result5_monetary_unavailable",
                origin=None,
            )
        if src.economics_payload is None:
            return _cell(
                applicable=True,
                known=False,
                value=None,
                binary_value=None,
                reason="no_verified_economics",
                origin=None,
            )
        ec_rows = {
            (as_string(r["question_id"]), as_string(r["strategy_id"])): r
            for r in map(as_object, as_array(src.economics_payload["rows"]))
        }
        ec_row = ec_rows[(qid, strategy_id)]
        cost_obj = as_object(ec_row["cost"])
        st_str = as_string(cost_obj["state"])
        curr = as_string(cost_obj["currency"])
        origin_schema = as_string(src.economics_payload["schema"])
        if st_str not in ("known", "not_applicable") or cost_obj["complete_total"] is None:
            return _cell(
                applicable=(st_str != "unmodeled"),
                known=False,
                value=None,
                binary_value=None,
                reason=_normalize_econ_reason(cost_obj.get("reason"), st_str),
                origin=origin_schema,
                currency=curr,
            )
        if status == "completed" and src.evaluator == "eval-v2":
            if src.eval_rows_by_pair.get((qid, strategy_id)) is None:
                return _cell(
                    applicable=True,
                    known=False,
                    value=None,
                    binary_value=None,
                    reason="evaluator_absent",
                    origin=origin_schema,
                    currency=curr,
                )
        return _cell(
            applicable=True,
            known=False,
            value=None,
            binary_value=None,
            reason="aggregate_ratio_metric",
            origin=origin_schema,
            currency=curr,
        )

    return _cell(
        applicable=False,
        known=False,
        value=None,
        binary_value=None,
        reason="aggregate_ratio_metric",
        origin=None,
    )


def _resolve_unexecuted_cell(
    *,
    metric_id: str,
    ans: bool,
    category: str | None,
    lang_rel: str | None,
    population_filter: str,
    cell_status: str = "unstarted",
) -> ExtractedCell:
    prefix = "interrupted" if cell_status == "interrupted" else "unstarted"
    if population_filter in ("answerable", "completed_answerable") and not ans:
        return ExtractedCell(
            prefix,
            False,
            False,
            False,
            None,
            None,
            "unanswerable_outside_population",
            None,
            category=category,
            language_relation=lang_rel,
            answerable=ans,
        )
    if population_filter in ("unanswerable", "completed_unanswerable") and ans:
        return ExtractedCell(
            prefix,
            False,
            False,
            False,
            None,
            None,
            "answerable_outside_population",
            None,
            category=category,
            language_relation=lang_rel,
            answerable=ans,
        )
    if metric_id in (
        "scheduled_success",
        "completion_rate",
        "attempt_rate",
        "failed_rate",
        "incompatible_rate",
    ):
        return ExtractedCell(
            prefix,
            False,
            True,
            True,
            0.0,
            0,
            f"{prefix}_operational_zero",
            "operational_composite",
            category=category,
            language_relation=lang_rel,
            answerable=ans,
        )
    return ExtractedCell(
        prefix,
        False,
        True,
        False,
        None,
        None,
        f"{prefix}_source",
        None,
        category=category,
        language_relation=lang_rel,
        answerable=ans,
    )


# ---------------------------------------------------------------------------
# Cluster / Unit Provenance Resolution
# ---------------------------------------------------------------------------


def _load_cluster_map(
    plan: ParsedAnalysisPlan, *, source_root: Path, budget: _InputBudget
) -> tuple[dict[str, dict[str, str]] | None, str | None]:
    if plan.design.cluster_map_path is None:
        return None, None
    raw, sha = _read_root_rel_bytes(
        source_root,
        plan.design.cluster_map_path,
        "design.cluster_map",
        max_bytes=MAX_PLAN_BYTES,
        budget=budget,
    )
    if plan.design.cluster_map_sha256 is not None and sha != plan.design.cluster_map_sha256:
        raise StatisticsError("design: cluster_map_sha256 mismatch")
    try:
        parsed = as_object(
            _loads_bounded_strict_json(
                raw, "cluster_map", max_bytes=MAX_PLAN_BYTES, error_cls=StatisticsError
            )
        )
        out: dict[str, dict[str, str]] = {}
        for w_key, q_map_raw in parsed.items():
            w_id = _check_id(w_key, "cluster_map workload key", max_len=256)
            q_map = as_object(q_map_raw)
            inner: dict[str, str] = {}
            for q_raw, c_raw in q_map.items():
                inner[_check_id(q_raw, "cluster_map question", max_len=256)] = _check_id(
                    c_raw, "cluster_map cluster_id", max_len=256
                )
            out[w_id] = inner
    except StatisticsError:
        raise
    except (ValueError, TypeError):
        raise StatisticsError("design.cluster_map: invalid structure") from None
    return out, sha


# ---------------------------------------------------------------------------
# Contrast Evaluation, Comparability & Eligibility Engine
# ---------------------------------------------------------------------------


def _treatment_signature(src: AdmittedSourceRecord, strategy_id: str) -> dict[str, Json]:
    if src.raw_result is None:
        return {"strategy_id": strategy_id, "unexecuted": True}
    exp = as_object(src.raw_result["experiment"])
    eff = as_object(exp["effective_config"])
    out: dict[str, Json] = {
        "strategy_id": strategy_id,
        "schema": src.result_schema,
        "top_k": as_object(eff.get("rag", {})).get("top_k"),
        "provider_kind": as_object(src.raw_result["provider"]).get("kind"),
        "provider_model": as_object(src.raw_result["provider"]).get("model"),
        "generation": eff.get("generation"),
        "budget": eff.get("budget"),
        "prompt": eff.get("prompt"),
        "embedding": eff.get("embedding"),
        "retrieval": eff.get("retrieval"),
        "is_cag": src.is_cag,
    }
    return out


def _detect_treatment_differences(
    src_a: AdmittedSourceRecord,
    strat_a: str,
    src_b: AdmittedSourceRecord,
    strat_b: str,
) -> tuple[set[str], list[str]]:
    """Compare non-intervention & intervention dimensions between two sources/strategies."""
    diffs: set[str] = set()
    blockers: list[str] = []
    if strat_a != strat_b:
        diffs.add("strategy")
    if src_a.dataset_fingerprint != src_b.dataset_fingerprint:
        if src_a.ref004_condition is not None and src_b.ref004_condition is not None:
            diffs.add("language_condition")
        elif (
            src_a.ref007_repository_id is not None
            and src_a.ref007_repository_id == src_b.ref007_repository_id
        ):
            diffs.add("dataset_revision")
        else:
            diffs.add("dataset")
            blockers.append("different_dataset_identity")
    if src_a.evaluator != src_b.evaluator:
        diffs.add("evaluator")
        blockers.append("different_evaluator_version")
    prof_a = src_a.profile.fingerprint if src_a.profile is not None else None
    prof_b = src_b.profile.fingerprint if src_b.profile is not None else None
    if prof_a != prof_b and "language_condition" not in diffs and "dataset_revision" not in diffs:
        diffs.add("profile")
        blockers.append("different_reference_profile")

    if src_a.raw_result is not None and src_b.raw_result is not None:
        sig_a = _treatment_signature(src_a, strat_a)
        sig_b = _treatment_signature(src_b, strat_b)
        if sig_a["provider_kind"] != sig_b["provider_kind"]:
            diffs.add("provider")
        if sig_a["provider_model"] != sig_b["provider_model"]:
            diffs.add("generation_model")
        if sig_a["prompt"] != sig_b["prompt"] and "language_condition" not in diffs:
            diffs.add("prompt")
        if sig_a["generation"] != sig_b["generation"] or sig_a["budget"] != sig_b["budget"]:
            diffs.add("generation_settings_or_budget")
            blockers.append("different_generation_or_budget_settings")
        if sig_a["embedding"] != sig_b["embedding"]:
            diffs.add("embedding")
        if sig_a["top_k"] != sig_b["top_k"]:
            diffs.add("top_k")
        if sig_a["retrieval"] != sig_b["retrieval"]:
            rt_a = as_object(sig_a["retrieval"]) if isinstance(sig_a["retrieval"], dict) else {}
            rt_b = as_object(sig_b["retrieval"]) if isinstance(sig_b["retrieval"], dict) else {}
            if rt_a.get("segmentation") != rt_b.get("segmentation"):
                diffs.add("segmentation")
            if rt_a.get("chunk_size") != rt_b.get("chunk_size"):
                diffs.add("chunk_size")
            if rt_a.get("chunk_overlap") != rt_b.get("chunk_overlap"):
                diffs.add("chunk_overlap")
            if rt_a.get("lexical_analyzer") != rt_b.get("lexical_analyzer"):
                diffs.add("lexical_analyzer")
            if rt_a.get("candidate_depth") != rt_b.get("candidate_depth"):
                diffs.add("candidate_depth")
            if rt_a.get("reranker") != rt_b.get("reranker"):
                diffs.add("reranker")
            diffs.add("retrieval_treatment")
        if sig_a["is_cag"] != sig_b["is_cag"]:
            diffs.add("prompt_cache")
        if src_a.execution_mode != src_b.execution_mode:
            diffs.add("execution_mode")
            blockers.append("mixed_execution_mode")
        if (src_a.pricing_model is not None) != (src_b.pricing_model is not None) or (
            src_a.pricing_model is not None
            and src_b.pricing_model is not None
            and src_a.pricing_model.fingerprint != src_b.pricing_model.fingerprint
        ):
            diffs.add("pricing")

    return diffs, blockers


def _pair_questions_across_sources(
    src_a: AdmittedSourceRecord,
    src_b: AdmittedSourceRecord,
    *,
    allowed_interventions: tuple[str, ...],
) -> tuple[list[tuple[str, str, str]], str | None]:
    """Return [(pair_key, qid_a, qid_b)] or blocker code if cross-dataset pairing prohibited."""
    if src_a.dataset_fingerprint == src_b.dataset_fingerprint:
        return [(qid, qid, qid) for qid in src_a.question_ids], None

    # Cross-language REF-004: only when both are built-in shared tidal-workshop-v1 and declared
    if (
        src_a.ref004_condition is not None
        and src_b.ref004_condition is not None
        and "language_condition" in allowed_interventions
        and src_a.ref004_case_scope == src_b.ref004_case_scope == "tidal-workshop-v1"
    ):
        b_by_case = {cid: qid for qid, cid in src_b.ref004_case_by_question.items()}
        pairs: list[tuple[str, str, str]] = []
        for qa in src_a.question_ids:
            cid = src_a.ref004_case_by_question[qa]
            qb = b_by_case.get(cid)
            if qb is None:
                return [], "incomplete_ref004_case_alignment"
            pairs.append((cid, qa, qb))
        return pairs, None

    if src_a.ref004_case_scope is not None or src_b.ref004_case_scope is not None:
        return [], "cross_language_unverified_or_external_case_scope"

    if src_a.ref007_repository_id is not None or src_b.ref007_repository_id is not None:
        return [], "different_snapshot_no_verified_case_mapping"

    return [], "different_dataset_no_verified_case_mapping"


def _resolve_cluster_id(
    *,
    unit_policy: str,
    unit_mapping_provenance: str,
    block_id: str,
    pair_key: str,
    qid_a: str,
    src_a: AdmittedSourceRecord,
    src_b: AdmittedSourceRecord,
    cluster_map: Mapping[str, Mapping[str, str]] | None,
    workload_id: str,
) -> tuple[str, bool, str | None]:
    """Return (cluster_id, verified_mapping, failure_reason)."""
    if unit_policy == "run_block":
        return block_id, True, None
    if unit_policy == "case_id":
        if src_a.ref004_case_scope is not None:
            cid = src_a.ref004_case_by_question[qid_a]
            return f"{src_a.ref004_case_scope}:{cid}", (src_a.ref004_condition is not None), None
        return pair_key, True, None
    if unit_policy == "repository_family":
        if src_a.ref007_repository_id is not None:
            return f"repo:{src_a.ref007_repository_id}", True, None
        return workload_id, False, "no_repository_family_provenance"
    if unit_policy == "cluster":
        if unit_mapping_provenance != "declared_cluster_map":
            return f"{workload_id}:{pair_key}", False, "unverified_cluster_map_provenance"
        if cluster_map is None:
            return f"{workload_id}:{pair_key}", False, "missing_cluster_map"
        w_map = cluster_map.get(workload_id) or cluster_map.get(src_a.dataset_id)
        if w_map is None or qid_a not in w_map:
            return f"{workload_id}:{pair_key}", False, "incomplete_cluster_map"
        if src_b.dataset_id != src_a.dataset_id:
            w_map_b = cluster_map.get(workload_id) or cluster_map.get(src_b.dataset_id)
            if w_map_b is None:
                return f"{workload_id}:{pair_key}", False, "incomplete_cluster_map"
        return w_map[qid_a], True, None
    # Default "question": check REF-004 cases / REF-007 revisions for shared unit dependence.
    if src_a.ref004_case_scope is not None:
        cid = src_a.ref004_case_by_question[qid_a]
        return f"{src_a.ref004_case_scope}:{cid}", (src_a.ref004_condition is not None), None
    if src_a.ref007_repository_id is not None:
        return (
            f"repo:{src_a.ref007_repository_id}:{pair_key}",
            False,
            "ref007_related_revisions_require_repository_family",
        )
    return f"{src_a.dataset_fingerprint}:{pair_key}", True, None


def _resolve_blocks_for_contrast(
    plan: ParsedAnalysisPlan,
    arm_a: PlanArmSpec,
    arm_b: PlanArmSpec,
    contrast: PlanContrastSpec,
    admitted: Mapping[str, AdmittedSourceRecord],
) -> list[PlanBlockSpec]:
    if plan.blocks:
        selected: list[PlanBlockSpec] = []
        used_a_sources: set[str] = set()
        used_b_sources: set[str] = set()
        for blk in plan.blocks:
            has_a = arm_a.arm_id in blk.arm_sources
            has_b = arm_b.arm_id in blk.arm_sources
            if has_a != has_b:
                if contrast.workloads is not None:
                    sa_opt = blk.arm_sources.get(arm_a.arm_id)
                    sb_opt = blk.arm_sources.get(arm_b.arm_id)
                    if (
                        blk.workload_id not in contrast.workloads
                        and (sa_opt not in contrast.workloads if sa_opt else True)
                        and (sb_opt not in contrast.workloads if sb_opt else True)
                    ):
                        continue
                raise StatisticsError(
                    "contrast: block omits an arm without explicit null assignment"
                )
            if has_a and has_b:
                sa = blk.arm_sources[arm_a.arm_id]
                sb = blk.arm_sources[arm_b.arm_id]
                if contrast.workloads is not None:
                    if (
                        blk.workload_id not in contrast.workloads
                        and (sa not in contrast.workloads if sa else True)
                        and (sb not in contrast.workloads if sb else True)
                    ):
                        continue
                if sa is not None:
                    used_a_sources.add(sa)
                if sb is not None:
                    used_b_sources.add(sb)
                selected.append(blk)
        if contrast.workloads is None:
            missing_a = set(arm_a.source_ids) - used_a_sources
            missing_b = set(arm_b.source_ids) - used_b_sources
            if missing_a or missing_b:
                raise StatisticsError("contrast: declared arm sources omitted from blocks")
        return selected

    # Auto-pair ONLY when arm_a and arm_b share identical single-run source_ids
    if set(arm_a.source_ids) != set(arm_b.source_ids):
        raise StatisticsError("contrast: cross-run comparison requires explicit 'blocks'")
    if len(arm_a.source_ids) > 1:
        raise StatisticsError("contrast: multi-run repetition requires explicit 'blocks'")
    sid = arm_a.source_ids[0]
    src = admitted[sid]
    if (
        contrast.workloads is not None
        and sid not in contrast.workloads
        and src.dataset_id not in contrast.workloads
    ):
        return []
    return [
        PlanBlockSpec(
            block_id=f"auto-run:{sid}",
            workload_id=src.dataset_id,
            arm_sources=MappingProxyType({arm_a.arm_id: sid, arm_b.arm_id: sid}),
        )
    ]


def _check_arm_identity_distinct(
    arm_a: PlanArmSpec,
    arm_b: PlanArmSpec,
    blocks: Sequence[PlanBlockSpec],
    admitted: Mapping[str, AdmittedSourceRecord],
) -> None:
    """Reject contrasts where arm_a and arm_b resolve to the exact same observation stream."""
    for blk in blocks:
        sa = blk.arm_sources[arm_a.arm_id]
        sb = blk.arm_sources[arm_b.arm_id]
        if sa is not None and sb is not None:
            ra, rb = admitted[sa], admitted[sb]
            if (
                ra.result_sha256 == rb.result_sha256
                and arm_a.strategy_id == arm_b.strategy_id
                and arm_a.effective_route == arm_b.effective_route
            ):
                raise StatisticsError(
                    "ambiguous arm assignment: contrasted arms reuse identical observations"
                )


def _stratum_matches(
    cell_a: ExtractedCell,
    cell_b: ExtractedCell,
    stratum: Mapping[str, Json] | None,
) -> bool:
    if stratum is None:
        return True
    if "answerable" in stratum:
        if (
            cell_a.answerable is not stratum["answerable"]
            or cell_b.answerable is not stratum["answerable"]
        ):
            return False
    if "category" in stratum:
        if cell_a.category != stratum["category"] or cell_b.category != stratum["category"]:
            return False
    if "cache_stratum" in stratum:
        if (
            cell_a.cache_stratum != stratum["cache_stratum"]
            or cell_b.cache_stratum != stratum["cache_stratum"]
        ):
            return False
    if "language_relation" in stratum:
        if (
            cell_a.language_relation != stratum["language_relation"]
            or cell_b.language_relation != stratum["language_relation"]
        ):
            return False
    if "effective_route" in stratum:
        if (
            cell_a.effective_route != stratum["effective_route"]
            or cell_b.effective_route != stratum["effective_route"]
        ):
            return False
    return True


def _single_stratum_matches(
    cell: ExtractedCell,
    stratum: Mapping[str, Json] | None,
) -> bool:
    return _stratum_matches(cell, cell, stratum)


def _compute_arm_cost_per_success(
    *,
    arm: PlanArmSpec,
    side_sources: Sequence[AdmittedSourceRecord | None],
    cells: Sequence[ExtractedCell],
    src_qid_pairs: Sequence[tuple[AdmittedSourceRecord | None, str]],
    population_filter: str,
    stratum: Mapping[str, Json] | None,
) -> dict[str, Json]:
    """Compute aggregate complete applicable scoped cost / successful answers (no row ratios)."""
    unscoped_strategy = (
        population_filter == "scheduled" and stratum is None and arm.effective_route is None
    )
    scope = (
        _CPS_SCHEDULED_SCOPE
        if unscoped_strategy
        else f"observation_scoped_cost_per_successful_answer(population={population_filter})"
    )

    def _unavailable(
        reason: str, *, curr: str | None = None, num: str | None = None, den: int = 0
    ) -> dict[str, Json]:
        return {
            "aggregate_ratio": None,
            "aggregate_ratio_decimal": None,
            "numerator_cost_decimal": num,
            "denominator_successes": den,
            "currency": curr,
            "scope": scope,
            "available": False,
            "availability_reason": reason,
        }

    currencies: set[str] = set()
    pricing_scopes: set[tuple[str, tuple[str, ...], tuple[str, ...]]] = set()
    econ_schemas: set[str] = set()
    distinct_sources: list[AdmittedSourceRecord] = []
    seen_sids: set[str] = set()

    for src in side_sources:
        if src is None or src.unexecuted or src.raw_result is None or src.replay is None:
            return _unavailable("unexecuted_source")
        if src.result_schema == RESULT_V5_SCHEMA:
            return _unavailable("result5_monetary_unavailable")
        if src.economics_payload is None or src.pricing_model is None:
            return _unavailable("no_verified_economics")
        currencies.add(src.pricing_model.currency)
        pricing_scopes.add(
            (
                src.pricing_model.basis_kind,
                src.pricing_model.excluded_categories,
                src.pricing_model.excluded_triggers,
            )
        )
        econ_schemas.add(as_string(src.economics_payload["schema"]))
        if src.source_id not in seen_sids:
            seen_sids.add(src.source_id)
            distinct_sources.append(src)

    if len(currencies) > 1:
        return _unavailable("mixed_currencies")
    if len(pricing_scopes) > 1 or len(econ_schemas) > 1:
        return _unavailable("incompatible_pricing_scope")

    currency = next(iter(currencies), None)
    if not cells or not distinct_sources:
        return _unavailable("empty_scoped_population", curr=currency)

    total_cost = Fraction(0, 1)
    successes = 0
    applicable_rows = 0

    # Cache per-source lookups cleanly
    ec_rows_by_src: dict[str, dict[tuple[str, str], dict[str, Json]]] = {}
    obs_by_src: dict[str, dict[tuple[str, str], object]] = {}
    for src in distinct_sources:
        assert src.economics_payload is not None and src.replay is not None
        ec_rows_by_src[src.source_id] = {
            (as_string(r["question_id"]), as_string(r["strategy_id"])): r
            for r in map(as_object, as_array(src.economics_payload["rows"]))
        }
        obs_by_src[src.source_id] = {obs.key: obs for obs in src.replay.observations}
        for entry_raw in as_array(src.economics_payload["ledger"]):
            entry = as_object(entry_raw)
            if entry["strategy_id"] != arm.strategy_id:
                continue
            l_scope = as_string(entry["scope"])
            l_state = as_string(entry["state"])
            if l_scope == "observation" and l_state in ("partial", "unavailable"):
                r_code = _normalize_econ_reason(entry.get("reason"), l_state)
                return _unavailable(f"incomplete_scoped_cost:{r_code}", curr=currency)
            if unscoped_strategy and l_scope in ("strategy_preparation", "configured_strategy"):
                if l_state in ("partial", "unavailable"):
                    r_code = _normalize_econ_reason(entry.get("reason"), l_state)
                    return _unavailable(f"incomplete_fixed_cost:{r_code}", curr=currency)
                if l_state == "known" and entry["amount"] is not None:
                    total_cost += Fraction(as_string(entry["amount"]))

    for cell, (src, qid) in zip(cells, src_qid_pairs, strict=True):
        if src is None or src.economics_payload is None:
            return _unavailable("unexecuted_source", curr=currency)
        if not cell.applicable:
            # Outside route, population filter, or excluded by pricing unmodeled category
            ec_row = ec_rows_by_src[src.source_id][(qid, arm.strategy_id)]
            c_obj = as_object(ec_row["cost"])
            if cell.reason in (
                "outside_selected_route",
                "unanswerable_outside_population",
                "answerable_outside_population",
            ):
                continue
            r_code = _normalize_econ_reason(c_obj.get("reason"), "unmodeled")
            return _unavailable(f"incomplete_scoped_cost:{r_code}", curr=currency)

        ec_row = ec_rows_by_src[src.source_id][(qid, arm.strategy_id)]
        c_obj = as_object(ec_row["cost"])
        c_state = as_string(c_obj["state"])
        if c_state not in ("known", "not_applicable") or c_obj["complete_total"] is None:
            return _unavailable(
                f"incomplete_scoped_cost:{_normalize_econ_reason(c_obj.get('reason'), c_state)}",
                curr=currency,
            )
        applicable_rows += 1
        total_cost += Fraction(as_string(c_obj["complete_total"]))

        if cell.status == "completed":
            if src.evaluator == "eval-v2":
                ev_row = src.eval_rows_by_pair.get((qid, arm.strategy_id))
                if ev_row is None:
                    return _unavailable("evaluator_absent", curr=currency)
                if as_string(ev_row["outcome"]) in _EVAL_V2_SUCCESS:
                    successes += 1
            else:
                obs = obs_by_src[src.source_id][(qid, arm.strategy_id)]
                if getattr(obs, "legacy_outcome", None) in _EVAL_V1_SUCCESS:
                    successes += 1

    if applicable_rows == 0:
        return _unavailable("empty_scoped_population", curr=currency)

    num_str = _fraction_to_decimal_str(total_cost)
    if successes == 0:
        return _unavailable(
            "zero_successful_answers_undefined_ratio",
            curr=currency,
            num=num_str,
            den=0,
        )

    ratio = total_cost / successes
    return {
        "aggregate_ratio": _fraction_to_finite_float(ratio),
        "aggregate_ratio_decimal": _fraction_to_decimal_str(ratio),
        "numerator_cost_decimal": num_str,
        "denominator_successes": successes,
        "currency": currency,
        "scope": scope,
        "available": True,
        "availability_reason": None,
    }


def _scientific_warrant_assessment(
    design: PlanDesignSpec,
    used_sources: Sequence[AdmittedSourceRecord],
) -> tuple[str, list[str]]:
    """Determine scientific warrant: 'descriptive_only' or 'conditional_inference'."""
    if design.target_scope != "conditional_inference":
        return "descriptive_only", ["finite_workload_default"]

    contradictions: list[str] = []
    if design.sampling_declaration in ("unknown", "fixed_benchmark", "sequential_dependent"):
        contradictions.append(f"sampling_declaration_{design.sampling_declaration}")
    if not design.exchangeability_justified:
        contradictions.append("exchangeability_not_justified")
    if not design.interference_absent:
        contradictions.append("interference_not_excluded")
    if any(
        d in ("crossed_corpus_run", "cache_prefix_sequence", "related_revisions")
        for d in design.known_dependence
    ):
        contradictions.append("incompatible_known_dependence")
    if "shared_templates" in design.known_dependence and (
        design.unit_mapping_provenance != "declared_cluster_map" or design.cluster_map_path is None
    ):
        contradictions.append("shared_templates_require_verified_cluster_map")
    if "clustered_cases" in design.known_dependence and design.unit_mapping_provenance not in (
        "builtin_ref004_case",
        "declared_cluster_map",
    ):
        contradictions.append("clustered_cases_require_cluster_provenance")
    if not design.design_evidence or design.design_evidence == ("none",):
        contradictions.append("missing_design_evidence")

    for src in used_sources:
        if src.dataset_kind in ("builtin", "synthetic_generated"):
            contradictions.append("builtin_or_synthetic_fixture_not_population_sample")
        if src.review_status == "provisional":
            contradictions.append("provisional_reference_status")
        if src.execution_mode != "live_endpoint":
            contradictions.append("offline_or_simulated_execution_mode")
        if src.is_cag:
            contradictions.append("cag_prefix_sequence_dependence")
        if src.is_m9_suite:
            contradictions.append("m9_fixed_ablation_suite")

    unique_reasons = sorted(set(contradictions))
    if unique_reasons:
        return "descriptive_only", unique_reasons
    return "conditional_inference", []


def _reconciliation_block(
    cells: Sequence[ExtractedCell],
) -> dict[str, Json]:
    status_counts = Counter(c.status for c in cells)
    attrition: Counter[str] = Counter()
    attempted_n = 0
    applicable_n = 0
    known_n = 0
    for c in cells:
        if c.attempted:
            attempted_n += 1
        if c.applicable:
            applicable_n += 1
        if c.known:
            known_n += 1
        else:
            attrition[c.reason] += 1
    return {
        "scheduled_slots": len(cells),
        "applicable_slots": applicable_n,
        "attempted_count": attempted_n,
        "metric_known_count": known_n,
        "status_counts": {
            st: status_counts[st]
            for st in ("completed", "failed", "incompatible", "skipped", "interrupted", "unstarted")
        },
        "attrition_reasons": dict[str, Json](sorted(attrition.items())),
    }


def _evaluate_contrast(
    contrast: PlanContrastSpec,
    plan: ParsedAnalysisPlan,
    admitted: Mapping[str, AdmittedSourceRecord],
    cluster_map: Mapping[str, Mapping[str, str]] | None,
    aliases: _StatAliases,
    *,
    remaining_work_budget: int = MAX_TOTAL_RESAMPLE_WORK,
) -> tuple[dict[str, Json], dict[str, tuple[str, str | None, float | None, Fraction | None]], int]:
    arm_map = {a.arm_id: a for a in plan.arms}
    arm_a = arm_map[contrast.arm_a]
    arm_b = arm_map[contrast.arm_b]
    metric_def = METRIC_REGISTRY[contrast.metric]
    blocks = _resolve_blocks_for_contrast(plan, arm_a, arm_b, contrast, admitted)
    if not blocks:
        raise StatisticsError("contrast: selected zero matching blocks")
    _check_arm_identity_distinct(arm_a, arm_b, blocks, admitted)

    used_sources: list[AdmittedSourceRecord] = []
    block_diff_sets: list[set[str]] = []
    comparability_blockers: list[str] = []
    pair_records: list[PairedBlockObservation] = []
    all_a_cells: list[ExtractedCell] = []
    all_b_cells: list[ExtractedCell] = []
    all_a_refs: list[tuple[AdmittedSourceRecord | None, str]] = []
    all_b_refs: list[tuple[AdmittedSourceRecord | None, str]] = []
    block_pair_contexts: list[
        tuple[
            PlanBlockSpec,
            AdmittedSourceRecord | None,
            AdmittedSourceRecord | None,
            str,
            str,
            str,
            ExtractedCell,
            ExtractedCell,
        ]
    ] = []
    side_sources_a: list[AdmittedSourceRecord | None] = []
    side_sources_b: list[AdmittedSourceRecord | None] = []
    seen_obs_a: set[tuple[str | None, str, str, str | None]] = set()
    seen_obs_b: set[tuple[str | None, str, str, str | None]] = set()
    matched_a_vals: list[float] = []
    matched_b_vals: list[float] = []
    binary_slots: list[tuple[int | None, int | None]] = []
    pair_classes = Counter({"both_eligible": 0, "a_only": 0, "b_only": 0, "neither": 0})
    pair_reasons_a: Counter[str] = Counter()
    pair_reasons_b: Counter[str] = Counter()
    origins_a: set[str] = set()
    origins_b: set[str] = set()
    currencies_a: set[str] = set()
    currencies_b: set[str] = set()
    cutoffs_a: set[int] = set()
    cutoffs_b: set[int] = set()
    cluster_map_ok = True
    cluster_err_reason: str | None = None
    cross_cluster_seen: dict[str, set[str]] = {}
    has_incomplete_execution = False
    scheduled_total_slots = 0
    n_obs_per_unit: Counter[str] = Counter()
    unknown_eval_completed_a = 0
    unknown_eval_completed_b = 0
    known_sched_success_a = 0
    known_sched_success_b = 0

    def _record_obs_identity(
        seen_set: set[tuple[str | None, str, str, str | None]],
        src: AdmittedSourceRecord | None,
        qid: str,
        arm: PlanArmSpec,
    ) -> None:
        if src is None or src.unexecuted or src.run_id is None:
            return
        key = (src.run_id, qid, arm.strategy_id, arm.effective_route)
        if key in seen_set:
            raise StatisticsError("admission: duplicate observation identity in contrast arm")
        seen_set.add(key)

    def _pricing_sig(src: AdmittedSourceRecord | None) -> tuple[object, ...] | None:
        if src is None or src.pricing_model is None:
            return None
        return (
            src.pricing_model.basis_kind,
            src.pricing_model.excluded_categories,
            src.pricing_model.excluded_triggers,
            src.economics_payload["schema"] if src.economics_payload is not None else None,
        )

    for blk in blocks:
        sa_id = blk.arm_sources[arm_a.arm_id]
        sb_id = blk.arm_sources[arm_b.arm_id]
        if sa_id is None and sb_id is None:
            raise StatisticsError("block: both arms missing source")
        src_a = admitted[sa_id] if sa_id is not None else None
        src_b = admitted[sb_id] if sb_id is not None else None
        side_sources_a.append(src_a)
        side_sources_b.append(src_b)
        if src_a is not None:
            used_sources.append(src_a)
        if src_b is not None:
            used_sources.append(src_b)

        if src_a is not None and src_b is not None:
            diffs, blk_blockers = _detect_treatment_differences(
                src_a, arm_a.strategy_id, src_b, arm_b.strategy_id
            )
            block_diff_sets.append(diffs)
            comparability_blockers.extend(blk_blockers)
            if metric_def.unit == "currency" and _pricing_sig(src_a) != _pricing_sig(src_b):
                comparability_blockers.append("incompatible_pricing_scope")
            unexpected = diffs - set(contrast.allowed_interventions)
            if unexpected:
                comparability_blockers.append(
                    f"undeclared_differences:{','.join(sorted(unexpected))}"
                )
            paired_q, pair_err = _pair_questions_across_sources(
                src_a, src_b, allowed_interventions=contrast.allowed_interventions
            )
            if pair_err is not None:
                comparability_blockers.append(pair_err)
                # Preserve independent per-arm marginal accounting without fabricating pairs
                for qa in src_a.question_ids:
                    _record_obs_identity(seen_obs_a, src_a, qa, arm_a)
                    ca = _resolve_metric_cell(
                        src_a,
                        qa,
                        arm_a.strategy_id,
                        contrast.metric,
                        population_filter=contrast.population,
                        expected_route=arm_a.effective_route,
                    )
                    if not _single_stratum_matches(ca, contrast.stratum):
                        continue
                    all_a_cells.append(ca)
                    all_a_refs.append((src_a, qa))
                    scheduled_total_slots += 1
                    if scheduled_total_slots > MAX_NORMALIZED_ROWS:
                        raise StatisticsError(
                            f"normalized row limit {MAX_NORMALIZED_ROWS} exceeded"
                        )
                    if ca.origin is not None:
                        origins_a.add(ca.origin)
                    if ca.currency is not None:
                        currencies_a.add(ca.currency)
                    if ca.metric_cutoff_k is not None:
                        cutoffs_a.add(ca.metric_cutoff_k)
                    if (
                        ca.status == "completed"
                        and not ca.known
                        and ca.reason == "evaluator_absent"
                    ):
                        unknown_eval_completed_a += 1
                    if ca.known and ca.binary_value == 1:
                        known_sched_success_a += 1
                    if ca.known:
                        pair_classes["a_only"] += 1
                    else:
                        pair_classes["neither"] += 1
                        pair_reasons_a[ca.reason] += 1
                    pair_reasons_b["incompatible_population_pairing"] += 1
                for qb in src_b.question_ids:
                    _record_obs_identity(seen_obs_b, src_b, qb, arm_b)
                    cb = _resolve_metric_cell(
                        src_b,
                        qb,
                        arm_b.strategy_id,
                        contrast.metric,
                        population_filter=contrast.population,
                        expected_route=arm_b.effective_route,
                    )
                    if not _single_stratum_matches(cb, contrast.stratum):
                        continue
                    all_b_cells.append(cb)
                    all_b_refs.append((src_b, qb))
                    scheduled_total_slots += 1
                    if scheduled_total_slots > MAX_NORMALIZED_ROWS:
                        raise StatisticsError(
                            f"normalized row limit {MAX_NORMALIZED_ROWS} exceeded"
                        )
                    if cb.origin is not None:
                        origins_b.add(cb.origin)
                    if cb.currency is not None:
                        currencies_b.add(cb.currency)
                    if cb.metric_cutoff_k is not None:
                        cutoffs_b.add(cb.metric_cutoff_k)
                    if (
                        cb.status == "completed"
                        and not cb.known
                        and cb.reason == "evaluator_absent"
                    ):
                        unknown_eval_completed_b += 1
                    if cb.known and cb.binary_value == 1:
                        known_sched_success_b += 1
                    if cb.known:
                        pair_classes["b_only"] += 1
                    else:
                        pair_classes["neither"] += 1
                        pair_reasons_b[cb.reason] += 1
                    pair_reasons_a["incompatible_population_pairing"] += 1
                has_incomplete_execution = True
                continue
        else:
            # One arm unexecuted in block; still enumerate scheduled slots from present arm
            present = src_a if src_a is not None else src_b
            assert present is not None
            paired_q = [(qid, qid, qid) for qid in present.question_ids]
            has_incomplete_execution = True
            comparability_blockers.append("missing_arm_source_in_block")

        for pair_key, qa, qb in paired_q:
            _record_obs_identity(seen_obs_a, src_a, qa, arm_a)
            _record_obs_identity(seen_obs_b, src_b, qb, arm_b)
            if src_a is not None:
                ca = _resolve_metric_cell(
                    src_a,
                    qa,
                    arm_a.strategy_id,
                    contrast.metric,
                    population_filter=contrast.population,
                    expected_route=arm_a.effective_route,
                )
            else:
                assert src_b is not None
                q_ann = next(a for a in src_b.dataset.annotations if a.question_id == qb)
                ca = _resolve_unexecuted_cell(
                    metric_id=contrast.metric,
                    ans=q_ann.answerable,
                    category=q_ann.category,
                    lang_rel=None,
                    population_filter=contrast.population,
                    cell_status="unstarted",
                )
            if src_b is not None:
                cb = _resolve_metric_cell(
                    src_b,
                    qb,
                    arm_b.strategy_id,
                    contrast.metric,
                    population_filter=contrast.population,
                    expected_route=arm_b.effective_route,
                )
            else:
                assert src_a is not None
                q_ann = next(a for a in src_a.dataset.annotations if a.question_id == qa)
                cb = _resolve_unexecuted_cell(
                    metric_id=contrast.metric,
                    ans=q_ann.answerable,
                    category=q_ann.category,
                    lang_rel=None,
                    population_filter=contrast.population,
                    cell_status="unstarted",
                )

            if src_a is not None and src_a.unexecuted and src_a.raw_result is None:
                # Propagate unexecuted_status ("interrupted" vs "unstarted") faithfully
                q_ann_a = next(a for a in src_a.dataset.annotations if a.question_id == qa)
                ca = _resolve_unexecuted_cell(
                    metric_id=contrast.metric,
                    ans=q_ann_a.answerable,
                    category=q_ann_a.category,
                    lang_rel=src_a.ref004_relation_by_question.get(qa),
                    population_filter=contrast.population,
                    cell_status=src_a.unexecuted_status,
                )
            if src_b is not None and src_b.unexecuted and src_b.raw_result is None:
                q_ann_b = next(a for a in src_b.dataset.annotations if a.question_id == qb)
                cb = _resolve_unexecuted_cell(
                    metric_id=contrast.metric,
                    ans=q_ann_b.answerable,
                    category=q_ann_b.category,
                    lang_rel=src_b.ref004_relation_by_question.get(qb),
                    population_filter=contrast.population,
                    cell_status=src_b.unexecuted_status,
                )

            if not _stratum_matches(ca, cb, contrast.stratum):
                continue

            scheduled_total_slots += 1
            if scheduled_total_slots > MAX_NORMALIZED_ROWS:
                raise StatisticsError(f"normalized row limit {MAX_NORMALIZED_ROWS} exceeded")
            all_a_cells.append(ca)
            all_b_cells.append(cb)
            all_a_refs.append((src_a, qa))
            all_b_refs.append((src_b, qb))
            if contrast.metric in (
                "completion_rate",
                "attempt_rate",
                "failed_rate",
                "incompatible_rate",
            ):
                if (
                    src_a is None
                    or src_b is None
                    or ca.status in ("not_attempted", "unstarted", "interrupted")
                    or cb.status in ("not_attempted", "unstarted", "interrupted")
                ):
                    has_incomplete_execution = True
            elif contrast.metric == "scheduled_success":
                if (
                    src_a is None
                    or src_b is None
                    or ca.status != "completed"
                    or cb.status != "completed"
                ):
                    has_incomplete_execution = True
            elif (ca.applicable or cb.applicable) and (
                not ca.applicable or not cb.applicable or not ca.known or not cb.known
            ):
                has_incomplete_execution = True
            if ca.status == "completed" and not ca.known and ca.reason == "evaluator_absent":
                unknown_eval_completed_a += 1
            if cb.status == "completed" and not cb.known and cb.reason == "evaluator_absent":
                unknown_eval_completed_b += 1
            if ca.known and ca.binary_value == 1:
                known_sched_success_a += 1
            if cb.known and cb.binary_value == 1:
                known_sched_success_b += 1
            if ca.origin is not None:
                origins_a.add(ca.origin)
            if cb.origin is not None:
                origins_b.add(cb.origin)
            if ca.currency is not None:
                currencies_a.add(ca.currency)
            if cb.currency is not None:
                currencies_b.add(cb.currency)
            if ca.metric_cutoff_k is not None:
                cutoffs_a.add(ca.metric_cutoff_k)
            if cb.metric_cutoff_k is not None:
                cutoffs_b.add(cb.metric_cutoff_k)

            # Verify cluster_map completeness & unit resolution across ALL scheduled slots
            ref_src = src_a if src_a is not None else src_b
            assert ref_src is not None
            other_src = src_b if src_b is not None else ref_src
            cid_u, cmap_ok, c_err = _resolve_cluster_id(
                unit_policy=contrast.unit_policy,
                unit_mapping_provenance=plan.design.unit_mapping_provenance,
                block_id=blk.block_id,
                pair_key=pair_key,
                qid_a=qa,
                src_a=ref_src,
                src_b=other_src,
                cluster_map=cluster_map,
                workload_id=blk.workload_id,
            )
            if not cmap_ok:
                cluster_map_ok = False
                if cluster_err_reason is None:
                    cluster_err_reason = c_err
            block_pair_contexts.append((blk, src_a, src_b, pair_key, qa, cid_u, ca, cb))
            if ca.known and cb.known:
                q_bound_key = f"{blk.workload_id}:{pair_key}"
                cross_cluster_seen.setdefault(q_bound_key, set()).add(cid_u)

    # Finalize origin/currency/cutoff/crossed-cluster compatibility BEFORE forming paired deltas
    check_origins_a = (
        origins_a - {"operational_composite"}
        if contrast.metric == "scheduled_success"
        else origins_a
    )
    check_origins_b = (
        origins_b - {"operational_composite"}
        if contrast.metric == "scheduled_success"
        else origins_b
    )
    if (
        len(check_origins_a) > 1
        or len(check_origins_b) > 1
        or (check_origins_a and check_origins_b and check_origins_a != check_origins_b)
    ):
        comparability_blockers.append("mixed_measurement_origins")
    if (
        len(currencies_a) > 1
        or len(currencies_b) > 1
        or (currencies_a and currencies_b and currencies_a != currencies_b)
    ):
        comparability_blockers.append("mixed_currencies")
    if (
        len(cutoffs_a) > 1
        or len(cutoffs_b) > 1
        or (cutoffs_a and cutoffs_b and cutoffs_a != cutoffs_b)
    ):
        comparability_blockers.append("incompatible_ranking_cutoffs")
    if any(len(cids) > 1 for cids in cross_cluster_seen.values()):
        comparability_blockers.append("crossed_non_nested_clustering")

    # Also check CAG sequence dependence if either arm is CAG
    if (
        any(s.is_cag for s in used_sources)
        and (contrast.stratum or {}).get("cache_stratum") is None
    ):
        comparability_blockers.append("cag_sequence_prefix_dependence")

    pairing_withheld = contrast.metric == "cost_per_success" or any(
        b in _PAIR_INCOMPATIBLE_BLOCKERS for b in comparability_blockers
    )
    for blk, _src_a, _src_b, pair_key, _qa, cid_u, ca, cb in block_pair_contexts:
        if pairing_withheld:
            pair_classes["neither"] += 1
            pair_reasons_a[ca.reason if not ca.known else "incompatible_paired_scope"] += 1
            pair_reasons_b[cb.reason if not cb.known else "incompatible_paired_scope"] += 1
            continue
        if ca.known and cb.known:
            pair_classes["both_eligible"] += 1
        elif ca.known and not cb.known:
            pair_classes["a_only"] += 1
            pair_reasons_b[cb.reason] += 1
        elif not ca.known and cb.known:
            pair_classes["b_only"] += 1
            pair_reasons_a[ca.reason] += 1
        else:
            pair_classes["neither"] += 1
            pair_reasons_a[ca.reason] += 1
            pair_reasons_b[cb.reason] += 1

        if (
            metric_def.is_binary
            and (ca.applicable or cb.applicable)
            and not (not ca.applicable and not cb.applicable)
        ):
            if ca.applicable and cb.applicable:
                binary_slots.append((ca.binary_value, cb.binary_value))

        if ca.known and cb.known and ca.value is not None and cb.value is not None:
            matched_a_vals.append(ca.value)
            matched_b_vals.append(cb.value)
            q_bound_key = f"{blk.workload_id}:{pair_key}"
            n_obs_per_unit[cid_u] += 1
            pair_records.append(
                PairedBlockObservation(
                    cluster_id=cid_u,
                    question_key=q_bound_key,
                    block_id=blk.block_id,
                    value_a=ca.value,
                    value_b=cb.value,
                )
            )

    # Unit cluster reduction
    reduction = reduce_unit_clusters(pair_records)
    if reduction.cluster_count > MAX_UNITS_PER_CONTRAST:
        raise StatisticsError(f"contrast: unit count exceeds {MAX_UNITS_PER_CONTRAST}")

    # Marginal & matched descriptive summaries
    marginal_a = summarize_distribution(
        [c.value for c in all_a_cells if c.known and c.value is not None]
    )
    marginal_b = summarize_distribution(
        [c.value for c in all_b_cells if c.known and c.value is not None]
    )
    if contrast.metric == "cost_per_success":
        marginal_a.update(
            _compute_arm_cost_per_success(
                arm=arm_a,
                side_sources=side_sources_a,
                cells=all_a_cells,
                src_qid_pairs=all_a_refs,
                population_filter=contrast.population,
                stratum=contrast.stratum,
            )
        )
        marginal_b.update(
            _compute_arm_cost_per_success(
                arm=arm_b,
                side_sources=side_sources_b,
                cells=all_b_cells,
                src_qid_pairs=all_b_refs,
                population_filter=contrast.population,
                stratum=contrast.stratum,
            )
        )
    matched_dist_a = summarize_distribution(matched_a_vals)
    matched_dist_b = summarize_distribution(matched_b_vals)
    effect = paired_effect_summary(
        matched_a_vals,
        matched_b_vals,
        metric_direction=metric_def.direction,
        is_binary=metric_def.is_binary,
        is_proportion=metric_def.is_proportion,
        is_ratio_scale=metric_def.is_ratio_scale,
        unit_deltas=reduction.unit_deltas if reduction.unit_deltas else None,
        include_dz=contrast.include_dz,
    )
    sensitivity = (
        binary_sensitivity_bounds(binary_slots)
        if (metric_def.is_binary and not pairing_withheld)
        else None
    )
    sched_bounds_a: dict[str, Json] | None = None
    sched_bounds_b: dict[str, Json] | None = None
    if (
        contrast.metric == "scheduled_success"
        and scheduled_total_slots > 0
        and not pairing_withheld
    ):
        sched_bounds_a = {
            "known_successes": known_sched_success_a,
            "unknown_completed": unknown_eval_completed_a,
            "scheduled": scheduled_total_slots,
            "lower": known_sched_success_a / scheduled_total_slots,
            "upper": (known_sched_success_a + unknown_eval_completed_a) / scheduled_total_slots,
        }
        sched_bounds_b = {
            "known_successes": known_sched_success_b,
            "unknown_completed": unknown_eval_completed_b,
            "scheduled": scheduled_total_slots,
            "lower": known_sched_success_b / scheduled_total_slots,
            "upper": (known_sched_success_b + unknown_eval_completed_b) / scheduled_total_slots,
        }

    # Eligibility Assessment
    warrant, warrant_reasons = _scientific_warrant_assessment(plan.design, used_sources)
    tech_blockers: list[str] = list(sorted(set(comparability_blockers)))
    if not cluster_map_ok and cluster_err_reason:
        tech_blockers.append(cluster_err_reason)
    # Reconcile declared dependence against per-contrast unit & cluster policies (IR-013-09)
    if "shared_templates" in plan.design.known_dependence and (
        contrast.unit_policy != "cluster"
        or plan.design.unit_mapping_provenance != "declared_cluster_map"
        or cluster_map is None
    ):
        tech_blockers.append("shared_templates_require_verified_cluster_policy")
    if "clustered_cases" in plan.design.known_dependence and contrast.unit_policy == "question":
        tech_blockers.append("clustered_cases_prohibit_question_unit_policy")
    if "related_revisions" in plan.design.known_dependence and contrast.unit_policy == "question":
        tech_blockers.append("related_revisions_prohibit_question_unit_policy")
    if (
        "repeated_runs_fixed_workload" in plan.design.known_dependence
        and contrast.unit_policy == "question"
    ):
        tech_blockers.append("repeated_runs_prohibit_question_unit_policy")
    if (
        any(s.ref004_case_scope is not None for s in used_sources)
        and contrast.unit_policy == "question"
    ):
        tech_blockers.append("ref004_clustered_cases_require_case_id_unit_policy")
    if reduction.cluster_count == 0:
        tech_blockers.append("empty_eligible_unit_set")
    elif reduction.cluster_count == 1:
        tech_blockers.append("single_cluster_n_equals_1")
    if plan.design.missingness_policy == "strict_complete_pairs" and has_incomplete_execution:
        tech_blockers.append("incomplete_paired_population")
    if plan.design.missingness_policy == "descriptive_complete_case":
        tech_blockers.append("complete_case_target_descriptive_only")
    if not metric_def.supports_inference:
        tech_blockers.append("ratio_estimand_no_v1_inference")

    tech_eligible = len(tech_blockers) == 0
    overall_eligible = tech_eligible and (warrant == "conditional_inference")
    all_eligibility_reasons = sorted(
        set(tech_blockers + (warrant_reasons if warrant != "conditional_inference" else []))
    )

    # Method execution (respecting technical + scientific gates + method-specific guards)
    method_results: dict[str, Json] = {}
    family_method_outcomes: dict[str, tuple[str, str | None, float | None, Fraction | None]] = {}
    work_used = 0
    stable_contrast_key = contrast.contrast_id

    for m_id in contrast.methods:
        if m_id == "descriptive":
            method_results[m_id] = {
                "method_id": "descriptive",
                "status": "computed",
                "reason": None,
            }
            continue
        if not overall_eligible:
            reason_code = all_eligibility_reasons[0] if all_eligibility_reasons else "not_eligible"
            method_results[m_id] = {
                "method_id": m_id,
                "status": "not_eligible",
                "reason": reason_code,
                "reasons": list[Json](all_eligibility_reasons),
            }
            if m_id in _FAMILY_METHODS:
                family_method_outcomes[m_id] = ("not_eligible", reason_code, None, None)
            continue

        if m_id == BOOTSTRAP_METHOD:
            if reduction.cluster_count >= 20:
                work_used += reduction.cluster_count * plan.resampling.iterations
                if work_used > remaining_work_budget:
                    raise StatisticsError(
                        f"resampling total work exceeds limit ({MAX_TOTAL_RESAMPLE_WORK})"
                    )
            method_results[m_id] = paired_percentile_bootstrap(
                reduction.unit_deltas,
                base_seed=plan.resampling.seed,
                contrast_id=stable_contrast_key,
                confidence=plan.resampling.confidence,
                iterations=plan.resampling.iterations,
            )
        elif m_id == MCNEMAR_METHOD:
            if not metric_def.is_binary:
                msg = "mcnemar_requires_binary_outcome"
                method_results[m_id] = {
                    "method_id": MCNEMAR_METHOD,
                    "status": "not_eligible",
                    "reason": msg,
                }
                family_method_outcomes[m_id] = ("not_eligible", msg, None, None)
            elif (
                any(cnt != 1 for cnt in n_obs_per_unit.values())
                or reduction.pairs_per_question_max > 1
                or reduction.questions_per_cluster_max > 1
            ):
                msg = "mcnemar_requires_single_observation_per_independent_unit"
                method_results[m_id] = {
                    "method_id": MCNEMAR_METHOD,
                    "status": "not_eligible",
                    "reason": msg,
                }
                family_method_outcomes[m_id] = ("not_eligible", msg, None, None)
            else:
                bt = as_object(effect["binary_table"])
                mc_res, mc_frac = mcnemar_exact_conditional(
                    int(as_number(bt["both_success"])),
                    int(as_number(bt["a_only"])),
                    int(as_number(bt["b_only"])),
                    int(as_number(bt["neither"])),
                )
                method_results[m_id] = mc_res
                family_method_outcomes[m_id] = (
                    "computed",
                    None,
                    float(as_number(mc_res["p_value"])),
                    mc_frac,
                )
        elif m_id == PERMUTATION_METHOD:
            if reduction.cluster_count > MAX_EXACT_PERMUTATION_UNITS:
                work_used += reduction.cluster_count * plan.resampling.iterations
                if work_used > remaining_work_budget:
                    raise StatisticsError(
                        f"resampling total work exceeds limit ({MAX_TOTAL_RESAMPLE_WORK})"
                    )
            perm_res, perm_frac = paired_sign_flip_permutation(
                reduction.unit_deltas,
                base_seed=plan.resampling.seed,
                contrast_id=stable_contrast_key,
                iterations=plan.resampling.iterations,
            )
            method_results[m_id] = perm_res
            family_method_outcomes[m_id] = (
                "computed",
                None,
                float(as_number(perm_res["p_value"])),
                perm_frac,
            )

    arm_a_alias = aliases.alias("arm", domain_digest("arm", arm_a.arm_id))
    arm_b_alias = aliases.alias("arm", domain_digest("arm", arm_b.arm_id))
    c_alias = aliases.alias("contrast", domain_digest("contrast", contrast.contrast_id))

    all_diffs = sorted({d for ds in block_diff_sets for d in ds})
    practical_eval: dict[str, Json] | None = None
    if contrast.practical_threshold is not None:
        u_mean = reduction.unit_weighted_mean_delta
        practical_eval = {
            "threshold_native_units": contrast.practical_threshold,
            "direction": metric_def.direction,
            "observed_unit_mean_delta": u_mean,
            "meets_threshold": (
                None
                if u_mean is None
                else (
                    u_mean >= contrast.practical_threshold
                    if metric_def.direction == "higher_better"
                    else -u_mean >= contrast.practical_threshold
                )
            ),
        }

    contrast_payload: dict[str, Json] = {
        "contrast_alias": c_alias,
        "contrast_digest": domain_digest("contrast", contrast.contrast_id),
        "arm_a_alias": arm_a_alias,
        "arm_b_alias": arm_b_alias,
        "strategy_a": arm_a.strategy_id,
        "strategy_b": arm_b.strategy_id,
        "metric": contrast.metric,
        "unit": metric_def.unit,
        "direction": metric_def.direction,
        "population": contrast.population,
        "unit_policy": contrast.unit_policy,
        "unit_weighting_method": UNIT_WEIGHTING_METHOD,
        "reconciliation": {
            "blocks_matched": len(blocks),
            "arm_a": _reconciliation_block(all_a_cells),
            "arm_b": _reconciliation_block(all_b_cells),
            "pair_classifications": dict[str, Json](pair_classes),
            "pair_exclusion_reasons_a": dict[str, Json](sorted(pair_reasons_a.items())),
            "pair_exclusion_reasons_b": dict[str, Json](sorted(pair_reasons_b.items())),
            "scheduled_success_bounds_arm_a": sched_bounds_a,
            "scheduled_success_bounds_arm_b": sched_bounds_b,
        },
        "comparability_manifest": {
            "comparable_for_inference": len(comparability_blockers) == 0,
            "allowed_interventions": list[Json](contrast.allowed_interventions),
            "observed_differences": list[Json](all_diffs),
            "blockers": list[Json](sorted(set(comparability_blockers))),
            "origins_arm_a": list[Json](sorted(origins_a)),
            "origins_arm_b": list[Json](sorted(origins_b)),
            "currencies_arm_a": list[Json](sorted(currencies_a)),
            "currencies_arm_b": list[Json](sorted(currencies_b)),
            "ranking_cutoffs_a": list[Json](sorted(cutoffs_a)),
            "ranking_cutoffs_b": list[Json](sorted(cutoffs_b)),
        },
        "unit_summary": {
            "raw_pairs": reduction.raw_pairs_count,
            "questions": reduction.question_count,
            "independent_units_n": reduction.cluster_count,
            "pairs_per_question_min": reduction.pairs_per_question_min,
            "pairs_per_question_max": reduction.pairs_per_question_max,
            "questions_per_cluster_min": reduction.questions_per_cluster_min,
            "questions_per_cluster_max": reduction.questions_per_cluster_max,
            "unit_weighted_mean_delta": reduction.unit_weighted_mean_delta,
            "question_weighted_descriptive_delta": reduction.question_weighted_mean_delta,
            "raw_pair_distribution": summarize_distribution(reduction.raw_pair_deltas),
            "unit_delta_distribution": summarize_distribution(reduction.unit_deltas),
        },
        "marginal_arm_a": marginal_a,
        "marginal_arm_b": marginal_b,
        "matched_arm_a": matched_dist_a,
        "matched_arm_b": matched_dist_b,
        "paired_effect": effect,
        "binary_sensitivity_bounds": sensitivity,
        "practical_threshold_evaluation": practical_eval,
        "eligibility": {
            "technical_eligible": tech_eligible,
            "scientific_warrant": warrant,
            "overall_inference_eligible": overall_eligible,
            "reasons": list[Json](all_eligibility_reasons),
        },
        "methods": method_results,
    }
    return contrast_payload, family_method_outcomes, work_used


# ---------------------------------------------------------------------------
# Economics Break-Even & Pareto Orchestration
# ---------------------------------------------------------------------------


def _extract_ledger_partition(
    src: AdmittedSourceRecord,
    strategy_id: str,
    *,
    allow_configured_fixed: bool,
) -> tuple[int, int, int, str, str | None]:
    """Return (setup_24, obs_24, scheduled_attempts, currency, blocker_reason)."""
    if src.unexecuted or src.raw_result is None:
        return 0, 0, 0, "", "unexecuted_source"
    if src.result_schema == RESULT_V5_SCHEMA:
        return 0, 0, 0, "", "result5_economics_unavailable"
    if src.economics_payload is None or src.pricing_model is None:
        return 0, 0, 0, "", "missing_verified_economics"

    ec = src.economics_payload
    currency = as_string(as_object(ec["pricing"])["currency"])
    ledger = [
        as_object(e) for e in as_array(ec["ledger"]) if as_object(e)["strategy_id"] == strategy_id
    ]
    if not ledger:
        return 0, 0, 0, currency, "missing_strategy_ledger"

    setup_24 = 0
    obs_24 = 0
    for entry in ledger:
        scope = as_string(entry["scope"])
        st = as_string(entry["state"])
        if st in ("partial", "unavailable"):
            return (
                0,
                0,
                0,
                currency,
                f"incomplete_ledger_{_normalize_econ_reason(entry.get('reason'), st)}",
            )
        if st == "unmodeled":
            # Excluded categories allowed if disclosed; unmodeled fixed charge okay unless needed
            continue
        amt_str = entry["amount"]
        amt_24 = _scaled24_from_decimal(as_string(amt_str)) if amt_str is not None else 0
        if scope == "strategy_preparation":
            setup_24 += amt_24
        elif scope == "configured_strategy":
            if amt_24 > 0 and not allow_configured_fixed:
                return (
                    0,
                    0,
                    0,
                    currency,
                    "configured_workload_charge_requires_explicit_fixed_declaration",
                )
            setup_24 += amt_24
        elif scope == "observation":
            obs_24 += amt_24

    # Denominator: matched scheduled query attempts (`query_started` or scheduled requests)
    attempts = sum(
        1
        for r in map(as_object, as_array(src.raw_result["observations"]))
        if as_string(r["strategy_id"]) == strategy_id and r["request_attempted"] is True
    )
    if attempts <= 0:
        return 0, 0, 0, currency, "zero_attempted_queries"
    return setup_24, obs_24, attempts, currency, None


def _scaled24_from_decimal(text: str) -> int:
    if "." in text:
        whole, frac = text.split(".", 1)
    else:
        whole, frac = text, ""
    return int(whole) * (10**24) + int(frac.ljust(24, "0"))


def _evaluate_break_even(
    spec: PlanBreakEvenSpec,
    plan: ParsedAnalysisPlan,
    admitted: Mapping[str, AdmittedSourceRecord],
    aliases: _StatAliases,
) -> dict[str, Json]:
    arm_map = {a.arm_id: a for a in plan.arms}
    arm_a = arm_map[spec.arm_a]
    arm_b = arm_map[spec.arm_b]
    sa_id = spec.source_a if spec.source_a is not None else arm_a.source_ids[0]
    sb_id = spec.source_b if spec.source_b is not None else arm_b.source_ids[0]
    src_a = admitted[sa_id]
    src_b = admitted[sb_id]

    p_alias = aliases.alias("breakeven", domain_digest("breakeven", spec.pair_id))
    aa_alias = aliases.alias("arm", domain_digest("arm", arm_a.arm_id))
    ab_alias = aliases.alias("arm", domain_digest("arm", arm_b.arm_id))

    if (src_a.is_cag or src_b.is_cag) and not spec.allow_cag_what_if:
        return {
            "pair_alias": p_alias,
            "arm_a_alias": aa_alias,
            "arm_b_alias": ab_alias,
            "status": "not_eligible",
            "reason": "cag_linear_extrapolation_withheld_by_default",
        }
    if not spec.stationary_marginal_assumed:
        return {
            "pair_alias": p_alias,
            "arm_a_alias": aa_alias,
            "arm_b_alias": ab_alias,
            "status": "not_eligible",
            "reason": "stationary_marginal_cost_assumption_not_declared",
        }
    if src_a.dataset_fingerprint != src_b.dataset_fingerprint:
        return {
            "pair_alias": p_alias,
            "arm_a_alias": aa_alias,
            "arm_b_alias": ab_alias,
            "status": "not_eligible",
            "reason": "different_workload_dataset",
        }
    if src_a.execution_mode != src_b.execution_mode:
        return {
            "pair_alias": p_alias,
            "arm_a_alias": aa_alias,
            "arm_b_alias": ab_alias,
            "status": "not_eligible",
            "reason": "mixed_execution_mode",
        }
    if src_a.pricing_model is None or src_b.pricing_model is None:
        return {
            "pair_alias": p_alias,
            "arm_a_alias": aa_alias,
            "arm_b_alias": ab_alias,
            "status": "unavailable",
            "reason": "missing_verified_pricing_or_result5",
        }
    if (
        src_a.economics_payload is not None
        and src_b.economics_payload is not None
        and src_a.economics_payload["schema"] != src_b.economics_payload["schema"]
    ):
        return {
            "pair_alias": p_alias,
            "arm_a_alias": aa_alias,
            "arm_b_alias": ab_alias,
            "status": "not_eligible",
            "reason": "incompatible_economics_schema_origin",
        }
    if src_a.pricing_model.currency != src_b.pricing_model.currency:
        return {
            "pair_alias": p_alias,
            "arm_a_alias": aa_alias,
            "arm_b_alias": ab_alias,
            "status": "not_eligible",
            "reason": "different_currency_no_conversion_v1",
        }
    if (
        src_a.pricing_model.basis_kind != src_b.pricing_model.basis_kind
        or src_a.pricing_model.excluded_categories != src_b.pricing_model.excluded_categories
        or src_a.pricing_model.excluded_triggers != src_b.pricing_model.excluded_triggers
    ):
        return {
            "pair_alias": p_alias,
            "arm_a_alias": aa_alias,
            "arm_b_alias": ab_alias,
            "status": "not_eligible",
            "reason": "different_pricing_basis_or_scope",
        }

    s_a, o_a, att_a, curr_a, err_a = _extract_ledger_partition(
        src_a, arm_a.strategy_id, allow_configured_fixed=spec.allow_configured_fixed
    )
    if err_a is not None:
        return {
            "pair_alias": p_alias,
            "arm_a_alias": aa_alias,
            "arm_b_alias": ab_alias,
            "status": "unavailable"
            if "unavailable" in err_a or "missing" in err_a
            else "not_eligible",
            "reason": err_a,
        }
    s_b, o_b, att_b, curr_b, err_b = _extract_ledger_partition(
        src_b, arm_b.strategy_id, allow_configured_fixed=spec.allow_configured_fixed
    )
    if err_b is not None:
        return {
            "pair_alias": p_alias,
            "arm_a_alias": aa_alias,
            "arm_b_alias": ab_alias,
            "status": "unavailable"
            if "unavailable" in err_b or "missing" in err_b
            else "not_eligible",
            "reason": err_b,
        }
    if len(src_a.question_ids) != len(src_b.question_ids):
        return {
            "pair_alias": p_alias,
            "arm_a_alias": aa_alias,
            "arm_b_alias": ab_alias,
            "status": "not_eligible",
            "reason": "unequal_scheduled_workload_size",
        }

    # Optional quality floor on common population
    q_passed: bool | None = None
    q_reason: str | None = None
    if spec.quality_metric is not None and spec.quality_floor is not None:
        m_def = METRIC_REGISTRY[spec.quality_metric]
        if src_a.evaluator != src_b.evaluator:
            q_passed = None
            q_reason = "different_evaluator_for_quality_floor"
        else:
            vals_a: list[float] = []
            vals_b: list[float] = []
            incomplete_q = False
            for qid in src_a.question_ids:
                ca = _resolve_metric_cell(
                    src_a,
                    qid,
                    arm_a.strategy_id,
                    spec.quality_metric,
                    population_filter="scheduled",
                    expected_route=arm_a.effective_route,
                )
                cb = _resolve_metric_cell(
                    src_b,
                    qid,
                    arm_b.strategy_id,
                    spec.quality_metric,
                    population_filter="scheduled",
                    expected_route=arm_b.effective_route,
                )
                if not ca.known or not cb.known or ca.value is None or cb.value is None:
                    incomplete_q = True
                else:
                    vals_a.append(ca.value)
                    vals_b.append(cb.value)
            if incomplete_q or not vals_a:
                q_passed = None
                q_reason = "incomplete_quality_floor_population"
            else:
                ma = safe_mean(vals_a)
                mb = safe_mean(vals_b)
                if m_def.direction == "higher_better":
                    ok_a = ma >= spec.quality_floor
                    ok_b = mb >= spec.quality_floor
                else:
                    ok_a = ma <= spec.quality_floor
                    ok_b = mb <= spec.quality_floor
                q_passed = ok_a and ok_b
                if not q_passed:
                    q_reason = (
                        "both_arms_failed_quality_floor"
                        if (not ok_a and not ok_b)
                        else (
                            "arm_a_failed_quality_floor"
                            if not ok_a
                            else "arm_b_failed_quality_floor"
                        )
                    )

    res = linear_scoped_cost_breakeven(
        setup_a_scaled24=s_a,
        obs_a_scaled24=o_a,
        attempts_a=att_a,
        setup_b_scaled24=s_b,
        obs_b_scaled24=o_b,
        attempts_b=att_b,
        currency=curr_a,
        horizons=spec.horizons,
        quality_gate_passed=q_passed,
        quality_gate_reason=q_reason,
    )
    res["pair_alias"] = p_alias
    res["arm_a_alias"] = aa_alias
    res["arm_b_alias"] = ab_alias
    res["hypothetical_what_if"] = spec.allow_cag_what_if
    return res


def _evaluate_pareto(
    spec: PlanParetoSpec,
    plan: ParsedAnalysisPlan,
    admitted: Mapping[str, AdmittedSourceRecord],
    aliases: _StatAliases,
) -> dict[str, Json]:
    arm_map = {a.arm_id: a for a in plan.arms}
    p_alias = aliases.alias("pareto", domain_digest("pareto", spec.pareto_id))
    # Map each arm to its primary source (matching optional workloads filter)
    arm_sources: dict[str, AdmittedSourceRecord] = {}
    for aid in spec.arm_ids:
        arm = arm_map[aid]
        candidates = [
            sid
            for sid in arm.source_ids
            if spec.workloads is None
            or sid in spec.workloads
            or admitted[sid].dataset_fingerprint in spec.workloads
            or admitted[sid].dataset_id in spec.workloads
        ]
        if len(candidates) != 1:
            return {
                "pareto_alias": p_alias,
                "method_id": PARETO_METHOD,
                "status": "not_eligible",
                "reason": "pareto_requires_unique_source_per_arm_for_workload",
                "common_support_n": 0,
                "objectives": dict[str, Json](spec.objectives),
                "eligible_arms": [],
                "excluded_arms": [],
                "dominance_edges": [],
                "nondominated_frontier": [],
                "dominated_arms": [],
                "limitations": ["observed_point_frontier_not_uncertainty_aware"],
            }
        arm_sources[aid] = admitted[candidates[0]]

    # Verify dataset identity across arms
    ds_fps = {src.dataset_fingerprint for src in arm_sources.values()}
    if len(ds_fps) != 1:
        return {
            "pareto_alias": p_alias,
            "method_id": PARETO_METHOD,
            "status": "not_eligible",
            "reason": "pareto_requires_identical_workload_dataset",
            "common_support_n": 0,
            "objectives": dict[str, Json](spec.objectives),
            "eligible_arms": [],
            "excluded_arms": [],
            "dominance_edges": [],
            "nondominated_frontier": [],
            "dominated_arms": [],
            "limitations": ["observed_point_frontier_not_uncertainty_aware"],
        }

    ref_src = next(iter(arm_sources.values()))
    all_questions = ref_src.question_ids
    all_needed_metrics = sorted(
        set(spec.objectives) | {qm for qm, _, _ in spec.quality_constraints}
    )

    # Check per-arm completeness, origins, currencies, evaluators, cutoffs, profiles, and modes
    prelim_eligible: list[str] = []
    excluded: list[dict[str, Json]] = []
    arm_cells: dict[str, dict[str, list[ExtractedCell]]] = {}
    baseline_evals: set[str] = set()
    baseline_currencies: set[str] = set()
    baseline_exec_modes: set[str | None] = set()
    baseline_profiles: set[str | None] = set()
    baseline_pricing_scopes: set[tuple[object, ...]] = set()
    cutoffs_by_metric: dict[str, set[int]] = {m: set() for m in all_needed_metrics}
    origins_by_metric: dict[str, set[str]] = {m: set() for m in all_needed_metrics}
    needs_currency = any(METRIC_REGISTRY[m].unit == "currency" for m in all_needed_metrics)

    for aid in spec.arm_ids:
        arm = arm_map[aid]
        src = arm_sources[aid]
        arm_alias = aliases.alias("arm", domain_digest("arm", aid))
        if src.unexecuted or src.raw_result is None:
            excluded.append({"arm_alias": arm_alias, "reason": "unexecuted_source"})
            continue
        baseline_evals.add(src.evaluator)
        baseline_exec_modes.add(src.execution_mode)
        baseline_profiles.add(src.profile.fingerprint if src.profile is not None else None)
        if src.pricing_model is not None:
            baseline_currencies.add(src.pricing_model.currency)
            if needs_currency:
                baseline_pricing_scopes.add(
                    (
                        src.pricing_model.basis_kind,
                        src.pricing_model.excluded_categories,
                        src.pricing_model.excluded_triggers,
                        src.economics_payload["schema"]
                        if src.economics_payload is not None
                        else None,
                    )
                )

        m_cells: dict[str, list[ExtractedCell]] = {}
        missing_reason: str | None = None
        for m_id in all_needed_metrics:
            rows_m = [
                _resolve_metric_cell(
                    src,
                    qid,
                    arm.strategy_id,
                    m_id,
                    population_filter="scheduled",
                    expected_route=arm.effective_route,
                )
                for qid in all_questions
            ]
            m_cells[m_id] = rows_m
            for cell in rows_m:
                if cell.metric_cutoff_k is not None:
                    cutoffs_by_metric[m_id].add(cell.metric_cutoff_k)
                if cell.applicable and not cell.known:
                    missing_reason = f"incomplete_{m_id}:{cell.reason}"
                    break
                if cell.known and cell.origin is not None:
                    origins_by_metric[m_id].add(cell.origin)
            if missing_reason is not None:
                break
        if missing_reason is not None:
            excluded.append({"arm_alias": arm_alias, "reason": missing_reason})
            continue
        if all(not any(c.known for c in m_cells[m_id]) for m_id in spec.objectives):
            excluded.append({"arm_alias": arm_alias, "reason": "no_known_objectives"})
            continue
        arm_cells[aid] = m_cells
        prelim_eligible.append(aid)

    incompat_pareto_reason: str | None = None
    if len(baseline_evals) > 1:
        incompat_pareto_reason = "mixed_evaluators_across_arms"
    elif len(baseline_currencies) > 1:
        incompat_pareto_reason = "mixed_currencies_across_arms"
    elif len(baseline_exec_modes) > 1:
        incompat_pareto_reason = "mixed_execution_modes_across_arms"
    elif len(baseline_profiles) > 1:
        incompat_pareto_reason = "mixed_reference_profiles_across_arms"
    elif needs_currency and len(baseline_pricing_scopes) > 1:
        incompat_pareto_reason = "incompatible_pricing_scope_across_arms"
    else:
        for m_id, ks in cutoffs_by_metric.items():
            if len(ks) > 1:
                incompat_pareto_reason = f"incompatible_ranking_cutoffs_on_{m_id}"
                break
        if incompat_pareto_reason is None:
            for m_id, origs in origins_by_metric.items():
                if len(origs) > 1:
                    incompat_pareto_reason = f"mixed_origins_on_{m_id}"
                    break
    if incompat_pareto_reason is not None:
        return {
            "pareto_alias": p_alias,
            "method_id": PARETO_METHOD,
            "status": "not_eligible",
            "reason": incompat_pareto_reason,
            "common_support_n": 0,
            "objectives": dict[str, Json](spec.objectives),
            "eligible_arms": [],
            "excluded_arms": list[Json](excluded),
            "dominance_edges": [],
            "nondominated_frontier": [],
            "dominated_arms": [],
            "limitations": ["observed_point_frontier_not_uncertainty_aware"],
        }

    # Build common support intersection across ALL preliminary eligible arms and ALL metrics
    common_indices: list[int] = []
    if prelim_eligible:
        for q_idx in range(len(all_questions)):
            if all(
                arm_cells[aid][m_id][q_idx].known and arm_cells[aid][m_id][q_idx].value is not None
                for aid in prelim_eligible
                for m_id in all_needed_metrics
            ):
                common_indices.append(q_idx)

    # Apply quality constraints FIRST on the common support
    final_eligible: list[str] = []
    for aid in prelim_eligible:
        arm_alias = aliases.alias("arm", domain_digest("arm", aid))
        if not common_indices:
            excluded.append({"arm_alias": arm_alias, "reason": "empty_common_support"})
            continue
        failed_constraint: str | None = None
        for qm, min_v, max_v in spec.quality_constraints:
            vals = [
                float(arm_cells[aid][qm][idx].value)  # type: ignore[arg-type]
                for idx in common_indices
            ]
            mean_val = safe_mean(vals)
            if min_v is not None and mean_val < min_v:
                failed_constraint = f"below_min_{qm}"
                break
            if max_v is not None and mean_val > max_v:
                failed_constraint = f"above_max_{qm}"
                break
        if failed_constraint is not None:
            excluded.append({"arm_alias": arm_alias, "reason": failed_constraint})
        else:
            final_eligible.append(aid)

    # Recompute single common intersection across remaining quality-eligible arms
    if len(final_eligible) >= 2:
        common_indices = [
            q_idx
            for q_idx in range(len(all_questions))
            if all(
                arm_cells[aid][m_id][q_idx].known and arm_cells[aid][m_id][q_idx].value is not None
                for aid in final_eligible
                for m_id in spec.objectives
            )
        ]

    points: list[ParetoArmPoint] = []
    for aid in final_eligible:
        arm_alias = aliases.alias("arm", domain_digest("arm", aid))
        src = arm_sources[aid]
        arm = arm_map[aid]
        obj_fracs: dict[str, Fraction] = {}
        disp_vals: dict[str, str] = {}
        for m_id in spec.objectives:
            if m_id == "observation_cost" and src.economics_payload is not None:
                ec_rows = {
                    (as_string(r["question_id"]), as_string(r["strategy_id"])): r
                    for r in map(as_object, as_array(src.economics_payload["rows"]))
                }
                exact_vals = [
                    Fraction(
                        as_string(
                            as_object(ec_rows[(all_questions[i], arm.strategy_id)]["cost"])[
                                "complete_total"
                            ]
                        )
                    )
                    for i in common_indices
                ]
                mean_f = sum(exact_vals, Fraction(0)) / len(exact_vals)
            else:
                f_vals = [
                    float(arm_cells[aid][m_id][i].value)  # type: ignore[arg-type]
                    for i in common_indices
                ]
                mean_f = Fraction(str(safe_mean(f_vals)))
            obj_fracs[m_id] = mean_f
            disp_vals[m_id] = _fraction_to_decimal_str(mean_f)
        points.append(
            ParetoArmPoint(arm_id=arm_alias, objectives=obj_fracs, display_values=disp_vals)
        )

    res = conditional_point_pareto(
        points,
        directions=spec.objectives,
        excluded_arms=excluded,
        common_support_n=len(common_indices),
    )
    res["pareto_alias"] = p_alias
    return res


# ---------------------------------------------------------------------------
# Full Payload Assembly & Strict Closed Validator
# ---------------------------------------------------------------------------


def build_statistical_analysis_payload(
    plan: ParsedAnalysisPlan,
    *,
    source_root: Path,
) -> dict[str, Json]:
    """Admit sources, compute analyses, and assemble ``contextra.statistical-analysis/1``."""
    budget = _InputBudget(MAX_CUMULATIVE_INPUT_BYTES)
    cluster_map, cluster_map_sha = _load_cluster_map(plan, source_root=source_root, budget=budget)

    admitted: dict[str, AdmittedSourceRecord] = {}
    if plan.sources is not None:
        for src_spec in plan.sources:
            admitted[src_spec.source_id] = _admit_single_source(
                src_spec, source_root=source_root, budget=budget, is_m9_suite=False
            )
    else:
        assert plan.suite is not None
        admitted = _admit_suite_sources(plan.suite, source_root=source_root, budget=budget)

    # Reject repeated admission of the same execution under alias source_ids (IR-013-02)
    seen_run_ids: set[str] = set()
    seen_result_shas: set[str] = set()
    det_fp_groups: dict[str, set[str]] = {}
    for src in admitted.values():
        if src.unexecuted or src.run_id is None or src.result_sha256 is None:
            continue
        if src.run_id in seen_run_ids:
            raise StatisticsError("admission: duplicate run_id across multiple sources")
        seen_run_ids.add(src.run_id)
        if src.result_sha256 in seen_result_shas:
            raise StatisticsError("admission: duplicate result artifact across multiple sources")
        seen_result_shas.add(src.result_sha256)
        if src.deterministic_content_sha256 is not None:
            det_fp_groups.setdefault(src.deterministic_content_sha256, set()).add(src.run_id)

    aliases = _StatAliases()
    # Deterministic sorted source records
    source_entries: list[Json] = []
    for sid in sorted(admitted):
        src = admitted[sid]
        src_alias = aliases.alias("source", domain_digest("source", sid))
        ds_alias = aliases.alias_dataset(
            {
                "dataset_id": src.dataset_id,
                "version": src.dataset.manifest.to_dict()["version"],
                "fingerprint": src.dataset_fingerprint,
            }
        )
        run_alias = (
            aliases.alias_run(domain_digest("run", src.run_id)) if src.run_id is not None else None
        )
        collision = (
            src.deterministic_content_sha256 is not None
            and len(det_fp_groups.get(src.deterministic_content_sha256, ())) > 1
        )
        source_entries.append(
            {
                "source_alias": src_alias,
                "source_digest": domain_digest("source", sid),
                "unexecuted": src.unexecuted,
                "run_alias": run_alias,
                "dataset_alias": ds_alias,
                "dataset_kind": src.dataset_kind,
                "dataset_fingerprint": src.dataset_fingerprint,
                "result_schema": src.result_schema,
                "result_sha256": src.result_sha256,
                "deterministic_content_sha256": src.deterministic_content_sha256,
                "deterministic_content_collision": collision,
                "evaluator": src.evaluator,
                "profile_fingerprint": src.profile.fingerprint if src.profile is not None else None,
                "code_profile_fingerprint": (
                    src.code_profile.fingerprint if src.code_profile is not None else None
                ),
                "execution_mode": src.execution_mode,
                "review_status": src.review_status,
                "is_cag": src.is_cag,
                "is_m9_suite": src.is_m9_suite,
                "strategies": list[Json](src.strategies),
                "question_count": len(src.question_ids),
                "scenario_provenance": (
                    dict[str, Json](src.scenario_provenance)
                    if src.scenario_provenance is not None
                    else None
                ),
            }
        )

    contrast_outputs: list[Json] = []
    contrast_hyp_outcomes: dict[
        str, dict[str, tuple[str, str | None, float | None, Fraction | None]]
    ] = {}
    total_work = 0
    for c_spec in plan.contrasts:
        c_out, hyp_map, c_work = _evaluate_contrast(
            c_spec,
            plan,
            admitted,
            cluster_map,
            aliases,
            remaining_work_budget=MAX_TOTAL_RESAMPLE_WORK - total_work,
        )
        total_work += c_work
        if total_work > MAX_TOTAL_RESAMPLE_WORK:
            raise StatisticsError(
                f"resampling total work {total_work} exceeds limit ({MAX_TOTAL_RESAMPLE_WORK})"
            )
        contrast_outputs.append(c_out)
        contrast_hyp_outcomes[c_spec.contrast_id] = hyp_map

    family_outputs: list[Json] = []
    for f_spec in plan.families:
        h_inputs: list[HypothesisInput] = []
        alias_to_digest: dict[str, str] = {}
        for h in f_spec.hypotheses:
            st, rsn, pv, pf = contrast_hyp_outcomes[h.contrast_id][h.method_id]
            h_dig = domain_digest("hypothesis", h.hypothesis_id)
            h_alias = aliases.alias("hypothesis", h_dig)
            alias_to_digest[h_alias] = h_dig
            h_inputs.append(
                HypothesisInput(
                    hypothesis_id=h_alias,
                    contrast_id=aliases.alias("contrast", domain_digest("contrast", h.contrast_id)),
                    method_id=h.method_id,
                    status=st,
                    reason=rsn,
                    p_value=pv,
                    p_fraction=pf,
                )
            )
        f_res = holm_step_down(h_inputs, alpha=f_spec.alpha, claim_mode=f_spec.claim_mode)
        remapped_hyps: list[Json] = []
        for row_raw in as_array(f_res["hypotheses"]):
            row = as_object(row_raw)
            h_alias = as_string(row["hypothesis_id"])
            remapped_hyps.append(
                {
                    "hypothesis_alias": h_alias,
                    "hypothesis_digest": alias_to_digest[h_alias],
                    "contrast_id": row["contrast_id"],
                    "method_id": row["method_id"],
                    "status": row["status"],
                    "reason": row["reason"],
                    "raw_p": row["raw_p"],
                    "adjusted_p": row["adjusted_p"],
                    "raw_p_rational": row["raw_p_rational"],
                    "adjusted_p_rational": row["adjusted_p_rational"],
                    "significant_at_alpha": row["significant_at_alpha"],
                }
            )
        f_res["hypotheses"] = remapped_hyps
        f_res["family_alias"] = aliases.alias("family", domain_digest("family", f_spec.family_id))
        f_res["family_digest"] = domain_digest("family", f_spec.family_id)
        f_res["predeclaration_evidence"] = (
            dict[str, Json](f_spec.predeclaration_evidence)
            if f_spec.predeclaration_evidence is not None
            else None
        )
        family_outputs.append(f_res)

    break_even_outputs: list[Json] = [
        _evaluate_break_even(be_spec, plan, admitted, aliases) for be_spec in plan.break_even_pairs
    ]
    pareto_outputs: list[Json] = [
        _evaluate_pareto(p_spec, plan, admitted, aliases) for p_spec in plan.pareto_specs
    ]

    all_used = list(admitted.values())
    warrant_global, warrant_reasons_global = _scientific_warrant_assessment(plan.design, all_used)

    limitations: list[Json] = [
        {"code": code, "text": text} for code, text in sorted(_CANONICAL_LIMITATIONS.items())
    ]

    payload: dict[str, Json] = {
        "schema": STATISTICAL_ANALYSIS_SCHEMA,
        "methods": {
            "quantiles": QUANTILE_METHOD,
            "rng": RNG_ALGORITHM,
            "bootstrap": BOOTSTRAP_METHOD,
            "mcnemar": MCNEMAR_METHOD,
            "permutation": PERMUTATION_METHOD,
            "multiplicity": HOLM_METHOD,
            "break_even": BREAK_EVEN_METHOD,
            "pareto": PARETO_METHOD,
            "unit_weighting": UNIT_WEIGHTING_METHOD,
        },
        "plan_semantic_digest": plan.semantic_digest,
        "source_binding": {
            "tier": "verified_original_sources",
            "source_count": len(source_entries),
            "sources": list[Json](source_entries),
        },
        "design_assessment": {
            "target_scope": plan.design.target_scope,
            "sampling_declaration": plan.design.sampling_declaration,
            "missingness_policy": plan.design.missingness_policy,
            "unit_mapping_provenance": plan.design.unit_mapping_provenance,
            "known_dependence": list[Json](plan.design.known_dependence),
            "exchangeability_justified": plan.design.exchangeability_justified,
            "interference_absent": plan.design.interference_absent,
            "design_evidence": list[Json](plan.design.design_evidence),
            "scientific_warrant": warrant_global,
            "warrant_reasons": list[Json](warrant_reasons_global),
            "cluster_map_sha256": cluster_map_sha or plan.design.cluster_map_sha256,
        },
        "resampling": {
            "seed": plan.resampling.seed,
            "confidence": plan.resampling.confidence,
            "iterations": plan.resampling.iterations,
            "total_work_units": total_work,
        },
        "contrasts": list[Json](contrast_outputs),
        "families": list[Json](family_outputs),
        "break_even": list[Json](break_even_outputs),
        "pareto": list[Json](pareto_outputs),
        "limitations": limitations,
    }
    payload["content_sha256"] = fingerprint(payload)
    return payload


_STAT_DIST_KEYS = frozenset(
    {"state", "reason", "n", "mean", "median", "min", "max", "q1", "q3", "iqr", "p05", "p95", "sd"}
)
_COST_RATIO_KEYS = frozenset(
    {
        "aggregate_ratio",
        "aggregate_ratio_decimal",
        "numerator_cost_decimal",
        "denominator_successes",
        "currency",
        "scope",
        "available",
        "availability_reason",
    }
)
_EXECUTION_MODES = frozenset({"offline_fixture", "live_endpoint", "mixed_or_unknown"})
_DATASET_KINDS = frozenset({"builtin", "synthetic_generated", "external"})
_REVIEW_STATUSES = frozenset(
    {"provisional", "synthetic_controlled", "external_unreviewed", "verified_none"}
)
_RESULT_SCHEMAS = frozenset(
    {
        "contextra.result/1",
        "contextra.result/2",
        "contextra.result/3",
        CACHE_SCHEMA,
        RESULT_V5_SCHEMA,
    }
)
_STATUS_COUNT_KEYS = frozenset(
    {"completed", "failed", "incompatible", "skipped", "interrupted", "unstarted"}
)
_OBSERVED_DIFF_CODES = _ALLOWED_INTERVENTIONS | frozenset(
    {
        "execution_mode",
        "evaluator",
        "profile",
        "dataset",
        "provider",
        "generation_settings_or_budget",
    }
)
_WARRANT_REASON_CODES = frozenset(
    {
        "finite_workload_default",
        "sampling_declaration_unknown",
        "sampling_declaration_fixed_benchmark",
        "sampling_declaration_sequential_dependent",
        "exchangeability_not_justified",
        "interference_not_excluded",
        "incompatible_known_dependence",
        "shared_templates_require_verified_cluster_map",
        "clustered_cases_require_cluster_provenance",
        "missing_design_evidence",
        "builtin_or_synthetic_fixture_not_population_sample",
        "provisional_reference_status",
        "offline_or_simulated_execution_mode",
        "cag_prefix_sequence_dependence",
        "m9_fixed_ablation_suite",
    }
)
_BLOCKER_EXACT_CODES = frozenset(
    {
        "different_dataset_identity",
        "different_evaluator_version",
        "different_reference_profile",
        "different_generation_or_budget_settings",
        "mixed_execution_mode",
        "incompatible_pricing_scope",
        "incomplete_ref004_case_alignment",
        "cross_language_unverified_or_external_case_scope",
        "different_snapshot_no_verified_case_mapping",
        "different_dataset_no_verified_case_mapping",
        "missing_arm_source_in_block",
        "mixed_measurement_origins",
        "mixed_currencies",
        "incompatible_ranking_cutoffs",
        "crossed_non_nested_clustering",
        "cag_sequence_prefix_dependence",
    }
)
_TECH_BLOCKER_EXACT_CODES = _BLOCKER_EXACT_CODES | frozenset(
    {
        "missing_cluster_map",
        "incomplete_cluster_map",
        "unverified_cluster_map_provenance",
        "no_repository_family_provenance",
        "ref007_related_revisions_require_repository_family",
        "shared_templates_require_verified_cluster_policy",
        "clustered_cases_prohibit_question_unit_policy",
        "related_revisions_prohibit_question_unit_policy",
        "repeated_runs_prohibit_question_unit_policy",
        "ref004_clustered_cases_require_case_id_unit_policy",
        "empty_eligible_unit_set",
        "single_cluster_n_equals_1",
        "incomplete_paired_population",
        "complete_case_target_descriptive_only",
        "ratio_estimand_no_v1_inference",
    }
)
_ELIGIBILITY_REASON_CODES = _TECH_BLOCKER_EXACT_CODES | _WARRANT_REASON_CODES
_METHOD_WARNING_CODES = frozenset(
    {
        "below_min_guard_internal_oracle_only",
        "small_sample_20_49",
        "discrete_or_boundary_distribution",
        "degenerate_constant_unit_deltas",
        "degenerate_bootstrap_replicates",
        "exact_conditional_conservative_low_power",
        "small_sample_limited_power",
        "no_discordant_pairs_not_equivalence",
        "all_zero_differences_not_equivalence",
        "monte_carlo_se_exceedance_only_not_sampling_ci",
    }
)
_METHOD_LIMITATION_CODES = frozenset(
    {
        "nominal_coverage_not_guaranteed",
        "monte_carlo_resampling_approximation",
        "no_p_value_inferred_from_ci",
    }
)
_FAMILY_LIMITATION_CODES = frozenset(
    {
        "controls_fwer_conditional_on_valid_individual_p_values",
        "does_not_repair_within_test_dependence_or_post_hoc_selection",
        "bootstrap_intervals_remain_marginal_unadjusted",
    }
)
_BREAKEVEN_RELATIONS = frozenset(
    {
        "identical_cost_all_n",
        "parallel_a_always_cheaper",
        "parallel_b_always_cheaper",
        "crossing_positive_b_cheaper_after",
        "crossing_zero_b_cheaper_positive_n",
        "crossing_negative_b_always_cheaper",
        "crossing_positive_a_cheaper_after",
        "crossing_zero_a_cheaper_positive_n",
        "crossing_negative_a_always_cheaper",
    }
)
_BREAKEVEN_DIRS = frozenset({"arm_a", "arm_b", "tie"})
_BREAKEVEN_REC_STATES = frozenset(
    {
        "withheld_quality_floor_failed",
        "withheld_quality_gate_unknown",
        "conditional_cost_comparison_only",
    }
)
_BREAKEVEN_LIMITATION_CODES = frozenset(
    {
        "modeled_not_billed",
        "stationary_marginal_cost_assumed",
        "rounding_display_34_digits_half_even_rational_exact",
    }
)
_PARETO_LIMITATION_CODES = frozenset(
    {
        "observed_point_frontier_not_uncertainty_aware",
        "overlapping_intervals_not_proof_of_equivalence",
        "no_global_winner_or_cross_workload_ranking",
    }
)

_TOKEN_SOURCES = frozenset(CACHE_SOURCES) | frozenset({"offline_fixture", "injected_provider"})
_MEASUREMENT_ORIGINS = (
    frozenset(
        {
            "calculated",
            "operational_composite",
            "eval-v1",
            "eval-v2",
            "code-exact-v1",
            "delivered-span-sufficiency-v1",
            "annotated-passage-ranking-v1",
            "measured",
            "estimated",
            "provider_reported",
            "mixed",
            ECONOMICS_SCHEMA,
            CACHE_ECONOMICS_SCHEMA,
        }
    )
    | _TOKEN_SOURCES
    | frozenset(
        f"{orig}:{src}" for orig in ("provider_reported", "mixed") for src in _TOKEN_SOURCES
    )
)

_CELL_REASON_CODES = (
    frozenset(
        {
            "outside_selected_route",
            "unanswerable_outside_population",
            "answerable_outside_population",
            "status_completed",
            "status_failed",
            "status_incompatible",
            "status_skipped",
            "status_interrupted",
            "status_unstarted",
            "status_not_attempted",
            "scheduled_operational_zero_failed",
            "scheduled_operational_zero_incompatible",
            "scheduled_operational_zero_skipped",
            "scheduled_operational_zero_interrupted",
            "scheduled_operational_zero_unstarted",
            "interrupted_operational_zero",
            "unstarted_operational_zero",
            "interrupted_source",
            "unstarted_source",
            "measured",
            "evaluator_absent",
            "code_profile_absent",
            "requires_eval_v2",
            "legacy_metric_not_defined",
            "requires_reference_profile_v2",
            "not_attempted",
            "strategy_not_dense",
            "requires_result_v4_cache",
            "cache_usage_unavailable",
            "result5_monetary_unavailable",
            "no_verified_economics",
            "not_applicable_zero",
            "aggregate_ratio_metric",
            "execution_not_completed",
            "abstention",
            "unanswerable",
            "full_context",
            "noncanonical_segmentation",
            "no_reached_route",
            "no_passage_gold",
            "ranking_not_completed",
            "missing_ranking",
            "unsupported_trace",
            "no_eligible_request",
            "no_gold_evidence",
            "missing_segments",
            "no_sufficiency_annotation",
            "incompatible",
            "retrieval_not_completed",
            "legacy_evidence_not_applicable",
            "legacy_evidence_unavailable",
            "timing_not_applicable",
            "timing_unavailable",
            "token_not_applicable",
            "token_unavailable",
        }
    )
    | _ECON_CELL_REASON_CODES
)

_PAIR_EXCLUSION_REASON_CODES = _CELL_REASON_CODES | frozenset(
    {"incompatible_population_pairing", "incompatible_paired_scope"}
)

_CPS_EXACT_AVAILABILITY_REASON_CODES = frozenset(
    {
        "unexecuted_source",
        "result5_monetary_unavailable",
        "no_verified_economics",
        "mixed_currencies",
        "incompatible_pricing_scope",
        "empty_scoped_population",
        "evaluator_absent",
        "zero_successful_answers_undefined_ratio",
    }
)

_METHOD_NOT_ELIGIBLE_REASON_CODES = _ELIGIBILITY_REASON_CODES | frozenset(
    {
        "not_eligible",
        "insufficient_independent_units_min_20",
        "mcnemar_requires_binary_outcome",
        "mcnemar_requires_single_observation_per_independent_unit",
    }
)

_BREAKEVEN_EXACT_REASON_CODES = frozenset(
    {
        "cag_linear_extrapolation_withheld_by_default",
        "stationary_marginal_cost_assumption_not_declared",
        "different_workload_dataset",
        "mixed_execution_mode",
        "missing_verified_pricing_or_result5",
        "incompatible_economics_schema_origin",
        "different_currency_no_conversion_v1",
        "different_pricing_basis_or_scope",
        "unexecuted_source",
        "result5_economics_unavailable",
        "missing_verified_economics",
        "missing_strategy_ledger",
        "configured_workload_charge_requires_explicit_fixed_declaration",
        "zero_attempted_queries",
        "unequal_scheduled_workload_size",
    }
)

_BREAKEVEN_QG_REASON_CODES = frozenset(
    {
        "different_evaluator_for_quality_floor",
        "incomplete_quality_floor_population",
        "both_arms_failed_quality_floor",
        "arm_a_failed_quality_floor",
        "arm_b_failed_quality_floor",
    }
)

_PARETO_EXACT_REASON_CODES = frozenset(
    {
        "pareto_requires_unique_source_per_arm_for_workload",
        "pareto_requires_identical_workload_dataset",
        "fewer_than_two_comparable_eligible_arms",
        "mixed_evaluators_across_arms",
        "mixed_currencies_across_arms",
        "mixed_execution_modes_across_arms",
        "mixed_reference_profiles_across_arms",
        "incompatible_pricing_scope_across_arms",
    }
)

_PARETO_EXCLUDED_EXACT_CODES = frozenset(
    {"unexecuted_source", "no_known_objectives", "empty_common_support"}
)

_ALIAS_RES: Mapping[str, re.Pattern[str]] = MappingProxyType(
    {
        prefix: re.compile(rf"^{re.escape(prefix)}-[0-9]{{3,}}$")
        for prefix in ("src", "arm", "cnt", "fam", "hyp", "brk", "par", "run", "dataset")
    }
)
_LOWER_TOKEN_RE = re.compile(r"^[a-z0-9][a-z0-9_.:/,-]{0,127}$")
_CURRENCY_RE = re.compile(r"^[A-Z]{3,12}$")
_DECIMAL_RE = re.compile(r"^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?$")
_INT_TEXT_RE = re.compile(r"^-?(?:0|[1-9][0-9]{0,4095})$")
_HEX16_RE = re.compile(r"^[0-9a-f]{16}$")
_SCENARIO_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,127}$")
_SCENARIO_VER_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,31}$")
_CPS_SCHEDULED_SCOPE = "scheduled_strategy_cost_per_successful_answer"
_CPS_OBS_SCOPE_BY_POP: Mapping[str, str] = MappingProxyType(
    {
        f"observation_scoped_cost_per_successful_answer(population={pop})": pop
        for pop in _POPULATIONS
    }
)
_MAX_CUTOFF_K = 100_000


def _approx_eq(a: float, b: float, *, scale: float = 0.0, rel_tol: float = 1e-11) -> bool:
    return abs(a - b) <= rel_tol * max(abs(a), abs(b), scale)


def _approx_le(a: float, b: float, *, scale: float = 0.0, rel_tol: float = 1e-12) -> bool:
    return a <= b + rel_tol * max(abs(a), abs(b), scale)


def _binary_type7_quantile(n: int, k_ones: int, prob: float) -> float:
    if k_ones == 0:
        return 0.0
    if k_ones == n:
        return 1.0
    n0 = n - k_ones
    h = (n - 1) * prob
    j = math.floor(h)
    gamma = h - j
    lo = 0.0 if j < n0 else 1.0
    hi = 0.0 if (j + 1) < n0 else 1.0
    return lo + gamma * (hi - lo)


def _check_nonneg_int(value: Json, label: str) -> int:
    if type(value) is not int or value < 0:
        raise StatisticsError(f"{label}: expected non-negative integer")
    return value


def _check_opt_finite(value: Json, label: str) -> float | None:
    if value is None:
        return None
    return _require_finite_num(value, label)


def _check_alias(value: Json, label: str, *, prefix: str) -> str:
    if not isinstance(value, str) or len(value) > 32 or not _ALIAS_RES[prefix].fullmatch(value):
        raise StatisticsError(f"{label}: invalid canonical '{prefix}' alias format")
    return value


def _check_token(
    value: Json,
    label: str,
    *,
    allowed: frozenset[str] | None = None,
    pattern: re.Pattern[str] = _LOWER_TOKEN_RE,
) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise StatisticsError(f"{label}: invalid token")
    if allowed is not None and value not in allowed:
        raise StatisticsError(f"{label}: unpermitted code")
    return value


def _check_decimal_str(value: Json, label: str, *, nonneg: bool = False) -> str:
    if not isinstance(value, str) or len(value) > 128 or not _DECIMAL_RE.fullmatch(value):
        raise StatisticsError(f"{label}: invalid canonical decimal string")
    if nonneg and value.startswith("-"):
        raise StatisticsError(f"{label}: expected non-negative decimal string")
    return value


def _check_token_list(
    value: Json,
    label: str,
    *,
    max_items: int,
    allowed: frozenset[str] | None = None,
    unique: bool = False,
    pattern: re.Pattern[str] = _LOWER_TOKEN_RE,
) -> list[str]:
    items = as_array(value)
    if len(items) > max_items:
        raise StatisticsError(f"{label}: exceeds max items ({max_items})")
    out: list[str] = []
    seen: set[str] = set()
    for idx, item in enumerate(items):
        tok = _check_token(item, f"{label}[{idx}]", allowed=allowed, pattern=pattern)
        if unique and tok in seen:
            raise StatisticsError(f"{label}: duplicate element")
        seen.add(tok)
        out.append(tok)
    return out


def _check_blocker_or_reason(value: Json, label: str, *, allowed_exact: frozenset[str]) -> str:
    tok = _check_token(value, label)
    if tok in allowed_exact:
        return tok
    if tok.startswith("undeclared_differences:"):
        diffs_raw = tok.removeprefix("undeclared_differences:")
        diff_parts = diffs_raw.split(",")
        if diffs_raw and all(part in _OBSERVED_DIFF_CODES for part in diff_parts):
            return tok
    raise StatisticsError(f"{label}: unpermitted blocker/reason code")


def _check_cps_availability_reason(value: Json, label: str) -> str:
    tok = _check_token(value, label)
    if tok in _CPS_EXACT_AVAILABILITY_REASON_CODES:
        return tok
    if (
        tok.startswith("incomplete_scoped_cost:")
        and tok.removeprefix("incomplete_scoped_cost:") in _CELL_REASON_CODES
    ):
        return tok
    if (
        tok.startswith("incomplete_fixed_cost:")
        and tok.removeprefix("incomplete_fixed_cost:") in _ECON_CELL_REASON_CODES
    ):
        return tok
    raise StatisticsError(f"{label}: unpermitted availability_reason")


def _check_breakeven_reason(value: Json, label: str) -> str:
    tok = _check_token(value, label)
    if tok in _BREAKEVEN_EXACT_REASON_CODES:
        return tok
    if (
        tok.startswith("incomplete_ledger_")
        and tok.removeprefix("incomplete_ledger_") in _ECON_CELL_REASON_CODES
    ):
        return tok
    raise StatisticsError(f"{label}: unpermitted break_even reason")


def _check_pareto_reason(value: Json, label: str) -> str:
    tok = _check_token(value, label)
    if tok in _PARETO_EXACT_REASON_CODES:
        return tok
    for prefix in ("incompatible_ranking_cutoffs_on_", "mixed_origins_on_"):
        if tok.startswith(prefix) and tok.removeprefix(prefix) in METRIC_REGISTRY:
            return tok
    raise StatisticsError(f"{label}: unpermitted pareto reason")


def _check_pareto_excluded_reason(value: Json, label: str) -> str:
    tok = _check_token(value, label)
    if tok in _PARETO_EXCLUDED_EXACT_CODES:
        return tok
    for prefix in ("below_min_", "above_max_"):
        if tok.startswith(prefix) and tok.removeprefix(prefix) in METRIC_REGISTRY:
            return tok
    if tok.startswith("incomplete_") and ":" in tok:
        body = tok.removeprefix("incomplete_")
        metric_part, reason_part = body.split(":", 1)
        if metric_part in METRIC_REGISTRY and reason_part in _CELL_REASON_CODES:
            return tok
    raise StatisticsError(f"{label}: unpermitted pareto excluded_arms reason")


def _parse_int_text(value: Json, label: str) -> int:
    s = as_string(value)
    if not _INT_TEXT_RE.fullmatch(s):
        raise StatisticsError(f"{label}: invalid rational integer text")
    return int(s)


def _check_rational_obj(
    value: Json,
    label: str,
    *,
    probability: bool = False,
    required_keys: frozenset[str] = frozenset({"numerator", "denominator"}),
) -> tuple[int, int]:
    obj = as_object(value)
    _check_fields(obj, required_keys, label=label)
    num = _parse_int_text(obj["numerator"], f"{label}.numerator")
    den = _parse_int_text(obj["denominator"], f"{label}.denominator")
    if den <= 0:
        raise StatisticsError(f"{label}: rational denominator must be positive")
    if probability and not (0 <= num <= den):
        raise StatisticsError(f"{label}: rational probability out of [0, 1]")
    if math.gcd(abs(num), den) != 1:
        raise StatisticsError(f"{label}: rational must be in reduced lowest terms")
    if "binomial_numerator" in required_keys:
        b_num = _parse_int_text(obj["binomial_numerator"], f"{label}.binomial_numerator")
        b_den = _parse_int_text(obj["binomial_denominator"], f"{label}.binomial_denominator")
        if b_den <= 0 or not (0 <= b_num <= b_den):
            raise StatisticsError(f"{label}: binomial rational out of [0, 1]")
        if Fraction(b_num, b_den) != Fraction(num, den):
            raise StatisticsError(f"{label}: binomial rational disagrees with reduced rational")
    return num, den


def _validate_dist_block(
    raw: Json,
    label: str,
    *,
    expect_cost_ratio: bool = False,
    value_kind: str = "any",
    expected_population: str | None = None,
) -> dict[str, Json]:
    obj = as_object(raw)
    expected_keys = _STAT_DIST_KEYS | (_COST_RATIO_KEYS if expect_cost_ratio else frozenset())
    _check_fields(obj, expected_keys, label=label)
    state = as_string(obj["state"])
    if state not in ("known", "unavailable"):
        raise StatisticsError(f"{label}.state invalid")
    n = _check_nonneg_int(obj["n"], f"{label}.n")
    if n > MAX_NORMALIZED_ROWS:
        raise StatisticsError(f"{label}.n exceeds maximum row count")
    mean_v = _check_opt_finite(obj["mean"], f"{label}.mean")
    med_v = _check_opt_finite(obj["median"], f"{label}.median")
    min_v = _check_opt_finite(obj["min"], f"{label}.min")
    max_v = _check_opt_finite(obj["max"], f"{label}.max")
    q1_v = _check_opt_finite(obj["q1"], f"{label}.q1")
    q3_v = _check_opt_finite(obj["q3"], f"{label}.q3")
    iqr_v = _check_opt_finite(obj["iqr"], f"{label}.iqr")
    p05_v = _check_opt_finite(obj["p05"], f"{label}.p05")
    p95_v = _check_opt_finite(obj["p95"], f"{label}.p95")
    sd_v = _check_opt_finite(obj["sd"], f"{label}.sd")
    if n == 0:
        if state != "unavailable" or obj["reason"] != "empty_population":
            raise StatisticsError(f"{label}: empty distribution must be unavailable")
        if any(
            v is not None
            for v in (mean_v, med_v, min_v, max_v, q1_v, q3_v, iqr_v, p05_v, p95_v, sd_v)
        ):
            raise StatisticsError(f"{label}: empty distribution cannot contain numeric values")
    else:
        if state != "known" or obj["reason"] is not None:
            raise StatisticsError(f"{label}: populated distribution must be known")
        if any(v is None for v in (mean_v, med_v, min_v, max_v, q1_v, q3_v, iqr_v, p05_v, p95_v)):
            raise StatisticsError(f"{label}: populated distribution missing required statistics")
        assert mean_v is not None and med_v is not None and min_v is not None and max_v is not None
        assert q1_v is not None and q3_v is not None and iqr_v is not None
        assert p05_v is not None and p95_v is not None
        if min_v > max_v:
            raise StatisticsError(f"{label}: min exceeds max")
        scale_ext = max(abs(min_v), abs(max_v))
        chain = (min_v, p05_v, q1_v, med_v, q3_v, p95_v, max_v)
        if any(
            not _approx_le(lo_q, hi_q, scale=scale_ext)
            for lo_q, hi_q in zip(chain[:-1], chain[1:], strict=True)
        ):
            raise StatisticsError(f"{label}: invalid quantile ordering")
        if not (
            _approx_le(min_v, mean_v, scale=scale_ext)
            and _approx_le(mean_v, max_v, scale=scale_ext)
            and _approx_le(min_v, med_v, scale=scale_ext)
            and _approx_le(med_v, max_v, scale=scale_ext)
        ):
            raise StatisticsError(f"{label}: mean or median outside observed [min, max] support")
        if iqr_v < 0.0:
            raise StatisticsError(f"{label}: negative IQR")
        exp_iqr = q3_v - q1_v
        if math.isfinite(exp_iqr):
            if q3_v == q1_v and iqr_v != 0.0:
                raise StatisticsError(f"{label}: zero-width quartiles must have zero IQR")
            if not _approx_eq(iqr_v, exp_iqr, scale=max(abs(q3_v), abs(q1_v))):
                raise StatisticsError(f"{label}: IQR disagrees with Q3 - Q1")
        if n == 1:
            if min_v != max_v or iqr_v != 0.0 or sd_v is not None:
                raise StatisticsError(
                    f"{label}: n=1 distribution must have sd=None and zero spread"
                )
            for qv in (mean_v, med_v, p05_v, q1_v, q3_v, p95_v):
                if not _approx_eq(qv, min_v, scale=scale_ext):
                    raise StatisticsError(f"{label}: n=1 statistics must equal sole observation")
        else:
            if abs(min_v) < 1e150 and abs(max_v) < 1e150 and sd_v is None:
                raise StatisticsError(
                    f"{label}: n>=2 finite distribution missing standard deviation"
                )
            if sd_v is not None:
                if sd_v < 0.0:
                    raise StatisticsError(f"{label}: negative standard deviation")
                if min_v == max_v and sd_v != 0.0:
                    raise StatisticsError(
                        f"{label}: constant sample must have zero standard deviation"
                    )
                if (
                    min_v < max_v
                    and scale_ext > 0.0
                    and (max_v - min_v) > 1e-14 * scale_ext
                    and math.isfinite(max_v - min_v)
                    and sd_v == 0.0
                ):
                    raise StatisticsError(
                        f"{label}: non-constant sample cannot have zero standard deviation"
                    )
                if math.isfinite(max_v - min_v):
                    pop_ub = (max_v - min_v) * math.sqrt(n / (4.0 * (n - 1.0)))
                    if sd_v > pop_ub + 1e-11 * max(pop_ub, scale_ext):
                        raise StatisticsError(
                            f"{label}: standard deviation exceeds Popoviciu bound"
                        )
                    if abs(min_v) < 1e140 and abs(max_v) < 1e140 and min_v <= mean_v <= max_v:
                        bd_prod = max(0.0, (max_v - mean_v) * (mean_v - min_v))
                        bd_ub = math.sqrt((n / (n - 1.0)) * bd_prod)
                        if sd_v > bd_ub + 1e-11 * max(bd_ub, scale_ext):
                            raise StatisticsError(
                                f"{label}: standard deviation exceeds Bhatia-Davis bound"
                            )

        if value_kind == "binary":
            if min_v not in (0.0, 1.0) or max_v not in (0.0, 1.0):
                raise StatisticsError(f"{label}: binary observations must lie in {{0, 1}}")
            k_ones = round(mean_v * n)
            if not (0 <= k_ones <= n) or abs(mean_v - (k_ones / n)) > 1e-12:
                raise StatisticsError(f"{label}: binary mean disagrees with integer count")
            for qv, qp in ((p05_v, 0.05), (q1_v, 0.25), (med_v, 0.50), (q3_v, 0.75), (p95_v, 0.95)):
                if abs(qv - _binary_type7_quantile(n, k_ones, qp)) > 1e-12:
                    raise StatisticsError(f"{label}: binary quantile inconsistent with count")
            if n >= 2:
                assert sd_v is not None
                exp_sd = math.sqrt((n / (n - 1.0)) * (k_ones / n) * (1.0 - (k_ones / n)))
                if abs(sd_v - exp_sd) > 1e-11:
                    raise StatisticsError(f"{label}: binary standard deviation disagrees with mean")
        elif value_kind == "unit_interval":
            if min_v < 0.0 or max_v > 1.0:
                raise StatisticsError(f"{label}: proportion values out of [0, 1]")
        elif value_kind == "signed_binary_delta":
            if min_v not in (-1.0, 0.0, 1.0) or max_v not in (-1.0, 0.0, 1.0):
                raise StatisticsError(f"{label}: binary pair deltas must lie in {{-1, 0, 1}}")
            if abs(mean_v * n - round(mean_v * n)) > 1e-11:
                raise StatisticsError(f"{label}: binary delta mean disagrees with integer sum")
        elif value_kind == "signed_unit":
            if min_v < -1.0 or max_v > 1.0:
                raise StatisticsError(f"{label}: signed unit deltas out of [-1, 1]")
        elif value_kind == "nonneg":
            if min_v < 0.0:
                raise StatisticsError(f"{label}: non-negative metric cannot have negative values")

    if expect_cost_ratio:
        if n != 0 or mean_v is not None:
            raise StatisticsError(
                f"{label}: cost_per_success must not populate per-row distribution"
            )
        avail = _check_bool(obj["available"], f"{label}.available")
        den_s = _check_nonneg_int(obj["denominator_successes"], f"{label}.denominator_successes")
        scope_val = obj["scope"]
        if scope_val == _CPS_SCHEDULED_SCOPE:
            if expected_population is not None and expected_population != "scheduled":
                raise StatisticsError(
                    f"{label}.scope: scheduled strategy scope requires scheduled population"
                )
        elif isinstance(scope_val, str) and scope_val in _CPS_OBS_SCOPE_BY_POP:
            if (
                expected_population is not None
                and _CPS_OBS_SCOPE_BY_POP[scope_val] != expected_population
            ):
                raise StatisticsError(
                    f"{label}.scope: observation-scoped population disagrees with contrast"
                )
        else:
            raise StatisticsError(f"{label}.scope invalid")
        ratio_v = _check_opt_finite(obj["aggregate_ratio"], f"{label}.aggregate_ratio")
        if obj["currency"] is not None:
            _check_token(obj["currency"], f"{label}.currency", pattern=_CURRENCY_RE)
        if obj["numerator_cost_decimal"] is not None:
            _check_decimal_str(
                obj["numerator_cost_decimal"], f"{label}.numerator_cost_decimal", nonneg=True
            )
        if avail:
            if (
                ratio_v is None
                or ratio_v < 0.0
                or den_s <= 0
                or obj["availability_reason"] is not None
                or obj["currency"] is None
            ):
                raise StatisticsError(f"{label}: incomplete available aggregate ratio fields")
            _check_decimal_str(
                obj["aggregate_ratio_decimal"], f"{label}.aggregate_ratio_decimal", nonneg=True
            )
            num_dec = _check_decimal_str(
                obj["numerator_cost_decimal"], f"{label}.numerator_cost_decimal", nonneg=True
            )
            exp_ratio = Fraction(num_dec) / den_s
            if obj["aggregate_ratio_decimal"] != _fraction_to_decimal_str(
                exp_ratio
            ) or not _approx_eq(ratio_v, _fraction_to_finite_float(exp_ratio), rel_tol=1e-12):
                raise StatisticsError(
                    f"{label}: aggregate ratio disagrees with numerator / denominator"
                )
        else:
            if ratio_v is not None or obj["aggregate_ratio_decimal"] is not None:
                raise StatisticsError(f"{label}: unavailable aggregate ratio invariant violated")
            _check_cps_availability_reason(
                obj["availability_reason"], f"{label}.availability_reason"
            )
    return obj


def _validate_arm_reconciliation(raw: Json, label: str) -> dict[str, Json]:
    obj = as_object(raw)
    _check_fields(
        obj,
        {
            "scheduled_slots",
            "applicable_slots",
            "attempted_count",
            "metric_known_count",
            "status_counts",
            "attrition_reasons",
        },
        label=label,
    )
    sched = _check_nonneg_int(obj["scheduled_slots"], f"{label}.scheduled_slots")
    if sched > MAX_NORMALIZED_ROWS:
        raise StatisticsError(f"{label}.scheduled_slots exceeds maximum")
    app = _check_nonneg_int(obj["applicable_slots"], f"{label}.applicable_slots")
    att = _check_nonneg_int(obj["attempted_count"], f"{label}.attempted_count")
    known = _check_nonneg_int(obj["metric_known_count"], f"{label}.metric_known_count")
    if app > sched or att > sched or known > app:
        raise StatisticsError(f"{label}: inconsistent reconciliation counts")
    sc = as_object(obj["status_counts"])
    _check_fields(sc, _STATUS_COUNT_KEYS, label=f"{label}.status_counts")
    sc_sum = 0
    for st_k, st_v in sc.items():
        sc_sum += _check_nonneg_int(st_v, f"{label}.status_counts.{st_k}")
    if sc_sum != sched:
        raise StatisticsError(f"{label}: status_counts sum != scheduled_slots")
    att_reasons = as_object(obj["attrition_reasons"])
    if len(att_reasons) > 64:
        raise StatisticsError(f"{label}.attrition_reasons exceeds maximum entries")
    att_sum = 0
    for r_k, r_v in att_reasons.items():
        _check_token(r_k, f"{label}.attrition_reasons key", allowed=_CELL_REASON_CODES)
        cnt = _check_int_range(
            r_v, f"{label}.attrition_reasons value", lo=1, hi=MAX_NORMALIZED_ROWS
        )
        att_sum += cnt
    if att_sum != (sched - known):
        raise StatisticsError(f"{label}: attrition_reasons sum != scheduled - known")
    return obj


def _validate_method_entry(
    m_id: str,
    raw: Json,
    label: str,
    *,
    overall_eligible: bool,
    raw_pairs_n: int,
    units_n: int,
    unit_mean_delta: float | None,
    unit_delta_min: float | None,
    unit_delta_max: float | None,
    is_binary: bool,
    single_obs_per_unit: bool,
    binary_table_counts: tuple[int, int, int, int] | None,
    res_seed: int,
    res_conf: float,
    res_iter: int,
) -> tuple[str, str | None, float | None, tuple[int, int] | None, int]:
    """Validate one contrast method entry and reconcile against contrast & resampling summary."""
    obj = as_object(raw)
    status = as_string(obj.get("status"))
    if status not in ("computed", "not_eligible") and not (
        m_id == BOOTSTRAP_METHOD and status == "unavailable"
    ):
        raise StatisticsError(f"{label}.status invalid")
    if m_id == "descriptive":
        _check_fields(obj, {"method_id", "status", "reason"}, label=label)
        if obj["method_id"] != "descriptive" or status != "computed" or obj["reason"] is not None:
            raise StatisticsError(f"{label}: invalid descriptive method payload")
        return status, None, None, None, 0

    if not overall_eligible:
        if status == "computed":
            raise StatisticsError("analysis: ineligible contrast cannot claim computed inference")
        if (
            obj.get("p_value") is not None
            or obj.get("ci_low") is not None
            or obj.get("ci_high") is not None
        ):
            raise StatisticsError("analysis: ineligible contrast cannot carry numeric p_value/CI")

    if status == "not_eligible":
        if m_id == BOOTSTRAP_METHOD and "n_units" in obj:
            _check_fields(
                obj,
                {
                    "method_id",
                    "algorithm_version",
                    "status",
                    "reason",
                    "n_units",
                    "observed_mean",
                    "ci_low",
                    "ci_high",
                    "confidence",
                    "iterations",
                    "base_seed",
                    "derived_seed_sha256_prefix",
                    "warnings",
                    "limitations",
                },
                label=label,
            )
            if obj["method_id"] != BOOTSTRAP_METHOD or obj["algorithm_version"] != RNG_ALGORITHM:
                raise StatisticsError(f"{label}: invalid bootstrap method metadata")
            rsn = _check_token(
                obj["reason"],
                f"{label}.reason",
                allowed=frozenset({"insufficient_independent_units_min_20"}),
            )
            n_u = _check_nonneg_int(obj["n_units"], f"{label}.n_units")
            if (
                n_u != units_n
                or n_u >= MIN_BOOTSTRAP_UNITS
                or obj["ci_low"] is not None
                or obj["ci_high"] is not None
                or obj["derived_seed_sha256_prefix"] is not None
            ):
                raise StatisticsError(f"{label}: invalid bootstrap not_eligible payload")
            obs_m = _check_opt_finite(obj["observed_mean"], f"{label}.observed_mean")
            if n_u == 0 and obs_m is not None:
                raise StatisticsError(f"{label}: n_units=0 observed_mean must be null")
            if n_u > 0 and (
                obs_m is None
                or unit_mean_delta is None
                or not _approx_eq(obs_m, unit_mean_delta, rel_tol=1e-11)
            ):
                raise StatisticsError(f"{label}: observed_mean disagrees with unit mean delta")
            conf = _require_finite_num(obj["confidence"], f"{label}.confidence")
            if not (MIN_CONFIDENCE <= conf <= MAX_CONFIDENCE) or conf != res_conf:
                raise StatisticsError(f"{label}.confidence invalid or disagrees with resampling")
            iters = _check_int_range(
                obj["iterations"], f"{label}.iterations", lo=MIN_RESAMPLES, hi=MAX_RESAMPLES
            )
            b_seed = _check_int_range(obj["base_seed"], f"{label}.base_seed", lo=0, hi=MAX_SEED)
            if iters != res_iter or b_seed != res_seed:
                raise StatisticsError(f"{label}: iterations/base_seed disagrees with resampling")
            _check_token_list(
                obj["warnings"], f"{label}.warnings", max_items=16, allowed=_METHOD_WARNING_CODES
            )
            _check_token_list(
                obj["limitations"],
                f"{label}.limitations",
                max_items=16,
                allowed=_METHOD_LIMITATION_CODES,
            )
            return status, rsn, None, None, 0
        else:
            _check_fields(obj, {"method_id", "status", "reason"}, {"reasons"}, label=label)
            if obj["method_id"] != m_id:
                raise StatisticsError(f"{label}: method_id mismatch")
            rsn = _check_blocker_or_reason(
                obj["reason"], f"{label}.reason", allowed_exact=_METHOD_NOT_ELIGIBLE_REASON_CODES
            )
            if "reasons" in obj:
                _ = [
                    _check_blocker_or_reason(
                        r_val, f"{label}.reasons[{r_idx}]", allowed_exact=_ELIGIBILITY_REASON_CODES
                    )
                    for r_idx, r_val in enumerate(as_array(obj["reasons"]))
                ]
            return status, rsn, None, None, 0

    if m_id == BOOTSTRAP_METHOD:
        _check_fields(
            obj,
            {
                "method_id",
                "algorithm_version",
                "status",
                "reason",
                "n_units",
                "observed_mean",
                "ci_low",
                "ci_high",
                "confidence",
                "iterations",
                "base_seed",
                "derived_seed_sha256_prefix",
                "warnings",
                "limitations",
            },
            label=label,
        )
        if obj["method_id"] != BOOTSTRAP_METHOD or obj["algorithm_version"] != RNG_ALGORITHM:
            raise StatisticsError(f"{label}: invalid bootstrap payload metadata")
        n_u = _check_int_range(
            obj["n_units"], f"{label}.n_units", lo=MIN_BOOTSTRAP_UNITS, hi=MAX_UNITS_PER_CONTRAST
        )
        obs_m = _require_finite_num(obj["observed_mean"], f"{label}.observed_mean")
        if n_u != units_n or unit_mean_delta is None or not _approx_eq(obs_m, unit_mean_delta):
            raise StatisticsError(f"{label}: n_units or observed_mean disagrees with unit summary")
        bs_rsn: str | None = obj["reason"] if isinstance(obj["reason"], str) else None
        if status == "unavailable":
            if (
                obj["reason"] != "degenerate_distribution"
                or obj["ci_low"] is not None
                or obj["ci_high"] is not None
            ):
                raise StatisticsError(f"{label}: invalid unavailable bootstrap payload")
            bs_rsn = "degenerate_distribution"
        else:
            if obj["reason"] is not None:
                raise StatisticsError(f"{label}: computed bootstrap cannot carry reason")
            c_lo = _require_finite_num(obj["ci_low"], f"{label}.ci_low")
            c_hi = _require_finite_num(obj["ci_high"], f"{label}.ci_high")
            if c_lo > c_hi:
                raise StatisticsError(f"{label}: bootstrap ci_low exceeds ci_high")
            if unit_delta_min is not None and unit_delta_max is not None:
                scale_u = max(abs(unit_delta_min), abs(unit_delta_max))
                if not _approx_le(unit_delta_min, c_lo, scale=scale_u) or not _approx_le(
                    c_hi, unit_delta_max, scale=scale_u
                ):
                    raise StatisticsError(
                        f"{label}: bootstrap CI lies outside [unit_delta.min, unit_delta.max]"
                    )
        conf = _require_finite_num(obj["confidence"], f"{label}.confidence")
        if not (MIN_CONFIDENCE <= conf <= MAX_CONFIDENCE) or conf != res_conf:
            raise StatisticsError(f"{label}.confidence invalid or disagrees with resampling")
        iters = _check_int_range(
            obj["iterations"], f"{label}.iterations", lo=MIN_RESAMPLES, hi=MAX_RESAMPLES
        )
        b_seed = _check_int_range(obj["base_seed"], f"{label}.base_seed", lo=0, hi=MAX_SEED)
        if iters != res_iter or b_seed != res_seed:
            raise StatisticsError(f"{label}: iterations/base_seed disagrees with resampling")
        if not isinstance(obj["derived_seed_sha256_prefix"], str) or not _HEX16_RE.fullmatch(
            obj["derived_seed_sha256_prefix"]
        ):
            raise StatisticsError(f"{label}.derived_seed_sha256_prefix invalid")
        _check_token_list(
            obj["warnings"], f"{label}.warnings", max_items=16, allowed=_METHOD_WARNING_CODES
        )
        _check_token_list(
            obj["limitations"],
            f"{label}.limitations",
            max_items=16,
            allowed=_METHOD_LIMITATION_CODES,
        )
        return status, bs_rsn, None, None, n_u * iters
    if m_id == MCNEMAR_METHOD:
        if not is_binary or not single_obs_per_unit or binary_table_counts is None:
            raise StatisticsError(f"{label}: computed McNemar violates contrast structure")
        _check_fields(
            obj,
            {
                "method_id",
                "status",
                "reason",
                "null_hypothesis",
                "n_units",
                "table",
                "discordant_m",
                "p_value",
                "p_value_rational",
                "risk_difference_b_minus_a",
                "odds_ratio_state",
                "warnings",
            },
            label=label,
        )
        if (
            obj["method_id"] != MCNEMAR_METHOD
            or obj["reason"] is not None
            or obj["null_hypothesis"] != "marginal_homogeneity_equal_discordant_probabilities"
            or obj["odds_ratio_state"]
            not in ("undefined_zero_discordant_denominator", "reported_discordant_ratio")
        ):
            raise StatisticsError(f"{label}: invalid McNemar metadata")
        n_u = _check_int_range(obj["n_units"], f"{label}.n_units", lo=1, hi=MAX_UNITS_PER_CONTRAST)
        if n_u != raw_pairs_n:
            raise StatisticsError(f"{label}.n_units disagrees with raw_pairs")
        tbl = as_object(obj["table"])
        _check_fields(tbl, {"both_success", "a_only", "b_only", "neither"}, label=f"{label}.table")
        bs = _check_nonneg_int(tbl["both_success"], f"{label}.table.both_success")
        ao = _check_nonneg_int(tbl["a_only"], f"{label}.table.a_only")
        bo = _check_nonneg_int(tbl["b_only"], f"{label}.table.b_only")
        ne = _check_nonneg_int(tbl["neither"], f"{label}.table.neither")
        if (bs, ao, bo, ne) != binary_table_counts:
            raise StatisticsError(f"{label}.table disagrees with paired_effect.binary_table")
        disc = _check_nonneg_int(obj["discordant_m"], f"{label}.discordant_m")
        if bs + ao + bo + ne != n_u or disc != ao + bo or disc > MAX_MCNEMAR_EXACT_M:
            raise StatisticsError(f"{label}: inconsistent McNemar 2x2 table counts")
        expected_or_state = (
            "undefined_zero_discordant_denominator"
            if (ao == 0 or bo == 0)
            else "reported_discordant_ratio"
        )
        if obj["odds_ratio_state"] != expected_or_state:
            raise StatisticsError(f"{label}: inconsistent odds_ratio_state")
        pv = _require_finite_num(obj["p_value"], f"{label}.p_value")
        if not (0.0 <= pv <= 1.0):
            raise StatisticsError(f"{label}.p_value out of [0, 1]")
        r_num, r_den = _check_rational_obj(
            obj["p_value_rational"],
            f"{label}.p_value_rational",
            probability=True,
            required_keys=frozenset(
                {"numerator", "denominator", "binomial_numerator", "binomial_denominator"}
            ),
        )
        rat_obj = as_object(obj["p_value_rational"])
        b_den = _parse_int_text(rat_obj["binomial_denominator"], f"{label}.p_value_rational.b_den")
        exp_b_den = 1 if disc == 0 else (1 << disc)
        if b_den != exp_b_den or (disc == 0 and (r_num, r_den) != (1, 1)) or r_num == 0:
            raise StatisticsError(f"{label}: invalid McNemar exact binomial rational")
        if not _approx_eq(pv, _fraction_to_finite_float(Fraction(r_num, r_den)), rel_tol=1e-12):
            raise StatisticsError(f"{label}.p_value disagrees with p_value_rational")
        rd = _require_finite_num(
            obj["risk_difference_b_minus_a"], f"{label}.risk_difference_b_minus_a"
        )
        if not (-1.0 <= rd <= 1.0) or not _approx_eq(rd, (bo - ao) / n_u, scale=1.0, rel_tol=1e-12):
            raise StatisticsError(f"{label}.risk_difference_b_minus_a invalid or out of [-1, 1]")
        _check_token_list(
            obj["warnings"], f"{label}.warnings", max_items=16, allowed=_METHOD_WARNING_CODES
        )
        return status, None, pv, (r_num, r_den), 0
    if m_id == PERMUTATION_METHOD:
        _check_fields(
            obj,
            {
                "method_id",
                "algorithm_version",
                "status",
                "reason",
                "null_hypothesis",
                "n_units",
                "observed_mean_delta",
                "exact_enumeration",
                "permutations_evaluated",
                "exceedance_count",
                "p_value",
                "p_value_rational",
                "attainable_min_p",
                "mc_raw_exceedance",
                "mc_exceedance_se",
                "base_seed",
                "warnings",
            },
            label=label,
        )
        if (
            obj["method_id"] != PERMUTATION_METHOD
            or obj["reason"] is not None
            or obj["null_hypothesis"] != "sharp_paired_exchangeability_or_independent_sign_symmetry"
        ):
            raise StatisticsError(f"{label}: invalid permutation metadata")
        n_u = _check_int_range(obj["n_units"], f"{label}.n_units", lo=1, hi=MAX_UNITS_PER_CONTRAST)
        obs_md = _require_finite_num(obj["observed_mean_delta"], f"{label}.observed_mean_delta")
        if n_u != units_n or unit_mean_delta is None or not _approx_eq(obs_md, unit_mean_delta):
            raise StatisticsError(
                f"{label}: n_units or observed_mean_delta disagrees with unit summary"
            )
        exact_enum = _check_bool(obj["exact_enumeration"], f"{label}.exact_enumeration")
        if exact_enum != (n_u <= MAX_EXACT_PERMUTATION_UNITS):
            raise StatisticsError(f"{label}: exact_enumeration contradicts n_units")
        pe = _check_int_range(
            obj["permutations_evaluated"],
            f"{label}.permutations_evaluated",
            lo=1,
            hi=MAX_TOTAL_RESAMPLE_WORK,
        )
        exc = _check_nonneg_int(obj["exceedance_count"], f"{label}.exceedance_count")
        if exc > pe:
            raise StatisticsError(f"{label}: exceedance_count exceeds permutations_evaluated")
        pv = _require_finite_num(obj["p_value"], f"{label}.p_value")
        if not (0.0 <= pv <= 1.0):
            raise StatisticsError(f"{label}.p_value out of [0, 1]")
        att_min = _require_finite_num(obj["attainable_min_p"], f"{label}.attainable_min_p")
        if not (0.0 < att_min <= 1.0):
            raise StatisticsError(f"{label}.attainable_min_p out of (0, 1]")
        mc_raw = _check_opt_finite(obj["mc_raw_exceedance"], f"{label}.mc_raw_exceedance")
        mc_se = _check_opt_finite(obj["mc_exceedance_se"], f"{label}.mc_exceedance_se")
        r_num, r_den = _check_rational_obj(
            obj["p_value_rational"], f"{label}.p_value_rational", probability=True
        )
        if exact_enum:
            if (
                obj["algorithm_version"] is not None
                or obj["base_seed"] is not None
                or pe != (1 << n_u)
                or mc_raw is not None
                or mc_se is not None
            ):
                raise StatisticsError(f"{label}: exact permutation invariant violated")
            exp_att = 1.0 / pe
            exp_frac = Fraction(exc, pe)
            work_cost = 0
        else:
            if obj["algorithm_version"] != RNG_ALGORITHM:
                raise StatisticsError(f"{label}: invalid MC permutation algorithm_version")
            b_seed = _check_int_range(obj["base_seed"], f"{label}.base_seed", lo=0, hi=MAX_SEED)
            if pe != res_iter or b_seed != res_seed:
                raise StatisticsError(f"{label}: MC iterations/base_seed disagrees with resampling")
            if unit_delta_min == 0.0 and unit_delta_max == 0.0:
                if exc != pe or mc_raw is not None or mc_se is not None:
                    raise StatisticsError(f"{label}: all-zero MC permutation stats inconsistent")
            else:
                if mc_raw is None or mc_se is None:
                    raise StatisticsError(f"{label}: MC permutation missing mc_raw_exceedance/se")
                if not (0.0 <= mc_raw <= 1.0) or not _approx_eq(mc_raw, exc / pe, scale=1.0):
                    raise StatisticsError(f"{label}: mc_raw_exceedance invalid")
                exp_se = math.sqrt(mc_raw * (1.0 - mc_raw) / pe)
                if mc_se < 0.0 or not _approx_eq(mc_se, exp_se, scale=1.0):
                    raise StatisticsError(f"{label}: mc_exceedance_se invalid")
            exp_att = 1.0 / (pe + 1)
            exp_frac = Fraction(exc + 1, pe + 1)
            work_cost = n_u * pe
        if Fraction(r_num, r_den) != exp_frac or not _approx_eq(att_min, exp_att):
            raise StatisticsError(f"{label}: p_value_rational or attainable_min_p inconsistent")
        if not _approx_eq(pv, _fraction_to_finite_float(exp_frac), rel_tol=1e-12):
            raise StatisticsError(f"{label}.p_value disagrees with p_value_rational")
        _check_token_list(
            obj["warnings"], f"{label}.warnings", max_items=16, allowed=_METHOD_WARNING_CODES
        )
        return status, None, pv, (r_num, r_den), work_cost
    raise StatisticsError(f"{label}: unsupported contrast method")


def _validate_contrast_entry(
    raw: Json,
    idx: int,
    *,
    global_warrant: str,
    res_seed: int,
    res_conf: float,
    res_iter: int,
) -> tuple[
    str,
    dict[str, tuple[str, str | None, float | None, tuple[int, int] | None]],
    int,
]:
    label = f"analysis.contrasts[{idx}]"
    c_obj = as_object(raw)
    _check_fields(
        c_obj,
        {
            "contrast_alias",
            "contrast_digest",
            "arm_a_alias",
            "arm_b_alias",
            "strategy_a",
            "strategy_b",
            "metric",
            "unit",
            "direction",
            "population",
            "unit_policy",
            "unit_weighting_method",
            "reconciliation",
            "comparability_manifest",
            "unit_summary",
            "marginal_arm_a",
            "marginal_arm_b",
            "matched_arm_a",
            "matched_arm_b",
            "paired_effect",
            "binary_sensitivity_bounds",
            "practical_threshold_evaluation",
            "eligibility",
            "methods",
        },
        label=label,
    )
    c_alias = _check_alias(c_obj["contrast_alias"], f"{label}.contrast_alias", prefix="cnt")
    _check_hex64(c_obj["contrast_digest"], f"{label}.contrast_digest")
    arm_a_al = _check_alias(c_obj["arm_a_alias"], f"{label}.arm_a_alias", prefix="arm")
    arm_b_al = _check_alias(c_obj["arm_b_alias"], f"{label}.arm_b_alias", prefix="arm")
    if arm_a_al == arm_b_al:
        raise StatisticsError(f"{label}: arm_a_alias and arm_b_alias must differ")
    _check_token(c_obj["strategy_a"], f"{label}.strategy_a", allowed=_STRATEGY_IDS)
    _check_token(c_obj["strategy_b"], f"{label}.strategy_b", allowed=_STRATEGY_IDS)
    metric = _check_token(c_obj["metric"], f"{label}.metric")
    if metric not in METRIC_REGISTRY:
        raise StatisticsError(f"{label}: unknown metric")
    m_def = METRIC_REGISTRY[metric]
    if c_obj["unit"] != m_def.unit or c_obj["direction"] != m_def.direction:
        raise StatisticsError(f"{label}: metric unit/direction mismatch")
    pop = as_string(c_obj["population"])
    if pop not in _POPULATIONS:
        raise StatisticsError(f"{label}: invalid population")
    if c_obj["unit_policy"] not in _UNIT_POLICIES:
        raise StatisticsError(f"{label}: invalid unit_policy")
    if c_obj["unit_weighting_method"] != UNIT_WEIGHTING_METHOD:
        raise StatisticsError(f"{label}: invalid unit_weighting_method")

    cm = as_object(c_obj["comparability_manifest"])
    _check_fields(
        cm,
        {
            "comparable_for_inference",
            "allowed_interventions",
            "observed_differences",
            "blockers",
            "origins_arm_a",
            "origins_arm_b",
            "currencies_arm_a",
            "currencies_arm_b",
            "ranking_cutoffs_a",
            "ranking_cutoffs_b",
        },
        label=f"{label}.comparability_manifest",
    )
    comp_ok = _check_bool(cm["comparable_for_inference"], f"{label}.comparable_for_inference")
    _check_token_list(
        cm["allowed_interventions"],
        f"{label}.allowed_interventions",
        max_items=32,
        allowed=_ALLOWED_INTERVENTIONS,
        unique=True,
    )
    _check_token_list(
        cm["observed_differences"],
        f"{label}.observed_differences",
        max_items=32,
        allowed=_OBSERVED_DIFF_CODES,
        unique=True,
    )
    raw_blockers = as_array(cm["blockers"])
    if len(raw_blockers) > 64:
        raise StatisticsError(f"{label}.blockers exceeds maximum count")
    blockers = [
        _check_blocker_or_reason(b, f"{label}.blockers[{b_i}]", allowed_exact=_BLOCKER_EXACT_CODES)
        for b_i, b in enumerate(raw_blockers)
    ]
    if len(set(blockers)) != len(blockers):
        raise StatisticsError(f"{label}.blockers contains duplicate codes")
    orig_a = _check_token_list(
        cm["origins_arm_a"],
        f"{label}.origins_arm_a",
        max_items=32,
        allowed=_MEASUREMENT_ORIGINS,
        unique=True,
    )
    orig_b = _check_token_list(
        cm["origins_arm_b"],
        f"{label}.origins_arm_b",
        max_items=32,
        allowed=_MEASUREMENT_ORIGINS,
        unique=True,
    )
    cur_a = _check_token_list(
        cm["currencies_arm_a"],
        f"{label}.currencies_arm_a",
        max_items=16,
        unique=True,
        pattern=_CURRENCY_RE,
    )
    cur_b = _check_token_list(
        cm["currencies_arm_b"],
        f"{label}.currencies_arm_b",
        max_items=16,
        unique=True,
        pattern=_CURRENCY_RE,
    )
    cutoffs_parsed: dict[str, list[int]] = {}
    for rk_k in ("ranking_cutoffs_a", "ranking_cutoffs_b"):
        rk_vals = as_array(cm[rk_k])
        if len(rk_vals) > 32:
            raise StatisticsError(f"{label}.{rk_k} exceeds maximum items")
        parsed_ks = [
            _check_int_range(rk_v, f"{label}.{rk_k}[{rk_i}]", lo=1, hi=_MAX_CUTOFF_K)
            for rk_i, rk_v in enumerate(rk_vals)
        ]
        if len(set(parsed_ks)) != len(parsed_ks):
            raise StatisticsError(f"{label}.{rk_k} contains duplicate values")
        cutoffs_parsed[rk_k] = parsed_ks
    if comp_ok != (len(blockers) == 0):
        raise StatisticsError(
            f"{label}.comparability_manifest: comparable_for_inference contradicts blockers"
        )
    chk_orig_a = (
        set(orig_a) - {"operational_composite"} if metric == "scheduled_success" else set(orig_a)
    )
    chk_orig_b = (
        set(orig_b) - {"operational_composite"} if metric == "scheduled_success" else set(orig_b)
    )
    if (
        len(chk_orig_a) > 1
        or len(chk_orig_b) > 1
        or (chk_orig_a and chk_orig_b and chk_orig_a != chk_orig_b)
    ) and "mixed_measurement_origins" not in blockers:
        raise StatisticsError(f"{label}: mixed origins require mixed_measurement_origins blocker")
    if (
        len(cur_a) > 1 or len(cur_b) > 1 or (cur_a and cur_b and set(cur_a) != set(cur_b))
    ) and "mixed_currencies" not in blockers:
        raise StatisticsError(f"{label}: mixed currencies require mixed_currencies blocker")
    rk_a = cutoffs_parsed["ranking_cutoffs_a"]
    rk_b = cutoffs_parsed["ranking_cutoffs_b"]
    if (
        len(rk_a) > 1 or len(rk_b) > 1 or (rk_a and rk_b and set(rk_a) != set(rk_b))
    ) and "incompatible_ranking_cutoffs" not in blockers:
        raise StatisticsError(
            f"{label}: mismatched ranking cutoffs require incompatible_ranking_cutoffs blocker"
        )
    pair_incompat = metric == "cost_per_success" or any(
        b in _PAIR_INCOMPATIBLE_BLOCKERS for b in blockers
    )

    rec = as_object(c_obj["reconciliation"])
    _check_fields(
        rec,
        {
            "blocks_matched",
            "arm_a",
            "arm_b",
            "pair_classifications",
            "pair_exclusion_reasons_a",
            "pair_exclusion_reasons_b",
            "scheduled_success_bounds_arm_a",
            "scheduled_success_bounds_arm_b",
        },
        label=f"{label}.reconciliation",
    )
    _check_int_range(
        rec["blocks_matched"], f"{label}.reconciliation.blocks_matched", lo=1, hi=MAX_SOURCES
    )
    rec_a = _validate_arm_reconciliation(rec["arm_a"], f"{label}.reconciliation.arm_a")
    rec_b = _validate_arm_reconciliation(rec["arm_b"], f"{label}.reconciliation.arm_b")
    pc = as_object(rec["pair_classifications"])
    _check_fields(
        pc, {"both_eligible", "a_only", "b_only", "neither"}, label=f"{label}.pair_classifications"
    )
    both_el = _check_nonneg_int(pc["both_eligible"], f"{label}.pair_classifications.both_eligible")
    a_only_c = _check_nonneg_int(pc["a_only"], f"{label}.pair_classifications.a_only")
    b_only_c = _check_nonneg_int(pc["b_only"], f"{label}.pair_classifications.b_only")
    neither_c = _check_nonneg_int(pc["neither"], f"{label}.pair_classifications.neither")
    sched_a_n = int(as_number(rec_a["scheduled_slots"]))
    sched_b_n = int(as_number(rec_b["scheduled_slots"]))
    app_a_n = int(as_number(rec_a["applicable_slots"]))
    app_b_n = int(as_number(rec_b["applicable_slots"]))
    known_a_n = int(as_number(rec_a["metric_known_count"]))
    known_b_n = int(as_number(rec_b["metric_known_count"]))
    total_cls = both_el + a_only_c + b_only_c + neither_c
    if sched_a_n != sched_b_n:
        if both_el != 0 or total_cls != (sched_a_n + sched_b_n):
            raise StatisticsError(f"{label}: unpaired pair_classifications population mismatch")
    else:
        if total_cls not in (sched_a_n, sched_a_n + sched_b_n):
            raise StatisticsError(f"{label}: pair_classifications sum mismatches scheduled_slots")
        if total_cls == (sched_a_n + sched_b_n) and (both_el != 0 or not pair_incompat):
            raise StatisticsError(
                f"{label}: split pair classification requires unpaired incompatibility"
            )
    if both_el + a_only_c > known_a_n or both_el + b_only_c > known_b_n:
        raise StatisticsError(f"{label}: pair_classifications exceed known metric counts")
    max_sched = max(sched_a_n, sched_b_n)
    expected_pair_sums = {
        "pair_exclusion_reasons_a": b_only_c + neither_c,
        "pair_exclusion_reasons_b": a_only_c + neither_c,
    }
    for side_r, expected_r_sum in expected_pair_sums.items():
        r_obj = as_object(rec[side_r])
        if len(r_obj) > 64:
            raise StatisticsError(f"{label}.{side_r} exceeds maximum entries")
        r_sum = 0
        for rk, rv in r_obj.items():
            _check_token(rk, f"{label}.{side_r} key", allowed=_PAIR_EXCLUSION_REASON_CODES)
            r_sum += _check_int_range(rv, f"{label}.{side_r} value", lo=1, hi=max_sched)
        if r_sum != expected_r_sum:
            raise StatisticsError(f"{label}.{side_r}: sum mismatches pair_classifications")

    expect_sched_bounds = metric == "scheduled_success" and not pair_incompat
    for sb_k, rec_side in (
        ("scheduled_success_bounds_arm_a", rec_a),
        ("scheduled_success_bounds_arm_b", rec_b),
    ):
        sb_val = rec[sb_k]
        if not expect_sched_bounds:
            if sb_val is not None:
                raise StatisticsError(f"{label}.{sb_k}: unexpected scheduled_success_bounds")
            continue
        if sb_val is None:
            raise StatisticsError(f"{label}.{sb_k}: missing scheduled_success_bounds")
        sb_obj = as_object(sb_val)
        _check_fields(
            sb_obj,
            {"known_successes", "unknown_completed", "scheduled", "lower", "upper"},
            label=f"{label}.{sb_k}",
        )
        ks = _check_nonneg_int(sb_obj["known_successes"], f"{label}.{sb_k}.known_successes")
        uk = _check_nonneg_int(sb_obj["unknown_completed"], f"{label}.{sb_k}.unknown_completed")
        sc = _check_nonneg_int(sb_obj["scheduled"], f"{label}.{sb_k}.scheduled")
        lo = _require_finite_num(sb_obj["lower"], f"{label}.{sb_k}.lower")
        hi = _require_finite_num(sb_obj["upper"], f"{label}.{sb_k}.upper")
        side_known = int(as_number(rec_side["metric_known_count"]))
        side_sched = int(as_number(rec_side["scheduled_slots"]))
        if sc <= 0 or sc != side_sched or ks > side_known or uk > (sc - side_known) or ks + uk > sc:
            raise StatisticsError(f"{label}.{sb_k}: inconsistent scheduled success counts")
        if (
            not (0.0 <= lo <= hi <= 1.0)
            or not _approx_eq(lo, ks / sc, scale=1.0, rel_tol=1e-12)
            or not _approx_eq(hi, (ks + uk) / sc, scale=1.0, rel_tol=1e-12)
        ):
            raise StatisticsError(f"{label}.{sb_k}: bounds disagree with counts")

    us = as_object(c_obj["unit_summary"])
    _check_fields(
        us,
        {
            "raw_pairs",
            "questions",
            "independent_units_n",
            "pairs_per_question_min",
            "pairs_per_question_max",
            "questions_per_cluster_min",
            "questions_per_cluster_max",
            "unit_weighted_mean_delta",
            "question_weighted_descriptive_delta",
            "raw_pair_distribution",
            "unit_delta_distribution",
        },
        label=f"{label}.unit_summary",
    )
    raw_p = _check_nonneg_int(us["raw_pairs"], f"{label}.unit_summary.raw_pairs")
    q_cnt = _check_nonneg_int(us["questions"], f"{label}.unit_summary.questions")
    u_cnt = _check_nonneg_int(
        us["independent_units_n"], f"{label}.unit_summary.independent_units_n"
    )
    pq_min = _check_nonneg_int(
        us["pairs_per_question_min"], f"{label}.unit_summary.pairs_per_question_min"
    )
    pq_max = _check_nonneg_int(
        us["pairs_per_question_max"], f"{label}.unit_summary.pairs_per_question_max"
    )
    qc_min = _check_nonneg_int(
        us["questions_per_cluster_min"], f"{label}.unit_summary.questions_per_cluster_min"
    )
    qc_max = _check_nonneg_int(
        us["questions_per_cluster_max"], f"{label}.unit_summary.questions_per_cluster_max"
    )
    u_delta = _check_opt_finite(
        us["unit_weighted_mean_delta"], f"{label}.unit_summary.unit_weighted_mean_delta"
    )
    q_delta = _check_opt_finite(
        us["question_weighted_descriptive_delta"],
        f"{label}.unit_summary.question_weighted_descriptive_delta",
    )
    if raw_p != both_el:
        raise StatisticsError(
            f"{label}: unit_summary.raw_pairs != pair_classifications.both_eligible"
        )
    if pair_incompat and (raw_p != 0 or u_delta is not None or q_delta is not None):
        raise StatisticsError(
            f"{label}: incompatible pair blocker cannot yield pooled paired effect"
        )
    if raw_p == 0:
        if (
            q_cnt != 0
            or u_cnt != 0
            or pq_min != 0
            or pq_max != 0
            or qc_min != 0
            or qc_max != 0
            or u_delta is not None
            or q_delta is not None
        ):
            raise StatisticsError(f"{label}: empty paired support cannot contain units or delta")
    elif not (
        1 <= u_cnt <= q_cnt <= raw_p
        and 1 <= pq_min <= pq_max
        and pq_min * q_cnt <= raw_p <= pq_max * q_cnt
        and 1 <= qc_min <= qc_max
        and qc_min * u_cnt <= q_cnt <= qc_max * u_cnt
    ):
        raise StatisticsError(f"{label}: inconsistent unit hierarchy counts")

    is_cps = metric == "cost_per_success"
    obs_kind = (
        "any"
        if is_cps
        else (
            "binary" if m_def.is_binary else ("unit_interval" if m_def.is_proportion else "nonneg")
        )
    )
    pair_delta_kind = (
        "signed_binary_delta"
        if m_def.is_binary
        else ("signed_unit" if m_def.is_proportion else "any")
    )
    unit_delta_kind = "signed_unit" if (m_def.is_binary or m_def.is_proportion) else "any"

    r_dist = _validate_dist_block(
        us["raw_pair_distribution"],
        f"{label}.unit_summary.raw_pair_distribution",
        value_kind=pair_delta_kind,
    )
    u_dist = _validate_dist_block(
        us["unit_delta_distribution"],
        f"{label}.unit_summary.unit_delta_distribution",
        value_kind=unit_delta_kind,
    )
    if r_dist["n"] != raw_p or u_dist["n"] != u_cnt:
        raise StatisticsError(f"{label}: unit_summary distribution counts mismatch")

    u_min_v: float | None = None
    u_max_v: float | None = None
    if raw_p > 0:
        r_min = float(as_number(r_dist["min"]))
        r_max = float(as_number(r_dist["max"]))
        r_mean = float(as_number(r_dist["mean"]))
        scale_r = max(abs(r_min), abs(r_max))
        u_min_v = float(as_number(u_dist["min"]))
        u_max_v = float(as_number(u_dist["max"]))
        u_mean_v = float(as_number(u_dist["mean"]))
        if u_delta is None or q_delta is None:
            raise StatisticsError(f"{label}: populated unit_summary missing delta")
        if not _approx_eq(u_delta, u_mean_v, scale=max(abs(u_min_v), abs(u_max_v))):
            raise StatisticsError(
                f"{label}: unit_weighted_mean_delta disagrees with unit_delta_distribution"
            )
        if not (
            _approx_le(r_min, q_delta, scale=scale_r) and _approx_le(q_delta, r_max, scale=scale_r)
        ):
            raise StatisticsError(f"{label}: question delta outside raw pair [min, max] support")
        if not (
            _approx_le(r_min, u_min_v, scale=scale_r) and _approx_le(u_max_v, r_max, scale=scale_r)
        ):
            raise StatisticsError(f"{label}: unit delta support exceeds raw pair support")
        if u_cnt == q_cnt and (
            qc_min != 1 or qc_max != 1 or not _approx_eq(u_delta, q_delta, scale=scale_r)
        ):
            raise StatisticsError(f"{label}: single-question units must match question delta")
        if q_cnt == raw_p and (
            pq_min != 1 or pq_max != 1 or not _approx_eq(q_delta, r_mean, scale=scale_r)
        ):
            raise StatisticsError(f"{label}: single-pair questions must match raw pair mean")
        if u_cnt == raw_p:
            for d_k in ("min", "max", "mean", "median", "q1", "q3", "iqr", "p05", "p95", "sd"):
                rv_d = r_dist[d_k]
                uv_d = u_dist[d_k]
                if (rv_d is None) != (uv_d is None):
                    raise StatisticsError(
                        f"{label}: identical raw/unit distributions disagree on sd"
                    )
                if rv_d is not None and uv_d is not None:
                    if not _approx_eq(
                        float(as_number(uv_d)), float(as_number(rv_d)), scale=scale_r
                    ):
                        raise StatisticsError(
                            f"{label}: 1:1 unit_delta_distribution disagrees with raw_pair"
                        )

    m_a = _validate_dist_block(
        c_obj["marginal_arm_a"],
        f"{label}.marginal_arm_a",
        expect_cost_ratio=is_cps,
        value_kind=obs_kind,
        expected_population=pop,
    )
    m_b = _validate_dist_block(
        c_obj["marginal_arm_b"],
        f"{label}.marginal_arm_b",
        expect_cost_ratio=is_cps,
        value_kind=obs_kind,
        expected_population=pop,
    )
    if m_a["n"] != rec_a["metric_known_count"] or m_b["n"] != rec_b["metric_known_count"]:
        raise StatisticsError(f"{label}: marginal count != metric_known_count")
    ma_match = _validate_dist_block(
        c_obj["matched_arm_a"], f"{label}.matched_arm_a", value_kind=obs_kind
    )
    mb_match = _validate_dist_block(
        c_obj["matched_arm_b"], f"{label}.matched_arm_b", value_kind=obs_kind
    )
    if ma_match["n"] != raw_p or mb_match["n"] != raw_p:
        raise StatisticsError(f"{label}: matched distribution count != raw_pairs")

    pe = as_object(c_obj["paired_effect"])
    _check_fields(
        pe,
        {
            "state",
            "reason",
            "n_pairs",
            "mean_a",
            "mean_b",
            "mean_delta_b_minus_a",
            "median_delta_b_minus_a",
            "percentage_points_b_minus_a",
            "relative_difference",
            "paired_dz",
            "favoring",
            "binary_table",
        },
        label=f"{label}.paired_effect",
    )
    pe_state = _check_token(
        pe["state"], f"{label}.paired_effect.state", allowed=frozenset({"known", "unavailable"})
    )
    pe_n = _check_nonneg_int(pe["n_pairs"], f"{label}.paired_effect.n_pairs")
    if pe_n != raw_p:
        raise StatisticsError(f"{label}: paired_effect.n_pairs != raw_pairs")
    if pe["favoring"] not in ("none", "arm_a", "arm_b", "tie"):
        raise StatisticsError(f"{label}: invalid paired_effect.favoring")
    pe_ma = _check_opt_finite(pe["mean_a"], f"{label}.paired_effect.mean_a")
    pe_mb = _check_opt_finite(pe["mean_b"], f"{label}.paired_effect.mean_b")
    pe_md = _check_opt_finite(
        pe["mean_delta_b_minus_a"], f"{label}.paired_effect.mean_delta_b_minus_a"
    )
    pe_med = _check_opt_finite(
        pe["median_delta_b_minus_a"], f"{label}.paired_effect.median_delta_b_minus_a"
    )
    pe_pp = _check_opt_finite(
        pe["percentage_points_b_minus_a"], f"{label}.paired_effect.percentage_points_b_minus_a"
    )
    pe_rel = _check_opt_finite(
        pe["relative_difference"], f"{label}.paired_effect.relative_difference"
    )
    pe_dz = _check_opt_finite(pe["paired_dz"], f"{label}.paired_effect.paired_dz")

    bt_counts: tuple[int, int, int, int] | None = None
    if raw_p == 0:
        if (
            pe_state != "unavailable"
            or pe["reason"] != "empty_paired_support"
            or pe["favoring"] != "none"
            or pe["binary_table"] is not None
            or any(v is not None for v in (pe_ma, pe_mb, pe_md, pe_med, pe_pp, pe_rel, pe_dz))
        ):
            raise StatisticsError(
                f"{label}: empty paired_effect must be unavailable with null stats"
            )
    else:
        if pe_state != "known" or pe["reason"] is not None:
            raise StatisticsError(f"{label}: non-empty paired_effect must be known")
        if pe_ma is None or pe_mb is None or pe_md is None or pe_med is None:
            raise StatisticsError(f"{label}: known paired_effect missing summary means/medians")
        scale_r = max(abs(float(as_number(r_dist["min"]))), abs(float(as_number(r_dist["max"]))))
        scale_a = max(
            abs(float(as_number(ma_match["min"]))), abs(float(as_number(ma_match["max"])))
        )
        scale_b = max(
            abs(float(as_number(mb_match["min"]))), abs(float(as_number(mb_match["max"])))
        )
        scale_ab = max(scale_a, scale_b, scale_r)
        if not _approx_eq(pe_ma, float(as_number(ma_match["mean"])), scale=scale_a):
            raise StatisticsError(
                f"{label}: paired_effect.mean_a disagrees with matched_arm_a.mean"
            )
        if not _approx_eq(pe_mb, float(as_number(mb_match["mean"])), scale=scale_b):
            raise StatisticsError(
                f"{label}: paired_effect.mean_b disagrees with matched_arm_b.mean"
            )
        if not _approx_eq(pe_md, float(as_number(r_dist["mean"])), scale=scale_r):
            raise StatisticsError(
                f"{label}: paired_effect.mean_delta disagrees with raw_pair_distribution.mean"
            )
        if math.isfinite(pe_mb - pe_ma) and not _approx_eq(
            pe_md, pe_mb - pe_ma, scale=max(1.0, scale_ab), rel_tol=1e-10
        ):
            raise StatisticsError(
                f"{label}: paired_effect.mean_delta disagrees with mean_b - mean_a"
            )
        if not _approx_eq(pe_med, float(as_number(r_dist["median"])), scale=scale_r):
            raise StatisticsError(
                f"{label}: paired_effect.median_delta disagrees with raw_pair_distribution.median"
            )
        if m_def.is_proportion:
            if pe_pp is None or not _approx_eq(pe_pp, pe_md * 100.0, scale=100.0):
                raise StatisticsError(
                    f"{label}: proportion percentage_points disagrees with mean_delta"
                )
        elif pe_pp is not None:
            raise StatisticsError(
                f"{label}: non-proportion paired_effect cannot set percentage_points"
            )
        if not m_def.is_ratio_scale:
            if pe_rel is not None:
                raise StatisticsError(f"{label}: non-ratio metric cannot set relative_difference")
        else:
            if pe_ma <= 0.0:
                if pe_rel is not None:
                    raise StatisticsError(
                        f"{label}: non-positive mean_a cannot yield relative_difference"
                    )
            elif math.isfinite((pe_mb - pe_ma) / pe_ma):
                if pe_rel is None or not _approx_eq(
                    pe_rel, (pe_mb - pe_ma) / pe_ma, scale=max(1.0, abs(pe_rel))
                ):
                    raise StatisticsError(
                        f"{label}: relative_difference disagrees with (mean_b-mean_a)/mean_a"
                    )
        exp_fav = (
            "tie"
            if pe_md == 0.0
            else (
                "arm_b"
                if (
                    (pe_md > 0.0 and m_def.direction == "higher_better")
                    or (pe_md < 0.0 and m_def.direction == "lower_better")
                )
                else "arm_a"
            )
        )
        if pe["favoring"] != exp_fav:
            raise StatisticsError(
                f"{label}: paired_effect.favoring disagrees with mean_delta/direction"
            )
        if pe_dz is not None:
            u_sd_raw = u_dist["sd"]
            if (
                m_def.is_binary
                or u_cnt < 2
                or u_delta is None
                or u_sd_raw is None
                or float(as_number(u_sd_raw)) <= 0.0
            ):
                raise StatisticsError(f"{label}: invalid paired_dz for unit distribution")
            u_sd_f = float(as_number(u_sd_raw))
            if not math.isfinite(u_delta / u_sd_f) or not _approx_eq(
                pe_dz, u_delta / u_sd_f, scale=1.0
            ):
                raise StatisticsError(f"{label}: paired_dz disagrees with unit mean / unit sd")
        if m_def.is_binary:
            if not (
                0.0 <= pe_ma <= 1.0
                and 0.0 <= pe_mb <= 1.0
                and -1.0 <= pe_md <= 1.0
                and -1.0 <= pe_med <= 1.0
                and pe_pp is not None
                and -100.0 <= pe_pp <= 100.0
                and pe_dz is None
            ):
                raise StatisticsError(f"{label}: binary paired_effect stats out of domain")
            if pe["binary_table"] is None:
                raise StatisticsError(f"{label}: binary paired_effect missing binary_table")
        elif pe["binary_table"] is not None:
            raise StatisticsError(f"{label}: non-binary metric cannot carry binary_table")

    if pe["binary_table"] is not None:
        bt = as_object(pe["binary_table"])
        _check_fields(
            bt,
            {
                "both_success",
                "a_only",
                "b_only",
                "neither",
                "discordant",
                "risk_difference_b_minus_a",
            },
            label=f"{label}.paired_effect.binary_table",
        )
        bs = _check_nonneg_int(bt["both_success"], f"{label}.bt.both_success")
        ao = _check_nonneg_int(bt["a_only"], f"{label}.bt.a_only")
        bo = _check_nonneg_int(bt["b_only"], f"{label}.bt.b_only")
        ne = _check_nonneg_int(bt["neither"], f"{label}.bt.neither")
        disc = _check_nonneg_int(bt["discordant"], f"{label}.bt.discordant")
        rd_bt = _require_finite_num(
            bt["risk_difference_b_minus_a"], f"{label}.bt.risk_difference_b_minus_a"
        )
        assert pe_ma is not None and pe_mb is not None and pe_md is not None
        exp_ma = (bs + ao) / raw_p
        exp_mb = (bs + bo) / raw_p
        exp_md = (bo - ao) / raw_p
        exp_rmin = -1.0 if ao > 0 else (0.0 if (bs + ne) > 0 else 1.0)
        exp_rmax = 1.0 if bo > 0 else (0.0 if (bs + ne) > 0 else -1.0)
        if (
            bs + ao + bo + ne != raw_p
            or disc != ao + bo
            or not (-1.0 <= rd_bt <= 1.0)
            or not _approx_eq(rd_bt, exp_md, scale=1.0, rel_tol=1e-12)
            or not _approx_eq(pe_ma, exp_ma, scale=1.0, rel_tol=1e-12)
            or not _approx_eq(pe_mb, exp_mb, scale=1.0, rel_tol=1e-12)
            or not _approx_eq(pe_md, exp_md, scale=1.0, rel_tol=1e-12)
            or float(as_number(r_dist["min"])) != exp_rmin
            or float(as_number(r_dist["max"])) != exp_rmax
        ):
            raise StatisticsError(f"{label}: paired_effect disagrees with binary_table")
        bt_counts = (bs, ao, bo, ne)

    expect_bs = m_def.is_binary and not pair_incompat
    bs_raw = c_obj["binary_sensitivity_bounds"]
    if not expect_bs:
        if bs_raw is not None:
            raise StatisticsError(f"{label}: unexpected binary_sensitivity_bounds")
    else:
        if bs_raw is None:
            raise StatisticsError(f"{label}: missing binary_sensitivity_bounds")
        bs_obj = as_object(bs_raw)
        _check_fields(
            bs_obj,
            {
                "state",
                "reason",
                "kind",
                "scheduled_applicable_pairs",
                "unknown_a_count",
                "unknown_b_count",
                "arm_a_lower",
                "arm_a_upper",
                "arm_b_lower",
                "arm_b_upper",
                "delta_b_minus_a_lower",
                "delta_b_minus_a_upper",
            },
            label=f"{label}.binary_sensitivity_bounds",
        )
        if bs_obj["kind"] != "identification_sensitivity_bounds_not_ci" or bs_obj["state"] not in (
            "known",
            "unavailable",
        ):
            raise StatisticsError(f"{label}: invalid binary_sensitivity_bounds metadata")
        sap = _check_nonneg_int(bs_obj["scheduled_applicable_pairs"], f"{label}.bs.sap")
        ua = _check_nonneg_int(bs_obj["unknown_a_count"], f"{label}.bs.unknown_a_count")
        ub = _check_nonneg_int(bs_obj["unknown_b_count"], f"{label}.bs.unknown_b_count")
        if (
            ua > sap
            or ub > sap
            or sap > min(app_a_n, app_b_n)
            or (sap - ua) < raw_p
            or (sap - ub) < raw_p
            or (sap - ua) > known_a_n
            or (sap - ub) > known_b_n
            or (sap - ua - ub) > raw_p
        ):
            raise StatisticsError(
                f"{label}: binary sensitivity counts inconsistent with reconciliation"
            )
        alo = _check_opt_finite(bs_obj["arm_a_lower"], f"{label}.bs.a_lo")
        ahi = _check_opt_finite(bs_obj["arm_a_upper"], f"{label}.bs.a_hi")
        blo = _check_opt_finite(bs_obj["arm_b_lower"], f"{label}.bs.b_lo")
        bhi = _check_opt_finite(bs_obj["arm_b_upper"], f"{label}.bs.b_hi")
        dlo = _check_opt_finite(bs_obj["delta_b_minus_a_lower"], f"{label}.bs.d_lo")
        dhi = _check_opt_finite(bs_obj["delta_b_minus_a_upper"], f"{label}.bs.d_hi")
        if sap == 0:
            if (
                bs_obj["state"] != "unavailable"
                or bs_obj["reason"] != "no_scheduled_applicable_pairs"
                or any(v is not None for v in (alo, ahi, blo, bhi, dlo, dhi))
            ):
                raise StatisticsError(f"{label}: empty sensitivity bounds must be unavailable")
        else:
            if (
                bs_obj["state"] != "known"
                or bs_obj["reason"] is not None
                or any(v is None for v in (alo, ahi, blo, bhi, dlo, dhi))
            ):
                raise StatisticsError(f"{label}: populated sensitivity bounds incomplete")
            assert alo is not None and ahi is not None and blo is not None
            assert bhi is not None and dlo is not None and dhi is not None
            if (
                not (
                    0.0 <= alo <= ahi <= 1.0
                    and 0.0 <= blo <= bhi <= 1.0
                    and -1.0 <= dlo <= dhi <= 1.0
                )
                or not _approx_eq(ahi - alo, ua / sap, scale=1.0, rel_tol=1e-12)
                or not _approx_eq(bhi - blo, ub / sap, scale=1.0, rel_tol=1e-12)
                or not _approx_eq(dlo, blo - ahi, scale=1.0, rel_tol=1e-12)
                or not _approx_eq(dhi, bhi - alo, scale=1.0, rel_tol=1e-12)
                or not _approx_eq(alo, round(alo * sap) / sap, scale=1.0, rel_tol=1e-12)
                or not _approx_eq(blo, round(blo * sap) / sap, scale=1.0, rel_tol=1e-12)
            ):
                raise StatisticsError(f"{label}: binary sensitivity bounds violate identities")

    if c_obj["practical_threshold_evaluation"] is not None:
        pt = as_object(c_obj["practical_threshold_evaluation"])
        _check_fields(
            pt,
            {"threshold_native_units", "direction", "observed_unit_mean_delta", "meets_threshold"},
            label=f"{label}.practical_threshold_evaluation",
        )
        thr_val = _require_finite_num(pt["threshold_native_units"], f"{label}.pt.threshold")
        if pt["direction"] != m_def.direction:
            raise StatisticsError(f"{label}.pt.direction mismatch")
        obs_pt = _check_opt_finite(pt["observed_unit_mean_delta"], f"{label}.pt.observed")
        if obs_pt != u_delta:
            raise StatisticsError(f"{label}.pt.observed_unit_mean_delta mismatch")
        if obs_pt is None:
            if pt["meets_threshold"] is not None:
                raise StatisticsError(f"{label}.pt.meets_threshold must be null")
        else:
            meets = _check_bool(pt["meets_threshold"], f"{label}.pt.meets_threshold")
            exp_meets = (
                obs_pt >= thr_val if m_def.direction == "higher_better" else -obs_pt >= thr_val
            )
            if meets != exp_meets:
                raise StatisticsError(f"{label}.pt.meets_threshold disagrees with threshold")

    elig = as_object(c_obj["eligibility"])
    _check_fields(
        elig,
        {"technical_eligible", "scientific_warrant", "overall_inference_eligible", "reasons"},
        label=f"{label}.eligibility",
    )
    tech_el = _check_bool(elig["technical_eligible"], f"{label}.eligibility.technical_eligible")
    c_warrant = as_string(elig["scientific_warrant"])
    if c_warrant not in ("descriptive_only", "conditional_inference"):
        raise StatisticsError(f"{label}.eligibility.scientific_warrant invalid")
    overall_el = _check_bool(
        elig["overall_inference_eligible"], f"{label}.eligibility.overall_inference_eligible"
    )
    if overall_el != (tech_el and c_warrant == "conditional_inference"):
        raise StatisticsError(f"{label}.eligibility: overall_inference_eligible inconsistent")
    if global_warrant == "descriptive_only" and overall_el:
        raise StatisticsError("analysis: descriptive_only design cannot hold eligible contrast")
    if (not comp_ok or not m_def.supports_inference or u_cnt <= 1) and overall_el:
        raise StatisticsError(
            f"{label}: ineligible condition contradicts overall_inference_eligible"
        )
    raw_elig_reasons = as_array(elig["reasons"])
    if len(raw_elig_reasons) > 64:
        raise StatisticsError(f"{label}.eligibility.reasons exceeds limit")
    elig_reasons = [
        _check_blocker_or_reason(
            r, f"{label}.eligibility.reasons[{r_i}]", allowed_exact=_ELIGIBILITY_REASON_CODES
        )
        for r_i, r in enumerate(raw_elig_reasons)
    ]
    if len(set(elig_reasons)) != len(elig_reasons):
        raise StatisticsError(f"{label}.eligibility.reasons contains duplicates")
    if not overall_el and not elig_reasons:
        raise StatisticsError(f"{label}: ineligible contrast must report reasons")
    if overall_el and elig_reasons:
        raise StatisticsError(f"{label}: eligible contrast cannot carry blocker reasons")

    single_obs_per_unit = raw_p > 0 and u_cnt == raw_p and pq_max == 1 and qc_max == 1
    methods = as_object(c_obj["methods"])
    if not methods or len(methods) > len(_CONTRAST_METHODS):
        raise StatisticsError(f"{label}.methods invalid cardinality")
    method_outcomes: dict[str, tuple[str, str | None, float | None, tuple[int, int] | None]] = {}
    contrast_work = 0
    for m_id, m_raw in methods.items():
        if m_id not in _CONTRAST_METHODS:
            raise StatisticsError(f"{label}: unknown method key")
        m_st, m_rsn, m_pv, m_rat, m_work = _validate_method_entry(
            m_id,
            m_raw,
            f"{label}.methods[{m_id}]",
            overall_eligible=overall_el,
            raw_pairs_n=raw_p,
            units_n=u_cnt,
            unit_mean_delta=u_delta,
            unit_delta_min=u_min_v,
            unit_delta_max=u_max_v,
            is_binary=m_def.is_binary,
            single_obs_per_unit=single_obs_per_unit,
            binary_table_counts=bt_counts,
            res_seed=res_seed,
            res_conf=res_conf,
            res_iter=res_iter,
        )
        method_outcomes[m_id] = (m_st, m_rsn, m_pv, m_rat)
        contrast_work += m_work
    return c_alias, method_outcomes, contrast_work


def _validate_family_entry(
    raw: Json,
    idx: int,
    *,
    contrast_method_outcomes: Mapping[
        str, Mapping[str, tuple[str, str | None, float | None, tuple[int, int] | None]]
    ],
    seen_family_aliases: set[str],
    seen_family_digests: set[str],
    seen_hyp_aliases: set[str],
    seen_hyp_digests: set[str],
) -> None:
    label = f"analysis.families[{idx}]"
    f_obj = as_object(raw)
    _check_fields(
        f_obj,
        {
            "method_id",
            "claim_mode",
            "alpha",
            "planned_m",
            "computed_m",
            "excluded_m",
            "hypotheses",
            "limitations",
            "family_alias",
            "family_digest",
            "predeclaration_evidence",
        },
        label=label,
    )
    if f_obj["method_id"] != HOLM_METHOD or f_obj["claim_mode"] not in _CLAIM_MODES:
        raise StatisticsError(f"{label}: invalid method_id or claim_mode")
    alpha = _require_finite_num(f_obj["alpha"], f"{label}.alpha")
    if not (0.0 < alpha < 1.0):
        raise StatisticsError(f"{label}.alpha out of (0, 1)")
    planned_m = _check_int_range(f_obj["planned_m"], f"{label}.planned_m", lo=1, hi=MAX_HYPOTHESES)
    computed_m = _check_nonneg_int(f_obj["computed_m"], f"{label}.computed_m")
    excluded_m = _check_nonneg_int(f_obj["excluded_m"], f"{label}.excluded_m")
    hyps = as_array(f_obj["hypotheses"])
    if planned_m != len(hyps) or computed_m + excluded_m != planned_m:
        raise StatisticsError(f"{label}: hypothesis count mismatch")
    f_dig = _check_hex64(f_obj["family_digest"], f"{label}.family_digest")
    f_alias = _check_alias(f_obj["family_alias"], f"{label}.family_alias", prefix="fam")
    if f_alias in seen_family_aliases or f_dig in seen_family_digests:
        raise StatisticsError(f"{label}: duplicate family_alias or family_digest")
    seen_family_aliases.add(f_alias)
    seen_family_digests.add(f_dig)
    _check_token_list(
        f_obj["limitations"], f"{label}.limitations", max_items=16, allowed=_FAMILY_LIMITATION_CODES
    )
    if f_obj["predeclaration_evidence"] is not None:
        pe_obj = as_object(f_obj["predeclaration_evidence"])
        _check_fields(
            pe_obj,
            {"protocol_digest", "declaration_note"},
            label=f"{label}.predeclaration_evidence",
        )
        _check_hex64(pe_obj["protocol_digest"], f"{label}.predeclaration_evidence.protocol_digest")
        if pe_obj["declaration_note"] != "user_declared_pre_outcome":
            raise StatisticsError(f"{label}.predeclaration_evidence.declaration_note invalid")
    elif f_obj["claim_mode"] == "predeclared":
        raise StatisticsError(f"{label}: predeclared claim_mode requires predeclaration_evidence")

    computed_rows: list[tuple[int, Fraction, Fraction, bool]] = []
    for h_idx, h_raw in enumerate(hyps):
        h_obj = as_object(h_raw)
        h_lbl = f"{label}.hypotheses[{h_idx}]"
        _check_fields(
            h_obj,
            {
                "hypothesis_alias",
                "hypothesis_digest",
                "contrast_id",
                "method_id",
                "status",
                "reason",
                "raw_p",
                "adjusted_p",
                "raw_p_rational",
                "adjusted_p_rational",
                "significant_at_alpha",
            },
            label=h_lbl,
        )
        h_alias = _check_alias(h_obj["hypothesis_alias"], f"{h_lbl}.hypothesis_alias", prefix="hyp")
        h_dig = _check_hex64(h_obj["hypothesis_digest"], f"{h_lbl}.hypothesis_digest")
        if h_alias in seen_hyp_aliases or h_dig in seen_hyp_digests:
            raise StatisticsError(f"{h_lbl}: duplicate hypothesis_alias or hypothesis_digest")
        seen_hyp_aliases.add(h_alias)
        seen_hyp_digests.add(h_dig)
        if len(seen_hyp_aliases) > MAX_HYPOTHESES:
            raise StatisticsError("analysis.families: total hypotheses exceed maximum")
        c_id = _check_alias(h_obj["contrast_id"], f"{h_lbl}.contrast_id", prefix="cnt")
        m_id = _check_token(h_obj["method_id"], f"{h_lbl}.method_id", allowed=_FAMILY_METHODS)
        if c_id not in contrast_method_outcomes or m_id not in contrast_method_outcomes[c_id]:
            raise StatisticsError(f"{h_lbl}: unknown contrast/method reference")
        m_st, m_rsn, m_pv, m_rat = contrast_method_outcomes[c_id][m_id]
        h_status = as_string(h_obj["status"])
        if h_status != m_st:
            raise StatisticsError(f"{h_lbl}: status disagrees with contrast method status")
        if h_status == "computed":
            if h_obj["reason"] is not None:
                raise StatisticsError(f"{h_lbl}: computed hypothesis cannot carry error reason")
            rp = _require_finite_num(h_obj["raw_p"], f"{h_lbl}.raw_p")
            ap = _require_finite_num(h_obj["adjusted_p"], f"{h_lbl}.adjusted_p")
            if not (0.0 <= rp <= 1.0 and 0.0 <= ap <= 1.0 and rp <= ap + 1e-12):
                raise StatisticsError(f"{h_lbl}: invalid Holm p-values")
            hr_num, hr_den = _check_rational_obj(
                h_obj["raw_p_rational"], f"{h_lbl}.raw_p_rational", probability=True
            )
            ha_num, ha_den = _check_rational_obj(
                h_obj["adjusted_p_rational"], f"{h_lbl}.adjusted_p_rational", probability=True
            )
            if m_rat is None or (hr_num, hr_den) != m_rat:
                raise StatisticsError(f"{h_lbl}: raw_p_rational disagrees with contrast method")
            if m_pv is None or not _approx_eq(rp, m_pv, rel_tol=1e-12):
                raise StatisticsError(f"{h_lbl}: raw_p disagrees with contrast method")
            adj_frac = Fraction(ha_num, ha_den)
            if not _approx_eq(ap, _fraction_to_finite_float(adj_frac), rel_tol=1e-12):
                raise StatisticsError(f"{h_lbl}: adjusted_p disagrees with adjusted_p_rational")
            sig = _check_bool(h_obj["significant_at_alpha"], f"{h_lbl}.significant_at_alpha")
            computed_rows.append((h_idx, Fraction(hr_num, hr_den), adj_frac, sig))
        else:
            h_rsn = _check_blocker_or_reason(
                h_obj["reason"], f"{h_lbl}.reason", allowed_exact=_METHOD_NOT_ELIGIBLE_REASON_CODES
            )
            if h_rsn != m_rsn:
                raise StatisticsError(f"{h_lbl}: reason disagrees with contrast method")
            if (
                h_obj["raw_p"] is not None
                or h_obj["adjusted_p"] is not None
                or h_obj["raw_p_rational"] is not None
                or h_obj["adjusted_p_rational"] is not None
                or h_obj["significant_at_alpha"] is not None
            ):
                raise StatisticsError(
                    f"{h_lbl}: non-computed hypothesis cannot hold p-values or rationals"
                )
    if len(computed_rows) != computed_m:
        raise StatisticsError(f"{label}: computed_m mismatch")

    alpha_frac = Fraction(str(alpha))
    computed_rows.sort(key=lambda item: (item[1], item[0]))
    running_max = Fraction(0, 1)
    for rank_idx, (h_idx, raw_f, adj_f, sig) in enumerate(computed_rows):
        candidate = min(Fraction(1, 1), (planned_m - rank_idx) * raw_f)
        running_max = max(running_max, candidate)
        expected_adj = min(Fraction(1, 1), running_max)
        if adj_f != expected_adj or sig != (expected_adj <= alpha_frac):
            raise StatisticsError(
                f"{label}.hypotheses[{h_idx}]: adjusted_p disagrees with Holm step-down"
            )


def _validate_breakeven_entry(raw: Json, idx: int, *, seen_pair_aliases: set[str]) -> None:
    label = f"analysis.break_even[{idx}]"
    obj = as_object(raw)
    status = as_string(obj.get("status"))
    p_al = _check_alias(obj.get("pair_alias"), f"{label}.pair_alias", prefix="brk")
    if p_al in seen_pair_aliases:
        raise StatisticsError(f"{label}: duplicate pair_alias")
    seen_pair_aliases.add(p_al)
    aa_al = _check_alias(obj.get("arm_a_alias"), f"{label}.arm_a_alias", prefix="arm")
    ab_al = _check_alias(obj.get("arm_b_alias"), f"{label}.arm_b_alias", prefix="arm")
    if aa_al == ab_al:
        raise StatisticsError(f"{label}: arm_a_alias and arm_b_alias must differ")
    if status in ("not_eligible", "unavailable"):
        _check_fields(
            obj, {"pair_alias", "arm_a_alias", "arm_b_alias", "status", "reason"}, label=label
        )
        _check_breakeven_reason(obj["reason"], f"{label}.reason")
        return
    if status != "computed":
        raise StatisticsError(f"{label}.status invalid")
    _check_fields(
        obj,
        {
            "method_id",
            "status",
            "reason",
            "currency",
            "s_a_decimal",
            "s_b_decimal",
            "q_a_decimal",
            "q_b_decimal",
            "q_a_rational",
            "q_b_rational",
            "relation",
            "direction_before_crossing",
            "direction_after_crossing",
            "crossing_rational",
            "crossing_decimal",
            "equality_integer_n",
            "first_strict_cheaper_n_arm_a",
            "first_strict_cheaper_n_arm_b",
            "crossing_within_requested_horizon",
            "horizons",
            "quality_gate",
            "limitations",
            "pair_alias",
            "arm_a_alias",
            "arm_b_alias",
            "hypothetical_what_if",
        },
        label=label,
    )
    if obj["method_id"] != BREAK_EVEN_METHOD or obj["reason"] is not None:
        raise StatisticsError(f"{label}: invalid computed break_even metadata")
    _check_token(obj["currency"], f"{label}.currency", pattern=_CURRENCY_RE)
    sa_str = _check_decimal_str(obj["s_a_decimal"], f"{label}.s_a_decimal", nonneg=True)
    sb_str = _check_decimal_str(obj["s_b_decimal"], f"{label}.s_b_decimal", nonneg=True)
    qa_str = _check_decimal_str(obj["q_a_decimal"], f"{label}.q_a_decimal", nonneg=True)
    qb_str = _check_decimal_str(obj["q_b_decimal"], f"{label}.q_b_decimal", nonneg=True)
    qa_num, qa_den = _check_rational_obj(obj["q_a_rational"], f"{label}.q_a_rational")
    qb_num, qb_den = _check_rational_obj(obj["q_b_rational"], f"{label}.q_b_rational")
    s_a = Fraction(sa_str)
    s_b = Fraction(sb_str)
    q_a = Fraction(qa_num, qa_den)
    q_b = Fraction(qb_num, qb_den)
    if (
        q_a < 0
        or q_b < 0
        or qa_str != _fraction_to_decimal_str(q_a)
        or qb_str != _fraction_to_decimal_str(q_b)
    ):
        raise StatisticsError(f"{label}: marginal cost decimal disagrees with rational")

    rel = _check_token(obj["relation"], f"{label}.relation", allowed=_BREAKEVEN_RELATIONS)
    dir_bef = _check_token(
        obj["direction_before_crossing"],
        f"{label}.direction_before_crossing",
        allowed=_BREAKEVEN_DIRS,
    )
    dir_aft = _check_token(
        obj["direction_after_crossing"],
        f"{label}.direction_after_crossing",
        allowed=_BREAKEVEN_DIRS,
    )

    exp_crossing: Fraction | None = None
    exp_eq_n: int | None = None
    exp_fs_a: int | None = None
    exp_fs_b: int | None = None
    if q_a == q_b:
        if s_a == s_b:
            exp_rel = "identical_cost_all_n"
        elif s_a < s_b:
            exp_rel = "parallel_a_always_cheaper"
            exp_fs_a = 0
        else:
            exp_rel = "parallel_b_always_cheaper"
            exp_fs_b = 0
        exp_bef = "tie" if s_a == s_b else ("arm_a" if s_a < s_b else "arm_b")
        exp_aft = exp_bef
    else:
        exp_crossing = (s_b - s_a) / (q_a - q_b)
        if exp_crossing.denominator == 1 and exp_crossing >= 0:
            exp_eq_n = int(exp_crossing)
        if q_a > q_b:
            exp_bef = "arm_a"
            exp_aft = "arm_b"
            if exp_crossing > 0:
                exp_rel = "crossing_positive_b_cheaper_after"
                exp_fs_a = 0
                exp_fs_b = math.floor(exp_crossing) + 1
            elif exp_crossing == 0:
                exp_rel = "crossing_zero_b_cheaper_positive_n"
                exp_fs_b = 1
            else:
                exp_rel = "crossing_negative_b_always_cheaper"
                exp_fs_b = 0
        else:
            exp_bef = "arm_b"
            exp_aft = "arm_a"
            if exp_crossing > 0:
                exp_rel = "crossing_positive_a_cheaper_after"
                exp_fs_b = 0
                exp_fs_a = math.floor(exp_crossing) + 1
            elif exp_crossing == 0:
                exp_rel = "crossing_zero_a_cheaper_positive_n"
                exp_fs_a = 1
            else:
                exp_rel = "crossing_negative_a_always_cheaper"
                exp_fs_a = 0

    if rel != exp_rel or dir_bef != exp_bef or dir_aft != exp_aft:
        raise StatisticsError(
            f"{label}: break_even relation/directions contradict linear equations"
        )
    if exp_crossing is None:
        if obj["crossing_rational"] is not None or obj["crossing_decimal"] is not None:
            raise StatisticsError(f"{label}: parallel lines cannot have crossing")
    else:
        cr_num, cr_den = _check_rational_obj(obj["crossing_rational"], f"{label}.crossing_rational")
        cr_dec = _check_decimal_str(obj["crossing_decimal"], f"{label}.crossing_decimal")
        if Fraction(cr_num, cr_den) != exp_crossing or cr_dec != _fraction_to_decimal_str(
            exp_crossing
        ):
            raise StatisticsError(f"{label}: crossing disagrees with linear equation")
    for k_opt, exp_int in (
        ("equality_integer_n", exp_eq_n),
        ("first_strict_cheaper_n_arm_a", exp_fs_a),
        ("first_strict_cheaper_n_arm_b", exp_fs_b),
    ):
        val_opt = None if obj[k_opt] is None else _check_nonneg_int(obj[k_opt], f"{label}.{k_opt}")
        if val_opt != exp_int:
            raise StatisticsError(f"{label}.{k_opt} disagrees with crossing geometry")

    cross_in_h = _check_bool(
        obj["crossing_within_requested_horizon"], f"{label}.crossing_within_requested_horizon"
    )
    _check_bool(obj["hypothetical_what_if"], f"{label}.hypothetical_what_if")
    horizons = as_array(obj["horizons"])
    if not horizons or len(horizons) > 64:
        raise StatisticsError(f"{label}.horizons invalid cardinality")
    prev_h = -1
    for h_i, h_raw in enumerate(horizons):
        h_row = as_object(h_raw)
        h_lbl = f"{label}.horizons[{h_i}]"
        _check_fields(h_row, {"n", "cost_a_decimal", "cost_b_decimal", "cheaper_arm"}, label=h_lbl)
        h_n = _check_int_range(h_row["n"], f"{h_lbl}.n", lo=0, hi=MAX_BREAK_EVEN_HORIZON)
        if (h_i == 0 and h_n != 0) or h_n <= prev_h:
            raise StatisticsError(f"{h_lbl}: horizons must be strictly increasing starting at 0")
        prev_h = h_n
        ca_str = _check_decimal_str(h_row["cost_a_decimal"], f"{h_lbl}.cost_a_decimal", nonneg=True)
        cb_str = _check_decimal_str(h_row["cost_b_decimal"], f"{h_lbl}.cost_b_decimal", nonneg=True)
        chp = _check_token(h_row["cheaper_arm"], f"{h_lbl}.cheaper_arm", allowed=_BREAKEVEN_DIRS)
        c_a = s_a + h_n * q_a
        c_b = s_b + h_n * q_b
        exp_chp = "tie" if c_a == c_b else ("arm_a" if c_a < c_b else "arm_b")
        if (
            ca_str != _fraction_to_decimal_str(c_a)
            or cb_str != _fraction_to_decimal_str(c_b)
            or chp != exp_chp
        ):
            raise StatisticsError(f"{h_lbl}: horizon costs or cheaper_arm disagree with S + N*Q")
    if cross_in_h != bool(exp_crossing is not None and 0 <= exp_crossing <= prev_h):
        raise StatisticsError(
            f"{label}.crossing_within_requested_horizon inconsistent with horizons"
        )

    qg = as_object(obj["quality_gate"])
    _check_fields(qg, {"passed", "reason", "recommendation_state"}, label=f"{label}.quality_gate")
    qg_passed: bool | None = (
        None if qg["passed"] is None else _check_bool(qg["passed"], f"{label}.quality_gate.passed")
    )
    qg_reason: str | None = (
        None
        if qg["reason"] is None
        else _check_token(
            qg["reason"], f"{label}.quality_gate.reason", allowed=_BREAKEVEN_QG_REASON_CODES
        )
    )
    rec_state = _check_token(
        qg["recommendation_state"],
        f"{label}.quality_gate.recommendation_state",
        allowed=_BREAKEVEN_REC_STATES,
    )
    if qg_passed is True and qg_reason is not None:
        raise StatisticsError(f"{label}.quality_gate: passed=True cannot carry failure reason")
    if qg_passed is False and qg_reason not in (
        "both_arms_failed_quality_floor",
        "arm_a_failed_quality_floor",
        "arm_b_failed_quality_floor",
    ):
        raise StatisticsError(f"{label}.quality_gate: invalid failure reason")
    if qg_passed is None and qg_reason not in (
        None,
        "different_evaluator_for_quality_floor",
        "incomplete_quality_floor_population",
    ):
        raise StatisticsError(f"{label}.quality_gate: invalid unknown reason")
    exp_rec = (
        "withheld_quality_floor_failed"
        if qg_passed is False
        else (
            "withheld_quality_gate_unknown"
            if (qg_passed is None and qg_reason is not None)
            else "conditional_cost_comparison_only"
        )
    )
    if rec_state != exp_rec:
        raise StatisticsError(f"{label}.quality_gate.recommendation_state inconsistent")
    _check_token_list(
        obj["limitations"],
        f"{label}.limitations",
        max_items=16,
        allowed=_BREAKEVEN_LIMITATION_CODES,
    )


def _validate_pareto_entry(raw: Json, idx: int, *, seen_pareto_aliases: set[str]) -> None:
    label = f"analysis.pareto[{idx}]"
    obj = as_object(raw)
    _check_fields(
        obj,
        {
            "pareto_alias",
            "method_id",
            "status",
            "reason",
            "common_support_n",
            "objectives",
            "eligible_arms",
            "excluded_arms",
            "dominance_edges",
            "nondominated_frontier",
            "dominated_arms",
            "limitations",
        },
        {"classification"},
        label=label,
    )
    p_al = _check_alias(obj["pareto_alias"], f"{label}.pareto_alias", prefix="par")
    if p_al in seen_pareto_aliases:
        raise StatisticsError(f"{label}: duplicate pareto_alias")
    seen_pareto_aliases.add(p_al)
    if (
        "classification" in obj
        and obj["classification"] != "conditional_observed_point_frontier_only"
    ):
        raise StatisticsError(f"{label}.classification invalid")
    if obj["method_id"] != PARETO_METHOD:
        raise StatisticsError(f"{label}.method_id invalid")
    status = as_string(obj["status"])
    if status not in ("computed", "not_eligible"):
        raise StatisticsError(f"{label}.status invalid")
    rsn: str | None = None
    if status == "computed":
        if obj["reason"] is not None:
            raise StatisticsError(f"{label}: computed Pareto cannot carry reason")
    else:
        rsn = _check_pareto_reason(obj["reason"], f"{label}.reason")
    csn = _check_nonneg_int(obj["common_support_n"], f"{label}.common_support_n")
    if csn > MAX_NORMALIZED_ROWS:
        raise StatisticsError(f"{label}.common_support_n exceeds maximum")
    objs_raw = as_object(obj["objectives"])
    if not objs_raw or len(objs_raw) > 16:
        raise StatisticsError(f"{label}.objectives invalid count")
    objs: dict[str, str] = {}
    for m_name, d_raw in objs_raw.items():
        if m_name not in METRIC_REGISTRY:
            raise StatisticsError(f"{label}: unknown objective")
        d_str = as_string(d_raw)
        exp_dir = "maximize" if METRIC_REGISTRY[m_name].direction == "higher_better" else "minimize"
        if d_str != exp_dir:
            raise StatisticsError(f"{label}: invalid objective direction")
        objs[m_name] = d_str
    el_arms = as_array(obj["eligible_arms"])
    ex_arms = as_array(obj["excluded_arms"])
    if len(el_arms) > MAX_ARMS or len(ex_arms) > MAX_ARMS:
        raise StatisticsError(f"{label}: arm lists exceed MAX_ARMS")
    nd = [
        _check_alias(x, f"{label}.nondominated_frontier[{n_i}]", prefix="arm")
        for n_i, x in enumerate(as_array(obj["nondominated_frontier"]))
    ]
    dom = [
        _check_alias(x, f"{label}.dominated_arms[{d_i}]", prefix="arm")
        for d_i, x in enumerate(as_array(obj["dominated_arms"]))
    ]
    if len(set(nd)) != len(nd) or len(set(dom)) != len(dom):
        raise StatisticsError(f"{label}: duplicate arm aliases in frontier or dominated list")
    el_ids_list: list[str] = []
    arm_vals: dict[str, dict[str, Decimal]] = {}
    for ea_i, ea_raw in enumerate(el_arms):
        ea_obj = as_object(ea_raw)
        ea_lbl = f"{label}.eligible_arms[{ea_i}]"
        _check_fields(ea_obj, {"arm_id", "values"}, label=ea_lbl)
        arm_id = _check_alias(ea_obj["arm_id"], f"{ea_lbl}.arm_id", prefix="arm")
        if arm_id in arm_vals:
            raise StatisticsError(f"{label}: duplicate eligible arm_id")
        el_ids_list.append(arm_id)
        vals_obj = as_object(ea_obj["values"])
        if set(vals_obj) != set(objs):
            raise StatisticsError(f"{ea_lbl}.values keys != objectives")
        parsed_vals: dict[str, Decimal] = {}
        for obj_m, val_raw in vals_obj.items():
            val_str = _check_decimal_str(val_raw, f"{ea_lbl}.values[{obj_m}]", nonneg=True)
            val_dec = Decimal(val_str)
            m_def = METRIC_REGISTRY[obj_m]
            if (m_def.is_binary or m_def.is_proportion) and val_dec > Decimal(1):
                raise StatisticsError(f"{ea_lbl}.values[{obj_m}] out of [0, 1]")
            parsed_vals[obj_m] = val_dec
        arm_vals[arm_id] = parsed_vals
    el_ids = set(el_ids_list)
    ex_ids: set[str] = set()
    for ex_i, ex_raw in enumerate(ex_arms):
        ex_obj = as_object(ex_raw)
        ex_lbl = f"{label}.excluded_arms[{ex_i}]"
        _check_fields(ex_obj, {"arm_alias", "reason"}, label=ex_lbl)
        ex_al = _check_alias(ex_obj["arm_alias"], f"{ex_lbl}.arm_alias", prefix="arm")
        if ex_al in ex_ids or ex_al in el_ids:
            raise StatisticsError(f"{label}: duplicate or overlapping excluded arm_alias")
        ex_ids.add(ex_al)
        _check_pareto_excluded_reason(ex_obj["reason"], f"{ex_lbl}.reason")
    edges = as_array(obj["dominance_edges"])
    if len(edges) > MAX_ARMS * MAX_ARMS:
        raise StatisticsError(f"{label}.dominance_edges exceeds limit")
    edges_seen: set[tuple[str, str]] = set()
    dominated_by_edges: set[str] = set()
    for edge_i, edge_raw in enumerate(edges):
        edge_obj = as_object(edge_raw)
        e_lbl = f"{label}.dominance_edges[{edge_i}]"
        _check_fields(
            edge_obj, {"dominator", "dominated", "strictly_better_objectives"}, label=e_lbl
        )
        dom_a = _check_alias(edge_obj["dominator"], f"{e_lbl}.dominator", prefix="arm")
        dom_b = _check_alias(edge_obj["dominated"], f"{e_lbl}.dominated", prefix="arm")
        if (
            dom_a == dom_b
            or dom_a not in el_ids
            or dom_b not in el_ids
            or (dom_a, dom_b) in edges_seen
        ):
            raise StatisticsError(f"{e_lbl}: invalid or duplicate dominance edge arm references")
        better_objs = _check_token_list(
            edge_obj["strictly_better_objectives"],
            f"{e_lbl}.strictly_better_objectives",
            max_items=len(objs),
            allowed=frozenset(objs),
            unique=True,
        )
        if not better_objs:
            raise StatisticsError(f"{e_lbl}: strictly_better_objectives cannot be empty")
        better_set = set(better_objs)
        for o_k, o_dir in objs.items():
            va = arm_vals[dom_a][o_k]
            vb = arm_vals[dom_b][o_k]
            is_worse = va < vb if o_dir == "maximize" else va > vb
            is_strict_better = va > vb if o_dir == "maximize" else va < vb
            if is_worse:
                raise StatisticsError(f"{e_lbl}: dominator worse than dominated on objective")
            if is_strict_better and o_k not in better_set:
                raise StatisticsError(f"{e_lbl}: missing strictly_better objective")
            if o_k in better_set and not is_strict_better:
                raise StatisticsError(f"{e_lbl}: claimed strictly_better objective is tied")
        edges_seen.add((dom_a, dom_b))
        dominated_by_edges.add(dom_b)
    _check_token_list(
        obj["limitations"],
        f"{label}.limitations",
        max_items=16,
        allowed=_PARETO_LIMITATION_CODES,
    )
    if status == "computed":
        for a_id in el_ids_list:
            for b_id in el_ids_list:
                if a_id == b_id:
                    continue
                no_worse = all(
                    (arm_vals[a_id][ok] >= arm_vals[b_id][ok])
                    if od == "maximize"
                    else (arm_vals[a_id][ok] <= arm_vals[b_id][ok])
                    for ok, od in objs.items()
                )
                has_better = any(
                    (arm_vals[a_id][ok] > arm_vals[b_id][ok])
                    if od == "maximize"
                    else (arm_vals[a_id][ok] < arm_vals[b_id][ok])
                    for ok, od in objs.items()
                )
                if no_worse and has_better and (a_id, b_id) not in edges_seen:
                    raise StatisticsError(f"{label}: missing dominance_edge implied by values")
        if (
            csn == 0
            or len(el_arms) < 2
            or not nd
            or (set(nd) & set(dom))
            or (set(nd) | set(dom)) != el_ids
            or set(dom) != dominated_by_edges
        ):
            raise StatisticsError(f"{label}: inconsistent computed Pareto frontier")
    else:
        if nd or dom or edges:
            raise StatisticsError(
                f"{label}: ineligible Pareto cannot contain frontier/dominated/edges"
            )
        if rsn == "fewer_than_two_comparable_eligible_arms":
            if len(el_arms) >= 2:
                raise StatisticsError(f"{label}: >=2 eligible arms contradicts reason")
        elif el_arms:
            raise StatisticsError(f"{label}: incomparable Pareto cannot carry eligible_arms")


def validate_statistical_analysis_payload(raw_json: Json) -> dict[str, Json]:
    """Validate closed analysis schema, nested structures, invariants, and content_sha256."""
    try:
        doc = as_object(raw_json)
        _check_fields(
            doc,
            {
                "schema",
                "methods",
                "plan_semantic_digest",
                "source_binding",
                "design_assessment",
                "resampling",
                "contrasts",
                "families",
                "break_even",
                "pareto",
                "limitations",
                "content_sha256",
            },
            label="analysis",
        )
        if doc["schema"] != STATISTICAL_ANALYSIS_SCHEMA:
            raise StatisticsError("analysis: unsupported schema")
        _check_hex64(doc["plan_semantic_digest"], "analysis.plan_semantic_digest")
        digest = _check_hex64(doc["content_sha256"], "analysis.content_sha256")
        expected_digest = fingerprint({k: v for k, v in doc.items() if k != "content_sha256"})
        if digest != expected_digest:
            raise StatisticsError("analysis: content_sha256 mismatch")

        methods_obj = as_object(doc["methods"])
        _check_fields(
            methods_obj,
            {
                "quantiles",
                "rng",
                "bootstrap",
                "mcnemar",
                "permutation",
                "multiplicity",
                "break_even",
                "pareto",
                "unit_weighting",
            },
            label="analysis.methods",
        )
        expected_methods = {
            "quantiles": QUANTILE_METHOD,
            "rng": RNG_ALGORITHM,
            "bootstrap": BOOTSTRAP_METHOD,
            "mcnemar": MCNEMAR_METHOD,
            "permutation": PERMUTATION_METHOD,
            "multiplicity": HOLM_METHOD,
            "break_even": BREAK_EVEN_METHOD,
            "pareto": PARETO_METHOD,
            "unit_weighting": UNIT_WEIGHTING_METHOD,
        }
        if any(methods_obj[k] != v for k, v in expected_methods.items()):
            raise StatisticsError("analysis.methods mismatch")

        sb = as_object(doc["source_binding"])
        _check_fields(sb, {"tier", "source_count", "sources"}, label="analysis.source_binding")
        if sb["tier"] != "verified_original_sources":
            raise StatisticsError("analysis.source_binding: invalid tier")
        sources = as_array(sb["sources"])
        if sb["source_count"] != len(sources) or not (1 <= len(sources) <= MAX_SOURCES):
            raise StatisticsError("analysis.source_binding: invalid source_count")
        seen_src_aliases: set[str] = set()
        seen_src_digests: set[str] = set()
        for s_idx, s_raw in enumerate(sources):
            s_lbl = f"analysis.source_binding.sources[{s_idx}]"
            s_obj = as_object(s_raw)
            _check_fields(
                s_obj,
                {
                    "source_alias",
                    "source_digest",
                    "unexecuted",
                    "run_alias",
                    "dataset_alias",
                    "dataset_kind",
                    "dataset_fingerprint",
                    "result_schema",
                    "result_sha256",
                    "deterministic_content_sha256",
                    "deterministic_content_collision",
                    "evaluator",
                    "profile_fingerprint",
                    "code_profile_fingerprint",
                    "execution_mode",
                    "review_status",
                    "is_cag",
                    "is_m9_suite",
                    "strategies",
                    "question_count",
                    "scenario_provenance",
                },
                label=s_lbl,
            )
            s_al = _check_alias(s_obj["source_alias"], f"{s_lbl}.source_alias", prefix="src")
            s_dig = _check_hex64(s_obj["source_digest"], f"{s_lbl}.source_digest")
            if s_al in seen_src_aliases or s_dig in seen_src_digests:
                raise StatisticsError(f"{s_lbl}: duplicate source_alias or source_digest")
            seen_src_aliases.add(s_al)
            seen_src_digests.add(s_dig)
            _check_alias(s_obj["dataset_alias"], f"{s_lbl}.dataset_alias", prefix="dataset")
            unexec = _check_bool(s_obj["unexecuted"], f"{s_lbl}.unexecuted")
            _check_bool(s_obj["deterministic_content_collision"], f"{s_lbl}.collision")
            _check_bool(s_obj["is_cag"], f"{s_lbl}.is_cag")
            _check_bool(s_obj["is_m9_suite"], f"{s_lbl}.is_m9_suite")
            _check_int_range(
                s_obj["question_count"], f"{s_lbl}.question_count", lo=1, hi=MAX_NORMALIZED_ROWS
            )
            ds_fp = _check_hex64(s_obj["dataset_fingerprint"], f"{s_lbl}.dataset_fingerprint")
            if s_obj["dataset_kind"] not in _DATASET_KINDS or s_obj["evaluator"] not in _EVALUATORS:
                raise StatisticsError(f"{s_lbl}: invalid dataset_kind or evaluator")
            if s_obj["review_status"] not in _REVIEW_STATUSES:
                raise StatisticsError(f"{s_lbl}: invalid review_status")
            if s_obj["profile_fingerprint"] is not None:
                _check_hex64(s_obj["profile_fingerprint"], f"{s_lbl}.profile_fingerprint")
            elif s_obj["evaluator"] == "eval-v2":
                raise StatisticsError(f"{s_lbl}: eval-v2 requires profile_fingerprint")
            if s_obj["code_profile_fingerprint"] is not None:
                _check_hex64(s_obj["code_profile_fingerprint"], f"{s_lbl}.code_profile_fingerprint")
            strats = _check_token_list(
                s_obj["strategies"],
                f"{s_lbl}.strategies",
                max_items=3,
                allowed=_STRATEGY_IDS,
                unique=True,
            )
            if unexec:
                if (
                    s_obj["run_alias"] is not None
                    or s_obj["result_schema"] is not None
                    or s_obj["result_sha256"] is not None
                    or s_obj["deterministic_content_sha256"] is not None
                    or s_obj["execution_mode"] is not None
                ):
                    raise StatisticsError(
                        f"{s_lbl}: unexecuted source cannot carry execution metadata"
                    )
            else:
                if not strats:
                    raise StatisticsError(f"{s_lbl}: executed source requires strategies")
                _check_alias(s_obj["run_alias"], f"{s_lbl}.run_alias", prefix="run")
                if s_obj["result_schema"] not in _RESULT_SCHEMAS:
                    raise StatisticsError(f"{s_lbl}.result_schema invalid")
                _check_hex64(s_obj["result_sha256"], f"{s_lbl}.result_sha256")
                if s_obj["deterministic_content_sha256"] is not None:
                    _check_hex64(
                        s_obj["deterministic_content_sha256"],
                        f"{s_lbl}.deterministic_content_sha256",
                    )
                if (
                    s_obj["execution_mode"] is None
                    or s_obj["execution_mode"] not in _EXECUTION_MODES
                ):
                    raise StatisticsError(f"{s_lbl}: executed source missing valid execution_mode")
            if s_obj["scenario_provenance"] is not None:
                sp = as_object(s_obj["scenario_provenance"])
                _check_fields(
                    sp,
                    {
                        "scenario_id",
                        "scenario_version",
                        "definition_fingerprint",
                        "instance_fingerprint",
                        "content_sha256",
                        "dataset_fingerprint",
                        "question_set_fingerprint",
                    },
                    label=f"{s_lbl}.scenario_provenance",
                )
                _check_token(sp["scenario_id"], f"{s_lbl}.scenario.id", pattern=_SCENARIO_ID_RE)
                _check_token(
                    sp["scenario_version"], f"{s_lbl}.scenario.ver", pattern=_SCENARIO_VER_RE
                )
                _check_hex64(sp["definition_fingerprint"], f"{s_lbl}.scenario.def_fp")
                _check_hex64(sp["instance_fingerprint"], f"{s_lbl}.scenario.inst_fp")
                _check_hex64(sp["content_sha256"], f"{s_lbl}.scenario.sha")
                _check_hex64(sp["question_set_fingerprint"], f"{s_lbl}.scenario.qset_fp")
                if _check_hex64(sp["dataset_fingerprint"], f"{s_lbl}.scenario.ds_fp") != ds_fp:
                    raise StatisticsError(f"{s_lbl}: scenario dataset_fingerprint mismatch")

        da = as_object(doc["design_assessment"])
        _check_fields(
            da,
            {
                "target_scope",
                "sampling_declaration",
                "missingness_policy",
                "unit_mapping_provenance",
                "known_dependence",
                "exchangeability_justified",
                "interference_absent",
                "design_evidence",
                "scientific_warrant",
                "warrant_reasons",
                "cluster_map_sha256",
            },
            label="analysis.design_assessment",
        )
        if (
            da["target_scope"] not in _TARGET_SCOPES
            or da["sampling_declaration"] not in _SAMPLING_DECLARATIONS
            or da["missingness_policy"] not in _MISSINGNESS_POLICIES
            or da["unit_mapping_provenance"] not in _UNIT_PROVENANCES
        ):
            raise StatisticsError("analysis.design_assessment: invalid enum value")
        exch = _check_bool(da["exchangeability_justified"], "analysis.design.exchangeability")
        interf = _check_bool(da["interference_absent"], "analysis.design.interference")
        known_d = _check_token_list(
            da["known_dependence"],
            "analysis.design_assessment.known_dependence",
            max_items=16,
            allowed=_KNOWN_DEPENDENCE_CODES,
            unique=True,
        )
        if "none_declared" in known_d and len(known_d) > 1:
            raise StatisticsError("analysis.design_assessment: contradictory known_dependence")
        design_ev = _check_token_list(
            da["design_evidence"],
            "analysis.design_assessment.design_evidence",
            max_items=16,
            allowed=_DESIGN_EVIDENCE_CODES,
            unique=True,
        )
        warrant_reasons = _check_token_list(
            da["warrant_reasons"],
            "analysis.design_assessment.warrant_reasons",
            max_items=32,
            allowed=_WARRANT_REASON_CODES,
            unique=True,
        )
        if da["cluster_map_sha256"] is not None:
            _check_hex64(da["cluster_map_sha256"], "analysis.design.cluster_map_sha256")
        elif da["unit_mapping_provenance"] == "declared_cluster_map":
            raise StatisticsError(
                "analysis.design_assessment: declared_cluster_map requires cluster_map_sha256"
            )
        warrant = as_string(da["scientific_warrant"])
        if warrant not in ("descriptive_only", "conditional_inference"):
            raise StatisticsError("analysis.design_assessment: invalid scientific_warrant")
        if warrant == "conditional_inference":
            if (
                da["target_scope"] != "conditional_inference"
                or da["sampling_declaration"]
                in ("unknown", "fixed_benchmark", "sequential_dependent")
                or not exch
                or not interf
                or warrant_reasons
                or not design_ev
                or design_ev == ["none"]
                or any(
                    d in ("crossed_corpus_run", "cache_prefix_sequence", "related_revisions")
                    for d in known_d
                )
            ):
                raise StatisticsError(
                    "analysis.design_assessment: invalid conditional_inference claim"
                )
        elif not warrant_reasons:
            raise StatisticsError("analysis.design_assessment: descriptive_only requires reasons")

        res = as_object(doc["resampling"])
        _check_fields(
            res,
            {"seed", "confidence", "iterations", "total_work_units"},
            label="analysis.resampling",
        )
        res_seed = _check_int_range(res["seed"], "analysis.resampling.seed", lo=0, hi=MAX_SEED)
        res_conf = _require_finite_num(res["confidence"], "analysis.resampling.confidence")
        if not (MIN_CONFIDENCE <= res_conf <= MAX_CONFIDENCE):
            raise StatisticsError("analysis.resampling.confidence out of range")
        res_iter = _check_int_range(
            res["iterations"], "analysis.resampling.iterations", lo=MIN_RESAMPLES, hi=MAX_RESAMPLES
        )
        res_work = _check_int_range(
            res["total_work_units"],
            "analysis.resampling.total_work_units",
            lo=0,
            hi=MAX_TOTAL_RESAMPLE_WORK,
        )

        raw_contrasts = as_array(doc["contrasts"])
        if not (1 <= len(raw_contrasts) <= MAX_CONTRASTS):
            raise StatisticsError("analysis.contrasts: invalid contrast count")
        contrast_method_outcomes: dict[
            str, dict[str, tuple[str, str | None, float | None, tuple[int, int] | None]]
        ] = {}
        observed_work = 0
        for c_idx, c_raw in enumerate(raw_contrasts):
            c_alias, m_outcomes, c_work = _validate_contrast_entry(
                c_raw,
                c_idx,
                global_warrant=warrant,
                res_seed=res_seed,
                res_conf=res_conf,
                res_iter=res_iter,
            )
            if c_alias in contrast_method_outcomes:
                raise StatisticsError("analysis.contrasts: duplicate contrast_alias")
            contrast_method_outcomes[c_alias] = m_outcomes
            observed_work += c_work
        if observed_work != res_work:
            raise StatisticsError("analysis.resampling.total_work_units disagrees with contrasts")

        raw_families = as_array(doc["families"])
        if len(raw_families) > MAX_HYPOTHESES:
            raise StatisticsError("analysis.families: exceeds maximum family count")
        seen_family_aliases: set[str] = set()
        seen_family_digests: set[str] = set()
        seen_hyp_aliases: set[str] = set()
        seen_hyp_digests: set[str] = set()
        for f_idx, f_raw in enumerate(raw_families):
            _validate_family_entry(
                f_raw,
                f_idx,
                contrast_method_outcomes=contrast_method_outcomes,
                seen_family_aliases=seen_family_aliases,
                seen_family_digests=seen_family_digests,
                seen_hyp_aliases=seen_hyp_aliases,
                seen_hyp_digests=seen_hyp_digests,
            )
        raw_bes = as_array(doc["break_even"])
        if len(raw_bes) > MAX_CONTRASTS:
            raise StatisticsError("analysis.break_even: exceeds maximum count")
        seen_pair_aliases: set[str] = set()
        for be_idx, be_raw in enumerate(raw_bes):
            _validate_breakeven_entry(be_raw, be_idx, seen_pair_aliases=seen_pair_aliases)
        raw_paretos = as_array(doc["pareto"])
        if len(raw_paretos) > MAX_CONTRASTS:
            raise StatisticsError("analysis.pareto: exceeds maximum count")
        seen_pareto_aliases: set[str] = set()
        for p_idx, p_raw in enumerate(raw_paretos):
            _validate_pareto_entry(p_raw, p_idx, seen_pareto_aliases=seen_pareto_aliases)
        raw_lims = as_array(doc["limitations"])
        if not raw_lims or len(raw_lims) > 64:
            raise StatisticsError("analysis.limitations: invalid count")
        seen_lim_codes: set[str] = set()
        for lim_idx, lim_raw in enumerate(raw_lims):
            lim_obj = as_object(lim_raw)
            _check_fields(lim_obj, {"code", "text"}, label=f"analysis.limitations[{lim_idx}]")
            l_code = lim_obj["code"]
            l_text = lim_obj["text"]
            if (
                not isinstance(l_code, str)
                or l_code not in _CANONICAL_LIMITATIONS
                or l_code in seen_lim_codes
                or l_text != _CANONICAL_LIMITATIONS[l_code]
            ):
                raise StatisticsError(f"analysis.limitations[{lim_idx}]: invalid limitation entry")
            seen_lim_codes.add(l_code)
    except StatisticsError:
        raise
    except (ValueError, KeyError, TypeError):
        raise StatisticsError("analysis: invalid payload structure or type") from None

    return doc
