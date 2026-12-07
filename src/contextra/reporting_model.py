"""Pure immutable reporting domain models, aliasing, compatibility and strict validators."""

from __future__ import annotations

import decimal
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from typing import Final, cast

from .cache import (
    CACHE_SCHEMA,
    MAX_COUNT,
    SIMULATED_MIN_WORDS,
    TTL_NS,
    CacheUsage,
    PrefixSimulator,
    summarize_cache,
)
from .economics_model import observed_cost_prefix
from .expanded_metrics import _OUTCOMES as EVAL_V2_OUTCOMES_TUPLE
from .jsonio import (
    MAX_BUNDLE_FILES,
    MAX_CELL_TEXT_CHARS,
    MAX_COMPARE_RUNS,
    MAX_CSV_BYTES,
    MAX_HTML_BYTES,
    MAX_MANIFEST_BYTES,
    MAX_MARKDOWN_BYTES,
    MAX_PATH_COMPONENT_CHARS,
    MAX_POPULATION_QUESTIONS,
    MAX_PROJECTION_JSON_BYTES,
    MAX_REPORTING_ARTIFACT_BYTES,
    MAX_REPORTING_DEPTH,
    MAX_REPORTING_ROWS,
    MAX_REPORTING_SOURCE_BYTES,
    Json,
    ReportingError,
    _check_canonical_reporting_budget,
    _loads_bounded_strict_json,
    as_array,
    as_number,
    as_object,
    as_string,
    canonical,
    fields,
)
from .pricing import CACHE_PRICING_SCHEMA, CACHE_TOKEN_CATEGORIES
from .providers import CATEGORIES as PROVIDER_FAILURE_CATEGORIES
from .results import OUTCOMES as EVAL_V1_OUTCOMES
from .results import STATUSES as RESULT_STATUSES

PROJECTION_SCHEMA: Final[str] = "contextra.reporting_projection/1"
PROJECTION_METHOD: Final[str] = "reporting-projection-v1"
CACHE_PROJECTION_SCHEMA: Final[str] = "contextra.reporting_projection/2"
CACHE_PROJECTION_METHOD: Final[str] = "reporting-projection-v2"
COMPARISON_SCHEMA: Final[str] = "contextra.comparison/1"
COMPARISON_METHOD: Final[str] = "comparison-v1"
CACHE_COMPARISON_SCHEMA: Final[str] = "contextra.comparison/2"
CACHE_COMPARISON_METHOD: Final[str] = "comparison-v2"
BUNDLE_SCHEMA: Final[str] = "contextra.export_bundle/1"
BUNDLE_METHOD: Final[str] = "portable-bundle-v1"
CACHE_BUNDLE_SCHEMA: Final[str] = "contextra.export_bundle/2"
PROJECTION_SCHEMAS = frozenset({PROJECTION_SCHEMA, CACHE_PROJECTION_SCHEMA})
COMPARISON_SCHEMAS = frozenset({COMPARISON_SCHEMA, CACHE_COMPARISON_SCHEMA})
BUNDLE_INTEGRITY_SCOPE: Final[str] = "manifest_consistency_only_not_source_authenticity"

EVIDENCE_TIERS: Final[frozenset[str]] = frozenset({"recorded_inspection", "verified_join"})
COMPARISON_CLASSIFICATIONS: Final[frozenset[str]] = frozenset(
    {"controlled", "recorded_identity", "exploratory"}
)
COMPARISON_METRIC_CLASSIFICATIONS: Final[frozenset[str]] = frozenset(
    {"controlled", "recorded_identity", "exploratory", "incompatible"}
)
MEASURE_STATES: Final[frozenset[str]] = frozenset(
    {
        "known",
        "partial",
        "unavailable",
        "not_applicable",
        "unmodeled",
        "undefined",
        "suppressed",
    }
)
STRATEGY_IDS: Final[frozenset[str]] = frozenset(
    {"full_context", "lexical_rag", "dense_rag", "hybrid", "cag"}
)
BUNDLE_FILE_NAMES: Final[tuple[str, ...]] = (
    "report.csv",
    "report.html",
    "report.json",
    "report.md",
)
BUNDLE_MEDIA_TYPES: Final[dict[str, str]] = {
    "report.csv": "text/csv; charset=utf-8",
    "report.html": "text/html; charset=utf-8",
    "report.json": "application/json",
    "report.md": "text/markdown; charset=utf-8",
}
EVAL_V2_OUTCOMES: Final[frozenset[str]] = frozenset(EVAL_V2_OUTCOMES_TUPLE)
ALL_OUTCOMES: Final[frozenset[str]] = frozenset({*EVAL_V1_OUTCOMES, *EVAL_V2_OUTCOMES})
PROVIDER_KINDS: Final[frozenset[str]] = frozenset(
    {"offline", "openai_compatible", "injected", "unknown_kind", "anthropic"}
)
DATASET_KINDS: Final[frozenset[str]] = frozenset(
    {"unverified_recorded", "builtin", "local_dataset"}
)
EMBEDDING_KINDS: Final[frozenset[str]] = frozenset(
    {"none", "offline", "ollama", "openrouter", "perplexity"}
)
EVALUATION_SOURCES: Final[frozenset[str]] = frozenset(
    {"recorded_eval_v1", "recomputed_eval_v1", "validated_eval_v2"}
)
EXECUTION_MODES: Final[frozenset[str]] = frozenset(
    {"offline_fixture", "live_endpoint", "mixed_or_unknown"}
)
RESULT_SCHEMAS: Final[frozenset[str]] = frozenset(
    {"contextra.result/1", "contextra.result/2", "contextra.result/3", CACHE_SCHEMA}
)
COMPARISON_SUPPRESSION_REASONS: Final[frozenset[str]] = frozenset(
    {
        "recorded_identity_only",
        "different_evidence_tier",
        "different_dataset",
        "different_question_population_or_order",
        "different_evaluator",
        "different_profile",
        "different_execution_mode",
        "unavailable_or_not_applicable_metric",
        "different_metric_or_denominator",
        "not_applicable_strategy_rank",
        "absent_gold_evidence",
        "different_passage_segmentation",
        "different_tokenizer_or_scope",
        "different_token_origin",
        "unknown_runtime_conditions",
        "different_currency",
        "different_pricing_basis_or_categories",
        "incomplete_cost",
        "zero_successes_undefined_cps",
        "multi_factor_exploratory",
        "cache_control_unverified",
    }
)
DECLARED_TREATMENT_FACTORS: Final[frozenset[str]] = frozenset(
    {
        "strategy",
        "dataset",
        "question_population",
        "evaluator",
        "profile",
        "generation_model",
        "embedding_model",
        "pricing",
        "runtime_config",
        "execution_mode",
    }
)
METRIC_FAMILIES: Final[tuple[str, ...]] = (
    "answer_evidence_quality",
    "retrieval_coverage_rank",
    "execution_status",
    "token_usage",
    "latency",
    "complete_modeled_cost",
    "cost_per_success",
)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_DECIMAL_STR_RE = re.compile(r"^(?!-0(?:\.0+)?$)-?(?:0|[1-9][0-9]*)(?:\.[0-9]*[1-9])?$")
_SEMVER_TOKEN_RE = re.compile(
    r"^(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)"
    r"(?:(?:a|b|rc)[0-9]+)?$"
)
_CURRENCY_RE = re.compile(r"^[A-Z]{3}$")
_CURRENCY_CPS_RE = re.compile(r"^[A-Z]{3}_per_success$")
_ALIAS_RUN_RE = re.compile(r"^run-[0-9]{3,}$")
_ALIAS_DATASET_RE = re.compile(r"^dataset-[0-9]{3,}$")
_ALIAS_PROVIDER_RE = re.compile(r"^provider-[0-9]{3,}$")
_ALIAS_MODEL_RE = re.compile(r"^model-[0-9]{3,}$")
_ALIAS_EMBED_RE = re.compile(r"^embed-model-[0-9]{3,}$")
_ALIAS_PROFILE_RE = re.compile(r"^profile-[0-9]{3,}$")
_ALIAS_PRICING_RE = re.compile(r"^pricing-[0-9]{3,}$")
_ALIAS_QUESTION_RE = re.compile(r"^q-[0-9]{3,}$")
_EXACT_DECIMAL_CTX = decimal.Context(
    prec=64,
    rounding=decimal.ROUND_HALF_EVEN,
    Emin=-999_999,
    Emax=999_999,
)

# Closed allowlist of normalized system reasons so untrusted error strings never leak.
_KNOWN_REASON_MAP: Final[dict[str, str]] = {
    "no pricing": "no_pricing",
    "execution stage not started": "execution_stage_not_started",
    "prompt not built": "prompt_not_built",
    "prompt estimate not completed": "prompt_estimate_not_completed",
    "context not built": "context_not_built",
    "ranking did not complete": "ranking_did_not_complete",
    "skipped_after_generation_failure": "skipped_after_generation_failure",
    "preparation interrupted": "preparation_interrupted",
    "run interrupted before hybrid preparation": "interrupted_before_hybrid_prep",
    "run interrupted during or before dense preparation": "interrupted_before_dense_prep",
    "abstention or unanswerable question": "abstention_or_unanswerable",
    "no applicable request with gold evidence": "no_applicable_gold_evidence",
    "not applicable": "not_applicable",
    "not_applicable": "not_applicable",
    "unavailable": "unavailable",
    "similarity search did not start": "similarity_search_not_started",
    "query vector not available": "query_vector_unavailable",
    "strategy does not use embeddings": "strategy_not_dense",
    "no known applicable cost components": "no_known_cost_components",
    "no observations from this origin": "no_observations_from_origin",
    "no_observations_from_origin": "no_observations_from_origin",
    "within_full_context_cap": "within_full_context_cap",
    "above_full_context_cap": "above_full_context_cap",
    "interrupted_before_routing": "interrupted_before_routing",
    "interrupted_during_routing": "interrupted_during_routing",
    "provider_reported usage unavailable": "provider_usage_unavailable",
    "incomplete_workload_cost": "incomplete_workload_cost",
    "zero_successes": "zero_successes",
    "all_categories_excluded": "all_categories_excluded",
    "excluded_by_pricing": "excluded_by_pricing",
    "not_modeled_missing_rate": "not_modeled_missing_rate",
    "not_modeled_missing_fixed_charge": "not_modeled_missing_fixed_charge",
    "missing_token_quantity": "missing_token_quantity",
    "unknown_event_occurrence": "unknown_event_occurrence",
    "event_did_not_occur": "event_did_not_occur",
    "no_applicable_events": "no_applicable_events",
    "empty_population": "empty_population",
    "population_not_applicable": "population_not_applicable",
    "population_unavailable": "population_unavailable",
    "population_not_evaluated": "population_not_evaluated",
    "outside_population": "outside_population",
    "other_cutoff": "other_cutoff",
    "comparison_unavailable": "comparison_unavailable",
    "context window exceeded": "context_window_exceeded",
    "execution completed": "execution_completed",
    "execution failed": "execution_failed",
    "execution incompatible": "execution_incompatible",
    "execution skipped": "execution_skipped",
    "execution interrupted": "execution_interrupted",
    "provider offline failure": "provider_offline_failure",
    "provider timeout": "provider_timeout",
    "provider authentication": "provider_authentication",
    "provider access_denied": "provider_access_denied",
    "provider rate_limit": "provider_rate_limit",
    "provider context_limit": "provider_context_limit",
    "provider provider_error": "provider_error",
    "provider malformed_response": "provider_malformed_response",
    "optional_artifact_not_supplied": "optional_artifact_not_supplied",
    "full_context_not_applicable": "full_context_not_applicable",
    "strategy_not_dense": "strategy_not_dense",
    "strategy_not_hybrid": "strategy_not_hybrid",
    "route_unreached": "route_unreached",
    "recorded_unverified_dataset": "recorded_unverified_dataset",
    "recorded_reason_redacted": "recorded_reason_redacted",
    "unanswerable": "unanswerable",
    "no_gold_evidence": "no_gold_evidence",
    "not_evaluated": "not_evaluated",
    "execution_not_completed": "execution_not_completed",
    "abstention": "abstention",
    "ranking_not_completed": "ranking_not_completed",
    "no_reached_route": "no_reached_route",
    "full_context": "full_context_not_applicable",
    "no_passage_gold": "no_passage_gold",
    "no_eligible_request": "no_eligible_request",
    "legacy_metric_not_defined": "legacy_metric_not_defined",
    "missing_segments": "missing_segments",
    "excluded_by_pricing_model": "excluded_by_pricing_model",
    "excluded_by_pricing_category": "excluded_by_pricing_category",
    "excluded_by_pricing_trigger": "excluded_by_pricing_trigger",
    "missing_quantity": "missing_quantity",
    "missing_rate": "missing_rate",
    "partial_embedding_tokens": "partial_embedding_tokens",
    "no_generation_attempt": "no_generation_attempt",
    "missing_charge_amount": "missing_charge_amount",
    "charge_declaration_omitted": "charge_declaration_omitted",
    "empty_ledger": "empty_ledger",
    "no_applicable_consumption_in_modeled_scope": "no_applicable_consumption_in_modeled_scope",
    "zero_successful_outcomes": "zero_successful_outcomes",
    "no_embedding_request_attempted": "no_embedding_request_attempted",
    "preparation_not_started": "preparation_not_started",
    "workload_not_configured": "workload_not_configured",
    "query_embedding_not_attempted": "query_embedding_not_attempted",
    "query_not_started": "query_not_started",
    "mixed_token_origins": "mixed_token_origins",
    "route_cps_not_applicable": "route_cps_not_applicable",
    "route_view_variable_only": "route_view_variable_only",
}

_VALID_REASON_TOKENS: Final[frozenset[str]] = frozenset(
    {
        *_KNOWN_REASON_MAP.values(),
        *MEASURE_STATES,
        *COMPARISON_SUPPRESSION_REASONS,
        "absent_gold_evidence",
        "zero_answerable",
        "no_value",
        "recorded_reason_redacted",
        "incompatible",
    }
)
_VALID_FAILURE_CATEGORIES: Final[frozenset[str]] = frozenset(
    PROVIDER_FAILURE_CATEGORIES
) | frozenset({"corpus_embedding", "query_embedding", "other_provider_error"})
_VALID_ROUTING_STATES: Final[frozenset[str]] = frozenset(
    {"selected", "interrupted", "not_reached", "not_started", "unavailable"}
)
_CANONICAL_LIMITATION_TEXTS: Final[dict[str, str]] = {
    "synthetic_offline_not_empirical_claim": (
        "Offline and synthetic results verify software behavior only, "
        "not universal architecture superiority."
    ),
    "match_digests_linkage_disclosure": (
        "Safe aliases omit raw identifiers; match_digests permit cross-run "
        "equality matching and are not anonymization or full DLP."
    ),
    "csv_escaping_vs_canonical_json": (
        "CSV text cells mitigate spreadsheet formula prefixes as display "
        "escaping; report.json is authoritative for typed values."
    ),
    "manifest_integrity_not_authenticity": (
        "Bundle manifest hashes verify internal directory file consistency "
        "only, not external source authenticity or billing."
    ),
    "recorded_tier_unverified_external_source": (
        "Recorded inspection reports saved run metadata only; original corpus, "
        "annotations, and ground truth were not re-verified."
    ),
    "controlled_necessary_not_causal_proof": (
        "Controlled comparability satisfies necessary experimental checks only and does "
        "not establish statistical significance or general architectural superiority."
    ),
    "modeled_not_billed": (
        "Modeled costs combine supplied pricing schedules and observed or estimated "
        "quantities for local comparison only; they do not represent actual provider billing."
    ),
}
_VALID_LIMITATION_CODES: Final[frozenset[str]] = frozenset(_CANONICAL_LIMITATION_TEXTS)
_VALID_BASIS_KINDS: Final[frozenset[str]] = frozenset(
    {"uniform_hypothetical", "provider_model_bound"}
)
_VALID_CHARGE_TRIGGERS: Final[frozenset[str]] = frozenset(
    {
        "preparation_started",
        "query_started",
        "generation_attempted",
        "configured_strategy_workload",
    }
)
_VALID_LEDGER_SCOPES: Final[frozenset[str]] = frozenset(
    {"strategy_preparation", "configured_strategy", "observation"}
)
_VALID_PROVENANCE_KINDS: Final[frozenset[str]] = frozenset(
    {"observed_or_estimated_usage", "modeled_assumption"}
)
_VALID_QUANTITY_ORIGINS: Final[frozenset[str]] = frozenset(
    {
        "provider_reported",
        "estimated",
        "mixed",
        "fixed_event",
        "no_consumption",
        "unavailable",
    }
)
_VALID_BINDING_STATES: Final[frozenset[str]] = frozenset(
    {"active", "declared_unused_in_workload", "not_declared"}
)
_VALID_BINDING_ROLES: Final[frozenset[str]] = frozenset({"generation", "embedding"})
_VALID_RATE_UNITS: Final[frozenset[str]] = frozenset({"per_million_tokens", "per_1m_tokens"})
_VALID_FIXED_CHARGE_UNITS: Final[frozenset[str]] = frozenset(
    {
        "per_preparation",
        "per_query_start",
        "per_generation_attempt",
        "per_configured_strategy",
    }
)
_VALID_MODELED_ASSUMPTIONS: Final[frozenset[str]] = frozenset(
    {
        "modeled_not_billed",
        "scope_limited_to_source_workload",
        "uniform_hypothetical_schedule",
        "provider_model_bound_schedule",
        "attempt_is_local",
        "simulation_not_empirical_usage",
        "no_tco_or_break_even",
        "no_cache_or_retry_extrapolation",
        "lexical_eval_not_semantic_truth",
        "historical_vectors_unverifiable",
        "hybrid_prep_allocated_at_strategy_level",
    }
)
_VALID_PREP_STATUSES: Final[frozenset[str]] = frozenset(
    {"completed", "failed", "skipped", "interrupted", "not_applicable", "unavailable"}
)
_VALID_PREP_SCOPES: Final[frozenset[str]] = frozenset(
    {"strategy_level_shared_prep", "variable_route_slice_excludes_shared_prep", "no_shared_prep"}
)
_INCOMPAT_SUPPRESSION_TOKENS: Final[frozenset[str]] = frozenset(
    {
        "not_applicable_strategy_rank",
        "different_currency",
        "different_evaluator",
        "different_profile",
        "different_dataset",
        "different_pricing_basis_or_categories",
        "different_metric_or_denominator",
        "different_passage_segmentation",
        "zero_successes_undefined_cps",
        "incomplete_cost",
        "unavailable_or_not_applicable_metric",
        "absent_gold_evidence",
    }
)
_VALID_FAILURE_STAGES: Final[frozenset[str]] = frozenset(
    {"corpus_embedding", "query_embedding", "generation", "routing"}
)
_VALID_ZERO_ORIGINS: Final[frozenset[str]] = frozenset({"no_consumption", "measured_or_zero_price"})
_VALID_MEASURE_ORIGINS: Final[frozenset[str]] = frozenset(
    {
        "measured",
        "estimated",
        "provider_reported",
        "mixed",
        "calculated",
        "modeled_economics_v1",
        "unavailable",
        "not_applicable",
        "unmodeled",
        "undefined",
        "suppressed",
        "partial",
        "recorded",
    }
)
_VALID_COST_CATEGORIES: Final[frozenset[str]] = (
    frozenset(
        {
            "corpus_embeddings",
            "fixed_preparation",
            "query_embeddings",
            "generation_input",
            "generation_output",
            "declared_infrastructure",
            "configured_strategy_workload",
            "strategy_fixed_preparation",
            "query_started",
            "generation_attempted",
            "redacted_category",
        }
    )
    | CACHE_TOKEN_CATEGORIES
)

_ALLOWED_STRATEGY_DIFFERENCES: Final[frozenset[str]] = frozenset(
    {
        "delivered context: all documents versus top-k qualifying passages",
        "rendering: document blocks versus passage blocks",
        "RAG-only ranking latency",
        "RAG-only paragraph preparation",
        "RAG-only semantic embedding preparation and similarity search latency",
        "hybrid per-question token-budget routing overhead",
        "hybrid fallback to lexical BM25 retrieval when full context exceeds cap",
    }
)

_LIMITATIONS_BASE: Final[tuple[dict[str, str], ...]] = (
    {
        "code": "synthetic_offline_not_empirical_claim",
        "text": (
            "Offline and synthetic results verify software behavior only, "
            "not universal architecture superiority."
        ),
    },
    {
        "code": "match_digests_linkage_disclosure",
        "text": (
            "Safe aliases omit raw identifiers; match_digests permit cross-run "
            "equality matching and are not anonymization or full DLP."
        ),
    },
    {
        "code": "csv_escaping_vs_canonical_json",
        "text": (
            "CSV text cells mitigate spreadsheet formula prefixes as display "
            "escaping; report.json is authoritative for typed values."
        ),
    },
    {
        "code": "manifest_integrity_not_authenticity",
        "text": (
            "Bundle manifest hashes verify internal directory file consistency "
            "only, not external source authenticity or billing."
        ),
    },
)


@dataclass(frozen=True, slots=True)
class ReportingLimits:
    """Explicit concrete finite bounds for Feature 006 readers, reducers and exporters."""

    max_source_bytes: int = MAX_REPORTING_SOURCE_BYTES
    max_artifact_bytes: int = MAX_REPORTING_ARTIFACT_BYTES
    max_projection_json_bytes: int = MAX_PROJECTION_JSON_BYTES
    max_csv_bytes: int = MAX_CSV_BYTES
    max_markdown_bytes: int = MAX_MARKDOWN_BYTES
    max_html_bytes: int = MAX_HTML_BYTES
    max_manifest_bytes: int = MAX_MANIFEST_BYTES
    max_depth: int = MAX_REPORTING_DEPTH
    max_compare_runs: int = MAX_COMPARE_RUNS
    max_population_questions: int = MAX_POPULATION_QUESTIONS
    max_rows: int = MAX_REPORTING_ROWS
    max_bundle_files: int = MAX_BUNDLE_FILES
    max_cell_text_chars: int = MAX_CELL_TEXT_CHARS
    max_path_component_chars: int = MAX_PATH_COMPONENT_CHARS


DEFAULT_LIMITS = ReportingLimits()


def domain_digest(kind: str, value: object) -> str:
    """Compute a domain-separated SHA-256 digest without leaking raw input values."""
    payload = f"contextra:v1:{kind}:{canonical(value)}".encode()
    return sha256(payload).hexdigest()


def compute_content_sha256(payload: Mapping[str, Json]) -> str:
    """Compute deterministic canonical SHA-256 excluding content_sha256 itself."""
    without_hash = {k: v for k, v in payload.items() if k != "content_sha256"}
    return sha256(canonical(without_hash).encode()).hexdigest()


class AliasRegistry:
    """Deterministic report-local opaque aliasing preserving identity equality safely."""

    def __init__(self) -> None:
        self._maps: dict[str, dict[str, str]] = {
            "run": {},
            "dataset": {},
            "question": {},
            "provider": {},
            "model": {},
            "embed_model": {},
            "profile": {},
            "pricing": {},
        }
        self._prefixes: dict[str, str] = {
            "run": "run",
            "dataset": "dataset",
            "question": "q",
            "provider": "provider",
            "model": "model",
            "embed_model": "embed-model",
            "profile": "profile",
            "pricing": "pricing",
        }

    def _alias(self, category: str, digest_key: str) -> str:
        table = self._maps[category]
        existing = table.get(digest_key)
        if existing is not None:
            return existing
        prefix = self._prefixes[category]
        alias = f"{prefix}-{len(table) + 1:03d}"
        table[digest_key] = alias
        return alias

    def question_digest(self, raw_question_id: str) -> str:
        return domain_digest("question", raw_question_id)

    def alias_question(self, raw_question_id: str) -> tuple[str, str]:
        digest = self.question_digest(raw_question_id)
        return self._alias("question", digest), digest

    def alias_run(self, raw_run_digest: str) -> str:
        return self._alias("run", raw_run_digest)

    def alias_dataset_digest(self, digest: str) -> str:
        return self._alias("dataset", digest)

    def alias_dataset(self, raw_dataset_identity: object) -> str:
        return self.alias_dataset_digest(domain_digest("dataset", raw_dataset_identity))

    def alias_provider_digest(self, digest: str) -> str:
        return self._alias("provider", digest)

    def alias_provider(self, raw_provider_identity: object) -> str:
        return self.alias_provider_digest(domain_digest("provider_model", raw_provider_identity))

    def alias_model_digest(self, digest: str) -> str:
        return self._alias("model", digest)

    def alias_model(self, raw_model_identity: object) -> str:
        return self.alias_model_digest(domain_digest("provider_model", raw_model_identity))

    def alias_embedding_digest(self, digest: str) -> str:
        return self._alias("embed_model", digest)

    def alias_embedding_model(self, raw_embed_identity: object) -> str:
        return self.alias_embedding_digest(domain_digest("embedding_model", raw_embed_identity))

    def alias_profile_digest(self, digest: str) -> str:
        return self._alias("profile", digest)

    def alias_pricing_digest(self, digest: str) -> str:
        return self._alias("pricing", digest)


def normalize_reason_token(raw: object) -> str | None:
    """Map an untrusted reason string to a closed contract-safe token or redaction marker."""
    if not isinstance(raw, str):
        return None
    cleaned = " ".join(raw.strip().casefold().split())
    if not cleaned:
        return None
    mapped = _KNOWN_REASON_MAP.get(cleaned)
    return mapped if mapped is not None else "recorded_reason_redacted"


def normalize_failure_category(raw: str | None) -> str | None:
    """Normalize provider failure categories strictly to closed contract enum tokens."""
    if raw is None:
        return None
    if raw in PROVIDER_FAILURE_CATEGORIES or raw in {"corpus_embedding", "query_embedding"}:
        return raw
    return "other_provider_error"


def normalize_strategy_difference(raw: str) -> str:
    """Normalize strategy difference notes to safe contract descriptions only."""
    if raw in _ALLOWED_STRATEGY_DIFFERENCES:
        return raw
    return "recorded_strategy_difference_redacted"


def normalize_version_token(raw: object) -> str:
    """Restrict version provenance tokens strictly to safe semver or redaction sentinel."""
    if isinstance(raw, str) and _SEMVER_TOKEN_RE.fullmatch(raw):
        return raw
    return "version_redacted"


def normalize_currency_token(raw: object) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, str) and _CURRENCY_RE.fullmatch(raw):
        return raw
    return "UNK"


def normalize_category_token(raw: object) -> str:
    if isinstance(raw, str) and raw in _VALID_COST_CATEGORIES:
        return raw
    return "redacted_category"


def format_exact_decimal(value: int | str | decimal.Decimal) -> str:
    """Format finite numeric values into canonical base-10 string independent of ambient ctx."""
    if type(value) is bool:
        raise ReportingError("reporting: boolean is not a valid decimal metric")
    if isinstance(value, int):
        return str(value)
    with decimal.localcontext(_EXACT_DECIMAL_CTX):
        try:
            dec = value if isinstance(value, decimal.Decimal) else decimal.Decimal(value)
        except decimal.InvalidOperation:
            raise ReportingError("reporting: invalid decimal value") from None
        if not dec.is_finite():
            raise ReportingError("reporting: nonfinite decimal value")
        if dec == 0:
            return "0"
        rendered = format(dec.normalize(_EXACT_DECIMAL_CTX), "f")
        if "." in rendered:
            rendered = rendered.rstrip("0").rstrip(".")
        return "0" if rendered in {"", "-0", "-0."} else rendered


def format_float_exact_decimal(value: int | float) -> str:
    """Format JSON number (int or finite float from validated stats/timings) canonically."""
    if type(value) is bool:
        raise ReportingError("reporting: boolean is not numeric")
    if type(value) is int:
        return str(value)
    with decimal.localcontext(_EXACT_DECIMAL_CTX):
        return format_exact_decimal(decimal.Decimal(str(value)))


def _decimal_from_numeric_json(value: int | float | str) -> decimal.Decimal:
    if type(value) is bool:
        raise ReportingError("reporting: boolean is not numeric")
    with decimal.localcontext(_EXACT_DECIMAL_CTX):
        if isinstance(value, (int, float)):
            return decimal.Decimal(str(value))
        try:
            dec = decimal.Decimal(value)
        except decimal.InvalidOperation:
            raise ReportingError("reporting: invalid decimal literal") from None
        if not dec.is_finite():
            raise ReportingError("reporting: nonfinite decimal literal")
        return dec


def _ratio_decimal(numerator: int, denominator: int) -> str:
    with decimal.localcontext(decimal.Context(prec=34, rounding=decimal.ROUND_HALF_EVEN)):
        q = decimal.Decimal(numerator) / decimal.Decimal(denominator)
        return format_exact_decimal(q)


def _mean_decimals(values: Sequence[decimal.Decimal]) -> str:
    with decimal.localcontext(decimal.Context(prec=34, rounding=decimal.ROUND_HALF_EVEN)):
        q = sum(values, decimal.Decimal(0)) / decimal.Decimal(len(values))
        return format_exact_decimal(q)


def loads_bounded_reporting_json(
    raw: bytes,
    *,
    stage: str,
    limits: ReportingLimits = DEFAULT_LIMITS,
    max_bytes: int | None = None,
) -> dict[str, Json]:
    """Parse strict UTF-8 bounded JSON object checking duplicates, nonfinite and depth."""
    limit = limits.max_artifact_bytes if max_bytes is None else max_bytes
    parsed = _loads_bounded_strict_json(
        raw,
        stage,
        max_bytes=limit,
        max_depth=limits.max_depth,
        error_cls=ReportingError,
    )
    if not isinstance(parsed, dict):
        raise ReportingError(f"{stage}: top-level JSON value must be an object")
    return as_object(parsed)


def _require_hex64(value: Json, stage: str) -> str:
    if not isinstance(value, str) or not _HEX64_RE.fullmatch(value):
        raise ReportingError(f"{stage}: invalid sha256 digest")
    return value


def _require_opt_hex64(value: Json, stage: str) -> str | None:
    return None if value is None else _require_hex64(value, stage)


def _require_decimal_str(value: Json, stage: str) -> str:
    if not isinstance(value, str) or not _DECIMAL_STR_RE.fullmatch(value):
        raise ReportingError(f"{stage}: invalid canonical decimal string")
    return value


def _require_opt_decimal_str(value: Json, stage: str) -> str | None:
    return None if value is None else _require_decimal_str(value, stage)


def _require_nonbool_int(value: Json, stage: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ReportingError(f"{stage}: invalid integer count")
    return value


def _require_cell_str(value: Json, stage: str, limits: ReportingLimits) -> str:
    if not isinstance(value, str):
        raise ReportingError(f"{stage}: expected string")
    if len(value) > limits.max_cell_text_chars:
        raise ReportingError(f"{stage}: text exceeds character limit")
    return value


def _require_opt_cell_str(value: Json, stage: str, limits: ReportingLimits) -> str | None:
    return None if value is None else _require_cell_str(value, stage, limits)


# ---------------------------------------------------------------------------
# Projection Extraction Helpers (US1: contextra.reporting_projection/1)
# ---------------------------------------------------------------------------


def _provider_kind(raw_kind: object) -> str:
    if isinstance(raw_kind, str) and raw_kind in PROVIDER_KINDS:
        return raw_kind
    return "unknown_kind"


def _execution_mode(
    raw_provider: Mapping[str, Json],
    raw_observations: Sequence[Mapping[str, Json]],
    raw_embed: object = None,
    raw_embed_prep: object = None,
) -> str:
    kind = raw_provider.get("kind")
    emb_obj = raw_embed if isinstance(raw_embed, Mapping) else None
    emb_kind = emb_obj.get("kind") if emb_obj is not None else None
    emb_remote = emb_kind in {"openrouter", "perplexity"}
    emb_simulated = (
        emb_obj is not None and emb_obj.get("simulated") is True
        if emb_remote
        else emb_kind == "offline"
    )
    emb_live = emb_remote and emb_obj is not None and emb_obj.get("simulated") is False

    sources: set[str] = set()
    emb_sources: set[str] = set()
    if isinstance(raw_embed_prep, Mapping):
        prep_tok = raw_embed_prep.get("tokens")
        if isinstance(prep_tok, Mapping):
            prep_src = prep_tok.get("source")
            if isinstance(prep_src, str):
                emb_sources.add(prep_src)
    for row in raw_observations:
        tokens = row.get("tokens")
        if isinstance(tokens, Mapping):
            for comp in ("prompt", "completion"):
                tok = tokens.get(comp)
                if isinstance(tok, Mapping):
                    src = tok.get("source")
                    if isinstance(src, str):
                        sources.add(src)
        row_emb = row.get("embedding")
        if isinstance(row_emb, Mapping):
            etok = row_emb.get("tokens")
            if isinstance(etok, Mapping):
                emb_src = etok.get("source")
                if isinstance(emb_src, str):
                    emb_sources.add(emb_src)

    if (
        "injected_provider" in sources | emb_sources
        or ("simulated_transport" in sources | emb_sources)
        or (emb_remote and emb_simulated)
    ):
        return "mixed_or_unknown"
    if kind == "offline":
        if emb_live or (emb_remote and "endpoint" in emb_sources):
            return "mixed_or_unknown"
        return "offline_fixture"
    if emb_kind == "offline" or "offline_fixture" in sources or "offline_fixture" in emb_sources:
        if sources == {"offline_fixture"} and not emb_live:
            return "offline_fixture"
        return "mixed_or_unknown"
    if kind in ("openai_compatible", "anthropic") or "endpoint" in sources:
        return "live_endpoint"
    return "mixed_or_unknown"


def _cache_execution_mode(source: Json, embedding_kind: Json, embedding_simulated: Json) -> str:
    if source == "simulated_prefix":
        return "mixed_or_unknown" if embedding_simulated is False else "offline_fixture"
    if (
        source == "simulated_transport"
        or embedding_kind == "offline"
        or embedding_simulated is True
    ):
        return "mixed_or_unknown"
    return "live_endpoint"


def _cache_token_source(source: Json, execution_mode: Json, provenance: Mapping[str, Json]) -> str:
    modes: tuple[str, ...]
    if source == "simulated_prefix":
        provider_kind, token_source = "offline", "offline_fixture"
        modes = ("offline_fixture", "mixed_or_unknown")
    elif source == "simulated_transport":
        provider_kind, token_source = "anthropic", "simulated_transport"
        modes = ("mixed_or_unknown",)
    elif source == "endpoint":
        provider_kind, token_source = "anthropic", "endpoint"
        modes = ("live_endpoint", "mixed_or_unknown")
    else:
        raise ReportingError("invalid generation cache source")
    if execution_mode not in modes or (
        provenance["provider_kind"] != provider_kind
        or execution_mode
        != _cache_execution_mode(
            source, provenance["embedding_kind"], provenance.get("embedding_simulated")
        )
    ):
        raise ReportingError("cache execution source disagrees with provider or execution mode")
    return token_source


def _extract_timing_cell(
    raw_timings: Mapping[str, Json],
    key: str,
    default_na_reason: str,
) -> dict[str, Json]:
    item = raw_timings.get(key)
    if not isinstance(item, Mapping):
        return {
            "origin": "not_applicable",
            "reason_code": default_na_reason,
            "state": "not_applicable",
            "unit": "ms",
            "value": None,
        }
    origin = item.get("origin")
    if origin == "measured" and "value" in item:
        return {
            "origin": "measured",
            "reason_code": None,
            "state": "known",
            "unit": "ms",
            "value": format_float_exact_decimal(as_number(item["value"])),
        }
    reason = normalize_reason_token(item.get("reason"))
    state = "not_applicable" if origin == "not_applicable" else "unavailable"
    return {
        "origin": state,
        "reason_code": reason or state,
        "state": state,
        "unit": "ms",
        "value": None,
    }


def _extract_token_cell(raw_tok: object, default_na_reason: str) -> dict[str, Json]:
    if not isinstance(raw_tok, Mapping):
        return {
            "method": None,
            "origin": "not_applicable",
            "reason_code": default_na_reason,
            "source": None,
            "state": "not_applicable",
            "unit": "tokens",
            "value": None,
        }
    origin = raw_tok.get("origin")
    if origin in {"provider_reported", "estimated"} and "value" in raw_tok:
        val = raw_tok["value"]
        if type(val) is not int or val < 0:
            raise ReportingError("source: invalid token integer value")
        src_val = raw_tok.get("source")
        safe_src = (
            src_val if src_val in {"offline_fixture", "simulated_transport", "endpoint"} else None
        )
        meth = "utf8-bytes-div4-v1" if raw_tok.get("method") == "utf8-bytes-div4-v1" else None
        return {
            "method": meth,
            "origin": str(origin),
            "reason_code": None,
            "source": safe_src,
            "state": "known",
            "unit": "tokens",
            "value": str(val),
        }
    reason = normalize_reason_token(raw_tok.get("reason"))
    state = "not_applicable" if origin == "not_applicable" else "unavailable"
    return {
        "method": None,
        "origin": state,
        "reason_code": reason or state,
        "source": None,
        "state": state,
        "unit": "tokens",
        "value": None,
    }


def _extract_coverage_cell(
    raw_ev: Mapping[str, Json],
    key: str,
    strategy_id: str,
) -> dict[str, Json]:
    val = raw_ev.get(key)
    if isinstance(val, Mapping) and (
        val.get("state") == "measured" or val.get("origin") in {"calculated", "measured"}
    ):
        if "value" in val:
            return {
                "reason_code": None,
                "state": "known",
                "value": format_float_exact_decimal(as_number(val["value"])),
            }
        if "coverage" in val:
            return {
                "reason_code": None,
                "state": "known",
                "value": format_float_exact_decimal(as_number(val["coverage"])),
            }
    reason = normalize_reason_token(val.get("reason")) if isinstance(val, Mapping) else None
    raw_st = val.get("state") or val.get("origin") if isinstance(val, Mapping) else None
    if not isinstance(val, Mapping):
        state = "not_applicable" if key != "evidence" else "unavailable"
        default_r = "legacy_metric_not_defined" if key != "evidence" else "unavailable"
    elif raw_st == "not_applicable":
        state = "not_applicable"
        default_r = "not_applicable"
    else:
        state = "unavailable"
        default_r = "unavailable"
    return {"reason_code": reason or default_r, "state": state, "value": None}


def _ordered_question_ids(result_data: Mapping[str, Json]) -> list[str]:
    dataset = as_object(result_data["dataset"])
    if "question_ids" in dataset:
        return [as_string(q) for q in as_array(dataset["question_ids"])]
    seen: list[str] = []
    seen_set: set[str] = set()
    for raw in as_array(result_data["observations"]):
        qid = as_string(as_object(raw)["question_id"])
        if qid not in seen_set:
            seen_set.add(qid)
            seen.append(qid)
    return seen


def _runtime_config_digest(effective_config: Mapping[str, Json]) -> str:
    raw_emb = effective_config.get("embedding")
    emb_rt: dict[str, Json] | None = None
    if isinstance(raw_emb, Mapping):
        emb_rt = {
            "batch_size": raw_emb.get("batch_size"),
            "document_prefix": raw_emb.get("document_prefix"),
            "kind": raw_emb.get("kind"),
            "max_input_bytes": raw_emb.get("max_input_bytes"),
            "query_prefix": raw_emb.get("query_prefix"),
        }
        kind = raw_emb.get("kind")
        if kind in {"openrouter", "perplexity"}:
            sub = raw_emb.get(kind)
            sub_map = sub if isinstance(sub, Mapping) else {}
            emb_rt["mode"] = raw_emb.get("mode")
            emb_rt["dimensions"] = sub_map.get("dimensions")
            emb_rt["encoding_format"] = sub_map.get("encoding_format")
            emb_rt["max_group_bytes"] = sub_map.get("max_group_bytes")
            emb_rt["max_request_bytes"] = sub_map.get("max_request_bytes")
            emb_rt["max_chunks_per_request"] = sub_map.get("max_chunks_per_request")
            if kind == "openrouter":
                emb_rt["provider"] = sub_map.get("provider")
    payload = {
        "budget": effective_config.get("budget"),
        "embedding": emb_rt,
        "generation": effective_config.get("generation"),
        "hybrid": effective_config.get("hybrid"),
        "prompt": effective_config.get("prompt"),
        "rag": effective_config.get("rag"),
        "schema_version": effective_config.get("schema_version"),
    }
    return domain_digest("runtime_config", payload)


def _index_pairs(
    items: Sequence[Json] | None,
) -> dict[tuple[str, str], Mapping[str, Json]]:
    if items is None:
        return {}
    out: dict[tuple[str, str], Mapping[str, Json]] = {}
    for entry in items:
        obj = as_object(entry)
        out[(as_string(obj["question_id"]), as_string(obj["strategy_id"]))] = obj
    return out


def _project_econ_cost_obj(
    cost_obj: Mapping[str, Json],
    currency: str | None,
) -> dict[str, Json]:
    state = as_string(cost_obj["state"])
    origin_raw = cost_obj.get("origin")
    zero_origin_raw = cost_obj.get("zero_origin")
    raw_cur = cost_obj.get("currency")
    unit = normalize_currency_token(raw_cur) if isinstance(raw_cur, str) else currency
    reason_code = normalize_reason_token(cost_obj.get("reason"))
    safe_origin = (
        origin_raw
        if isinstance(origin_raw, str) and origin_raw in _VALID_MEASURE_ORIGINS
        else "modeled_economics_v1"
    )
    safe_zero = (
        zero_origin_raw
        if isinstance(zero_origin_raw, str) and zero_origin_raw in _VALID_ZERO_ORIGINS
        else None
    )
    if state == "known":
        raw_total = cost_obj.get("complete_total", cost_obj.get("amount"))
        val = format_exact_decimal(as_string(raw_total))
        return {
            "origin": safe_origin,
            "reason_code": None,
            "state": "known",
            "unit": unit,
            "value": val,
            "zero_origin": safe_zero,
        }
    known_sub = cost_obj.get("known_subtotal", cost_obj.get("known_amount"))
    safe_st_origin = state if state in _VALID_MEASURE_ORIGINS else "unavailable"
    return {
        "origin": safe_st_origin,
        "reason_code": reason_code or safe_st_origin,
        "state": state,
        "unit": unit,
        "value": format_exact_decimal(as_string(known_sub)) if isinstance(known_sub, str) else None,
        "zero_origin": safe_zero,
    }


def _missing_reasons_list(obj: Mapping[str, Json]) -> list[Json]:
    out: list[Json] = []
    for mr in as_array(obj.get("missing_reasons", [])):
        mro = as_object(mr)
        out.append(
            {
                "count": int(as_number(mro["count"])),
                "reason_code": normalize_reason_token(mro.get("reason")) or "unavailable",
            }
        )
    return out


def _normalize_charge_triggers(raw_triggers: object) -> list[str]:
    out: list[str] = []
    for t in as_array(raw_triggers if isinstance(raw_triggers, list) else []):
        if isinstance(t, str) and t in _VALID_CHARGE_TRIGGERS and t not in out:
            out.append(t)
    return sorted(out)


def _entry_quantity_origins(entry: Mapping[str, Json]) -> set[str]:
    origins: set[str] = set()
    q_by = entry.get("quantity_by_origin")
    if isinstance(q_by, Mapping):
        for orig_k, orig_cnt in q_by.items():
            if (
                isinstance(orig_k, str)
                and orig_k in _VALID_QUANTITY_ORIGINS
                and type(orig_cnt) is int
                and orig_cnt > 0
            ):
                origins.add(orig_k)
    q_orig = entry.get("quantity_origin")
    if isinstance(q_orig, str) and q_orig in _VALID_QUANTITY_ORIGINS:
        origins.add(q_orig)
    if not origins:
        if entry.get("trigger") is not None:
            ev_st = entry.get("event_state")
            if ev_st == "true":
                origins.add("fixed_event")
            elif ev_st == "false" or entry.get("state") == "not_applicable":
                origins.add("no_consumption")
            elif entry.get("state") == "unavailable":
                origins.add("unavailable")
        elif entry.get("state") == "not_applicable":
            origins.add("no_consumption")
        elif entry.get("state") == "unavailable":
            origins.add("unavailable")
    return origins


def _ledger_ownership_summary(
    entries: Sequence[Mapping[str, Json]],
    *,
    owns_fixed_and_prep: bool,
) -> dict[str, Json]:
    scopes: set[str] = set()
    prov_kinds: set[str] = set()
    qty_origins: set[str] = set()
    prep_cnt = 0
    cfg_cnt = 0
    obs_cnt = 0
    for entry in entries:
        sc = entry.get("scope")
        if isinstance(sc, str) and sc in _VALID_LEDGER_SCOPES:
            scopes.add(sc)
            if sc == "strategy_preparation":
                prep_cnt += 1
            elif sc == "configured_strategy":
                cfg_cnt += 1
            elif sc == "observation":
                obs_cnt += 1
        pk = entry.get("provenance_kind")
        if isinstance(pk, str) and pk in _VALID_PROVENANCE_KINDS:
            prov_kinds.add(pk)
        qty_origins.update(_entry_quantity_origins(entry))
    return {
        "configured_strategy_entries": cfg_cnt,
        "entry_count": len(entries),
        "observation_entries": obs_cnt,
        "owns_fixed_and_prep": owns_fixed_and_prep,
        "provenance_kinds": cast(list[Json], sorted(prov_kinds)),
        "quantity_origins": cast(list[Json], sorted(qty_origins)),
        "scopes": cast(list[Json], sorted(scopes)),
        "strategy_preparation_entries": prep_cnt,
    }


def _project_by_category_breakdown(
    cost_obj: Mapping[str, Json],
    entries: Sequence[Mapping[str, Json]],
    currency: str | None,
    *,
    include_ledger_meta: bool,
) -> dict[str, Json]:
    raw_by_cat = cost_obj.get("by_category")
    if not isinstance(raw_by_cat, Mapping):
        return {}
    by_cat_entries: dict[str, list[Mapping[str, Json]]] = {}
    if include_ledger_meta:
        for entry in entries:
            cat = entry.get("category")
            if isinstance(cat, str):
                by_cat_entries.setdefault(cat, []).append(entry)
    out: dict[str, Json] = {}
    for cat in sorted(raw_by_cat):
        cat_tok = normalize_category_token(cat)
        sub = as_object(raw_by_cat[cat])
        st = as_string(sub["state"])
        raw_comp = sub.get("complete_total")
        raw_known = sub.get("known_subtotal")
        raw_cur = sub.get("currency")
        sub_cur = normalize_currency_token(raw_cur) if isinstance(raw_cur, str) else currency
        z_raw = sub.get("zero_origin")
        safe_zero = z_raw if isinstance(z_raw, str) and z_raw in _VALID_ZERO_ORIGINS else None
        item: dict[str, Json] = {
            "complete_total": format_exact_decimal(as_string(raw_comp))
            if isinstance(raw_comp, str)
            else None,
            "known_subtotal": format_exact_decimal(as_string(raw_known))
            if isinstance(raw_known, str)
            else None,
            "reason_code": normalize_reason_token(sub.get("reason")),
            "state": st,
            "zero_origin": safe_zero,
        }
        if include_ledger_meta:
            cat_entries = by_cat_entries.get(cat, [])
            scopes = {
                str(e["scope"])
                for e in cat_entries
                if isinstance(e.get("scope"), str) and e["scope"] in _VALID_LEDGER_SCOPES
            }
            pks = {
                str(e["provenance_kind"])
                for e in cat_entries
                if isinstance(e.get("provenance_kind"), str)
                and e["provenance_kind"] in _VALID_PROVENANCE_KINDS
            }
            trigs = {
                str(e["trigger"])
                for e in cat_entries
                if isinstance(e.get("trigger"), str) and e["trigger"] in _VALID_CHARGE_TRIGGERS
            }
            q_origs: set[str] = set()
            for e in cat_entries:
                q_origs.update(_entry_quantity_origins(e))
            item.update(
                {
                    "currency": sub_cur,
                    "entry_count": int(as_number(sub["entry_count"])),
                    "known_count": int(as_number(sub["known_count"])),
                    "lifecycle_scopes": cast(list[Json], sorted(scopes)),
                    "not_applicable_count": int(as_number(sub["not_applicable_count"])),
                    "partial_count": int(as_number(sub["partial_count"])),
                    "provenance_kinds": cast(list[Json], sorted(pks)),
                    "quantity_origins": cast(list[Json], sorted(q_origs)),
                    "triggers": cast(list[Json], sorted(trigs)),
                    "unavailable_count": int(as_number(sub["unavailable_count"])),
                    "unmodeled_count": int(as_number(sub["unmodeled_count"])),
                }
            )
        out[cat_tok] = item
    return out


def _project_observation_cost(
    econ_row: Mapping[str, Json] | None,
    obs_entries: Sequence[Mapping[str, Json]],
    currency: str | None,
) -> dict[str, Json]:
    if econ_row is None:
        return {
            "amount": None,
            "by_category": {},
            "currency": None,
            "excluded_triggers": [],
            "known_subtotal": None,
            "origin": "unavailable",
            "provenance_kinds": [],
            "quantity_origins": [],
            "reason_code": "optional_artifact_not_supplied",
            "state": "unavailable",
            "zero_origin": None,
        }
    rc = as_object(econ_row["cost"])
    rc_state = as_string(rc["state"])
    rc_amt = rc.get("complete_total") if rc_state == "known" else rc.get("known_subtotal")
    known_sub = rc.get("known_subtotal")
    z_raw = rc.get("zero_origin")
    safe_zero = z_raw if isinstance(z_raw, str) and z_raw in _VALID_ZERO_ORIGINS else None
    pks = sorted(
        {
            str(e["provenance_kind"])
            for e in obs_entries
            if isinstance(e.get("provenance_kind"), str)
            and e["provenance_kind"] in _VALID_PROVENANCE_KINDS
        }
    )
    q_origs: set[str] = set()
    for e in obs_entries:
        q_origs.update(_entry_quantity_origins(e))
    return {
        "amount": format_exact_decimal(as_string(rc_amt)) if isinstance(rc_amt, str) else None,
        "by_category": _project_by_category_breakdown(
            rc, obs_entries, currency, include_ledger_meta=False
        ),
        "currency": currency,
        "excluded_triggers": cast(
            list[Json], _normalize_charge_triggers(rc.get("excluded_triggers"))
        ),
        "known_subtotal": (
            format_exact_decimal(as_string(known_sub)) if isinstance(known_sub, str) else None
        ),
        "origin": "modeled_economics_v1" if rc_state == "known" else rc_state,
        "provenance_kinds": cast(list[Json], pks),
        "quantity_origins": cast(list[Json], sorted(q_origs)),
        "reason_code": normalize_reason_token(rc.get("reason")),
        "state": rc_state,
        "zero_origin": safe_zero,
    }


def _project_pricing_scope(
    pricing_data: Mapping[str, Json],
    economics_data: Mapping[str, Json] | None,
    embed_kind: str,
    currency: str | None,
    included_cats: list[str],
    excluded_categories: list[str],
) -> dict[str, Json]:
    basis_kind = as_string(pricing_data["basis_kind"])
    if basis_kind not in _VALID_BASIS_KINDS:
        raise ReportingError("pricing: unsupported pricing basis_kind")
    excluded_triggers = _normalize_charge_triggers(pricing_data.get("excluded_triggers"))

    raw_bindings = pricing_data.get("bindings")
    gen_state = "not_declared"
    emb_state = "not_declared"
    gen_prov_kind: str | None = None
    emb_prov_kind: str | None = None
    unused_bindings: list[str] = []
    if isinstance(raw_bindings, Mapping):
        if isinstance(raw_bindings.get("generation"), Mapping):
            gen_state = "active"
            gen_prov_kind = _provider_kind(
                as_object(raw_bindings["generation"]).get("provider_kind")
            )
        if isinstance(raw_bindings.get("embedding"), Mapping):
            emb_prov_kind = _provider_kind(
                as_object(raw_bindings["embedding"]).get("provider_kind")
            )
            if embed_kind == "none":
                emb_state = "declared_unused_in_workload"
                unused_bindings.append("embedding")
            else:
                emb_state = "active"

    rates_raw = pricing_data.get("token_rates", pricing_data.get("rates", {}))
    rates_obj = as_object(rates_raw) if isinstance(rates_raw, Mapping) else {}
    projected_rates: dict[str, Json] = {}
    for cat in sorted(rates_obj):
        cat_tok = normalize_category_token(cat)
        entry = as_object(rates_obj[cat])
        r_st = as_string(entry["state"])
        r_unit = as_string(entry.get("unit", "per_million_tokens"))
        if r_unit not in _VALID_RATE_UNITS:
            r_unit = "per_million_tokens"
        raw_rate = entry.get("rate")
        projected_rates[cat_tok] = {
            "rate": format_exact_decimal(as_string(raw_rate))
            if r_st == "known" and isinstance(raw_rate, str)
            else None,
            "reason_code": normalize_reason_token(entry.get("reason")),
            "state": r_st,
            "unit": r_unit,
        }

    fixed_raw = pricing_data.get("fixed_charges", [])
    fixed_items = (
        [as_object(c) for c in as_array(fixed_raw)]
        if isinstance(fixed_raw, list)
        else [as_object(c) for c in as_object(fixed_raw).values()]
    )
    projected_fixed: list[tuple[str, str, dict[str, Json]]] = []
    for fc in fixed_items:
        f_cat = normalize_category_token(fc.get("category", fc.get("charge_id", "fixed")))
        f_trig_raw = fc.get("trigger")
        f_trig = (
            str(f_trig_raw)
            if isinstance(f_trig_raw, str) and f_trig_raw in _VALID_CHARGE_TRIGGERS
            else "configured_strategy_workload"
        )
        f_unit_raw = fc.get("unit")
        f_unit = (
            str(f_unit_raw)
            if isinstance(f_unit_raw, str) and f_unit_raw in _VALID_FIXED_CHARGE_UNITS
            else "per_configured_strategy"
        )
        f_st = as_string(fc.get("state", "unavailable"))
        raw_amt = fc.get("amount")
        projected_fixed.append(
            (
                f_cat,
                f_trig,
                {
                    "amount": format_exact_decimal(as_string(raw_amt))
                    if f_st == "known" and isinstance(raw_amt, str)
                    else None,
                    "category": f_cat,
                    "reason_code": normalize_reason_token(fc.get("reason")),
                    "state": f_st,
                    "trigger": f_trig,
                    "unit": f_unit,
                },
            )
        )
    projected_fixed.sort(key=lambda item: (item[0], item[1]))

    assumptions: set[str] = {
        "modeled_not_billed",
        "scope_limited_to_source_workload",
        (
            "provider_model_bound_schedule"
            if basis_kind == "provider_model_bound"
            else "uniform_hypothetical_schedule"
        ),
    }
    if economics_data is not None:
        for lim_tok in as_array(economics_data.get("limitations", [])):
            if isinstance(lim_tok, str) and lim_tok in _VALID_MODELED_ASSUMPTIONS:
                assumptions.add(lim_tok)
        methods_map = economics_data.get("methods")
        if isinstance(methods_map, Mapping) and methods_map.get("hybrid_allocation") is not None:
            assumptions.add("hybrid_prep_allocated_at_strategy_level")

    return {
        "basis_kind": basis_kind,
        "bindings_summary": {
            "embedding": emb_state,
            "embedding_provider_kind": emb_prov_kind,
            "generation": gen_state,
            "generation_provider_kind": gen_prov_kind,
        },
        "currency": currency,
        "excluded_categories": cast(list[Json], sorted(set(excluded_categories))),
        "excluded_triggers": cast(list[Json], excluded_triggers),
        "fixed_charges": [item[2] for item in projected_fixed],
        "included_categories": cast(list[Json], sorted(set(included_cats))),
        "modeled_assumptions": cast(list[Json], sorted(assumptions)),
        "pricing_method": "pricing-v2"
        if pricing_data.get("schema") == CACHE_PRICING_SCHEMA
        else "pricing-v1",
        **(
            {"effective_date": pricing_data["effective_date"]}
            if pricing_data.get("schema") == CACHE_PRICING_SCHEMA
            else {}
        ),
        "token_rates": projected_rates,
        "unit_scale": "per_1m_tokens",
        "unused_bindings": cast(list[Json], sorted(unused_bindings)),
    }


def _project_workload_preparation_scope(
    result_data: Mapping[str, Json],
    configured_strategies: Sequence[str],
) -> dict[str, Json]:
    raw_prep_ms = as_object(result_data.get("strategy_preparation_ms", {}))
    raw_ep = result_data.get("embedding_preparation")
    raw_ept = result_data.get("embedding_preparation_timings")
    if "dense_rag" in configured_strategies and isinstance(raw_ep, Mapping):
        ep = as_object(raw_ep)
        ept = as_object(raw_ept) if isinstance(raw_ept, Mapping) else {}
        ep_status = as_string(ep.get("status", "unavailable"))
        if ep_status not in _VALID_PREP_STATUSES:
            ep_status = "unavailable"
        dense_prep: dict[str, Json] = {
            "attempted": bool(ep.get("attempted", False)),
            "batches_attempted": int(as_number(ep.get("batches_attempted", 0))),
            "batches_completed": int(as_number(ep.get("batches_completed", 0))),
            "corpus_embedding_ms": _extract_timing_cell(
                ept, "corpus_embedding_ms", "strategy_not_dense"
            ),
            "failure_category": normalize_failure_category(
                as_string(ep["failure_category"])
                if isinstance(ep.get("failure_category"), str)
                else None
            ),
            "items_attempted": int(as_number(ep.get("items_attempted", 0))),
            "items_completed": int(as_number(ep.get("items_completed", 0))),
            "reason_code": normalize_reason_token(ep.get("reason")),
            "segmentation_ms": _extract_timing_cell(ept, "segmentation_ms", "strategy_not_dense"),
            "shared_across_questions": True,
            "state": "known" if ep_status == "completed" else "unavailable",
            "status": ep_status,
        }
    else:
        dense_prep = {
            "attempted": False,
            "batches_attempted": 0,
            "batches_completed": 0,
            "corpus_embedding_ms": _extract_timing_cell(
                {}, "corpus_embedding_ms", "strategy_not_dense"
            ),
            "failure_category": None,
            "items_attempted": 0,
            "items_completed": 0,
            "reason_code": "strategy_not_dense",
            "segmentation_ms": _extract_timing_cell({}, "segmentation_ms", "strategy_not_dense"),
            "shared_across_questions": False,
            "state": "not_applicable",
            "status": "not_applicable",
        }

    raw_hp = result_data.get("hybrid_preparation")
    if "hybrid" in configured_strategies and isinstance(raw_hp, Mapping):
        hp = as_object(raw_hp)
        hp_status = as_string(hp.get("status", "unavailable"))
        if hp_status not in _VALID_PREP_STATUSES:
            hp_status = "unavailable"
        hybrid_prep: dict[str, Json] = {
            "preparation_ms": _extract_timing_cell(raw_prep_ms, "hybrid", "strategy_not_hybrid"),
            "reason_code": normalize_reason_token(hp.get("reason")),
            "shared_across_routes": True,
            "state": "known" if hp_status == "completed" else "unavailable",
            "status": hp_status,
        }
    else:
        hybrid_prep = {
            "preparation_ms": _extract_timing_cell({}, "hybrid", "strategy_not_hybrid"),
            "reason_code": "strategy_not_hybrid",
            "shared_across_routes": False,
            "state": "not_applicable",
            "status": "not_applicable",
        }

    return {
        "dense_embedding": dense_prep,
        "hybrid": hybrid_prep,
        "shared_prep_never_double_counted": True,
    }


def _project_strategy_preparation(
    strat: str,
    effective_route: str | None,
    prep_scope: Mapping[str, Json],
    raw_prep_ms: Mapping[str, Json],
) -> dict[str, Json]:
    if effective_route is not None:
        return {
            "effective_scope": "variable_route_slice_excludes_shared_prep",
            "owns_shared_preparation": False,
            "preparation_ms": {
                "origin": "not_applicable",
                "reason_code": "route_view_variable_only",
                "state": "not_applicable",
                "unit": "ms",
                "value": None,
            },
            "reason_code": "route_view_variable_only",
            "status": "not_applicable",
        }
    strat_ms = _extract_timing_cell(raw_prep_ms, strat, "not_applicable")
    if strat == "dense_rag":
        dp = as_object(prep_scope["dense_embedding"])
        st = as_string(dp["status"])
        rc = dp["reason_code"]
        scope_tok = "strategy_level_shared_prep"
    elif strat == "hybrid":
        hp = as_object(prep_scope["hybrid"])
        st = as_string(hp["status"])
        rc = hp["reason_code"]
        scope_tok = "strategy_level_shared_prep"
    else:
        st = (
            "completed"
            if strat_ms["state"] == "known"
            else ("not_applicable" if strat_ms["state"] == "not_applicable" else "unavailable")
        )
        rc = strat_ms["reason_code"]
        scope_tok = "no_shared_prep"
    return {
        "effective_scope": scope_tok,
        "owns_shared_preparation": True,
        "preparation_ms": strat_ms,
        "reason_code": rc,
        "status": st,
    }


def _project_economics_section(
    strategy_id: str,
    effective_route: str | None,
    econ_strat: Mapping[str, Json] | None,
    strat_entries: Sequence[Mapping[str, Json]],
    currency: str | None,
    excluded_categories: list[str],
    has_economics: bool,
) -> dict[str, Json]:
    if not has_economics or econ_strat is None:
        return {
            "by_category": {},
            "complete_total": {
                "origin": "unavailable",
                "reason_code": "optional_artifact_not_supplied",
                "state": "unavailable",
                "unit": None,
                "value": None,
                "zero_origin": None,
            },
            "cps": {
                "denominator_successes": 0,
                "origin": "unavailable",
                "reason_code": "optional_artifact_not_supplied",
                "state": "unavailable",
                "unit": None,
                "value": None,
            },
            "currency": None,
            "excluded_categories": [],
            "excluded_triggers": [],
            "known_subtotal": {
                "origin": "unavailable",
                "reason_code": "optional_artifact_not_supplied",
                "state": "unavailable",
                "unit": None,
                "value": None,
            },
            "ledger_ownership": _ledger_ownership_summary([], owns_fixed_and_prep=False),
            "missing_reasons": [],
            "route_subtotals": [],
            "unallocated_shared_prep": {
                "origin": "not_applicable" if strategy_id != "hybrid" else "unavailable",
                "reason_code": (
                    "strategy_not_hybrid"
                    if strategy_id != "hybrid"
                    else "optional_artifact_not_supplied"
                ),
                "state": "not_applicable" if strategy_id != "hybrid" else "unavailable",
                "unit": None,
                "value": None,
            },
        }

    if effective_route is not None:
        rv_cost = as_object(econ_strat["variable_cost"])
        comp_cost = _project_econ_cost_obj(rv_cost, currency)
        return {
            "by_category": _project_by_category_breakdown(
                rv_cost, strat_entries, currency, include_ledger_meta=True
            ),
            "complete_total": comp_cost,
            "cps": {
                "denominator_successes": 0,
                "origin": "not_applicable",
                "reason_code": "route_cps_not_applicable",
                "state": "not_applicable",
                "unit": f"{currency}_per_success" if currency else None,
                "value": None,
            },
            "currency": currency,
            "excluded_categories": cast(list[Json], list(excluded_categories)),
            "excluded_triggers": cast(
                list[Json], _normalize_charge_triggers(rv_cost.get("excluded_triggers"))
            ),
            "known_subtotal": {
                "origin": comp_cost["origin"],
                "reason_code": comp_cost["reason_code"],
                "state": comp_cost["state"],
                "unit": currency,
                "value": comp_cost["value"],
            },
            "ledger_ownership": _ledger_ownership_summary(strat_entries, owns_fixed_and_prep=False),
            "missing_reasons": _missing_reasons_list(rv_cost),
            "route_subtotals": [],
            "unallocated_shared_prep": {
                "origin": "not_applicable",
                "reason_code": "route_view_variable_only",
                "state": "not_applicable",
                "unit": currency,
                "value": None,
            },
        }

    cost_obj = as_object(econ_strat["cost"])
    comp_cost = _project_econ_cost_obj(cost_obj, currency)
    cps_obj = as_object(econ_strat["cps"])
    cps_state = as_string(cps_obj["state"])
    cps_reason = normalize_reason_token(cps_obj.get("reason"))
    cps_val = (
        format_exact_decimal(as_string(cps_obj["value"]))
        if cps_state == "known" and isinstance(cps_obj.get("value"), str)
        else None
    )
    route_subtotals: list[Json] = []
    unallocated: dict[str, Json] = {
        "origin": "not_applicable",
        "reason_code": "strategy_not_hybrid",
        "state": "not_applicable",
        "unit": currency,
        "value": None,
    }
    if strategy_id == "hybrid":
        recon = econ_strat.get("hybrid_reconciliation")
        if isinstance(recon, Mapping):
            un_obj = as_object(recon["unallocated_strategy"])
            un_st = as_string(un_obj["state"])
            un_amt = (
                un_obj.get("complete_total") if un_st == "known" else un_obj.get("known_subtotal")
            )
            unallocated = {
                "origin": "modeled_economics_v1" if un_st == "known" else un_st,
                "reason_code": normalize_reason_token(un_obj.get("reason")),
                "state": un_st,
                "unit": currency,
                "value": format_exact_decimal(as_string(un_amt))
                if isinstance(un_amt, str)
                else None,
            }
            for r_name, rv_raw in sorted(as_object(recon["reached_routes"]).items()):
                rv_c = as_object(rv_raw)
                rv_st = as_string(rv_c["state"])
                rv_amt = (
                    rv_c.get("complete_total") if rv_st == "known" else rv_c.get("known_subtotal")
                )
                route_subtotals.append(
                    {
                        "complete_total": (
                            format_exact_decimal(as_string(rv_amt))
                            if isinstance(rv_amt, str)
                            else None
                        ),
                        "effective_route": str(r_name),
                        "state": rv_st,
                        "variable_only": True,
                    }
                )
    known_sub = cost_obj.get("known_subtotal")
    known_sub_val = (
        format_exact_decimal(as_string(known_sub))
        if isinstance(known_sub, str)
        else (comp_cost["value"] if comp_cost["state"] == "known" else None)
    )
    k_state = (
        "known"
        if comp_cost["state"] == "known"
        else ("partial" if known_sub_val is not None else comp_cost["state"])
    )
    return {
        "by_category": _project_by_category_breakdown(
            cost_obj, strat_entries, currency, include_ledger_meta=True
        ),
        "complete_total": comp_cost,
        "cps": {
            "denominator_successes": int(as_number(cps_obj["denominator_successes"])),
            "origin": "modeled_economics_v1" if cps_state == "known" else cps_state,
            "reason_code": cps_reason,
            "state": cps_state,
            "unit": f"{currency}_per_success" if currency else None,
            "value": cps_val,
        },
        "currency": currency,
        "excluded_categories": cast(list[Json], list(excluded_categories)),
        "excluded_triggers": cast(
            list[Json], _normalize_charge_triggers(cost_obj.get("excluded_triggers"))
        ),
        "known_subtotal": {
            "origin": "modeled_economics_v1" if known_sub_val is not None else comp_cost["state"],
            "reason_code": None if known_sub_val is not None else comp_cost["reason_code"],
            "state": k_state,
            "unit": currency,
            "value": known_sub_val,
        },
        "ledger_ownership": _ledger_ownership_summary(strat_entries, owns_fixed_and_prep=True),
        "missing_reasons": _missing_reasons_list(cost_obj),
        "route_subtotals": route_subtotals,
        "unallocated_shared_prep": unallocated,
    }


def _aggregate_timing(
    rows: Sequence[Mapping[str, Json]],
    key: str,
    na_default: str,
) -> dict[str, Json]:
    vals: list[decimal.Decimal] = []
    unavail = 0
    na = 0
    for row in rows:
        t = as_object(as_object(row["timings"])[key])
        st = t["state"]
        if st == "known" and isinstance(t["value"], str):
            vals.append(_decimal_from_numeric_json(t["value"]))
        elif st == "not_applicable":
            na += 1
        else:
            unavail += 1
    if not rows or na == len(rows):
        return {
            "denominator": 0,
            "max": None,
            "mean": None,
            "min": None,
            "reason_code": na_default if rows else "empty_population",
            "state": "not_applicable" if rows else "unavailable",
            "sum": None,
            "unit": "ms",
        }
    if not vals:
        return {
            "denominator": 0,
            "max": None,
            "mean": None,
            "min": None,
            "reason_code": "unavailable",
            "state": "unavailable",
            "sum": None,
            "unit": "ms",
        }
    state = "known" if unavail == 0 else "partial"
    with decimal.localcontext(_EXACT_DECIMAL_CTX):
        sum_val = sum(vals, decimal.Decimal(0))
        min_val = min(vals)
        max_val = max(vals)
    return {
        "denominator": len(vals),
        "max": format_exact_decimal(max_val),
        "mean": _mean_decimals(vals),
        "min": format_exact_decimal(min_val),
        "reason_code": None if state == "known" else "unavailable",
        "state": state,
        "sum": format_exact_decimal(sum_val),
        "unit": "ms",
    }


def _aggregate_token_sum(
    rows: Sequence[Mapping[str, Json]],
    component: str,
    target_origin: str,
    *,
    strategy_id: str,
) -> dict[str, Json]:
    vals: list[int] = []
    unavail = 0
    for row in rows:
        cell = as_object(as_object(row["tokens"])[component])
        if (
            cell["origin"] == target_origin
            and cell["state"] == "known"
            and isinstance(cell["value"], str)
        ):
            vals.append(int(cell["value"]))
        elif cell["origin"] == "unavailable" and (
            component == "context" or row["request_attempted"] is True
        ):
            unavail += 1
    if strategy_id != "dense_rag" and component == "embedding":
        return {
            "origin": "not_applicable",
            "reason_code": "strategy_not_dense",
            "state": "not_applicable",
            "unit": "tokens",
            "value": None,
        }
    if not vals:
        st = "unavailable" if unavail > 0 else "not_applicable"
        reason = "unavailable" if unavail > 0 else "no_observations_from_origin"
        return {"origin": st, "reason_code": reason, "state": st, "unit": "tokens", "value": None}
    st = "known" if unavail == 0 else "partial"
    return {
        "origin": target_origin,
        "reason_code": None if st == "known" else "unavailable",
        "state": st,
        "unit": "tokens",
        "value": str(sum(vals)),
    }


def _span_cov_summary(rows: Sequence[Mapping[str, Json]]) -> dict[str, Json]:
    ev_cov_vals = [
        _decimal_from_numeric_json(as_string(span["value"]))
        for r in rows
        for span in [as_object(as_object(r["retrieval"])["span_coverage"])]
        if span["state"] == "known" and isinstance(span["value"], str)
    ]
    if not ev_cov_vals:
        return {
            "denominator": 0,
            "origin": "not_applicable",
            "reason_code": "no_applicable_gold_evidence",
            "state": "not_applicable",
            "unit": "ratio",
            "value": None,
        }
    return {
        "denominator": len(ev_cov_vals),
        "origin": "calculated",
        "reason_code": None,
        "state": "known",
        "unit": "ratio",
        "value": _mean_decimals(ev_cov_vals),
    }


def _aggregate_strategy_quality(
    rows: Sequence[Mapping[str, Json]],
    eval_v2_view: Mapping[str, Json] | None,
    has_eval_v2: bool,
) -> dict[str, Json]:
    configured = len(rows)
    completed = [r for r in rows if r["status"] == "completed"]
    completed_ans = [r for r in completed if r["answerable"] == "true"]
    outcome_counts = Counter(as_string(r["outcome"]) for r in rows)
    ev_cov = _span_cov_summary(rows)

    if has_eval_v2 and eval_v2_view is not None:
        rates = as_object(eval_v2_view["rates"])

        def _conv(name: str) -> dict[str, Json]:
            r = as_object(rates[name])
            st = as_string(r["state"])
            mst = "known" if st == "measured" else ("unavailable" if st == "not_evaluated" else st)
            return {
                "denominator": int(as_number(r["denominator"])),
                "origin": "calculated" if mst == "known" else mst,
                "reason_code": normalize_reason_token(r.get("reason")),
                "state": mst,
                "unit": "ratio",
                "value": format_float_exact_decimal(as_number(r["value"]))
                if mst == "known"
                else None,
            }

        strict_cnt = sum(r["outcome"] == "strict_component_match" for r in completed_ans)
        ans_c: dict[str, Json] = (
            {
                "denominator": len(completed_ans),
                "origin": "calculated",
                "reason_code": None,
                "state": "known",
                "unit": "ratio",
                "value": _ratio_decimal(strict_cnt, len(completed_ans)),
            }
            if completed_ans
            else {
                "denominator": 0,
                "origin": "unavailable",
                "reason_code": "empty_population",
                "state": "unavailable",
                "unit": "ratio",
                "value": None,
            }
        )
        return {
            "answerable_correct_rate": ans_c,
            "configured_success_rate": _conv("configured_outcome_success"),
            "evidence_coverage_mean": ev_cov,
            "mean_component_coverage": _conv("mean_component_coverage"),
            "outcome_counts": {k: int(outcome_counts[k]) for k in sorted(outcome_counts)},
            "strict_component_match_rate": _conv("completed_answerable_success"),
        }

    succ_cnt = sum(r["outcome"] in {"correct", "justified_abstention"} for r in rows)
    ans_cnt = sum(r["outcome"] == "correct" for r in completed_ans)
    na_ratio: dict[str, Json] = {
        "denominator": 0,
        "origin": "not_applicable",
        "reason_code": "not_applicable",
        "state": "not_applicable",
        "unit": "ratio",
        "value": None,
    }
    return {
        "answerable_correct_rate": (
            {
                "denominator": len(completed_ans),
                "origin": "calculated",
                "reason_code": None,
                "state": "known",
                "unit": "ratio",
                "value": _ratio_decimal(ans_cnt, len(completed_ans)),
            }
            if completed_ans
            else {
                "denominator": 0,
                "origin": "unavailable",
                "reason_code": "empty_population",
                "state": "unavailable",
                "unit": "ratio",
                "value": None,
            }
        ),
        "configured_success_rate": (
            {
                "denominator": configured,
                "origin": "calculated",
                "reason_code": None,
                "state": "known",
                "unit": "ratio",
                "value": _ratio_decimal(succ_cnt, configured),
            }
            if configured > 0
            else {
                "denominator": 0,
                "origin": "unavailable",
                "reason_code": "empty_population",
                "state": "unavailable",
                "unit": "ratio",
                "value": None,
            }
        ),
        "evidence_coverage_mean": ev_cov,
        "mean_component_coverage": dict(na_ratio),
        "outcome_counts": {k: int(outcome_counts[k]) for k in sorted(outcome_counts)},
        "strict_component_match_rate": dict(na_ratio),
    }


def _aggregate_strategy_retrieval(
    strategy_id: str,
    effective_route: str | None,
    rows: Sequence[Mapping[str, Json]],
    eval_v2_view: Mapping[str, Json] | None,
    evidence_tier: str,
) -> dict[str, Json]:
    is_fc = strategy_id in ("full_context", "cag") or effective_route == "full_context"

    def _conv_cov(obj: Mapping[str, Json]) -> dict[str, Json]:
        raw_s = as_string(obj["state"])
        st = (
            "known"
            if raw_s == "measured"
            else ("unavailable" if raw_s == "not_evaluated" else raw_s)
        )
        return {
            "denominator": int(as_number(obj["denominator"])),
            "origin": "calculated" if st == "known" else st,
            "reason_code": normalize_reason_token(obj.get("reason")),
            "state": st,
            "unit": "ratio",
            "value": format_float_exact_decimal(as_number(obj["value"])) if st == "known" else None,
        }

    default_missing = (
        "absent_gold_evidence"
        if evidence_tier == "verified_join"
        else "recorded_unverified_dataset"
    )

    def _mean_cov(key: str) -> dict[str, Json]:
        vals = [
            _decimal_from_numeric_json(as_string(cell["value"]))
            for r in rows
            for cell in [as_object(as_object(r["retrieval"])[key])]
            if cell["state"] == "known" and isinstance(cell["value"], str)
        ]
        if vals:
            return {
                "denominator": len(vals),
                "origin": "calculated",
                "reason_code": None,
                "state": "known",
                "unit": "ratio",
                "value": _mean_decimals(vals),
            }
        all_na = bool(rows) and all(
            as_object(as_object(r["retrieval"])[key])["state"] == "not_applicable" for r in rows
        )
        if is_fc and all_na:
            return {
                "denominator": 0,
                "origin": "not_applicable",
                "reason_code": "full_context_not_applicable",
                "state": "not_applicable",
                "unit": "ratio",
                "value": None,
            }
        if all_na:
            return {
                "denominator": 0,
                "origin": "not_applicable",
                "reason_code": "legacy_metric_not_defined",
                "state": "not_applicable",
                "unit": "ratio",
                "value": None,
            }
        return {
            "denominator": 0,
            "origin": "unavailable",
            "reason_code": default_missing,
            "state": "unavailable",
            "unit": "ratio",
            "value": None,
        }

    if eval_v2_view is not None:
        ev_map = as_object(eval_v2_view["evidence"])
        doc_mean = _conv_cov(as_object(ev_map["document"]))
        pas_mean = _conv_cov(as_object(ev_map["passage"]))
    else:
        doc_mean = _mean_cov("document_coverage")
        pas_mean = _mean_cov("passage_coverage")

    if is_fc:
        return {
            "document_coverage_mean": doc_mean,
            "passage_coverage_mean": pas_mean,
            "ranking_by_cutoff": [],
            "ranking_eligible_rows": 0,
            "ranking_state": "not_applicable",
            "reason_code": "full_context_not_applicable",
        }
    if eval_v2_view is not None:
        rank_obj = as_object(eval_v2_view["ranking"])
        by_cutoff: list[Json] = []
        for entry in as_array(rank_obj.get("by_cutoff", [])):
            e = as_object(entry)
            by_cutoff.append(
                {
                    "k": int(as_number(e["k"])),
                    "mean_precision_fixed_k": _conv_cov(as_object(e["mean_precision_fixed_k"])),
                    "mean_recall": _conv_cov(as_object(e["mean_recall"])),
                    "mrr": _conv_cov(as_object(e["mrr"])),
                }
            )
        r_state = "known" if rank_obj["state"] == "measured" else as_string(rank_obj["state"])
        r_reason = None if r_state == "known" else normalize_reason_token(rank_obj.get("reason"))
        return {
            "document_coverage_mean": doc_mean,
            "passage_coverage_mean": pas_mean,
            "ranking_by_cutoff": by_cutoff,
            "ranking_eligible_rows": int(as_number(rank_obj["eligible_rows"])),
            "ranking_state": r_state,
            "reason_code": r_reason,
        }

    rank_eligible = [
        as_object(r["retrieval"])
        for r in rows
        if as_object(r["retrieval"])["applicable"] is True
        and as_object(r["retrieval"])["state"] == "known"
    ]
    cutoffs = sorted({int(as_number(r["k"])) for r in rank_eligible if type(r["k"]) is int})
    by_cutoff = []
    for k in cutoffs:
        sub = [r for r in rank_eligible if r["k"] == k]
        recalls = [
            _decimal_from_numeric_json(
                _ratio_decimal(
                    int(as_number(r["delivered_gold_count"])), int(as_number(r["gold_count"]))
                )
            )
            for r in sub
            if type(r["gold_count"]) is int and int(as_number(r["gold_count"])) > 0
        ]
        precisions = [
            _decimal_from_numeric_json(_ratio_decimal(int(as_number(r["delivered_gold_count"])), k))
            for r in sub
            if k > 0
        ]
        with decimal.localcontext(decimal.Context(prec=34, rounding=decimal.ROUND_HALF_EVEN)):
            mrrs = [
                (
                    decimal.Decimal(1)
                    / decimal.Decimal(int(as_string(as_object(r["first_relevant_rank"])["value"])))
                    if as_object(r["first_relevant_rank"])["state"] == "known"
                    and isinstance(as_object(r["first_relevant_rank"])["value"], str)
                    else decimal.Decimal(0)
                )
                for r in sub
            ]
        if recalls:
            by_cutoff.append(
                {
                    "k": k,
                    "mean_precision_fixed_k": {
                        "denominator": len(precisions),
                        "origin": "calculated",
                        "reason_code": None,
                        "state": "known",
                        "unit": "ratio",
                        "value": _mean_decimals(precisions),
                    },
                    "mean_recall": {
                        "denominator": len(recalls),
                        "origin": "calculated",
                        "reason_code": None,
                        "state": "known",
                        "unit": "ratio",
                        "value": _mean_decimals(recalls),
                    },
                    "mrr": {
                        "denominator": len(mrrs),
                        "origin": "calculated",
                        "reason_code": None,
                        "state": "known",
                        "unit": "ratio",
                        "value": _mean_decimals(mrrs),
                    },
                }
            )
    r_state = "known" if by_cutoff else "unavailable"
    return {
        "document_coverage_mean": _mean_cov("document_coverage"),
        "passage_coverage_mean": _mean_cov("passage_coverage"),
        "ranking_by_cutoff": by_cutoff,
        "ranking_eligible_rows": len(rank_eligible),
        "ranking_state": r_state,
        "reason_code": None if r_state == "known" else default_missing,
    }


def _first_relevant_rank(
    row: Mapping[str, Json],
    strategy_id: str,
    effective_route: str | None,
    gold_passages: set[str] | None,
) -> tuple[dict[str, Json], bool]:
    if strategy_id in ("full_context", "cag") or effective_route == "full_context":
        return {
            "reason_code": "full_context_not_applicable",
            "state": "not_applicable",
            "value": None,
        }, False
    trace = row.get("trace")
    if not isinstance(trace, Mapping) or "selected" not in trace:
        return {"reason_code": "unavailable", "state": "unavailable", "value": None}, False
    if gold_passages:
        selected = [as_string(p) for p in as_array(trace["selected"])]
        for idx, pid in enumerate(selected, 1):
            if pid in gold_passages:
                return {"reason_code": None, "state": "known", "value": str(idx)}, True
        return {"reason_code": None, "state": "known", "value": None}, True
    return {"reason_code": "absent_gold_evidence", "state": "unavailable", "value": None}, False


def _build_observation_row(
    raw_row: Mapping[str, Json],
    *,
    q_alias: str,
    q_digest: str,
    eval1: Mapping[str, Json],
    eval2: Mapping[str, Json] | None,
    econ_row: Mapping[str, Json] | None,
    obs_entries: Sequence[Mapping[str, Json]],
    currency: str | None,
    evidence_tier: str,
    answerable_map: Mapping[str, bool] | None,
    gold_passages: set[str] | None,
) -> dict[str, Json]:
    raw_qid = as_string(raw_row["question_id"])
    strat = as_string(raw_row["strategy_id"])
    status = as_string(raw_row["status"])
    req_attempted = bool(raw_row["request_attempted"])

    routing = raw_row.get("routing")
    effective_route: str | None = None
    routing_state: str | None = None
    routing_reason: str | None = None
    if isinstance(routing, Mapping):
        routing_state = as_string(routing["state"])
        routing_reason = normalize_reason_token(routing.get("reason"))
        if routing_state == "selected" and isinstance(routing.get("route"), str):
            effective_route = as_string(routing["route"])

    ans_flag = "unknown"
    if answerable_map is not None and raw_qid in answerable_map:
        ans_flag = "true" if answerable_map[raw_qid] else "false"
    else:
        ref = eval1.get("reference")
        if isinstance(ref, Mapping) and type(ref.get("answerable")) is bool:
            ans_flag = "true" if ref["answerable"] else "false"

    outcome = as_string(eval2["outcome"]) if eval2 is not None else as_string(eval1["outcome"])
    raw_tokens = as_object(raw_row["tokens"])
    raw_emb = raw_row.get("embedding")
    emb_tok = (
        as_object(raw_emb).get("tokens")
        if isinstance(raw_emb, Mapping) and "tokens" in raw_emb
        else raw_emb
    )

    raw_timings = as_object(raw_row["timings"])
    route_timings: dict[str, Json] = (
        {"routing_ms": routing["routing_ms"]}
        if isinstance(routing, Mapping) and "routing_ms" in routing
        else {}
    )
    ret_na_default = (
        "full_context_not_applicable"
        if strat in ("full_context", "cag")
        else "execution_stage_not_started"
    )
    timings_out: dict[str, Json] = {
        "end_to_end_ms": _extract_timing_cell(raw_timings, "end_to_end_ms", "unavailable"),
        "generation_ms": _extract_timing_cell(
            raw_timings, "generation_ms", "execution_stage_not_started"
        ),
        "query_embedding_ms": _extract_timing_cell(
            raw_timings, "query_embedding_ms", "strategy_not_dense"
        ),
        "retrieval_ms": _extract_timing_cell(raw_timings, "retrieval_ms", ret_na_default),
        "routing_ms": _extract_timing_cell(route_timings, "routing_ms", "strategy_not_hybrid"),
        "similarity_search_ms": _extract_timing_cell(
            raw_timings, "similarity_search_ms", "strategy_not_dense"
        ),
    }

    rank_applicable = False
    ret_k: int | None = None
    returned_cnt: int | None = None
    gold_cnt: int | None = None
    deliv_cnt: int | None = None
    if strat in ("full_context", "cag") or effective_route == "full_context":
        ret_state = "not_applicable"
        ret_reason: str | None = "full_context_not_applicable"
        frr_cell: dict[str, Json] = {
            "reason_code": "full_context_not_applicable",
            "state": "not_applicable",
            "value": None,
        }
    elif eval2 is not None:
        r_obj = as_object(eval2["ranking"])
        r_st = as_string(r_obj["state"])
        if r_st == "measured":
            rank_applicable = True
            ret_state = "known"
            ret_reason = None
            ret_k = int(as_number(r_obj["k"]))
            returned_cnt = int(as_number(r_obj["returned_count"]))
            gold_cnt = int(as_number(r_obj["gold_count"]))
            dc_obj = as_object(eval2["delivery_comparison"])
            deliv_raw = (
                dc_obj["delivered_gold_count"]
                if dc_obj.get("state") == "measured"
                else r_obj["hit_count"]
            )
            deliv_cnt = int(as_number(deliv_raw))
            frr = r_obj.get("first_hit_rank", r_obj.get("first_relevant_rank"))
            frr_cell = {
                "reason_code": None,
                "state": "known",
                "value": str(int(as_number(frr))) if type(frr) is int else None,
            }
        else:
            ret_state = "not_applicable" if r_st == "not_applicable" else "unavailable"
            ret_reason = normalize_reason_token(r_obj.get("reason")) or ret_state
            frr_cell = {"reason_code": ret_reason, "state": ret_state, "value": None}
    else:
        frr_cell, rank_ok = _first_relevant_rank(raw_row, strat, effective_route, gold_passages)
        if rank_ok and isinstance(raw_row.get("trace"), Mapping):
            tr = as_object(raw_row["trace"])
            sel = [as_string(p) for p in as_array(tr.get("selected", []))]
            rank_applicable = True
            ret_state = "known"
            ret_reason = None
            ret_k = int(as_number(tr["top_k"])) if type(tr.get("top_k")) is int else len(sel)
            returned_cnt = len(sel)
            assert gold_passages is not None
            gold_cnt = len(gold_passages)
            deliv_cnt = len(gold_passages.intersection(sel))
        else:
            ret_state = "not_applicable" if frr_cell["state"] == "not_applicable" else "unavailable"
            default_ret = (
                "absent_gold_evidence"
                if evidence_tier == "verified_join"
                else "recorded_unverified_dataset"
            )
            fc_reason = frr_cell["reason_code"]
            ret_reason = fc_reason if isinstance(fc_reason, str) else default_ret

    if eval2 is not None:
        ev_obj = as_object(eval2["evidence"])
        doc_cov_cell = _extract_coverage_cell(ev_obj, "document", strat)
        pas_cov_cell = _extract_coverage_cell(ev_obj, "passage", strat)
    else:
        doc_cov_cell = _extract_coverage_cell(eval1, "document_coverage", strat)
        pas_cov_cell = _extract_coverage_cell(eval1, "passage_coverage", strat)
    span_cov_cell = _extract_coverage_cell(eval1, "evidence", strat)

    cost_cell = _project_observation_cost(econ_row, obs_entries, currency)

    raw_fc = raw_row.get("failure_category")
    raw_fs = raw_row.get("failure_stage")
    safe_fs = (
        as_string(raw_fs)
        if raw_fs in {"corpus_embedding", "query_embedding", "generation", "routing"}
        else None
    )
    return {
        "answerable": ans_flag,
        "cost": cost_cell,
        "effective_route": effective_route,
        "failure_category": normalize_failure_category(
            as_string(raw_fc) if isinstance(raw_fc, str) else None
        ),
        "failure_stage": safe_fs,
        "outcome": outcome,
        "question_alias": q_alias,
        "question_match_digest": q_digest,
        "reason_code": normalize_reason_token(raw_row.get("reason")),
        "request_attempted": req_attempted,
        "retrieval": {
            "applicable": rank_applicable,
            "delivered_gold_count": deliv_cnt,
            "document_coverage": doc_cov_cell,
            "first_relevant_rank": frr_cell,
            "gold_count": gold_cnt,
            "k": ret_k,
            "passage_coverage": pas_cov_cell,
            "reason_code": ret_reason,
            "returned_count": returned_cnt,
            "span_coverage": span_cov_cell,
            "state": ret_state,
        },
        "routing_reason": routing_reason,
        "routing_state": routing_state,
        "status": status,
        "strategy_id": strat,
        "timings": timings_out,
        "tokens": {
            "completion": _extract_token_cell(raw_tokens.get("completion"), "not_applicable"),
            "context": _extract_token_cell(raw_tokens.get("context"), "not_applicable"),
            "embedding": _extract_token_cell(emb_tok, "strategy_not_dense"),
            "prompt": _extract_token_cell(raw_tokens.get("prompt"), "not_applicable"),
        },
    }


def _strategy_population(
    sub_rows: Sequence[Mapping[str, Json]], has_eval_v2: bool
) -> dict[str, Json]:
    pop_completed = [r for r in sub_rows if r["status"] == "completed"]
    succ_outcomes = (
        {"strict_component_match", "justified_abstention"}
        if has_eval_v2
        else {"correct", "justified_abstention"}
    )
    succ_count = sum(r["outcome"] in succ_outcomes for r in sub_rows)
    return {
        "answerable_completed": sum(r["answerable"] == "true" for r in pop_completed),
        "answerable_configured": sum(r["answerable"] == "true" for r in sub_rows),
        "completed": len(pop_completed),
        "configured": len(sub_rows),
        "evaluated": sum(r["outcome"] != "not_evaluated" for r in sub_rows),
        "failed": sum(r["status"] == "failed" for r in sub_rows),
        "incompatible": sum(r["status"] == "incompatible" for r in sub_rows),
        "interrupted": sum(r["status"] == "interrupted" for r in sub_rows),
        "skipped": sum(r["status"] == "skipped" for r in sub_rows),
        "successful": succ_count,
    }


def _build_strategy_summary(
    strat: str,
    eff_route: str | None,
    sub_rows: Sequence[Mapping[str, Json]],
    *,
    eval2_view: Mapping[str, Json] | None,
    has_eval_v2: bool,
    econ_strat: Mapping[str, Json] | None,
    strat_entries: Sequence[Mapping[str, Json]],
    currency: str | None,
    excluded_categories: list[str],
    has_economics: bool,
    emb_prep_cell: Mapping[str, Json],
    prep_scope: Mapping[str, Json],
    raw_prep_ms: Mapping[str, Json],
    evidence_tier: str,
) -> dict[str, Json]:
    if strat == "dense_rag":
        emb_prep_agg: dict[str, Json] = {
            "origin": emb_prep_cell["origin"],
            "reason_code": emb_prep_cell["reason_code"],
            "state": emb_prep_cell["state"],
            "unit": "tokens",
            "value": emb_prep_cell["value"],
        }
    else:
        emb_prep_agg = {
            "origin": "not_applicable",
            "reason_code": "strategy_not_dense",
            "state": "not_applicable",
            "unit": "tokens",
            "value": None,
        }

    ctx_vals = [
        int(str(as_object(as_object(r["tokens"])["context"])["value"]))
        for r in sub_rows
        if as_object(as_object(r["tokens"])["context"])["state"] == "known"
    ]
    ctx_unavail = sum(
        as_object(as_object(r["tokens"])["context"])["origin"] == "unavailable" for r in sub_rows
    )
    if not ctx_vals:
        st_c = "unavailable" if ctx_unavail > 0 else "not_applicable"
        ctx_sum_cell: dict[str, Json] = {
            "origin": st_c,
            "reason_code": "unavailable" if ctx_unavail > 0 else "no_observations_from_origin",
            "state": st_c,
            "unit": "tokens",
            "value": None,
        }
        ctx_mean_cell: dict[str, Json] = dict(ctx_sum_cell)
    else:
        st_c = "known" if ctx_unavail == 0 else "partial"
        ctx_sum_cell = {
            "origin": "estimated",
            "reason_code": None if st_c == "known" else "unavailable",
            "state": st_c,
            "unit": "tokens",
            "value": str(sum(ctx_vals)),
        }
        with decimal.localcontext(_EXACT_DECIMAL_CTX):
            ctx_mean_val = _mean_decimals([decimal.Decimal(v) for v in ctx_vals])
        ctx_mean_cell = {
            "origin": "estimated",
            "reason_code": None if st_c == "known" else "unavailable",
            "state": st_c,
            "unit": "tokens",
            "value": ctx_mean_val,
        }

    query_emb_sum: dict[str, Json]
    if strat != "dense_rag":
        query_emb_sum = {
            "origin": "not_applicable",
            "reason_code": "strategy_not_dense",
            "state": "not_applicable",
            "unit": "tokens",
            "value": None,
        }
    else:
        rep_vals = [
            int(str(cell["value"]))
            for r in sub_rows
            for cell in [as_object(as_object(r["tokens"])["embedding"])]
            if cell["origin"] == "provider_reported"
            and cell["state"] == "known"
            and isinstance(cell["value"], str)
        ]
        est_vals = [
            int(str(cell["value"]))
            for r in sub_rows
            for cell in [as_object(as_object(r["tokens"])["embedding"])]
            if cell["origin"] == "estimated"
            and cell["state"] == "known"
            and isinstance(cell["value"], str)
        ]
        emb_unavail = sum(
            cell["origin"] == "unavailable"
            for r in sub_rows
            for cell in [as_object(as_object(r["tokens"])["embedding"])]
        )
        if rep_vals and est_vals:
            q_emb_origin = "mixed"
            q_emb_vals = rep_vals + est_vals
        elif rep_vals:
            q_emb_origin = "provider_reported"
            q_emb_vals = rep_vals
        elif est_vals:
            q_emb_origin = "estimated"
            q_emb_vals = est_vals
        else:
            q_emb_origin = ""
            q_emb_vals = []
        if not q_emb_vals:
            st_e = "unavailable" if emb_unavail > 0 else "not_applicable"
            query_emb_sum = {
                "origin": st_e,
                "reason_code": "unavailable" if emb_unavail > 0 else "no_observations_from_origin",
                "state": st_e,
                "unit": "tokens",
                "value": None,
            }
        else:
            st_e = "known" if emb_unavail == 0 else "partial"
            query_emb_sum = {
                "origin": q_emb_origin,
                "reason_code": None
                if st_e == "known" and q_emb_origin != "mixed"
                else ("unavailable" if st_e != "known" else "mixed_token_origins"),
                "state": st_e,
                "unit": "tokens",
                "value": str(sum(q_emb_vals)),
            }
    ret_ms_na = (
        "full_context_not_applicable"
        if (strat in ("full_context", "cag") or eff_route == "full_context")
        else "execution_stage_not_started"
    )
    return {
        "economics": _project_economics_section(
            strat,
            eff_route,
            econ_strat,
            strat_entries,
            currency,
            excluded_categories,
            has_economics,
        ),
        "effective_route": eff_route,
        "latency": {
            "end_to_end_ms": _aggregate_timing(sub_rows, "end_to_end_ms", "unavailable"),
            "generation_ms": _aggregate_timing(
                sub_rows, "generation_ms", "execution_stage_not_started"
            ),
            "query_embedding_ms": _aggregate_timing(
                sub_rows, "query_embedding_ms", "strategy_not_dense"
            ),
            "retrieval_ms": _aggregate_timing(sub_rows, "retrieval_ms", ret_ms_na),
            "routing_ms": _aggregate_timing(sub_rows, "routing_ms", "strategy_not_hybrid"),
            "similarity_search_ms": _aggregate_timing(
                sub_rows, "similarity_search_ms", "strategy_not_dense"
            ),
        },
        "population": _strategy_population(sub_rows, has_eval_v2),
        "preparation": _project_strategy_preparation(strat, eff_route, prep_scope, raw_prep_ms),
        "quality": _aggregate_strategy_quality(sub_rows, eval2_view, has_eval_v2),
        "retrieval": _aggregate_strategy_retrieval(
            strat, eff_route, sub_rows, eval2_view, evidence_tier
        ),
        "strategy_id": strat,
        "tokens": {
            "completion_estimated_sum": _aggregate_token_sum(
                sub_rows, "completion", "estimated", strategy_id=strat
            ),
            "completion_provider_reported_sum": _aggregate_token_sum(
                sub_rows, "completion", "provider_reported", strategy_id=strat
            ),
            "context_estimated_mean": ctx_mean_cell,
            "context_estimated_sum": ctx_sum_cell,
            "embedding_preparation_sum": emb_prep_agg,
            "prompt_estimated_sum": _aggregate_token_sum(
                sub_rows, "prompt", "estimated", strategy_id=strat
            ),
            "prompt_provider_reported_sum": _aggregate_token_sum(
                sub_rows, "prompt", "provider_reported", strategy_id=strat
            ),
            "query_embedding_sum": query_emb_sum,
        },
    }


def build_projection_payload(
    result_data: Mapping[str, Json],
    *,
    result_sha256: str,
    evidence_tier: str,
    limits: ReportingLimits = DEFAULT_LIMITS,
    dataset_kind: str = "unverified_recorded",
    dataset_question_answerable: Mapping[str, bool] | None = None,
    dataset_gold_passages: Mapping[str, set[str]] | None = None,
    evaluation_data: Mapping[str, Json] | None = None,
    evaluation_sha256: str | None = None,
    economics_data: Mapping[str, Json] | None = None,
    economics_sha256: str | None = None,
    profile_data: Mapping[str, Json] | None = None,
    profile_sha256: str | None = None,
    pricing_data: Mapping[str, Json] | None = None,
    pricing_sha256: str | None = None,
    verified_embedding_prep: Mapping[str, Json] | None = None,
) -> dict[str, Json]:
    """Build strictly allowlisted canonical ``contextra.reporting_projection/1`` object."""
    if evidence_tier not in EVIDENCE_TIERS:
        raise ReportingError("projection: unsupported evidence tier")
    run_obj = as_object(result_data["run"])
    dataset_obj = as_object(result_data["dataset"])
    experiment_obj = as_object(result_data["experiment"])
    effective_cfg = as_object(experiment_obj["effective_config"])
    provider_obj = as_object(result_data["provider"])
    methods_obj = as_object(experiment_obj["methods"])

    q_order = _ordered_question_ids(result_data)
    if len(q_order) > limits.max_population_questions:
        raise ReportingError("projection: question population exceeds limit")
    raw_obs = [as_object(r) for r in as_array(result_data["observations"])]
    cache_aware = result_data["schema"] == CACHE_SCHEMA
    if len(raw_obs) > limits.max_rows:
        raise ReportingError("projection: observation rows exceed limit")

    aliases = AliasRegistry()
    run_alias = aliases.alias_run(domain_digest("run", as_string(run_obj["run_id"])))
    ds_digest = domain_digest(
        "dataset",
        {
            "dataset_id": dataset_obj["dataset_id"],
            "fingerprint": dataset_obj["fingerprint"],
            "version": dataset_obj["version"],
        },
    )
    ds_alias = aliases.alias_dataset_digest(ds_digest)

    provider_settings = provider_obj.get("settings")
    if cache_aware and provider_obj.get("kind") == "anthropic":
        provider_settings = {
            k: v for k, v in as_object(provider_settings).items() if k != "authorize_prompt_caching"
        }
    provider_model_digest = domain_digest(
        "provider_model",
        {
            "kind": provider_obj.get("kind"),
            "label": provider_obj.get("label"),
            "model": provider_obj.get("model"),
            "name": provider_obj.get("name"),
            "settings": provider_settings,
        },
    )
    provider_alias = aliases.alias_provider_digest(provider_model_digest)
    model_alias = aliases.alias_model_digest(provider_model_digest)

    raw_embed = result_data.get("embedding")
    embed_kind = "none"
    embed_digest: str | None = None
    embed_alias: str | None = None
    if isinstance(raw_embed, Mapping) and raw_embed.get("kind") is not None:
        embed_kind = as_string(raw_embed["kind"])
        embed_digest = domain_digest(
            "embedding_model",
            {
                "kind": embed_kind,
                "requested_model": raw_embed.get("requested_model"),
                "resolved_model": raw_embed.get("resolved_model"),
            },
        )
        embed_alias = aliases.alias_embedding_digest(embed_digest)

    profile_alias: str | None = None
    profile_digest: str | None = None
    profile_fp: str | None = None
    if profile_data is not None:
        raw_fp = profile_data.get("fingerprint")
        profile_fp = (
            raw_fp
            if isinstance(raw_fp, str) and _HEX64_RE.fullmatch(raw_fp)
            else domain_digest("profile_fp", profile_data)
        )
        profile_digest = domain_digest(
            "profile",
            {
                "profile_fingerprint": profile_fp,
                "profile_id": as_string(profile_data["profile_id"]),
                "questions": profile_data.get("questions"),
                "revision": profile_data.get("revision"),
            },
        )
        profile_alias = aliases.alias_profile_digest(profile_digest)

    pricing_alias: str | None = None
    pricing_digest: str | None = None
    pricing_fp: str | None = None
    pricing_scope: Json = None
    currency: str | None = None
    excluded_categories: list[str] = []
    if pricing_data is not None:
        pricing_fp = as_string(pricing_data["fingerprint"])
        currency = normalize_currency_token(pricing_data["currency"])
        pricing_digest = domain_digest(
            "pricing",
            {
                "currency": currency,
                "fingerprint": pricing_fp,
                "pricing_id": pricing_data.get("pricing_id"),
            },
        )
        pricing_alias = aliases.alias_pricing_digest(pricing_digest)
        rates_raw = pricing_data.get("token_rates", pricing_data.get("rates", {}))
        rates_obj = as_object(rates_raw) if isinstance(rates_raw, Mapping) else {}
        fixed_raw = pricing_data.get("fixed_charges", [])
        included_cats: list[str] = []
        if "excluded_categories" in pricing_data:
            excluded_categories.extend(
                normalize_category_token(as_string(c))
                for c in as_array(pricing_data["excluded_categories"])
            )
        for cat, item in rates_obj.items():
            st = as_object(item)["state"]
            cat_tok = normalize_category_token(cat)
            if st in {"known", "unmodeled", "excluded"}:
                if st == "known":
                    included_cats.append(cat_tok)
                elif cat_tok not in excluded_categories:
                    excluded_categories.append(cat_tok)
        fixed_items = (
            [as_object(c) for c in as_array(fixed_raw)]
            if isinstance(fixed_raw, list)
            else [as_object(c) for c in as_object(fixed_raw).values()]
        )
        for fc in fixed_items:
            cat_name = normalize_category_token(fc.get("category", fc.get("charge_id", "fixed")))
            if fc.get("state") == "known":
                if cat_name not in included_cats:
                    included_cats.append(cat_name)
            elif fc.get("state") == "excluded" and cat_name not in excluded_categories:
                excluded_categories.append(cat_name)
        pricing_scope = _project_pricing_scope(
            pricing_data,
            economics_data,
            embed_kind,
            currency,
            included_cats,
            excluded_categories,
        )

    q_entries: list[Json] = []
    q_alias_by_raw: dict[str, str] = {}
    q_digest_by_raw: dict[str, str] = {}
    q_digests: list[str] = []
    for raw_qid in q_order:
        q_alias, q_digest = aliases.alias_question(raw_qid)
        q_alias_by_raw[raw_qid] = q_alias
        q_digest_by_raw[raw_qid] = q_digest
        q_digests.append(q_digest)
        q_entries.append({"alias": q_alias, "match_digest": q_digest})

    pop_order_digest = domain_digest("population_order", q_digests)
    eval_method = "eval-v2" if evaluation_data is not None else "eval-v1"
    eval_source = (
        "validated_eval_v2"
        if evaluation_data is not None
        else ("recomputed_eval_v1" if evidence_tier == "verified_join" else "recorded_eval_v1")
    )
    evaluator_digest = domain_digest(
        "evaluator",
        {
            "evaluation_method": eval_method,
            "methods": {
                "abstention": methods_obj.get("abstention"),
                "normalization": methods_obj.get("normalization"),
            },
        },
    )

    eval_v1_by_pair = _index_pairs(as_array(result_data["evaluation"]))
    eval_v2_by_pair = _index_pairs(
        as_array(evaluation_data["rows"]) if evaluation_data is not None else None
    )
    econ_by_pair = _index_pairs(
        as_array(economics_data["rows"]) if economics_data is not None else None
    )
    eval_v2_views = (
        {
            (
                as_string(as_object(v)["strategy_id"]),
                str(r) if isinstance((r := as_object(v).get("effective_route")), str) else None,
            ): as_object(v)
            for v in as_array(evaluation_data["summaries"])
        }
        if evaluation_data is not None
        else {}
    )
    econ_strats = (
        {
            (
                as_string(as_object(e)["strategy_id"]),
                str(r) if isinstance((r := as_object(e).get("effective_route")), str) else None,
            ): as_object(e)
            for e in as_array(economics_data["summaries"])
        }
        if economics_data is not None
        else {}
    )
    ledger_by_strat: dict[str, list[Mapping[str, Json]]] = {}
    ledger_by_route: dict[tuple[str, str], list[Mapping[str, Json]]] = {}
    ledger_by_obs: dict[tuple[str, str], list[Mapping[str, Json]]] = {}
    if economics_data is not None:
        for raw_le in as_array(economics_data.get("ledger", [])):
            le = as_object(raw_le)
            le_strat = le.get("strategy_id")
            if not isinstance(le_strat, str):
                continue
            ledger_by_strat.setdefault(le_strat, []).append(le)
            le_qid = le.get("question_id")
            if isinstance(le_qid, str):
                ledger_by_obs.setdefault((le_qid, le_strat), []).append(le)
            le_route = le.get("effective_route")
            if isinstance(le_route, str) and le.get("scope") == "observation":
                ledger_by_route.setdefault((le_strat, le_route), []).append(le)

    configured_strategies = [
        as_string(s) for s in as_array(as_object(effective_cfg["strategies"])["enabled"])
    ]
    prep_scope = _project_workload_preparation_scope(result_data, configured_strategies)
    raw_prep_ms = as_object(result_data.get("strategy_preparation_ms", {}))
    raw_emb_prep = result_data.get("embedding_preparation")
    emb_prep_src = (
        verified_embedding_prep.get("tokens")
        if verified_embedding_prep is not None and "tokens" in verified_embedding_prep
        else (as_object(raw_emb_prep).get("tokens") if isinstance(raw_emb_prep, Mapping) else None)
    )
    emb_prep_cell = _extract_token_cell(emb_prep_src, "strategy_not_dense")

    projected_rows = [
        _build_observation_row(
            raw_row,
            q_alias=q_alias_by_raw[raw_qid],
            q_digest=q_digest_by_raw[raw_qid],
            eval1=eval_v1_by_pair[(raw_qid, strat)],
            eval2=eval_v2_by_pair.get((raw_qid, strat)),
            econ_row=econ_by_pair.get((raw_qid, strat)) if economics_data is not None else None,
            obs_entries=ledger_by_obs.get((raw_qid, strat), ()),
            currency=currency,
            evidence_tier=evidence_tier,
            answerable_map=dataset_question_answerable,
            gold_passages=(
                dataset_gold_passages.get(raw_qid) if dataset_gold_passages is not None else None
            ),
        )
        for raw_row in raw_obs
        for raw_qid in [as_string(raw_row["question_id"])]
        for strat in [as_string(raw_row["strategy_id"])]
    ]

    if cache_aware:
        for original, projected in zip(raw_obs, projected_rows, strict=True):
            raw_cache = as_object(original["cache"])
            cache = {
                key: value
                for key, value in raw_cache.items()
                if key not in {"resolved_model", "simulated_prefix_words"}
            }
            cache["model_confirmed"] = raw_cache["resolved_model"] is not None
            raw_gap = as_object(as_object(original["timings"]).get("inter_request_ns", {}))
            cache["inter_request_ms"] = (
                as_number(raw_gap["value"]) / 1_000_000 if "value" in raw_gap else None
            )
            projected["cache"] = cache

    strategies_out: list[Json] = []
    for strat in configured_strategies:
        strat_rows = [r for r in projected_rows if r["strategy_id"] == strat]
        emit_views: list[tuple[str | None, Sequence[Mapping[str, Json]]]] = [(None, strat_rows)]
        if strat == "hybrid":
            for route in ("full_context", "lexical_rag"):
                route_rows = [r for r in strat_rows if r["effective_route"] == route]
                if route_rows:
                    emit_views.append((route, route_rows))
        for eff_route, sub_rows in emit_views:
            slice_entries = (
                ledger_by_strat.get(strat, ())
                if eff_route is None
                else ledger_by_route.get((strat, eff_route), ())
            )
            strategies_out.append(
                _build_strategy_summary(
                    strat,
                    eff_route,
                    sub_rows,
                    eval2_view=eval_v2_views.get((strat, eff_route)),
                    has_eval_v2=evaluation_data is not None,
                    econ_strat=econ_strats.get((strat, eff_route)),
                    strat_entries=slice_entries,
                    currency=currency,
                    excluded_categories=excluded_categories,
                    has_economics=economics_data is not None,
                    emb_prep_cell=emb_prep_cell,
                    prep_scope=prep_scope,
                    raw_prep_ms=raw_prep_ms,
                    evidence_tier=evidence_tier,
                )
            )

    limitations: list[Json] = [dict(item) for item in _LIMITATIONS_BASE]
    if economics_data is not None:
        limitations.append(
            {
                "code": "modeled_not_billed",
                "text": _CANONICAL_LIMITATION_TEXTS["modeled_not_billed"],
            }
        )
    if evidence_tier == "recorded_inspection":
        limitations.append(
            {
                "code": "recorded_tier_unverified_external_source",
                "text": _CANONICAL_LIMITATION_TEXTS["recorded_tier_unverified_external_source"],
            }
        )

    eval_hash = (
        as_string(evaluation_data["content_sha256"]) if evaluation_data is not None else None
    )
    econ_hash = as_string(economics_data["content_sha256"]) if economics_data is not None else None
    payload: dict[str, Json] = {
        "aliases": {
            "dataset": ds_alias,
            "embedding_model": embed_alias,
            "generation_model": model_alias,
            "pricing": pricing_alias,
            "profile": profile_alias,
            "provider": provider_alias,
            "questions": q_entries,
            "run": run_alias,
        },
        "evidence_tier": evidence_tier,
        "hashes": {
            "binding_digests": {
                "economics_content_sha256": econ_hash,
                "evaluation_content_sha256": eval_hash,
                "pricing_fingerprint": pricing_fp,
                "profile_fingerprint": profile_fp,
            },
            "match_digests": {
                "dataset_identity_sha256": ds_digest,
                "embedding_model_sha256": embed_digest,
                "evaluator_identity_sha256": evaluator_digest,
                "population_order_sha256": pop_order_digest,
                "pricing_identity_sha256": pricing_digest,
                "profile_identity_sha256": profile_digest,
                "provider_model_sha256": provider_model_digest,
                "runtime_config_sha256": _runtime_config_digest(effective_cfg),
            },
            "recorded_semantic": {
                "config_fingerprint": as_string(experiment_obj["config_fingerprint"]),
                "deterministic_content_sha256": as_string(
                    result_data["deterministic_content_sha256"]
                ),
                "experiment_fingerprint": as_string(experiment_obj["experiment_fingerprint"]),
            },
            "source_bytes": {
                "economics_sha256": economics_sha256,
                "evaluation_sha256": evaluation_sha256,
                "pricing_sha256": pricing_sha256,
                "profile_sha256": profile_sha256,
                "result_sha256": result_sha256,
            },
        },
        "limitations": limitations,
        "observations": cast(list[Json], projected_rows),
        "projection_method": CACHE_PROJECTION_METHOD if cache_aware else PROJECTION_METHOD,
        "provenance": {
            "contextra_version_token": normalize_version_token(run_obj["contextra_version"]),
            "dataset_kind": dataset_kind,
            "embedding_kind": embed_kind,
            **(
                {
                    "embedding_mode": as_string(as_object(raw_embed)["mode"]),
                    "embedding_simulated": bool(as_object(raw_embed)["simulated"]),
                }
                if embed_kind in {"openrouter", "perplexity"} and isinstance(raw_embed, Mapping)
                else {}
            ),
            "evaluation_method": eval_method,
            "evaluation_source": eval_source,
            "execution_mode": (
                _cache_execution_mode(
                    result_data["generation_execution_source"],
                    embed_kind,
                    as_object(raw_embed)["simulated"]
                    if embed_kind in {"openrouter", "perplexity"}
                    else None,
                )
                if cache_aware
                else _execution_mode(provider_obj, raw_obs, raw_embed, raw_emb_prep)
            ),
            "optional_artifacts": {
                "dataset": "verified" if evidence_tier == "verified_join" else "absent_unverified",
                "economics": "verified" if economics_data is not None else "absent",
                "evaluation": "verified" if evaluation_data is not None else "absent",
                "pricing": "verified" if pricing_data is not None else "absent",
                "profile": "verified" if profile_data is not None else "absent",
            },
            "pricing_scope": pricing_scope,
            "provider_kind": _provider_kind(provider_obj.get("kind")),
            "result_schema": as_string(result_data["schema"]),
            "runtime_conditions_known": False,
        },
        "schema": CACHE_PROJECTION_SCHEMA if cache_aware else PROJECTION_SCHEMA,
        "strategies": strategies_out,
        "workload": {
            "configured_question_count": len(q_order),
            "configured_strategies": cast(list[Json], configured_strategies),
            "preparation_scope": prep_scope,
            "run_status": as_string(run_obj["status"]),
            "strategy_differences": [
                normalize_strategy_difference(as_string(d))
                for d in as_array(experiment_obj["strategy_differences"])
            ],
        },
    }
    if cache_aware:
        payload["generation_cache"] = {
            "source": result_data["generation_execution_source"],
            "summaries": _project_cache_summaries(projected_rows, configured_strategies),
            "observed_cost_prefix": (
                observed_cost_prefix(list[Json](projected_rows))
                if economics_data is not None
                else None
            ),
        }
    payload["content_sha256"] = compute_content_sha256(payload)
    validate_projection_payload(payload, limits=limits)
    return payload


def _validate_measure_node(
    node: Json,
    stage: str,
    limits: ReportingLimits,
    *,
    allowed_fields: set[str] | None = None,
    optional_fields: set[str] | None = None,
    allow_null_known_value: bool = False,
) -> dict[str, Json]:
    obj = as_object(node)
    if allowed_fields is not None:
        fields(obj, allowed_fields, optional=optional_fields or frozenset())
    if "state" not in obj or obj["state"] not in MEASURE_STATES:
        raise ReportingError(f"{stage}: invalid measure state")
    st = as_string(obj["state"])
    if "reason_code" in obj:
        rc = _require_opt_cell_str(obj["reason_code"], stage, limits)
        if rc is not None and rc not in _VALID_REASON_TOKENS:
            raise ReportingError(f"{stage}: invalid reason_code token")
    if "origin" in obj:
        if not isinstance(obj["origin"], str) or obj["origin"] not in _VALID_MEASURE_ORIGINS:
            raise ReportingError(f"{stage}: invalid measure origin")
    if "zero_origin" in obj and obj["zero_origin"] is not None:
        if not isinstance(obj["zero_origin"], str) or obj["zero_origin"] not in _VALID_ZERO_ORIGINS:
            raise ReportingError(f"{stage}: invalid zero_origin token")
    for dec_key in ("value", "amount", "sum", "mean", "min", "max"):
        if dec_key in obj:
            _require_opt_decimal_str(obj[dec_key], stage)
    if "unit" in obj and obj["unit"] is not None:
        u = obj["unit"]
        if not isinstance(u, str) or (
            u not in {"ratio", "ms", "tokens", "observations"}
            and not _CURRENCY_RE.fullmatch(u)
            and not _CURRENCY_CPS_RE.fullmatch(u)
        ):
            raise ReportingError(f"{stage}: invalid measure unit")
    if "denominator" in obj:
        _require_nonbool_int(obj["denominator"], stage)
    if st == "known" and not allow_null_known_value:
        val_field = (
            "amount"
            if "amount" in obj
            else ("mean" if "mean" in obj else ("value" if "value" in obj else None))
        )
        if val_field is not None and obj[val_field] is None:
            raise ReportingError(f"{stage}: known measure must provide a value")
    return obj


def _validate_pricing_scope(
    ps: Mapping[str, Json], limits: ReportingLimits, *, cache_aware: bool = False
) -> None:
    categories = (
        _VALID_COST_CATEGORIES if cache_aware else _VALID_COST_CATEGORIES - CACHE_TOKEN_CATEGORIES
    )
    fields(
        ps,
        {
            "basis_kind",
            "bindings_summary",
            "currency",
            "excluded_categories",
            "excluded_triggers",
            "fixed_charges",
            "included_categories",
            "modeled_assumptions",
            "pricing_method",
            "token_rates",
            "unit_scale",
            "unused_bindings",
        }
        | ({"effective_date"} if cache_aware else set()),
    )
    if ps["basis_kind"] not in _VALID_BASIS_KINDS:
        raise ReportingError("projection.pricing_scope: invalid basis_kind")
    ps_curr = _require_opt_cell_str(ps["currency"], "projection.pricing_scope", limits)
    if ps_curr is not None and not _CURRENCY_RE.fullmatch(ps_curr):
        raise ReportingError("projection.pricing_scope: invalid currency")
    if (
        ps["pricing_method"] != ("pricing-v2" if cache_aware else "pricing-v1")
        or ps["unit_scale"] != "per_1m_tokens"
    ):
        raise ReportingError("projection.pricing_scope: invalid pricing_method or unit_scale")
    if cache_aware:
        effective = as_string(ps["effective_date"])
        if date.fromisoformat(effective).isoformat() != effective:
            raise ReportingError("projection.pricing_scope: invalid effective date")
    for cat_k in ("included_categories", "excluded_categories"):
        for cat_v in as_array(ps[cat_k]):
            if not isinstance(cat_v, str) or cat_v not in categories:
                raise ReportingError(f"projection.pricing_scope: invalid {cat_k} item")
    trigs = [
        _require_cell_str(t, "projection.pricing_scope.excluded_triggers", limits)
        for t in as_array(ps["excluded_triggers"])
    ]
    if any(t not in _VALID_CHARGE_TRIGGERS for t in trigs) or trigs != sorted(set(trigs)):
        raise ReportingError("projection.pricing_scope: invalid excluded_triggers")
    bs = as_object(ps["bindings_summary"])
    fields(
        bs,
        {
            "embedding",
            "embedding_provider_kind",
            "generation",
            "generation_provider_kind",
        },
    )
    if (
        bs["embedding"] not in _VALID_BINDING_STATES
        or bs["generation"] not in _VALID_BINDING_STATES
    ):
        raise ReportingError("projection.pricing_scope.bindings_summary: invalid binding state")
    for pk_field in ("embedding_provider_kind", "generation_provider_kind"):
        pv = bs[pk_field]
        if pv is not None and pv not in PROVIDER_KINDS:
            raise ReportingError("projection.pricing_scope.bindings_summary: invalid provider_kind")
    unused = [
        _require_cell_str(u, "projection.pricing_scope.unused_bindings", limits)
        for u in as_array(ps["unused_bindings"])
    ]
    if any(u not in _VALID_BINDING_ROLES for u in unused) or unused != sorted(set(unused)):
        raise ReportingError("projection.pricing_scope: invalid unused_bindings")
    assumps = [
        _require_cell_str(a, "projection.pricing_scope.modeled_assumptions", limits)
        for a in as_array(ps["modeled_assumptions"])
    ]
    if any(a not in _VALID_MODELED_ASSUMPTIONS for a in assumps) or assumps != sorted(set(assumps)):
        raise ReportingError("projection.pricing_scope: invalid modeled_assumptions")
    rates_map = as_object(ps["token_rates"])
    for r_cat, r_raw in rates_map.items():
        if r_cat not in categories:
            raise ReportingError("projection.pricing_scope.token_rates: invalid category")
        ro = as_object(r_raw)
        fields(ro, {"rate", "reason_code", "state", "unit"})
        if ro["state"] not in {"known", "unavailable", "excluded", "unmodeled"}:
            raise ReportingError("projection.pricing_scope.token_rates: invalid state")
        if ro["unit"] not in _VALID_RATE_UNITS:
            raise ReportingError("projection.pricing_scope.token_rates: invalid unit")
        rate_str = _require_opt_decimal_str(ro["rate"], "projection.pricing_scope.token_rates")
        if (ro["state"] == "known") != (rate_str is not None):
            raise ReportingError(
                "projection.pricing_scope.token_rates: inconsistent rate and state"
            )
        r_rc = _require_opt_cell_str(
            ro["reason_code"], "projection.pricing_scope.token_rates", limits
        )
        if r_rc is not None and r_rc not in _VALID_REASON_TOKENS:
            raise ReportingError("projection.pricing_scope.token_rates: invalid reason_code")
    for fc_raw in as_array(ps["fixed_charges"]):
        fc = as_object(fc_raw)
        fields(fc, {"amount", "category", "reason_code", "state", "trigger", "unit"})
        if (
            fc["category"] not in categories
            or fc["trigger"] not in _VALID_CHARGE_TRIGGERS
            or fc["unit"] not in _VALID_FIXED_CHARGE_UNITS
            or fc["state"] not in {"known", "unavailable"}
        ):
            raise ReportingError("projection.pricing_scope.fixed_charges: invalid descriptor")
        amt_str = _require_opt_decimal_str(fc["amount"], "projection.pricing_scope.fixed_charges")
        if (fc["state"] == "known") != (amt_str is not None):
            raise ReportingError(
                "projection.pricing_scope.fixed_charges: inconsistent amount and state"
            )
        f_rc = _require_opt_cell_str(
            fc["reason_code"], "projection.pricing_scope.fixed_charges", limits
        )
        if f_rc is not None and f_rc not in _VALID_REASON_TOKENS:
            raise ReportingError("projection.pricing_scope.fixed_charges: invalid reason_code")


def _validate_by_category_map(
    raw_map: Json,
    stage: str,
    limits: ReportingLimits,
    *,
    include_ledger_meta: bool,
    cache_aware: bool = False,
) -> None:
    categories = (
        _VALID_COST_CATEGORIES if cache_aware else _VALID_COST_CATEGORIES - CACHE_TOKEN_CATEGORIES
    )
    cat_obj = as_object(raw_map)
    base_fields = {"complete_total", "known_subtotal", "reason_code", "state", "zero_origin"}
    extra_fields = {
        "currency",
        "entry_count",
        "known_count",
        "lifecycle_scopes",
        "not_applicable_count",
        "partial_count",
        "provenance_kinds",
        "quantity_origins",
        "triggers",
        "unavailable_count",
        "unmodeled_count",
    }
    allowed = base_fields | extra_fields if include_ledger_meta else base_fields
    for cat_k, cat_raw in cat_obj.items():
        if cat_k not in categories:
            raise ReportingError(f"{stage}: invalid category key")
        co = as_object(cat_raw)
        fields(co, allowed)
        if co["state"] not in MEASURE_STATES:
            raise ReportingError(f"{stage}: invalid category state")
        _require_opt_decimal_str(co["complete_total"], stage)
        _require_opt_decimal_str(co["known_subtotal"], stage)
        rc = _require_opt_cell_str(co["reason_code"], stage, limits)
        if rc is not None and rc not in _VALID_REASON_TOKENS:
            raise ReportingError(f"{stage}: invalid reason_code")
        zo = co["zero_origin"]
        if zo is not None and (not isinstance(zo, str) or zo not in _VALID_ZERO_ORIGINS):
            raise ReportingError(f"{stage}: invalid zero_origin")
        if include_ledger_meta:
            cur = co["currency"]
            if cur is not None and (not isinstance(cur, str) or not _CURRENCY_RE.fullmatch(cur)):
                raise ReportingError(f"{stage}: invalid category currency")
            ec = _require_nonbool_int(co["entry_count"], stage)
            kc = _require_nonbool_int(co["known_count"], stage)
            pc = _require_nonbool_int(co["partial_count"], stage)
            uc = _require_nonbool_int(co["unavailable_count"], stage)
            nc = _require_nonbool_int(co["not_applicable_count"], stage)
            umc = _require_nonbool_int(co["unmodeled_count"], stage)
            if kc + pc + uc + nc + umc != ec:
                raise ReportingError(f"{stage}: inconsistent category counts")
            for arr_k, valid_set in (
                ("lifecycle_scopes", _VALID_LEDGER_SCOPES),
                ("provenance_kinds", _VALID_PROVENANCE_KINDS),
                ("quantity_origins", _VALID_QUANTITY_ORIGINS),
                ("triggers", _VALID_CHARGE_TRIGGERS),
            ):
                vals = [_require_cell_str(x, stage, limits) for x in as_array(co[arr_k])]
                if any(v not in valid_set for v in vals) or vals != sorted(set(vals)):
                    raise ReportingError(f"{stage}: invalid {arr_k}")


def _validate_ledger_ownership(raw_lo: Json, stage: str, limits: ReportingLimits) -> None:
    lo = as_object(raw_lo)
    fields(
        lo,
        {
            "configured_strategy_entries",
            "entry_count",
            "observation_entries",
            "owns_fixed_and_prep",
            "provenance_kinds",
            "quantity_origins",
            "scopes",
            "strategy_preparation_entries",
        },
    )
    if type(lo["owns_fixed_and_prep"]) is not bool:
        raise ReportingError(f"{stage}: owns_fixed_and_prep must be boolean")
    ec = _require_nonbool_int(lo["entry_count"], stage)
    cfg_c = _require_nonbool_int(lo["configured_strategy_entries"], stage)
    obs_c = _require_nonbool_int(lo["observation_entries"], stage)
    prep_c = _require_nonbool_int(lo["strategy_preparation_entries"], stage)
    if cfg_c + obs_c + prep_c != ec:
        raise ReportingError(f"{stage}: inconsistent ledger entry counts")
    for arr_k, valid_set in (
        ("scopes", _VALID_LEDGER_SCOPES),
        ("provenance_kinds", _VALID_PROVENANCE_KINDS),
        ("quantity_origins", _VALID_QUANTITY_ORIGINS),
    ):
        vals = [_require_cell_str(x, stage, limits) for x in as_array(lo[arr_k])]
        if any(v not in valid_set for v in vals) or vals != sorted(set(vals)):
            raise ReportingError(f"{stage}: invalid {arr_k}")


def _validate_preparation_scope(raw_ps: Json, stage: str, limits: ReportingLimits) -> None:
    ps = as_object(raw_ps)
    fields(ps, {"dense_embedding", "hybrid", "shared_prep_never_double_counted"})
    if ps["shared_prep_never_double_counted"] is not True:
        raise ReportingError(f"{stage}: shared_prep_never_double_counted must be true")
    dp = as_object(ps["dense_embedding"])
    fields(
        dp,
        {
            "attempted",
            "batches_attempted",
            "batches_completed",
            "corpus_embedding_ms",
            "failure_category",
            "items_attempted",
            "items_completed",
            "reason_code",
            "segmentation_ms",
            "shared_across_questions",
            "state",
            "status",
        },
    )
    if type(dp["attempted"]) is not bool or type(dp["shared_across_questions"]) is not bool:
        raise ReportingError(f"{stage}.dense_embedding: invalid boolean flag")
    if dp["state"] not in {"known", "unavailable", "not_applicable"}:
        raise ReportingError(f"{stage}.dense_embedding: invalid state")
    if dp["status"] not in _VALID_PREP_STATUSES:
        raise ReportingError(f"{stage}.dense_embedding: invalid status")
    ba = _require_nonbool_int(dp["batches_attempted"], f"{stage}.dense_embedding")
    bc = _require_nonbool_int(dp["batches_completed"], f"{stage}.dense_embedding")
    ia = _require_nonbool_int(dp["items_attempted"], f"{stage}.dense_embedding")
    ic = _require_nonbool_int(dp["items_completed"], f"{stage}.dense_embedding")
    if bc > ba or ic > ia or bc > ic or ba > ia:
        raise ReportingError(f"{stage}.dense_embedding: inconsistent counts")
    if (
        dp["failure_category"] is not None
        and dp["failure_category"] not in _VALID_FAILURE_CATEGORIES
    ):
        raise ReportingError(f"{stage}.dense_embedding: invalid failure_category")
    d_rc = _require_opt_cell_str(dp["reason_code"], f"{stage}.dense_embedding", limits)
    if d_rc is not None and d_rc not in _VALID_REASON_TOKENS:
        raise ReportingError(f"{stage}.dense_embedding: invalid reason_code")
    for tk in ("segmentation_ms", "corpus_embedding_ms"):
        tc = _validate_measure_node(
            dp[tk],
            f"{stage}.dense_embedding.{tk}",
            limits,
            allowed_fields={"origin", "reason_code", "state", "unit", "value"},
        )
        if tc["unit"] not in {None, "ms"}:
            raise ReportingError(f"{stage}.dense_embedding.{tk}: invalid unit")

    hp = as_object(ps["hybrid"])
    fields(hp, {"preparation_ms", "reason_code", "shared_across_routes", "state", "status"})
    if type(hp["shared_across_routes"]) is not bool:
        raise ReportingError(f"{stage}.hybrid: invalid boolean flag")
    if hp["state"] not in {"known", "unavailable", "not_applicable"}:
        raise ReportingError(f"{stage}.hybrid: invalid state")
    if hp["status"] not in _VALID_PREP_STATUSES:
        raise ReportingError(f"{stage}.hybrid: invalid status")
    h_rc = _require_opt_cell_str(hp["reason_code"], f"{stage}.hybrid", limits)
    if h_rc is not None and h_rc not in _VALID_REASON_TOKENS:
        raise ReportingError(f"{stage}.hybrid: invalid reason_code")
    ht = _validate_measure_node(
        hp["preparation_ms"],
        f"{stage}.hybrid.preparation_ms",
        limits,
        allowed_fields={"origin", "reason_code", "state", "unit", "value"},
    )
    if ht["unit"] not in {None, "ms"}:
        raise ReportingError(f"{stage}.hybrid.preparation_ms: invalid unit")


def _validate_strategy_preparation(raw_prep: Json, stage: str, limits: ReportingLimits) -> None:
    sp = as_object(raw_prep)
    fields(
        sp,
        {
            "effective_scope",
            "owns_shared_preparation",
            "preparation_ms",
            "reason_code",
            "status",
        },
    )
    if sp["effective_scope"] not in _VALID_PREP_SCOPES:
        raise ReportingError(f"{stage}: invalid effective_scope")
    if type(sp["owns_shared_preparation"]) is not bool:
        raise ReportingError(f"{stage}: owns_shared_preparation must be boolean")
    if sp["status"] not in _VALID_PREP_STATUSES:
        raise ReportingError(f"{stage}: invalid status")
    s_rc = _require_opt_cell_str(sp["reason_code"], stage, limits)
    if s_rc is not None and s_rc not in _VALID_REASON_TOKENS:
        raise ReportingError(f"{stage}: invalid reason_code")
    pt = _validate_measure_node(
        sp["preparation_ms"],
        f"{stage}.preparation_ms",
        limits,
        allowed_fields={"origin", "reason_code", "state", "unit", "value"},
    )
    if pt["unit"] not in {None, "ms"}:
        raise ReportingError(f"{stage}.preparation_ms: invalid unit")


def _validate_limitations_list(
    raw_lims: Json,
    stage: str,
    limits: ReportingLimits,
    *,
    required_codes: set[str],
) -> None:
    lims = as_array(raw_lims)
    if not lims:
        raise ReportingError(f"{stage}: limitations list must be non-empty")
    seen_codes: set[str] = set()
    for lim in lims:
        lo = as_object(lim)
        fields(lo, {"code", "text"})
        l_code = _require_cell_str(lo["code"], stage, limits)
        if l_code not in _VALID_LIMITATION_CODES:
            raise ReportingError(f"{stage}: invalid limitation code")
        if l_code in seen_codes:
            raise ReportingError(f"{stage}: duplicate limitation code")
        seen_codes.add(l_code)
        l_text = _require_cell_str(lo["text"], stage, limits)
        if l_text != _CANONICAL_LIMITATION_TEXTS[l_code]:
            raise ReportingError(f"{stage}: untrusted or modified limitation text")
    if not required_codes <= seen_codes:
        raise ReportingError(f"{stage}: missing required trusted limitation codes")


def _validate_projection_provenance(
    prov: Mapping[str, Json],
    tier: Json,
    aliases: Mapping[str, Json],
    src_b: Mapping[str, Json],
    bind_d: Mapping[str, Json],
    match_d: Mapping[str, Json],
    limits: ReportingLimits,
) -> None:
    fields(
        prov,
        {
            "contextra_version_token",
            "dataset_kind",
            "embedding_kind",
            "evaluation_method",
            "evaluation_source",
            "execution_mode",
            "optional_artifacts",
            "pricing_scope",
            "provider_kind",
            "result_schema",
            "runtime_conditions_known",
        },
        {"embedding_mode", "embedding_simulated"},
    )
    ver_tok = _require_cell_str(prov["contextra_version_token"], "projection.provenance", limits)
    if ver_tok != "version_redacted" and not _SEMVER_TOKEN_RE.fullmatch(ver_tok):
        raise ReportingError("projection: invalid contextra_version_token")
    if prov["dataset_kind"] not in DATASET_KINDS:
        raise ReportingError("projection: invalid dataset_kind")
    if prov["embedding_kind"] not in EMBEDDING_KINDS:
        raise ReportingError("projection: invalid embedding_kind")
    if prov["embedding_kind"] in {"openrouter", "perplexity"}:
        if prov.get("embedding_mode") not in {"independent", "contextual"} or (
            type(prov.get("embedding_simulated")) is not bool
        ):
            raise ReportingError("projection: invalid remote embedding provenance fields")
    elif "embedding_mode" in prov or "embedding_simulated" in prov:
        raise ReportingError("projection: unexpected remote embedding provenance fields")
    if prov["evaluation_method"] not in {"eval-v1", "eval-v2"}:
        raise ReportingError("projection: invalid evaluation_method")
    if prov["evaluation_source"] not in EVALUATION_SOURCES:
        raise ReportingError("projection: invalid evaluation_source")
    if prov["result_schema"] not in RESULT_SCHEMAS:
        raise ReportingError("projection: invalid result_schema")
    if prov["provider_kind"] not in PROVIDER_KINDS:
        raise ReportingError("projection: invalid provider_kind")
    if type(prov["runtime_conditions_known"]) is not bool:
        raise ReportingError("projection: runtime_conditions_known must be boolean")
    if prov["execution_mode"] not in EXECUTION_MODES:
        raise ReportingError("projection: invalid execution_mode")
    if prov["execution_mode"] == "live_endpoint" and (
        prov.get("embedding_simulated") is True
        or (
            prov["provider_kind"] == "offline"
            and prov["embedding_kind"] in {"openrouter", "perplexity"}
        )
    ):
        raise ReportingError(
            "projection: live_endpoint execution_mode invalid for offline/simulated remote runs"
        )
    if prov["pricing_scope"] is not None:
        _validate_pricing_scope(
            as_object(prov["pricing_scope"]),
            limits,
            cache_aware=prov["result_schema"] == CACHE_SCHEMA,
        )
    opt_art = as_object(prov["optional_artifacts"])
    fields(opt_art, {"dataset", "economics", "evaluation", "pricing", "profile"})
    if opt_art["dataset"] not in {"verified", "absent_unverified"} or any(
        opt_art[k] not in {"verified", "absent"}
        for k in ("economics", "evaluation", "pricing", "profile")
    ):
        raise ReportingError("projection: invalid optional_artifacts status")
    if tier == "recorded_inspection" and (
        opt_art["dataset"] != "absent_unverified"
        or any(opt_art[k] != "absent" for k in ("economics", "evaluation", "pricing", "profile"))
        or prov["dataset_kind"] != "unverified_recorded"
        or prov["evaluation_method"] != "eval-v1"
        or prov["evaluation_source"] != "recorded_eval_v1"
    ):
        raise ReportingError("projection: inconsistent recorded_inspection provenance")
    if tier == "verified_join":
        if opt_art["dataset"] != "verified" or prov["dataset_kind"] == "unverified_recorded":
            raise ReportingError("projection: verified_join requires verified dataset provenance")
        if prov["evaluation_method"] == "eval-v1" and (
            opt_art["evaluation"] != "absent" or prov["evaluation_source"] != "recomputed_eval_v1"
        ):
            raise ReportingError("projection: invalid eval-v1 verified_join provenance")
        if prov["evaluation_method"] == "eval-v2" and (
            opt_art["evaluation"] != "verified" or prov["evaluation_source"] != "validated_eval_v2"
        ):
            raise ReportingError("projection: invalid eval-v2 verified_join provenance")
    if opt_art["economics"] == "verified":
        if bind_d["economics_content_sha256"] is None:
            raise ReportingError("projection: verified economics requires content digest")
    elif src_b["economics_sha256"] is not None or bind_d["economics_content_sha256"] is not None:
        raise ReportingError("projection: absent economics cannot carry digests")
    if opt_art["evaluation"] == "verified":
        if bind_d["evaluation_content_sha256"] is None:
            raise ReportingError("projection: verified evaluation requires content digest")
    elif src_b["evaluation_sha256"] is not None or bind_d["evaluation_content_sha256"] is not None:
        raise ReportingError("projection: absent evaluation cannot carry digests")
    if opt_art["pricing"] == "verified":
        if any(
            x is None
            for x in (
                bind_d["pricing_fingerprint"],
                aliases["pricing"],
                match_d["pricing_identity_sha256"],
                prov["pricing_scope"],
            )
        ):
            raise ReportingError("projection: verified pricing requires digests and scope")
    elif any(
        x is not None
        for x in (
            src_b["pricing_sha256"],
            bind_d["pricing_fingerprint"],
            aliases["pricing"],
            match_d["pricing_identity_sha256"],
            prov["pricing_scope"],
        )
    ):
        raise ReportingError("projection: absent pricing cannot carry pricing bindings")
    if opt_art["profile"] == "verified":
        if any(
            x is None
            for x in (
                bind_d["profile_fingerprint"],
                aliases["profile"],
                match_d["profile_identity_sha256"],
            )
        ):
            raise ReportingError("projection: verified profile requires digests and alias")
    elif any(
        x is not None
        for x in (
            src_b["profile_sha256"],
            bind_d["profile_fingerprint"],
            aliases["profile"],
            match_d["profile_identity_sha256"],
        )
    ):
        raise ReportingError("projection: absent profile cannot carry profile bindings")
    if prov["embedding_kind"] == "none":
        if aliases["embedding_model"] is not None or match_d["embedding_model_sha256"] is not None:
            raise ReportingError("projection: none embedding_kind cannot carry embedding model")
    elif aliases["embedding_model"] is None or match_d["embedding_model_sha256"] is None:
        raise ReportingError("projection: active embedding_kind requires embedding bindings")


def _validate_projection_aliases_and_hashes(
    obj: Mapping[str, Json],
    limits: ReportingLimits,
) -> tuple[
    dict[str, Json],
    dict[str, str],
    dict[str, Json],
    dict[str, Json],
    dict[str, Json],
]:
    aliases = as_object(obj["aliases"])
    fields(
        aliases,
        {
            "dataset",
            "embedding_model",
            "generation_model",
            "pricing",
            "profile",
            "provider",
            "questions",
            "run",
        },
    )
    for req_a, pat in (
        ("dataset", _ALIAS_DATASET_RE),
        ("provider", _ALIAS_PROVIDER_RE),
        ("generation_model", _ALIAS_MODEL_RE),
        ("run", _ALIAS_RUN_RE),
    ):
        val = _require_cell_str(aliases[req_a], "projection.aliases", limits)
        if not pat.fullmatch(val):
            raise ReportingError(f"projection.aliases: invalid {req_a} alias")
    for opt_a, pat in (
        ("embedding_model", _ALIAS_EMBED_RE),
        ("pricing", _ALIAS_PRICING_RE),
        ("profile", _ALIAS_PROFILE_RE),
    ):
        val_opt = _require_opt_cell_str(aliases[opt_a], "projection.aliases", limits)
        if val_opt is not None and not pat.fullmatch(val_opt):
            raise ReportingError(f"projection.aliases: invalid {opt_a} alias")
    q_list = as_array(aliases["questions"])
    if len(q_list) > limits.max_population_questions:
        raise ReportingError("projection: question aliases exceed limit")
    seen_q_aliases: set[str] = set()
    seen_q_digests: set[str] = set()
    q_alias_to_digest: dict[str, str] = {}
    for idx, q_item in enumerate(q_list):
        qi = as_object(q_item)
        fields(qi, {"alias", "match_digest"})
        q_al = _require_cell_str(qi["alias"], "projection.aliases.question", limits)
        q_dig = _require_hex64(qi["match_digest"], "projection.aliases.question")
        if not _ALIAS_QUESTION_RE.fullmatch(q_al) or q_al != f"q-{idx + 1:03d}":
            raise ReportingError("projection.aliases.question: invalid question alias")
        if q_al in seen_q_aliases or q_dig in seen_q_digests:
            raise ReportingError("projection.aliases.question: duplicate question identity")
        seen_q_aliases.add(q_al)
        seen_q_digests.add(q_dig)
        q_alias_to_digest[q_al] = q_dig

    hashes = as_object(obj["hashes"])
    fields(hashes, {"binding_digests", "match_digests", "recorded_semantic", "source_bytes"})
    src_b = as_object(hashes["source_bytes"])
    fields(
        src_b,
        {
            "economics_sha256",
            "evaluation_sha256",
            "pricing_sha256",
            "profile_sha256",
            "result_sha256",
        },
    )
    _require_hex64(src_b["result_sha256"], "projection.hashes")
    for opt_h in ("economics_sha256", "evaluation_sha256", "pricing_sha256", "profile_sha256"):
        _require_opt_hex64(src_b[opt_h], "projection.hashes")

    rec_s = as_object(hashes["recorded_semantic"])
    fields(
        rec_s,
        {"config_fingerprint", "deterministic_content_sha256", "experiment_fingerprint"},
    )
    for k in rec_s:
        _require_hex64(rec_s[k], "projection.hashes")

    bind_d = as_object(hashes["binding_digests"])
    fields(
        bind_d,
        {
            "economics_content_sha256",
            "evaluation_content_sha256",
            "pricing_fingerprint",
            "profile_fingerprint",
        },
    )
    for k in bind_d:
        _require_opt_hex64(bind_d[k], "projection.hashes")

    match_d = as_object(hashes["match_digests"])
    fields(
        match_d,
        {
            "dataset_identity_sha256",
            "embedding_model_sha256",
            "evaluator_identity_sha256",
            "population_order_sha256",
            "pricing_identity_sha256",
            "profile_identity_sha256",
            "provider_model_sha256",
            "runtime_config_sha256",
        },
    )
    for req_m in (
        "dataset_identity_sha256",
        "evaluator_identity_sha256",
        "population_order_sha256",
        "provider_model_sha256",
        "runtime_config_sha256",
    ):
        _require_hex64(match_d[req_m], "projection.hashes.match_digests")
    for opt_m in ("embedding_model_sha256", "pricing_identity_sha256", "profile_identity_sha256"):
        _require_opt_hex64(match_d[opt_m], "projection.hashes.match_digests")

    return aliases, q_alias_to_digest, src_b, bind_d, match_d


def _validate_projection_observation(
    raw_obs: Json,
    cfg_strats: list[str],
    q_alias_to_digest: Mapping[str, str],
    seen_obs_pairs: set[tuple[str, str]],
    limits: ReportingLimits,
    *,
    cache_aware: bool = False,
) -> None:
    obs = as_object(raw_obs)
    fields(
        obs,
        {
            "answerable",
            "cost",
            "effective_route",
            "failure_category",
            "failure_stage",
            "outcome",
            "question_alias",
            "question_match_digest",
            "reason_code",
            "request_attempted",
            "retrieval",
            "routing_reason",
            "routing_state",
            "status",
            "strategy_id",
            "timings",
            "tokens",
        }
        | ({"cache"} if cache_aware else set()),
    )
    if obs["answerable"] not in {"true", "false", "unknown"}:
        raise ReportingError("projection.obs: invalid answerable marker")
    if obs["status"] not in RESULT_STATUSES or obs["strategy_id"] not in cfg_strats:
        raise ReportingError("projection: invalid observation status or strategy")
    if obs["effective_route"] is not None and obs["effective_route"] not in {
        "full_context",
        "lexical_rag",
    }:
        raise ReportingError("projection.obs: invalid effective_route")
    if obs["outcome"] not in ALL_OUTCOMES or type(obs["request_attempted"]) is not bool:
        raise ReportingError("projection: invalid observation outcome or request flag")
    fc = obs["failure_category"]
    if fc is not None and fc not in _VALID_FAILURE_CATEGORIES:
        raise ReportingError("projection.obs: invalid failure_category")
    fs = obs["failure_stage"]
    if fs is not None and fs not in _VALID_FAILURE_STAGES:
        raise ReportingError("projection.obs: invalid failure_stage")
    rs = obs["routing_state"]
    if rs is not None and rs not in _VALID_ROUTING_STATES:
        raise ReportingError("projection.obs: invalid routing_state")
    for rk in ("reason_code", "routing_reason"):
        rv = _require_opt_cell_str(obs[rk], f"projection.obs.{rk}", limits)
        if rv is not None and rv not in _VALID_REASON_TOKENS:
            raise ReportingError(f"projection.obs.{rk}: invalid reason token")
    q_al_obs = _require_cell_str(obs["question_alias"], "projection.obs", limits)
    q_dig_obs = _require_hex64(obs["question_match_digest"], "projection.obs")
    if q_alias_to_digest.get(q_al_obs) != q_dig_obs:
        raise ReportingError(
            "projection.obs: question alias/digest mismatch with aliases.questions"
        )
    obs_pair = (as_string(obs["strategy_id"]), q_al_obs)
    if obs_pair in seen_obs_pairs:
        raise ReportingError("projection.obs: duplicate (strategy_id, question_alias)")
    seen_obs_pairs.add(obs_pair)

    cost_obj = _validate_measure_node(
        obs["cost"],
        "projection.obs.cost",
        limits,
        allowed_fields={
            "amount",
            "by_category",
            "currency",
            "excluded_triggers",
            "known_subtotal",
            "origin",
            "provenance_kinds",
            "quantity_origins",
            "reason_code",
            "state",
            "zero_origin",
        },
    )
    if cost_obj["currency"] is not None and (
        not isinstance(cost_obj["currency"], str)
        or not _CURRENCY_RE.fullmatch(cost_obj["currency"])
    ):
        raise ReportingError("projection.obs.cost: invalid currency")
    _require_opt_decimal_str(cost_obj["known_subtotal"], "projection.obs.cost.known_subtotal")
    _validate_by_category_map(
        cost_obj["by_category"],
        "projection.obs.cost.by_category",
        limits,
        include_ledger_meta=False,
        cache_aware=cache_aware,
    )
    obs_trigs = [
        _require_cell_str(t, "projection.obs.cost.excluded_triggers", limits)
        for t in as_array(cost_obj["excluded_triggers"])
    ]
    if any(t not in _VALID_CHARGE_TRIGGERS for t in obs_trigs) or obs_trigs != sorted(
        set(obs_trigs)
    ):
        raise ReportingError("projection.obs.cost: invalid excluded_triggers")
    obs_pks = [
        _require_cell_str(p, "projection.obs.cost.provenance_kinds", limits)
        for p in as_array(cost_obj["provenance_kinds"])
    ]
    if any(p not in _VALID_PROVENANCE_KINDS for p in obs_pks) or obs_pks != sorted(set(obs_pks)):
        raise ReportingError("projection.obs.cost: invalid provenance_kinds")
    obs_qos = [
        _require_cell_str(q, "projection.obs.cost.quantity_origins", limits)
        for q in as_array(cost_obj["quantity_origins"])
    ]
    if any(q not in _VALID_QUANTITY_ORIGINS for q in obs_qos) or obs_qos != sorted(set(obs_qos)):
        raise ReportingError("projection.obs.cost: invalid quantity_origins")

    timings_obj = as_object(obs["timings"])
    fields(
        timings_obj,
        {
            "end_to_end_ms",
            "generation_ms",
            "query_embedding_ms",
            "retrieval_ms",
            "routing_ms",
            "similarity_search_ms",
        },
    )
    for t_name, t_item in timings_obj.items():
        tc = _validate_measure_node(
            t_item,
            f"projection.obs.timings.{t_name}",
            limits,
            allowed_fields={"origin", "reason_code", "state", "unit", "value"},
        )
        if tc["unit"] not in {None, "ms"}:
            raise ReportingError(f"projection.obs.timings.{t_name}: invalid unit")

    tokens_obj = as_object(obs["tokens"])
    fields(tokens_obj, {"completion", "context", "embedding", "prompt"})
    for tk_name, tk_item in tokens_obj.items():
        tkc = _validate_measure_node(
            tk_item,
            f"projection.obs.tokens.{tk_name}",
            limits,
            allowed_fields={
                "method",
                "origin",
                "reason_code",
                "source",
                "state",
                "unit",
                "value",
            },
        )
        if tkc["unit"] not in {None, "tokens"}:
            raise ReportingError(f"projection.obs.tokens.{tk_name}: invalid unit")
        if tkc["method"] not in {None, "utf8-bytes-div4-v1"}:
            raise ReportingError(f"projection.obs.tokens.{tk_name}: invalid method")
        if tkc["source"] not in {None, "offline_fixture", "simulated_transport", "endpoint"}:
            raise ReportingError(f"projection.obs.tokens.{tk_name}: invalid source")

    ret = as_object(obs["retrieval"])
    fields(
        ret,
        {
            "applicable",
            "delivered_gold_count",
            "document_coverage",
            "first_relevant_rank",
            "gold_count",
            "k",
            "passage_coverage",
            "reason_code",
            "returned_count",
            "span_coverage",
            "state",
        },
    )
    if type(ret["applicable"]) is not bool or ret["state"] not in MEASURE_STATES:
        raise ReportingError("projection: invalid observation retrieval node")
    ret_rc = _require_opt_cell_str(ret["reason_code"], "projection.obs.retrieval", limits)
    if ret_rc is not None and ret_rc not in _VALID_REASON_TOKENS:
        raise ReportingError("projection.obs.retrieval: invalid reason_code")
    for cnt_k in ("delivered_gold_count", "gold_count", "k", "returned_count"):
        if ret[cnt_k] is not None:
            _require_nonbool_int(ret[cnt_k], f"projection.obs.retrieval.{cnt_k}")
    for cov_k in (
        "document_coverage",
        "passage_coverage",
        "span_coverage",
        "first_relevant_rank",
    ):
        _validate_measure_node(
            ret[cov_k],
            f"projection.obs.retrieval.{cov_k}",
            limits,
            allowed_fields={"reason_code", "state", "value"},
            allow_null_known_value=(cov_k == "first_relevant_rank"),
        )


def _validate_projection_strategy(
    raw_s: Json,
    whole_strats: list[str],
    seen_strat_routes: set[tuple[str, str | None]],
    limits: ReportingLimits,
    *,
    cache_aware: bool = False,
) -> None:
    so = as_object(raw_s)
    fields(
        so,
        {
            "economics",
            "effective_route",
            "latency",
            "population",
            "preparation",
            "quality",
            "retrieval",
            "strategy_id",
            "tokens",
        },
    )
    if so["strategy_id"] not in STRATEGY_IDS:
        raise ReportingError("projection: invalid strategy_id")
    if so["effective_route"] is not None and so["effective_route"] not in {
        "full_context",
        "lexical_rag",
    }:
        raise ReportingError("projection: invalid effective_route")
    sr_key = (
        as_string(so["strategy_id"]),
        as_string(so["effective_route"]) if so["effective_route"] is not None else None,
    )
    if sr_key in seen_strat_routes:
        raise ReportingError("projection: duplicate strategy summary entry")
    seen_strat_routes.add(sr_key)
    if so["effective_route"] is None:
        whole_strats.append(as_string(so["strategy_id"]))

    pop = as_object(so["population"])
    pop_fields = {
        "configured",
        "completed",
        "failed",
        "incompatible",
        "skipped",
        "interrupted",
        "evaluated",
        "successful",
        "answerable_configured",
        "answerable_completed",
    }
    fields(pop, pop_fields)
    pop_vals = {
        pk: _require_nonbool_int(pop[pk], "projection.strategies.population") for pk in pop_fields
    }
    if (
        pop_vals["completed"]
        + pop_vals["failed"]
        + pop_vals["incompatible"]
        + pop_vals["skipped"]
        + pop_vals["interrupted"]
        != pop_vals["configured"]
        or pop_vals["successful"] > pop_vals["completed"]
        or pop_vals["evaluated"] > pop_vals["configured"]
        or pop_vals["answerable_completed"] > pop_vals["answerable_configured"]
        or pop_vals["answerable_configured"] > pop_vals["configured"]
    ):
        raise ReportingError("projection.strategies.population: inconsistent counts")

    econ = as_object(so["economics"])
    fields(
        econ,
        {
            "by_category",
            "complete_total",
            "cps",
            "currency",
            "excluded_categories",
            "excluded_triggers",
            "known_subtotal",
            "ledger_ownership",
            "missing_reasons",
            "route_subtotals",
            "unallocated_shared_prep",
        },
    )
    if econ["currency"] is not None and (
        not isinstance(econ["currency"], str) or not _CURRENCY_RE.fullmatch(econ["currency"])
    ):
        raise ReportingError("projection.strategies.econ: invalid currency")
    for cat_v in as_array(econ["excluded_categories"]):
        if not isinstance(cat_v, str) or cat_v not in _VALID_COST_CATEGORIES:
            raise ReportingError("projection.strategies.econ: invalid excluded_categories")
    s_trigs = [
        _require_cell_str(t, "projection.strategies.econ.excluded_triggers", limits)
        for t in as_array(econ["excluded_triggers"])
    ]
    if any(t not in _VALID_CHARGE_TRIGGERS for t in s_trigs) or s_trigs != sorted(set(s_trigs)):
        raise ReportingError("projection.strategies.econ: invalid excluded_triggers")
    _validate_by_category_map(
        econ["by_category"],
        "projection.strategies.econ.by_category",
        limits,
        include_ledger_meta=True,
        cache_aware=cache_aware,
    )
    _validate_ledger_ownership(
        econ["ledger_ownership"], "projection.strategies.econ.ledger_ownership", limits
    )
    _validate_strategy_preparation(so["preparation"], "projection.strategies.preparation", limits)
    _validate_measure_node(
        econ["complete_total"],
        "projection.strategies.econ.complete_total",
        limits,
        allowed_fields={"origin", "reason_code", "state", "unit", "value", "zero_origin"},
    )
    _validate_measure_node(
        econ["known_subtotal"],
        "projection.strategies.econ.known_subtotal",
        limits,
        allowed_fields={"origin", "reason_code", "state", "unit", "value"},
    )
    _validate_measure_node(
        econ["unallocated_shared_prep"],
        "projection.strategies.econ.unallocated_shared_prep",
        limits,
        allowed_fields={"origin", "reason_code", "state", "unit", "value"},
    )
    econ_cps = _validate_measure_node(
        econ["cps"],
        "projection.strategies.econ.cps",
        limits,
        allowed_fields={
            "denominator_successes",
            "origin",
            "reason_code",
            "state",
            "unit",
            "value",
        },
    )
    _require_nonbool_int(econ_cps["denominator_successes"], "projection.strategies.econ.cps")
    for mr_item in as_array(econ["missing_reasons"]):
        mro = as_object(mr_item)
        fields(mro, {"count", "reason_code"})
        _require_nonbool_int(mro["count"], "projection.strategies.econ.missing_reasons", minimum=1)
        mr_rc = _require_cell_str(
            mro["reason_code"], "projection.strategies.econ.missing_reasons", limits
        )
        if mr_rc not in _VALID_REASON_TOKENS:
            raise ReportingError("projection.strategies.econ.missing_reasons: invalid reason_code")
    for rs_item in as_array(econ["route_subtotals"]):
        rso = as_object(rs_item)
        fields(rso, {"complete_total", "effective_route", "state", "variable_only"})
        if rso["effective_route"] not in {"full_context", "lexical_rag"}:
            raise ReportingError("projection.strategies.econ.route_subtotals: invalid route")
        if rso["state"] not in MEASURE_STATES or type(rso["variable_only"]) is not bool:
            raise ReportingError(
                "projection.strategies.econ.route_subtotals: invalid state or flag"
            )
        _require_opt_decimal_str(
            rso["complete_total"], "projection.strategies.econ.route_subtotals"
        )

    qual = as_object(so["quality"])
    qual_measure_fields = {
        "answerable_correct_rate",
        "configured_success_rate",
        "evidence_coverage_mean",
        "mean_component_coverage",
        "strict_component_match_rate",
    }
    fields(qual, qual_measure_fields | {"outcome_counts"})
    std_measure_fields = {"denominator", "origin", "reason_code", "state", "unit", "value"}
    for qk in qual_measure_fields:
        qm = _validate_measure_node(
            qual[qk],
            f"projection.strategies.quality.{qk}",
            limits,
            allowed_fields=std_measure_fields,
        )
        if qm["unit"] not in {None, "ratio"}:
            raise ReportingError(f"projection.strategies.quality.{qk}: invalid unit")
    oc_obj = as_object(qual["outcome_counts"])
    oc_sum = 0
    for ok_k, ok_v in oc_obj.items():
        if ok_k not in ALL_OUTCOMES:
            raise ReportingError("projection.strategies.quality: invalid outcome key")
        oc_sum += _require_nonbool_int(ok_v, "projection.strategies.quality.outcome_counts")
    if oc_sum != pop_vals["configured"]:
        raise ReportingError("projection.strategies.quality.outcome_counts: sum mismatch")

    ret_s = as_object(so["retrieval"])
    fields(
        ret_s,
        {
            "document_coverage_mean",
            "passage_coverage_mean",
            "ranking_by_cutoff",
            "ranking_eligible_rows",
            "ranking_state",
            "reason_code",
        },
    )
    for cov_m in ("document_coverage_mean", "passage_coverage_mean"):
        cm = _validate_measure_node(
            ret_s[cov_m],
            f"projection.strategies.retrieval.{cov_m}",
            limits,
            allowed_fields=std_measure_fields,
        )
        if cm["unit"] not in {None, "ratio"}:
            raise ReportingError(f"projection.strategies.retrieval.{cov_m}: invalid unit")
    _require_nonbool_int(ret_s["ranking_eligible_rows"], "projection.strategies.retrieval")
    if ret_s["ranking_state"] not in MEASURE_STATES:
        raise ReportingError("projection.strategies.retrieval: invalid ranking_state")
    ret_s_rc = _require_opt_cell_str(
        ret_s["reason_code"], "projection.strategies.retrieval", limits
    )
    if ret_s_rc is not None and ret_s_rc not in _VALID_REASON_TOKENS:
        raise ReportingError("projection.strategies.retrieval: invalid reason_code")
    for cut_item in as_array(ret_s["ranking_by_cutoff"]):
        co = as_object(cut_item)
        fields(co, {"k", "mean_precision_fixed_k", "mean_recall", "mrr"})
        _require_nonbool_int(co["k"], "projection.strategies.retrieval.cutoff", minimum=1)
        for rm in ("mean_precision_fixed_k", "mean_recall", "mrr"):
            _validate_measure_node(
                co[rm],
                f"projection.strategies.retrieval.cutoff.{rm}",
                limits,
                allowed_fields=std_measure_fields,
            )

    lat_s = as_object(so["latency"])
    fields(
        lat_s,
        {
            "end_to_end_ms",
            "generation_ms",
            "query_embedding_ms",
            "retrieval_ms",
            "routing_ms",
            "similarity_search_ms",
        },
    )
    for lk, lv in lat_s.items():
        lc = _validate_measure_node(
            lv,
            f"projection.strategies.latency.{lk}",
            limits,
            allowed_fields={
                "denominator",
                "max",
                "mean",
                "min",
                "reason_code",
                "state",
                "unit",
            },
            optional_fields={"sum"},
        )
        if lc["unit"] not in {None, "ms"}:
            raise ReportingError(f"projection.strategies.latency.{lk}: invalid unit")

    tok_s = as_object(so["tokens"])
    fields(
        tok_s,
        {
            "completion_estimated_sum",
            "completion_provider_reported_sum",
            "context_estimated_mean",
            "context_estimated_sum",
            "embedding_preparation_sum",
            "prompt_estimated_sum",
            "prompt_provider_reported_sum",
            "query_embedding_sum",
        },
    )
    for tk, tv in tok_s.items():
        tkc = _validate_measure_node(
            tv,
            f"projection.strategies.tokens.{tk}",
            limits,
            allowed_fields={"origin", "reason_code", "state", "unit", "value"},
        )
        if tkc["unit"] not in {None, "tokens"}:
            raise ReportingError(f"projection.strategies.tokens.{tk}: invalid unit")


def _project_cache_summaries(rows: list[dict[str, Json]], strategies: list[str]) -> dict[str, Json]:
    groups: dict[str, list[dict[str, Json]]] = {sid: [] for sid in strategies}
    for row in rows:
        timings = as_object(row["timings"])
        times: dict[str, Json] = {}
        for component in ("generation_ms", "end_to_end_ms"):
            measure = as_object(timings[component])
            value = measure["value"]
            times[component] = {"value": float(as_string(value))} if value is not None else {}
        groups[as_string(row["strategy_id"])].append(row | {"timings": times})
    return {sid: summarize_cache(group) for sid, group in groups.items()}


def _validate_projected_cache(
    raw: Json,
    observations: list[Json],
    strategies: list[str],
    provenance: dict[str, Json],
) -> None:
    cache = as_object(raw)
    fields(cache, {"source", "summaries", "observed_cost_prefix"})
    source = cache["source"]
    token_source = _cache_token_source(source, provenance["execution_mode"], provenance)
    simulator = PrefixSimulator() if source == "simulated_prefix" else None
    simulated_time = 0
    prefix_size: int | None = None
    constructed_prefix: str | None = None
    prior = False
    prefix_attempts = 0
    rows = list(map(as_object, observations))
    for row in rows:
        evidence = as_object(row["cache"])
        fields(
            evidence,
            {
                "source",
                "policy",
                "usage",
                "model_confirmed",
                "activity",
                "prefix_sha256",
                "attempt",
                "inter_request_ms",
            },
        )
        usage = CacheUsage.from_dict(evidence["usage"])
        attempted = row["request_attempted"] is True
        requested = row["strategy_id"] == "cag"
        prefix = _require_opt_hex64(evidence["prefix_sha256"], "projection.cache")
        if requested and prefix is not None:
            if constructed_prefix is not None and prefix != constructed_prefix:
                raise ReportingError("projection: constructed CAG prefix changed within the run")
            constructed_prefix = prefix
        ordinal = None
        if attempted and prefix is not None:
            prefix_attempts += 1
            ordinal = prefix_attempts
        if (
            evidence["source"] != source
            or evidence["policy"] != ("explicit_prefix" if requested else "not_requested")
            or evidence["activity"] != (usage.activity if attempted else "not_applicable")
            or (not attempted and usage != CacheUsage())
            or (not requested and prefix is not None)
            or (requested and attempted and prefix is None)
            or (evidence["attempt"] is not None and type(evidence["attempt"]) is not int)
            or evidence["attempt"] != ordinal
            or type(evidence["model_confirmed"]) is not bool
            or (
                evidence["model_confirmed"] is True
                and (not attempted or source == "simulated_prefix")
            )
            or (
                source != "simulated_prefix"
                and row["status"] == "completed"
                and evidence["model_confirmed"] is not True
            )
        ):
            raise ReportingError("projection: inconsistent cache observation")
        gap = evidence["inter_request_ms"]
        if prior and attempted:
            elapsed_ms = as_number(gap)
            if elapsed_ms < 0:
                raise ReportingError("projection: negative inter-request interval")
            # Clamping a single gap at the TTL preserves all simulator expiry decisions.
            simulated_time += round(min(elapsed_ms, TTL_NS / 1_000_000) * 1_000_000)
        elif gap is not None:
            raise ReportingError("projection: unexpected inter-request interval")
        prior |= attempted
        if simulator is not None and attempted:
            prefix_words = 0
            logical = usage.logical_input
            if row["status"] == "completed" and prefix is not None and logical is not None:
                # The portable counts reveal the size of an eligible simulated prefix.
                # Zero activity records ineligibility without exposing the exact word count.
                prefix_words = max(usage.read or 0, usage.write or 0)
                if 0 < prefix_words < SIMULATED_MIN_WORDS or (
                    prefix_size is not None and prefix_size != prefix_words
                ):
                    raise ReportingError("projection: inconsistent simulated prefix size")
                prefix_size = prefix_words
            expected = (
                simulator.observe(simulated_time, prefix, prefix_words, logical, usage.output)
                if row["status"] == "completed"
                else CacheUsage()
            )
            if expected != usage:
                raise ReportingError("projection: impossible simulated cache lifecycle")
        tokens = as_object(row["tokens"])
        for name, count in (("prompt", usage.logical_input), ("completion", usage.output)):
            measurement = as_object(tokens[name])
            if (
                measurement["origin"] == "provider_reported"
                and (
                    count is None
                    or measurement["value"] != str(count)
                    or measurement["source"] != token_source
                )
                or measurement["origin"] != "provider_reported"
                and (count is not None or measurement["source"] is not None)
            ):
                raise ReportingError("projection: cache usage disagrees with token totals")
    if canonical(cache["summaries"]) != canonical(_project_cache_summaries(rows, strategies)):
        raise ReportingError("projection: cache summary mismatch")
    has_economics = as_object(provenance["optional_artifacts"])["economics"] == "verified"
    if cache["observed_cost_prefix"] != (
        observed_cost_prefix(observations) if has_economics else None
    ):
        raise ReportingError("projection: cumulative observation cost mismatch")


def _validate_cache_population(
    observations: list[Json],
    strategies: list[Json],
    questions: Mapping[str, str],
    configured: list[str],
    run_status: Json,
    has_eval_v2: bool,
) -> None:
    if not questions or len(observations) != len(questions) * len(configured):
        raise ReportingError("projection: incomplete scheduled cache workload")
    schedule = ((question, strategy) for question in questions for strategy in configured)
    groups: dict[tuple[str, str | None], list[dict[str, Json]]] = {}
    statuses = set()
    for raw, (question, strategy) in zip(observations, schedule, strict=True):
        row = as_object(raw)
        if (row["question_alias"], row["strategy_id"]) != (question, strategy):
            raise ReportingError("projection: cache workload must follow question-major order")
        status = row["status"]
        attempted = row["request_attempted"] is True
        if (
            (status == "completed" and not attempted)
            or (attempted and status in ("incompatible", "skipped"))
            or ((row["outcome"] == "not_evaluated") != (status != "completed"))
        ):
            raise ReportingError("projection: cache observation status contradicts execution")
        statuses.add(as_string(status))
        groups.setdefault((strategy, None), []).append(row)
        if row["effective_route"] is not None:
            if strategy != "hybrid" or row["routing_state"] != "selected":
                raise ReportingError("projection: invalid routed cache observation")
            groups.setdefault((strategy, as_string(row["effective_route"])), []).append(row)
    expected_status = (
        "interrupted"
        if "interrupted" in statuses
        else "complete"
        if statuses == {"completed"}
        else "partial"
    )
    if run_status != expected_status:
        raise ReportingError("projection: cache workload run status mismatch")
    for value in strategies:
        summary = as_object(value)
        route = summary["effective_route"]
        key = (as_string(summary["strategy_id"]), as_string(route) if route is not None else None)
        rows = groups.pop(key, None)
        if rows is None or summary["population"] != _strategy_population(rows, has_eval_v2):
            raise ReportingError("projection: cache strategy population mismatch")
        if as_object(summary["quality"])["outcome_counts"] != dict(
            Counter(as_string(row["outcome"]) for row in rows)
        ):
            raise ReportingError("projection: cache strategy outcome counts mismatch")
    if groups:
        raise ReportingError("projection: missing cache strategy population")


def validate_projection_payload(
    data: Mapping[str, Json],
    *,
    limits: ReportingLimits = DEFAULT_LIMITS,
) -> dict[str, Json]:
    """Strictly validate persisted or built ``contextra.reporting_projection/1`` payload."""
    try:
        obj = as_object(data)
        cache_aware = obj.get("schema") == CACHE_PROJECTION_SCHEMA
        fields(
            obj,
            {
                "aliases",
                "content_sha256",
                "evidence_tier",
                "hashes",
                "limitations",
                "observations",
                "projection_method",
                "provenance",
                "schema",
                "strategies",
                "workload",
            }
            | ({"generation_cache"} if cache_aware else set()),
        )
        if obj["schema"] not in PROJECTION_SCHEMAS or obj["projection_method"] != (
            CACHE_PROJECTION_METHOD if cache_aware else PROJECTION_METHOD
        ):
            raise ReportingError("projection: unsupported projection schema or method")
        if obj["evidence_tier"] not in EVIDENCE_TIERS:
            raise ReportingError("projection: invalid evidence tier")

        expected_hash = _require_hex64(obj["content_sha256"], "projection")
        if compute_content_sha256(obj) != expected_hash:
            raise ReportingError("projection: content_sha256 mismatch")

        aliases, q_alias_to_digest, src_b, bind_d, match_d = (
            _validate_projection_aliases_and_hashes(obj, limits)
        )
        prov = as_object(obj["provenance"])
        _validate_projection_provenance(
            prov, obj["evidence_tier"], aliases, src_b, bind_d, match_d, limits
        )

        if cache_aware != (prov["result_schema"] == CACHE_SCHEMA):
            raise ReportingError("projection: result/cache schema mismatch")
        if not cache_aware and prov["provider_kind"] == "anthropic":
            raise ReportingError("projection: native provider requires cache-aware schema")
        wl = as_object(obj["workload"])
        fields(
            wl,
            {
                "configured_question_count",
                "configured_strategies",
                "preparation_scope",
                "run_status",
                "strategy_differences",
            },
        )
        _validate_preparation_scope(
            wl["preparation_scope"], "projection.workload.preparation_scope", limits
        )
        q_cnt = _require_nonbool_int(wl["configured_question_count"], "projection.workload")
        if q_cnt > limits.max_population_questions or q_cnt != len(q_alias_to_digest):
            raise ReportingError(
                "projection: configured_question_count invalid or mismatches aliases"
            )
        cfg_strats = [as_string(s) for s in as_array(wl["configured_strategies"])]
        if not cfg_strats or len(set(cfg_strats)) != len(cfg_strats):
            raise ReportingError("projection: configured_strategies must be non-empty and unique")
        for s_id in cfg_strats:
            if s_id not in STRATEGY_IDS or (s_id == "cag" and not cache_aware):
                raise ReportingError("projection: unsupported strategy_id")
        if wl["run_status"] not in {"complete", "partial", "interrupted"}:
            raise ReportingError("projection: invalid run_status")
        for diff in as_array(wl["strategy_differences"]):
            d_s = _require_cell_str(diff, "projection.workload", limits)
            if (
                d_s not in _ALLOWED_STRATEGY_DIFFERENCES
                and d_s != "recorded_strategy_difference_redacted"
            ):
                raise ReportingError("projection.workload: unapproved strategy_differences token")

        obs_list = as_array(obj["observations"])
        if len(obs_list) > limits.max_rows:
            raise ReportingError("projection: observations exceed row limit")
        seen_obs_pairs: set[tuple[str, str]] = set()
        for raw_obs in obs_list:
            _validate_projection_observation(
                raw_obs,
                cfg_strats,
                q_alias_to_digest,
                seen_obs_pairs,
                limits,
                cache_aware=cache_aware,
            )
            toks = as_object(as_object(raw_obs)["tokens"])
            for tk_name in ("prompt", "completion", "embedding"):
                if as_object(toks[tk_name]).get("source") == "simulated_transport":
                    if prov["execution_mode"] == "live_endpoint":
                        raise ReportingError(
                            "projection: live_endpoint conflicts with simulated_transport source"
                        )
                    if tk_name == "embedding" and prov.get("embedding_simulated") is False:
                        raise ReportingError(
                            "projection: simulated_transport conflicts with simulated=false"
                        )

        strats = as_array(obj["strategies"])
        if not strats:
            raise ReportingError("projection: strategies array must be non-empty")
        whole_strats: list[str] = []
        seen_strat_routes: set[tuple[str, str | None]] = set()
        for raw_s in strats:
            _validate_projection_strategy(
                raw_s, whole_strats, seen_strat_routes, limits, cache_aware=cache_aware
            )
        if whole_strats != as_array(wl["configured_strategies"]):
            raise ReportingError("projection: strategies mismatch workload.configured_strategies")

        if cache_aware:
            if match_d["population_order_sha256"] != domain_digest(
                "population_order", list(q_alias_to_digest.values())
            ):
                raise ReportingError("projection: cache population order digest mismatch")
            _validate_cache_population(
                obs_list,
                strats,
                q_alias_to_digest,
                cfg_strats,
                wl["run_status"],
                prov["evaluation_method"] == "eval-v2",
            )
            _validate_projected_cache(obj["generation_cache"], obs_list, cfg_strats, prov)

        req_proj_lims = {"synthetic_offline_not_empirical_claim"}
        if obj["evidence_tier"] == "recorded_inspection":
            req_proj_lims.add("recorded_tier_unverified_external_source")
        _validate_limitations_list(
            obj["limitations"], "projection.limitations", limits, required_codes=req_proj_lims
        )

        _check_canonical_reporting_budget(
            obj,
            "projection",
            max_bytes=limits.max_projection_json_bytes,
            max_depth=limits.max_depth,
            include_lf=True,
        )
        return dict(obj)
    except ReportingError:
        raise
    except (ValueError, TypeError, KeyError, OverflowError):
        raise ReportingError("projection: invalid canonical projection artifact") from None


# ---------------------------------------------------------------------------
# Comparison & 7-Family Compatibility Engine (US2: contextra.comparison/1)
# ---------------------------------------------------------------------------


def _pair_strategies(
    base_strats: Sequence[str],
    cand_strats: Sequence[str],
    explicit_pairs: Sequence[tuple[str, str]] | None,
) -> list[tuple[str, str]]:
    if explicit_pairs is not None:
        if not explicit_pairs:
            raise ReportingError("comparison: strategy_pairs must not be empty")
        base_set, cand_set = set(base_strats), set(cand_strats)
        out: list[tuple[str, str]] = []
        for b_s, c_s in explicit_pairs:
            if b_s not in base_set or c_s not in cand_set:
                raise ReportingError("comparison: strategy pair not present in compared runs")
            out.append((b_s, c_s))
        return out
    shared = [s for s in base_strats if s in cand_strats]
    if shared:
        return [(s, s) for s in shared]
    if len(base_strats) == 1 and len(cand_strats) == 1:
        return [(base_strats[0], cand_strats[0])]
    raise ReportingError("comparison: no overlapping strategy; provide explicit strategy_pairs")


def _find_whole_strategy(proj: Mapping[str, Json], strategy_id: str) -> Mapping[str, Json]:
    for item in as_array(proj["strategies"]):
        obj = as_object(item)
        if obj["strategy_id"] == strategy_id and obj["effective_route"] is None:
            return obj
    raise ReportingError("comparison: missing requested strategy summary")


def _safe_metric_delta(
    base_val: object,
    cand_val: object,
    *,
    unit: str | None,
    delta_permitted: bool,
    base_state: str,
    cand_state: str,
    suppressions: Sequence[str],
) -> dict[str, Json]:
    if not delta_permitted:
        if "not_applicable" in {base_state, cand_state}:
            st = "not_applicable"
        elif "zero_successes_undefined_cps" in suppressions:
            st = "undefined"
        elif base_state in {"unavailable", "unmodeled", "partial"} or cand_state in {
            "unavailable",
            "unmodeled",
            "partial",
        }:
            st = "unavailable"
        else:
            st = "suppressed"
        return {
            "reason_code": suppressions[0] if suppressions else "incompatible",
            "state": st,
            "unit": unit,
            "value": None,
        }
    if not isinstance(base_val, (str, int, float)) or not isinstance(cand_val, (str, int, float)):
        raise ReportingError("comparison: comparable delta requires numeric values")
    with decimal.localcontext(_EXACT_DECIMAL_CTX):
        b_dec = _decimal_from_numeric_json(base_val)
        c_dec = _decimal_from_numeric_json(cand_val)
        diff_val = format_exact_decimal(c_dec - b_dec)
    return {
        "reason_code": None,
        "state": "known",
        "unit": unit,
        "value": diff_val,
    }


def _dedup_ordered(items: Iterable[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _prompt_origin_set(strategy_obj: Mapping[str, Json]) -> set[str]:
    toks = as_object(strategy_obj["tokens"])
    origins: set[str] = set()
    if as_object(toks["prompt_provider_reported_sum"])["state"] in {"known", "partial"}:
        origins.add("provider_reported")
    if as_object(toks["prompt_estimated_sum"])["state"] in {"known", "partial"}:
        origins.add("estimated")
    return origins


def _tier_reasons_for_pair(both_verified: bool, mixed_tier: bool) -> list[str]:
    if both_verified:
        return []
    return ["different_evidence_tier"] if mixed_tier else ["recorded_identity_only"]


def _emit_comparison_row(
    *,
    base_alias: str,
    cand_alias: str,
    b_strat: str,
    c_strat: str,
    pair_q_count: int,
    family: str,
    metric: str,
    b_cell: dict[str, Json],
    c_cell: dict[str, Json],
    b_val: object,
    c_val: object,
    b_state: str,
    c_state: str,
    unit: str | None,
    reasons: list[str],
    structural_ok: bool,
    multi_factor_scope: set[str],
) -> dict[str, Json]:
    eff_reasons = list(reasons)
    if len(multi_factor_scope) > 1 and "multi_factor_exploratory" not in eff_reasons:
        eff_reasons.append("multi_factor_exploratory")
    eff_reasons = _dedup_ordered(eff_reasons)
    permitted = len(eff_reasons) == 0 and b_state == "known" and c_state == "known"
    if permitted:
        m_cls = "controlled"
    elif eff_reasons == ["recorded_identity_only"]:
        m_cls = "recorded_identity"
    elif any(r in _INCOMPAT_SUPPRESSION_TOKENS for r in eff_reasons):
        m_cls = "incompatible"
    else:
        m_cls = "exploratory"
    delta_obj = _safe_metric_delta(
        b_val,
        c_val,
        unit=unit,
        delta_permitted=permitted,
        base_state=b_state,
        cand_state=c_state,
        suppressions=eff_reasons,
    )
    return {
        "baseline_run": base_alias,
        "baseline_strategy": b_strat,
        "candidate_run": cand_alias,
        "candidate_strategy": c_strat,
        "classification": m_cls,
        "comparable": permitted,
        "delta": delta_obj,
        "delta_permitted": permitted,
        "family": family,
        "metric": metric,
        "paired_question_count": pair_q_count,
        "structural_comparable": structural_ok,
        "suppression_reasons": cast(list[Json], eff_reasons),
        "values": [b_cell, c_cell],
    }


def _compare_strategy_pair(
    base: Mapping[str, Json],
    cand: Mapping[str, Json],
    *,
    base_alias: str,
    cand_alias: str,
    b_strat: str,
    c_strat: str,
    pair_q_count: int,
    same_dataset: bool,
    same_population_order: bool,
    same_eval_method: bool,
    same_profile: bool,
    same_model: bool,
    same_pricing: bool,
    same_runtime_cfg: bool,
    same_exec_mode: bool,
    both_verified: bool,
    mixed_tier: bool,
    factors: set[str],
    cache_control_qualified: bool = True,
) -> list[Json]:
    base_prov = as_object(base["provenance"])
    cand_prov = as_object(cand["provenance"])
    b_so = _find_whole_strategy(base, b_strat)
    c_so = _find_whole_strategy(cand, c_strat)
    b_qual, c_qual = as_object(b_so["quality"]), as_object(c_so["quality"])
    b_ret, c_ret = as_object(b_so["retrieval"]), as_object(c_so["retrieval"])
    b_pop, c_pop = as_object(b_so["population"]), as_object(c_so["population"])
    b_tok, c_tok = as_object(b_so["tokens"]), as_object(c_so["tokens"])
    b_lat, c_lat = as_object(b_so["latency"]), as_object(c_so["latency"])
    b_econ, c_econ = as_object(b_so["economics"]), as_object(c_so["economics"])
    tier_r = _tier_reasons_for_pair(both_verified, mixed_tier)
    if not cache_control_qualified:
        tier_r.append("cache_control_unverified")
    out: list[Json] = []

    def _emit(
        family: str,
        metric: str,
        b_c: dict[str, Json],
        c_c: dict[str, Json],
        bv: object,
        cv: object,
        bs: str,
        cs: str,
        unit: str | None,
        reasons: list[str],
        ok: bool,
        scope: set[str],
    ) -> None:
        out.append(
            _emit_comparison_row(
                base_alias=base_alias,
                cand_alias=cand_alias,
                b_strat=b_strat,
                c_strat=c_strat,
                pair_q_count=pair_q_count,
                family=family,
                metric=metric,
                b_cell=b_c,
                c_cell=c_c,
                b_val=bv,
                c_val=cv,
                b_state=bs,
                c_state=cs,
                unit=unit,
                reasons=reasons,
                structural_ok=ok,
                multi_factor_scope=scope,
            )
        )

    # 1. answer_evidence_quality
    qual_scope = factors & {
        "strategy",
        "dataset",
        "question_population",
        "evaluator",
        "profile",
        "generation_model",
        "embedding_model",
        "runtime_config",
        "execution_mode",
    }
    has_v2_eval = (
        base_prov["evaluation_method"] == "eval-v2" or cand_prov["evaluation_method"] == "eval-v2"
    )
    for m_name in (
        "configured_success_rate",
        "answerable_correct_rate",
        "outcome_correct_rate" if "outcome_correct_rate" in b_qual else None,
        "strict_component_match_rate",
        "mean_component_coverage",
        "evidence_coverage_mean",
    ):
        if m_name is None:
            continue
        bm, cm = as_object(b_qual[m_name]), as_object(c_qual[m_name])
        reasons = list(tier_r)
        if not same_dataset:
            reasons.append("different_dataset")
        if not same_population_order:
            reasons.append("different_question_population_or_order")
        if not same_eval_method:
            reasons.append("different_evaluator")
        if not same_profile and has_v2_eval:
            reasons.append("different_profile")
        if not same_exec_mode:
            reasons.append("different_execution_mode")
        if bm["state"] != "known" or cm["state"] != "known":
            reasons.append("unavailable_or_not_applicable_metric")
        if (
            not reasons
            and bm["denominator"] != cm["denominator"]
            and m_name != "configured_success_rate"
            and not (factors <= {"strategy"})
        ):
            reasons.append("different_metric_or_denominator")
        b_cell = {
            "denominator": bm["denominator"],
            "origin": bm["origin"],
            "reason_code": bm["reason_code"],
            "run_alias": base_alias,
            "state": bm["state"],
            "unit": bm["unit"],
            "value": bm["value"],
        }
        c_cell = {
            "denominator": cm["denominator"],
            "origin": cm["origin"],
            "reason_code": cm["reason_code"],
            "run_alias": cand_alias,
            "state": cm["state"],
            "unit": cm["unit"],
            "value": cm["value"],
        }
        _emit(
            "answer_evidence_quality",
            m_name,
            b_cell,
            c_cell,
            bm["value"],
            cm["value"],
            as_string(bm["state"]),
            as_string(cm["state"]),
            as_string(bm["unit"]) if isinstance(bm["unit"], str) else "ratio",
            reasons,
            same_dataset and same_population_order and same_eval_method and same_profile,
            qual_scope,
        )

    # 2. retrieval_coverage_rank
    ret_scope = factors & {
        "strategy",
        "dataset",
        "question_population",
        "embedding_model",
        "runtime_config",
    }
    fc_involved = b_strat in ("full_context", "cag") or c_strat in ("full_context", "cag")
    for m_name in ("document_coverage_mean", "passage_coverage_mean"):
        bm, cm = as_object(b_ret[m_name]), as_object(c_ret[m_name])
        reasons = list(tier_r)
        cov_na = bm["state"] == "not_applicable" or cm["state"] == "not_applicable"
        if fc_involved and cov_na:
            reasons.append("not_applicable_strategy_rank")
        if not same_dataset:
            reasons.append("different_dataset")
        if not same_population_order:
            reasons.append("different_question_population_or_order")
        if bm["state"] != "known" or cm["state"] != "known":
            if "absent_gold_evidence" in {bm.get("reason_code"), cm.get("reason_code")}:
                reasons.append("absent_gold_evidence")
            elif "not_applicable_strategy_rank" not in reasons:
                reasons.append("unavailable_or_not_applicable_metric")
        b_cell = {
            "denominator": bm["denominator"],
            "origin": bm["origin"],
            "reason_code": bm["reason_code"],
            "run_alias": base_alias,
            "state": bm["state"],
            "unit": bm["unit"],
            "value": bm["value"],
        }
        c_cell = {
            "denominator": cm["denominator"],
            "origin": cm["origin"],
            "reason_code": cm["reason_code"],
            "run_alias": cand_alias,
            "state": cm["state"],
            "unit": cm["unit"],
            "value": cm["value"],
        }
        _emit(
            "retrieval_coverage_rank",
            m_name,
            b_cell,
            c_cell,
            bm["value"],
            cm["value"],
            as_string(bm["state"]),
            as_string(cm["state"]),
            "ratio",
            reasons,
            not cov_na and same_dataset and same_population_order,
            ret_scope,
        )

    b_cuts = {
        int(as_number(as_object(e)["k"])): as_object(e)
        for e in as_array(b_ret["ranking_by_cutoff"])
    }
    c_cuts = {
        int(as_number(as_object(e)["k"])): as_object(e)
        for e in as_array(c_ret["ranking_by_cutoff"])
    }
    all_k = sorted(set(b_cuts) | set(c_cuts))
    if not all_k:
        na_b: dict[str, Json] = {
            "denominator": 0,
            "origin": "not_applicable",
            "reason_code": b_ret["reason_code"] or "unavailable",
            "run_alias": base_alias,
            "state": b_ret["ranking_state"],
            "unit": "ratio",
            "value": None,
        }
        na_c: dict[str, Json] = {
            "denominator": 0,
            "origin": "not_applicable",
            "reason_code": c_ret["reason_code"] or "unavailable",
            "run_alias": cand_alias,
            "state": c_ret["ranking_state"],
            "unit": "ratio",
            "value": None,
        }
        reasons = list(tier_r) + (
            ["not_applicable_strategy_rank"] if fc_involved else ["absent_gold_evidence"]
        )
        if not same_dataset:
            reasons.append("different_dataset")
        if not same_population_order:
            reasons.append("different_question_population_or_order")
        if not same_eval_method:
            reasons.append("different_metric_or_denominator")
        _emit(
            "retrieval_coverage_rank",
            "mrr",
            na_b,
            na_c,
            None,
            None,
            as_string(b_ret["ranking_state"]),
            as_string(c_ret["ranking_state"]),
            "ratio",
            reasons,
            False,
            ret_scope,
        )
    for k_val in all_k:
        be, ce = b_cuts.get(k_val), c_cuts.get(k_val)
        for rm_key in ("mean_recall", "mean_precision_fixed_k", "mrr"):
            bm = (
                as_object(be[rm_key])
                if be is not None
                else {
                    "denominator": 0,
                    "origin": b_ret["ranking_state"],
                    "reason_code": b_ret["reason_code"] or "unavailable",
                    "state": b_ret["ranking_state"],
                    "unit": "ratio",
                    "value": None,
                }
            )
            cm = (
                as_object(ce[rm_key])
                if ce is not None
                else {
                    "denominator": 0,
                    "origin": c_ret["ranking_state"],
                    "reason_code": c_ret["reason_code"] or "unavailable",
                    "state": c_ret["ranking_state"],
                    "unit": "ratio",
                    "value": None,
                }
            )
            reasons = list(tier_r)
            if fc_involved:
                reasons.append("not_applicable_strategy_rank")
            if not same_dataset:
                reasons.append("different_dataset")
            if not same_population_order:
                reasons.append("different_question_population_or_order")
            if not same_eval_method:
                reasons.append("different_metric_or_denominator")
            if (be is None or ce is None) and not fc_involved:
                reasons.append("different_passage_segmentation")
            if bm["state"] != "known" or cm["state"] != "known":
                reasons.append(
                    "not_applicable_strategy_rank"
                    if "not_applicable_strategy_rank" in reasons
                    else "unavailable_or_not_applicable_metric"
                )
            b_cell = {
                "denominator": bm["denominator"],
                "origin": bm["origin"],
                "reason_code": bm["reason_code"],
                "run_alias": base_alias,
                "state": bm["state"],
                "unit": "ratio",
                "value": bm["value"],
            }
            c_cell = {
                "denominator": cm["denominator"],
                "origin": cm["origin"],
                "reason_code": cm["reason_code"],
                "run_alias": cand_alias,
                "state": cm["state"],
                "unit": "ratio",
                "value": cm["value"],
            }
            label_k = rm_key if rm_key != "mean_precision_fixed_k" else "mean_precision"
            _emit(
                "retrieval_coverage_rank",
                f"{label_k}@{k_val}",
                b_cell,
                c_cell,
                bm["value"],
                cm["value"],
                as_string(bm["state"]),
                as_string(cm["state"]),
                "ratio",
                reasons,
                not fc_involved
                and be is not None
                and ce is not None
                and same_dataset
                and same_population_order
                and same_eval_method,
                ret_scope,
            )

    # 3. execution_status
    status_scope = factors & {
        "strategy",
        "dataset",
        "question_population",
        "generation_model",
        "embedding_model",
        "runtime_config",
        "execution_mode",
    }
    b_conf, c_conf = int(as_number(b_pop["configured"])), int(as_number(c_pop["configured"]))
    b_rate = _ratio_decimal(int(as_number(b_pop["completed"])), b_conf) if b_conf else None
    c_rate = _ratio_decimal(int(as_number(c_pop["completed"])), c_conf) if c_conf else None
    st_reasons = list(tier_r)
    if not same_dataset:
        st_reasons.append("different_dataset")
    if not same_population_order:
        st_reasons.append("different_question_population_or_order")
    _emit(
        "execution_status",
        "completion_rate",
        {
            "denominator": b_conf,
            "origin": "calculated",
            "reason_code": None,
            "run_alias": base_alias,
            "state": "known" if b_rate is not None else "unavailable",
            "unit": "ratio",
            "value": b_rate,
        },
        {
            "denominator": c_conf,
            "origin": "calculated",
            "reason_code": None,
            "run_alias": cand_alias,
            "state": "known" if c_rate is not None else "unavailable",
            "unit": "ratio",
            "value": c_rate,
        },
        b_rate,
        c_rate,
        "known" if b_rate is not None else "unavailable",
        "known" if c_rate is not None else "unavailable",
        "ratio",
        st_reasons,
        same_dataset and same_population_order,
        status_scope,
    )
    for cnt_k in ("completed", "failed", "incompatible", "skipped", "interrupted"):
        bv, cv = str(int(as_number(b_pop[cnt_k]))), str(int(as_number(c_pop[cnt_k])))
        _emit(
            "execution_status",
            f"{cnt_k}_count",
            {
                "denominator": b_conf,
                "origin": "calculated",
                "reason_code": None,
                "run_alias": base_alias,
                "state": "known",
                "unit": "observations",
                "value": bv,
            },
            {
                "denominator": c_conf,
                "origin": "calculated",
                "reason_code": None,
                "run_alias": cand_alias,
                "state": "known",
                "unit": "observations",
                "value": cv,
            },
            bv,
            cv,
            "known",
            "known",
            "observations",
            st_reasons,
            same_dataset and same_population_order,
            status_scope,
        )

    # 4. token_usage
    tok_scope = status_scope
    prompt_origin_mismatch = bool(
        _prompt_origin_set(b_so)
        and _prompt_origin_set(c_so)
        and _prompt_origin_set(b_so) != _prompt_origin_set(c_so)
    )
    for tk_name in (
        "context_estimated_sum",
        "prompt_provider_reported_sum",
        "completion_provider_reported_sum",
        "prompt_estimated_sum",
        "completion_estimated_sum",
        "embedding_preparation_sum",
        "query_embedding_sum",
    ):
        bm, cm = as_object(b_tok[tk_name]), as_object(c_tok[tk_name])
        reasons = list(tier_r)
        if not same_dataset:
            reasons.append("different_dataset")
        if not same_population_order:
            reasons.append("different_question_population_or_order")
        if not same_exec_mode:
            reasons.append("different_execution_mode")
        if not same_model and "context" not in tk_name:
            reasons.append("different_tokenizer_or_scope")
        if ("prompt" in tk_name or "completion" in tk_name) and prompt_origin_mismatch:
            reasons.append("different_token_origin")
        emb_origin_mismatch = (
            tk_name in {"embedding_preparation_sum", "query_embedding_sum"}
            and bm["state"] in {"known", "partial"}
            and cm["state"] in {"known", "partial"}
            and (bm["origin"] != cm["origin"] or "mixed" in {bm["origin"], cm["origin"]})
        )
        if emb_origin_mismatch:
            reasons.append("different_token_origin")
        if bm["state"] != "known" or cm["state"] != "known":
            reasons.append("unavailable_or_not_applicable_metric")
        b_cell = {
            "denominator": b_conf,
            "origin": bm["origin"],
            "reason_code": bm["reason_code"],
            "run_alias": base_alias,
            "state": bm["state"],
            "unit": "tokens",
            "value": bm["value"],
        }
        c_cell = {
            "denominator": c_conf,
            "origin": cm["origin"],
            "reason_code": cm["reason_code"],
            "run_alias": cand_alias,
            "state": cm["state"],
            "unit": "tokens",
            "value": cm["value"],
        }
        _emit(
            "token_usage",
            tk_name,
            b_cell,
            c_cell,
            bm["value"],
            cm["value"],
            as_string(bm["state"]),
            as_string(cm["state"]),
            "tokens",
            reasons,
            same_dataset
            and same_population_order
            and not prompt_origin_mismatch
            and not emb_origin_mismatch
            and (same_model or "context" in tk_name),
            tok_scope,
        )

    # 5. latency
    runtime_known = bool(
        base_prov["runtime_conditions_known"] and cand_prov["runtime_conditions_known"]
    )
    for lk in (
        "end_to_end_ms",
        "retrieval_ms",
        "generation_ms",
        "routing_ms",
        "query_embedding_ms",
        "similarity_search_ms",
    ):
        bm, cm = as_object(b_lat[lk]), as_object(c_lat[lk])
        reasons = list(tier_r)
        if not runtime_known:
            reasons.append("unknown_runtime_conditions")
        if not same_dataset:
            reasons.append("different_dataset")
        if not same_population_order:
            reasons.append("different_question_population_or_order")
        if not same_exec_mode:
            reasons.append("different_execution_mode")
        if bm["state"] != "known" or cm["state"] != "known":
            reasons.append("unavailable_or_not_applicable_metric")
        b_cell = {
            "denominator": bm["denominator"],
            "origin": "measured" if bm["state"] == "known" else bm["state"],
            "reason_code": bm["reason_code"],
            "run_alias": base_alias,
            "state": bm["state"],
            "unit": "ms",
            "value": bm["mean"],
        }
        c_cell = {
            "denominator": cm["denominator"],
            "origin": "measured" if cm["state"] == "known" else cm["state"],
            "reason_code": cm["reason_code"],
            "run_alias": cand_alias,
            "state": cm["state"],
            "unit": "ms",
            "value": cm["mean"],
        }
        _emit(
            "latency",
            f"{lk}_mean",
            b_cell,
            c_cell,
            bm["mean"],
            cm["mean"],
            as_string(bm["state"]),
            as_string(cm["state"]),
            "ms",
            reasons,
            runtime_known and same_exec_mode and same_dataset and same_population_order,
            status_scope,
        )

    # 6. complete_modeled_cost
    cost_scope = factors & {
        "strategy",
        "dataset",
        "question_population",
        "generation_model",
        "embedding_model",
        "pricing",
        "runtime_config",
        "execution_mode",
    }
    bm_tot, cm_tot = as_object(b_econ["complete_total"]), as_object(c_econ["complete_total"])
    b_curr, c_curr = b_econ["currency"], c_econ["currency"]
    b_sc, c_sc = base_prov.get("pricing_scope"), cand_prov.get("pricing_scope")
    cost_reasons = list(tier_r)
    if not same_dataset:
        cost_reasons.append("different_dataset")
    if not same_population_order:
        cost_reasons.append("different_question_population_or_order")
    if b_curr != c_curr and b_curr is not None and c_curr is not None:
        cost_reasons.append("different_currency")
    same_basis = False
    if isinstance(b_sc, Mapping) and isinstance(c_sc, Mapping):
        b_rates = {
            k: (as_object(v).get("state"), as_object(v).get("unit"))
            for k, v in as_object(b_sc.get("token_rates", {})).items()
        }
        c_rates = {
            k: (as_object(v).get("state"), as_object(v).get("unit"))
            for k, v in as_object(c_sc.get("token_rates", {})).items()
        }
        b_fixed = [
            (
                as_object(fc).get("category"),
                as_object(fc).get("trigger"),
                as_object(fc).get("unit"),
                as_object(fc).get("state"),
            )
            for fc in as_array(b_sc.get("fixed_charges", []))
        ]
        c_fixed = [
            (
                as_object(fc).get("category"),
                as_object(fc).get("trigger"),
                as_object(fc).get("unit"),
                as_object(fc).get("state"),
            )
            for fc in as_array(c_sc.get("fixed_charges", []))
        ]
        same_basis = (
            b_sc.get("basis_kind") == c_sc.get("basis_kind")
            and b_sc.get("included_categories") == c_sc.get("included_categories")
            and b_sc.get("excluded_categories") == c_sc.get("excluded_categories")
            and b_sc.get("excluded_triggers") == c_sc.get("excluded_triggers")
            and b_sc.get("unit_scale") == c_sc.get("unit_scale")
            and b_sc.get("modeled_assumptions") == c_sc.get("modeled_assumptions")
            and b_rates == c_rates
            and b_fixed == c_fixed
        )
    if b_sc is not None and c_sc is not None and (not same_basis or not same_pricing):
        cost_reasons.append("different_pricing_basis_or_categories")
    if bm_tot["state"] != "known" or cm_tot["state"] != "known":
        if "partial" in {bm_tot["state"], cm_tot["state"]} or "unmodeled" in {
            bm_tot["state"],
            cm_tot["state"],
        }:
            cost_reasons.append("incomplete_cost")
        else:
            cost_reasons.append("unavailable_or_not_applicable_metric")
    b_c_cell = {
        "denominator": b_conf,
        "origin": bm_tot["origin"],
        "reason_code": bm_tot["reason_code"],
        "run_alias": base_alias,
        "state": bm_tot["state"],
        "unit": b_curr,
        "value": bm_tot["value"],
    }
    c_c_cell = {
        "denominator": c_conf,
        "origin": cm_tot["origin"],
        "reason_code": cm_tot["reason_code"],
        "run_alias": cand_alias,
        "state": cm_tot["state"],
        "unit": c_curr,
        "value": cm_tot["value"],
    }
    _emit(
        "complete_modeled_cost",
        "complete_total",
        b_c_cell,
        c_c_cell,
        bm_tot["value"],
        cm_tot["value"],
        as_string(bm_tot["state"]),
        as_string(cm_tot["state"]),
        str(b_curr) if isinstance(b_curr, str) and b_curr == c_curr else None,
        cost_reasons,
        both_verified
        and same_dataset
        and same_population_order
        and b_curr == c_curr
        and same_basis
        and same_pricing,
        cost_scope,
    )

    # 7. cost_per_success
    cps_scope = cost_scope | (factors & {"evaluator", "profile"})
    bm_cps, cm_cps = as_object(b_econ["cps"]), as_object(c_econ["cps"])
    cps_reasons = [r for r in cost_reasons if r != "unavailable_or_not_applicable_metric"]
    if not same_eval_method:
        cps_reasons.append("different_evaluator")
    if not same_profile and has_v2_eval:
        cps_reasons.append("different_profile")
    if bm_cps["state"] == "undefined" or cm_cps["state"] == "undefined":
        cps_reasons.append("zero_successes_undefined_cps")
    if (
        (bm_cps["state"] != "known" or cm_cps["state"] != "known")
        and "incomplete_cost" not in cps_reasons
        and "zero_successes_undefined_cps" not in cps_reasons
    ):
        cps_reasons.append("unavailable_or_not_applicable_metric")
    b_cps_cell = {
        "denominator": bm_cps["denominator_successes"],
        "origin": bm_cps["origin"],
        "reason_code": bm_cps["reason_code"],
        "run_alias": base_alias,
        "state": bm_cps["state"],
        "unit": bm_cps["unit"],
        "value": bm_cps["value"],
    }
    c_cps_cell = {
        "denominator": cm_cps["denominator_successes"],
        "origin": cm_cps["origin"],
        "reason_code": cm_cps["reason_code"],
        "run_alias": cand_alias,
        "state": cm_cps["state"],
        "unit": cm_cps["unit"],
        "value": cm_cps["value"],
    }
    _emit(
        "cost_per_success",
        "cps",
        b_cps_cell,
        c_cps_cell,
        bm_cps["value"],
        cm_cps["value"],
        as_string(bm_cps["state"]),
        as_string(cm_cps["state"]),
        (
            as_string(bm_cps["unit"])
            if isinstance(bm_cps["unit"], str) and bm_cps["unit"] == cm_cps["unit"]
            else None
        ),
        cps_reasons,
        both_verified
        and same_dataset
        and same_population_order
        and same_eval_method
        and same_profile
        and b_curr == c_curr
        and same_basis
        and same_pricing,
        cps_scope,
    )
    return out


def _cache_pair_key(row: dict[str, Json]) -> tuple[str, str, str, str]:
    return (
        as_string(row["baseline_run"]),
        as_string(row["candidate_run"]),
        as_string(row["baseline_strategy"]),
        as_string(row["candidate_strategy"]),
    )


def _cache_pair(
    baseline: dict[str, Json],
    candidate: dict[str, Json],
    baseline_strategy: str,
    candidate_strategy: str,
    *,
    same_pop: bool,
) -> dict[str, Json]:
    def summary(run: dict[str, Json], strategy: str) -> tuple[Json, dict[str, Json]]:
        cache = run["generation_cache"]
        if cache is None:
            return None, {}
        entry = as_object(cache)
        return entry["source"], as_object(as_object(entry["summaries"])[strategy])

    baseline_source, baseline_cache = summary(baseline, baseline_strategy)
    candidate_source, candidate_cache = summary(candidate, candidate_strategy)
    control, treatment = (
        (baseline_cache, candidate_cache)
        if baseline_strategy == "full_context"
        else (candidate_cache, baseline_cache)
    )
    control_tokens = as_object(control.get("tokens", {}))
    control_activity = as_object(control.get("activity", {}))
    control_status = "unverified"
    if any(
        as_number(total) > 0
        for component in ("read", "write")
        if (total := as_object(control_tokens.get(component, {})).get("total")) is not None
    ):
        control_status = "observed_cache_activity"
    elif control.get("attempted", 0) != 0 and control_activity.get("unknown") == 0:
        control_status = "reported_no_activity"
    treatment_known = bool(
        treatment.get("attempted", 0) != 0
        and as_object(treatment.get("activity", {})).get("unknown") == 0
    )
    matching_controls = (
        same_pop
        and baseline["evidence_tier"] == candidate["evidence_tier"] == "verified_join"
        and baseline_source is not None
        and baseline_source == candidate_source
        and all(
            baseline[key] == candidate[key]
            for key in (
                "dataset_match_digest",
                "generation_model_alias",
                "profile_alias",
                "runtime_config_sha256",
                "evaluation_method",
                "execution_mode",
            )
        )
        and (
            baseline_source == "simulated_prefix"
            or (
                all(
                    summary.get("attempted") == summary.get("confirmed_models")
                    for summary in (control, treatment)
                )
                and all(
                    evidence["reported_token_source"] is not None
                    or _cache_execution_mode(
                        "endpoint", evidence["embedding_kind"], evidence["embedding_simulated"]
                    )
                    != "mixed_or_unknown"
                    for evidence in map(
                        as_object,
                        (baseline["generation_provenance"], candidate["generation_provenance"]),
                    )
                )
            )
        )
    )
    return {
        "baseline_run": baseline["run_alias"],
        "candidate_run": candidate["run_alias"],
        "baseline_strategy": baseline_strategy,
        "candidate_strategy": candidate_strategy,
        "intentional_difference": "generation_cache_policy",
        "control_cache_status": control_status,
        "treatment_telemetry_complete": treatment_known,
        "qualification": (
            "controlled"
            if matching_controls and control_status == "reported_no_activity" and treatment_known
            else "qualified"
        ),
    }


def _validate_observed_cache_prefix(
    summary: dict[str, Json], scheduled: int, attempted: int
) -> None:
    points = as_array(summary["observed_latency_prefix"])
    if len(points) != scheduled:
        raise ValueError("invalid observed latency prefix population")
    previous = 0
    for index, value in enumerate(points, start=1):
        point = as_object(value)
        fields(point, {"scheduled", "attempted", "generation_ms", "end_to_end_ms"})
        dispatches = _require_nonbool_int(point["attempted"], "comparison.cache")
        if point["scheduled"] != index or dispatches not in (previous, previous + 1):
            raise ValueError("invalid cumulative attempts")
        previous = dispatches
        for key in ("generation_ms", "end_to_end_ms"):
            measure = as_object(point[key])
            fields(measure, {"known_subtotal", "samples", "missing"})
            samples = _require_nonbool_int(measure["samples"], "comparison.cache")
            if (
                samples + _require_nonbool_int(measure["missing"], "comparison.cache") != dispatches
                or (samples == 0 and measure["known_subtotal"] is not None)
                or (samples > 0 and as_number(measure["known_subtotal"]) < 0)
            ):
                raise ValueError("invalid cumulative latency")
    if previous != attempted:
        raise ValueError("cumulative dispatch count mismatch")


def _validate_cache_partition_summary(
    item: Mapping[str, Json],
    attempted: int,
    activity: Mapping[str, int],
) -> None:
    tokens = as_object(item["tokens"])
    fields(tokens, {"ordinary", "write", "read", "output", "logical_input"})
    known: dict[str, int] = {}
    totals: dict[str, int] = {}
    for component, measure in tokens.items():
        token = as_object(measure)
        fields(token, {"total", "known", "missing"})
        n = _require_nonbool_int(token["known"], "comparison.cache")
        if n + _require_nonbool_int(token["missing"], "comparison.cache") != attempted:
            raise ValueError("invalid cache token coverage")
        if n:
            totals[component] = _require_nonbool_int(token["total"], "comparison.cache")
            if totals[component] > n * MAX_COUNT:
                raise ValueError("cache token total exceeds supported count")
        elif token["total"] is not None:
            raise ValueError("unavailable cache quantity has total")
        else:
            totals[component] = 0
        known[component] = n

    both = attempted - activity["unknown"]
    read_known, write_known = known["read"], known["write"]
    complete = known["logical_input"]
    if not max(0, read_known + write_known - attempted) <= both <= min(
        read_known, write_known
    ) or not max(0, both + known["ordinary"] - attempted) <= complete <= min(
        both, known["ordinary"]
    ):
        raise ValueError("inconsistent cache partition coverage")

    hit = as_object(item["hit_rate"])
    fields(hit, {"hits", "known", "unknown", "value"})
    hits = _require_nonbool_int(hit["hits"], "comparison.cache")
    known_hits = activity["read"] + activity["mixed"]
    # Only the read-known subset of unknown-activity rows can add hits.
    if (
        _require_nonbool_int(hit["known"], "comparison.cache") != read_known
        or _require_nonbool_int(hit["unknown"], "comparison.cache") != attempted - read_known
        or not known_hits <= hits <= known_hits + read_known - both
        or not hits <= totals["read"] <= hits * MAX_COUNT
        or (as_number(hit["value"]) if hit["value"] is not None else None)
        != (hits / read_known if read_known else None)
    ):
        raise ValueError("invalid hit incidence")

    writes = activity["write"] + activity["mixed"]
    max_writes = min(writes + write_known - both, totals["write"])
    if not writes <= totals["write"] <= max_writes * MAX_COUNT:
        raise ValueError("invalid cache write total")

    fraction = as_object(item["cache_read_fraction"])
    fields(fraction, {"read_tokens", "logical_input_tokens", "complete_attempts", "value"})
    numerator = _require_nonbool_int(fraction["read_tokens"], "comparison.cache")
    denominator = totals["logical_input"]
    if (
        _require_nonbool_int(fraction["complete_attempts"], "comparison.cache") != complete
        or _require_nonbool_int(fraction["logical_input_tokens"], "comparison.cache") != denominator
        or (as_number(fraction["value"]) if fraction["value"] is not None else None)
        != (numerator / denominator if denominator else None)
    ):
        raise ValueError("invalid cache read fraction")

    def complete_bounds(
        component: str,
        min_positive: int,
        max_positive: int,
        confirmed: int | None = None,
    ) -> tuple[int, int]:
        outside = known[component] - complete
        min_inside = max(0, min_positive - outside)
        max_inside = min(complete, max_positive)
        if confirmed is not None:
            min_inside = max(min_inside, confirmed - (both - complete))
            max_inside = min(max_inside, confirmed)
        min_outside = max(0, min_positive - max_inside)
        max_outside = min(outside, max_positive - min_inside)
        total = totals[component]
        return (
            max(min_inside, total - max_outside * MAX_COUNT),
            min(total - min_outside, max_inside * MAX_COUNT),
        )

    read_low, read_high = complete_bounds("read", hits, hits, known_hits)
    write_low, write_high = complete_bounds("write", writes, max_writes, writes)
    ordinary_low, ordinary_high = complete_bounds("ordinary", 0, known["ordinary"])
    # The complete-row sums partition the denominator. The bounds collapse to
    # the exact component totals whenever all known counts are on complete rows.
    if (
        not read_low <= numerator <= read_high
        or not ordinary_low + write_low <= denominator - numerator <= ordinary_high + write_high
    ):
        raise ValueError("cache read fraction disagrees with known token totals")


def _generation_provenance(projection: Mapping[str, Json]) -> dict[str, Json]:
    provenance = as_object(projection["provenance"])
    source = next(
        (
            token["source"]
            for row in as_array(projection["observations"])
            for component in ("prompt", "completion")
            if (token := as_object(as_object(as_object(row)["tokens"])[component]))["origin"]
            == "provider_reported"
        ),
        None,
    )
    return {
        "provider_kind": provenance["provider_kind"],
        "embedding_kind": provenance["embedding_kind"],
        "embedding_simulated": provenance.get("embedding_simulated"),
        "reported_token_source": source,
    }


def _validate_comparison_cache(run: Mapping[str, Json]) -> None:
    raw = run["generation_cache"]
    if run["result_schema"] != CACHE_SCHEMA:
        if raw is not None or "generation_provenance" in run:
            raise ReportingError("comparison.runs: cache evidence requires result/4")
        return
    cache = as_object(raw)
    fields(cache, {"source", "summaries", "observed_cost_prefix"})
    if "generation_provenance" not in run:
        raise ReportingError("comparison.runs: cache-aware run requires generation provenance")
    evidence = as_object(run["generation_provenance"])
    fields(
        evidence,
        {"provider_kind", "embedding_kind", "embedding_simulated", "reported_token_source"},
    )
    kind = evidence["embedding_kind"]
    simulated = evidence["embedding_simulated"]
    if (
        kind not in EMBEDDING_KINDS
        or (
            type(simulated) is not bool
            if kind in ("openrouter", "perplexity")
            else simulated is not None
        )
        or (kind == "none") != (run["embedding_model_alias"] is None)
    ):
        raise ValueError("invalid comparison embedding provenance")
    token_source = _cache_token_source(cache["source"], run["execution_mode"], evidence)
    summaries = as_object(cache["summaries"])
    if not summaries or set(summaries) - STRATEGY_IDS:
        raise ValueError("invalid cache strategies")
    _validate_comparison_cost_prefix(cache["observed_cost_prefix"], summaries)
    any_reported = False
    for sid, value in summaries.items():
        item = as_object(value)
        fields(
            item,
            {
                "scheduled",
                "attempted",
                "status_counts",
                "activity",
                "first_attempts",
                "subsequent_attempts",
                "confirmed_models",
                "hit_rate",
                "cache_read_fraction",
                "tokens",
                "latency",
                "observed_latency_prefix",
            },
        )
        scheduled = _require_nonbool_int(item["scheduled"], "comparison.cache")
        attempted = _require_nonbool_int(item["attempted"], "comparison.cache")
        counts = {
            key: _require_nonbool_int(value, "comparison.cache")
            for key, value in as_object(item["status_counts"]).items()
        }
        if set(counts) - set(RESULT_STATUSES) or sum(counts.values()) != scheduled:
            raise ValueError("invalid cache status counts")
        activity = as_object(item["activity"])
        states = {"read", "write", "mixed", "unknown", "no_activity"}
        fields(activity, states)
        counts_by_activity = {
            key: _require_nonbool_int(value, "comparison.cache") for key, value in activity.items()
        }
        first = _require_nonbool_int(item["first_attempts"], "comparison.cache")
        later = _require_nonbool_int(item["subsequent_attempts"], "comparison.cache")
        confirmed = _require_nonbool_int(item["confirmed_models"], "comparison.cache")
        if (
            not counts.get("completed", 0)
            <= attempted
            <= (scheduled - counts.get("skipped", 0) - counts.get("incompatible", 0))
            or sum(counts_by_activity.values()) != attempted
            or confirmed > attempted
            or (
                confirmed != 0
                if cache["source"] == "simulated_prefix"
                else confirmed < counts.get("completed", 0)
            )
            or first + later != (attempted if sid == "cag" else 0)
        ):
            raise ValueError("invalid cache activity population")
        _validate_cache_partition_summary(item, attempted, counts_by_activity)
        tokens = as_object(item["tokens"])
        any_reported |= any(
            as_object(tokens[component])["known"] != 0 for component in ("logical_input", "output")
        )
        _validate_observed_cache_prefix(item, scheduled, attempted)
        latency = as_object(item["latency"])
        fields(latency, states | {"first", "subsequent"})
        for key, measures in latency.items():
            timings = as_object(measures)
            fields(timings, {"generation_ms", "end_to_end_ms"})
            population = {"first": first, "subsequent": later}.get(
                key, counts_by_activity.get(key, 0)
            )
            for entry in timings.values():
                measure = as_object(entry)
                fields(measure, {"samples", "missing", "mean_ms"})
                samples = _require_nonbool_int(measure["samples"], "comparison.cache")
                if (
                    samples + _require_nonbool_int(measure["missing"], "comparison.cache")
                    != population
                    or (samples == 0 and measure["mean_ms"] is not None)
                    or (samples > 0 and as_number(measure["mean_ms"]) < 0)
                ):
                    raise ValueError("invalid cache latency population")
    if evidence["reported_token_source"] != (token_source if any_reported else None):
        raise ReportingError("comparison.runs: cache source disagrees with generation tokens")


def _validate_comparison_cost_prefix(raw: Json, summaries: dict[str, Json]) -> None:
    if raw is None:
        return
    prefixes = as_object(raw)
    fields(prefixes, set(summaries))
    for sid, value in prefixes.items():
        points = as_array(value)
        if len(points) != as_object(summaries[sid])["scheduled"]:
            raise ValueError("invalid observed cost prefix population")
        prior_missing = 0
        for index, raw_point in enumerate(points, start=1):
            point = as_object(raw_point)
            fields(
                point, {"scheduled", "known_subtotal", "complete_total", "incomplete_observations"}
            )
            known = _require_opt_decimal_str(point["known_subtotal"], "comparison.cache")
            complete = _require_opt_decimal_str(point["complete_total"], "comparison.cache")
            missing = _require_nonbool_int(point["incomplete_observations"], "comparison.cache")
            if (
                point["scheduled"] != index
                or missing not in (prior_missing, prior_missing + 1)
                or complete != (known if missing == 0 else None)
            ):
                raise ValueError("invalid cumulative cache cost")
            prior_missing = missing


def build_comparison_payload(
    projections: Sequence[Mapping[str, Json]],
    *,
    strategy_pairs: Sequence[tuple[str, str]] | None = None,
    limits: ReportingLimits = DEFAULT_LIMITS,
) -> dict[str, Json]:
    """Build strictly compatibility-checked ``contextra.comparison/1`` artifact."""
    if len(projections) < 2:
        raise ReportingError("comparison: at least 2 runs are required")
    if len(projections) > limits.max_compare_runs:
        raise ReportingError("comparison: run count exceeds MAX_COMPARE_RUNS")

    validated = [validate_projection_payload(p, limits=limits) for p in projections]
    cache_aware = any(p["schema"] == CACHE_PROJECTION_SCHEMA for p in validated)
    cache_pairs: list[Json] = []
    global_aliases = AliasRegistry()
    run_summaries: list[Json] = []
    base = validated[0]
    base_match = as_object(as_object(base["hashes"])["match_digests"])
    base_prov = as_object(base["provenance"])
    base_q_digests = [
        as_string(as_object(q)["match_digest"])
        for q in as_array(as_object(base["aliases"])["questions"])
    ]
    base_q_set = set(base_q_digests)

    run_aliases: list[str] = []
    paired_counts_per_run: list[Json] = []
    exact_set_match = True
    exact_order_match = True
    all_declared_treatments: list[str] = []
    ds_map: dict[str, str] = {}
    provider_map: dict[str, str] = {}
    model_map: dict[str, str] = {}
    embed_map: dict[str, str] = {}
    profile_map: dict[str, str] = {}
    pricing_map: dict[str, str] = {}

    for idx, proj in enumerate(validated):
        hashes = as_object(proj["hashes"])
        match = as_object(hashes["match_digests"])
        src_b = as_object(hashes["source_bytes"])
        prov = as_object(proj["provenance"])

        r_alias = global_aliases.alias_run(f"slot-{idx}-{as_string(proj['content_sha256'])}")
        run_aliases.append(r_alias)

        ds_dig = as_string(match["dataset_identity_sha256"])
        ds_alias = global_aliases.alias_dataset_digest(ds_dig)
        ds_map[ds_alias] = ds_dig

        pm_dig = as_string(match["provider_model_sha256"])
        prov_alias = global_aliases.alias_provider_digest(pm_dig)
        mod_alias = global_aliases.alias_model_digest(pm_dig)
        provider_map[prov_alias] = pm_dig
        model_map[mod_alias] = pm_dig

        emb_dig = match.get("embedding_model_sha256")
        emb_alias: str | None = None
        if isinstance(emb_dig, str):
            emb_alias = global_aliases.alias_embedding_digest(emb_dig)
            embed_map[emb_alias] = emb_dig

        prof_dig = match.get("profile_identity_sha256")
        prof_alias: str | None = None
        if isinstance(prof_dig, str):
            prof_alias = global_aliases.alias_profile_digest(prof_dig)
            profile_map[prof_alias] = prof_dig

        price_dig = match.get("pricing_identity_sha256")
        price_alias: str | None = None
        if isinstance(price_dig, str):
            price_alias = global_aliases.alias_pricing_digest(price_dig)
            pricing_map[price_alias] = price_dig

        q_digs = [
            as_string(as_object(q)["match_digest"])
            for q in as_array(as_object(proj["aliases"])["questions"])
        ]
        if set(q_digs) != base_q_set:
            exact_set_match = False
            exact_order_match = False
        elif q_digs != base_q_digests:
            exact_order_match = False
        unmatched = len(set(q_digs) - base_q_set) + len(base_q_set - set(q_digs))
        paired_counts_per_run.append(
            {
                "configured_questions": len(q_digs),
                "run_alias": r_alias,
                "unmatched_count": unmatched,
            }
        )
        run_summaries.append(
            {
                "content_sha256": as_string(proj["content_sha256"]),
                "dataset_alias": ds_alias,
                "dataset_match_digest": ds_dig,
                "embedding_model_alias": emb_alias,
                "evaluation_method": as_string(prov["evaluation_method"]),
                "evaluation_source": as_string(prov["evaluation_source"]),
                "evidence_tier": as_string(proj["evidence_tier"]),
                "execution_mode": as_string(prov["execution_mode"]),
                "generation_model_alias": mod_alias,
                "pricing_alias": price_alias,
                "profile_alias": prof_alias,
                "provider_alias": prov_alias,
                "result_schema": as_string(prov["result_schema"]),
                "run_alias": r_alias,
                "runtime_conditions_known": bool(prov["runtime_conditions_known"]),
                **(
                    {
                        "runtime_config_sha256": as_string(match["runtime_config_sha256"]),
                        "generation_cache": proj.get("generation_cache"),
                        **(
                            {"generation_provenance": _generation_provenance(proj)}
                            if prov["result_schema"] == CACHE_SCHEMA
                            else {}
                        ),
                    }
                    if cache_aware
                    else {}
                ),
                "source_result_sha256": as_string(src_b["result_sha256"]),
            }
        )

    compat_rows: list[Json] = []
    pair_factor_sets: list[set[str]] = []
    any_recorded = any(p["evidence_tier"] == "recorded_inspection" for p in validated)
    any_verified = any(p["evidence_tier"] == "verified_join" for p in validated)

    for k in range(1, len(validated)):
        cand = validated[k]
        cand_match = as_object(as_object(cand["hashes"])["match_digests"])
        cand_prov = as_object(cand["provenance"])
        base_strats = [
            as_string(s) for s in as_array(as_object(base["workload"])["configured_strategies"])
        ]
        cand_strats = [
            as_string(s) for s in as_array(as_object(cand["workload"])["configured_strategies"])
        ]
        cand_q_digs = [
            as_string(as_object(q)["match_digest"])
            for q in as_array(as_object(cand["aliases"])["questions"])
        ]

        same_dataset = (
            base_match["dataset_identity_sha256"] == cand_match["dataset_identity_sha256"]
        )
        same_pop = base_q_digests == cand_q_digs
        same_eval = base_prov["evaluation_method"] == cand_prov["evaluation_method"]
        same_prof = base_match["profile_identity_sha256"] == cand_match["profile_identity_sha256"]
        same_model = base_match["provider_model_sha256"] == cand_match["provider_model_sha256"]
        same_emb = base_match["embedding_model_sha256"] == cand_match["embedding_model_sha256"]
        same_price = base_match["pricing_identity_sha256"] == cand_match["pricing_identity_sha256"]
        same_rt = base_match["runtime_config_sha256"] == cand_match["runtime_config_sha256"]
        same_mode = base_prov["execution_mode"] == cand_prov["execution_mode"]
        both_ver = (
            base["evidence_tier"] == "verified_join" and cand["evidence_tier"] == "verified_join"
        )
        both_rec = (
            base["evidence_tier"] == "recorded_inspection"
            and cand["evidence_tier"] == "recorded_inspection"
        )
        mixed_tier = not both_ver and not both_rec

        for b_strat, c_strat in _pair_strategies(base_strats, cand_strats, strategy_pairs):
            factors: set[str] = set()
            for flag, label in (
                (b_strat == c_strat, "strategy"),
                (same_dataset, "dataset"),
                (same_pop, "question_population"),
                (same_eval, "evaluator"),
                (same_prof, "profile"),
                (same_model, "generation_model"),
                (same_emb, "embedding_model"),
                (
                    same_price and base_prov.get("pricing_scope") == cand_prov.get("pricing_scope"),
                    "pricing",
                ),
                (same_rt, "runtime_config"),
                (same_mode, "execution_mode"),
            ):
                if not flag:
                    factors.add(label)
            pair_factor_sets.append(factors)
            all_declared_treatments.extend(sorted(factors))
            qualified = True
            if {b_strat, c_strat} == {"full_context", "cag"}:
                pair = _cache_pair(
                    as_object(run_summaries[0]),
                    as_object(run_summaries[k]),
                    b_strat,
                    c_strat,
                    same_pop=same_pop,
                )
                cache_pairs.append(pair)
                qualified = pair["qualification"] == "controlled"
            compat_rows.extend(
                _compare_strategy_pair(
                    base,
                    cand,
                    base_alias=run_aliases[0],
                    cand_alias=run_aliases[k],
                    b_strat=b_strat,
                    c_strat=c_strat,
                    pair_q_count=len(set(base_q_digests) & set(cand_q_digs)),
                    same_dataset=same_dataset,
                    same_population_order=same_pop,
                    same_eval_method=same_eval,
                    same_profile=same_prof,
                    same_model=same_model,
                    same_pricing=same_price,
                    same_runtime_cfg=same_rt,
                    same_exec_mode=same_mode,
                    both_verified=both_ver,
                    mixed_tier=mixed_tier,
                    factors=factors,
                    cache_control_qualified=qualified,
                )
            )

    declared_unique = sorted(set(all_declared_treatments))
    if (
        any(len(fs) > 1 for fs in pair_factor_sets)
        or not exact_order_match
        or any(as_object(pair)["qualification"] != "controlled" for pair in cache_pairs)
    ):
        top_classification = "exploratory"
    elif any_recorded and not any_verified and exact_set_match and exact_order_match:
        top_classification = "recorded_identity"
    elif any_recorded:
        top_classification = (
            "recorded_identity"
            if exact_order_match and len(declared_unique) <= 1
            else "exploratory"
        )
    else:
        top_classification = "controlled"

    limitations: list[Json] = [dict(item) for item in _LIMITATIONS_BASE]
    limitations.append(
        {
            "code": "controlled_necessary_not_causal_proof",
            "text": (
                "Controlled comparability satisfies necessary experimental checks only and does "
                "not establish statistical significance or general architectural superiority."
            ),
        }
    )

    paired_all = sum(
        1
        for q in base_q_digests
        if all(
            any(
                as_object(aq)["match_digest"] == q
                for aq in as_array(as_object(p["aliases"])["questions"])
            )
            for p in validated
        )
    )
    payload: dict[str, Json] = {
        "classification": top_classification,
        "declared_treatment_differences": cast(list[Json], declared_unique),
        "global_aliases": {
            "datasets": [{"alias": k, "match_digest": v} for k, v in sorted(ds_map.items())],
            "embedding_models": [
                {"alias": k, "match_digest": v} for k, v in sorted(embed_map.items())
            ],
            "generation_models": [
                {"alias": k, "match_digest": v} for k, v in sorted(model_map.items())
            ],
            "pricings": [{"alias": k, "match_digest": v} for k, v in sorted(pricing_map.items())],
            "profiles": [{"alias": k, "match_digest": v} for k, v in sorted(profile_map.items())],
            "providers": [{"alias": k, "match_digest": v} for k, v in sorted(provider_map.items())],
        },
        "limitations": limitations,
        "metric_compatibility": compat_rows,
        "population_alignment": {
            "baseline_run": run_aliases[0],
            "exact_question_order_match": exact_order_match,
            "exact_question_set_match": exact_set_match,
            "paired_question_count": paired_all,
            "per_run": paired_counts_per_run,
        },
        "runs": run_summaries,
        "schema": CACHE_COMPARISON_SCHEMA if cache_aware else COMPARISON_SCHEMA,
        "schema_method": CACHE_COMPARISON_METHOD if cache_aware else COMPARISON_METHOD,
        "statistical_inference_supported": False,
    }
    if cache_aware:
        payload["cache_pairs"] = cache_pairs
    payload["content_sha256"] = compute_content_sha256(payload)
    validate_comparison_payload(payload, limits=limits)
    return payload


_VALID_METRIC_NAMES: Final[dict[str, frozenset[str]]] = {
    "answer_evidence_quality": frozenset(
        {
            "configured_success_rate",
            "answerable_correct_rate",
            "outcome_correct_rate",
            "strict_component_match_rate",
            "mean_component_coverage",
            "evidence_coverage_mean",
        }
    ),
    "retrieval_coverage_rank": frozenset(
        {"document_coverage_mean", "passage_coverage_mean", "mrr"}
    ),
    "execution_status": frozenset(
        {
            "completion_rate",
            "completed_count",
            "failed_count",
            "incompatible_count",
            "skipped_count",
            "interrupted_count",
        }
    ),
    "token_usage": frozenset(
        {
            "context_estimated_sum",
            "prompt_provider_reported_sum",
            "completion_provider_reported_sum",
            "prompt_estimated_sum",
            "completion_estimated_sum",
            "embedding_preparation_sum",
            "query_embedding_sum",
        }
    ),
    "latency": frozenset(
        {
            "end_to_end_ms_mean",
            "retrieval_ms_mean",
            "generation_ms_mean",
            "routing_ms_mean",
            "query_embedding_ms_mean",
            "similarity_search_ms_mean",
        }
    ),
    "complete_modeled_cost": frozenset({"complete_total"}),
    "cost_per_success": frozenset({"cps"}),
}
_RET_METRIC_AT_K_RE = re.compile(r"^(?:mrr|mean_recall|mean_precision)@[1-9][0-9]*$")


def _validate_comparison_runs(
    runs: Sequence[Json],
    ga_lookup: Mapping[str, Mapping[str, str]],
    limits: ReportingLimits,
    *,
    cache_aware: bool = False,
) -> tuple[dict[str, dict[str, Json]], list[str]]:
    run_by_alias: dict[str, dict[str, Json]] = {}
    run_order: list[str] = []
    for idx, r in enumerate(runs):
        ro = as_object(r)
        fields(
            ro,
            {
                "content_sha256",
                "dataset_alias",
                "dataset_match_digest",
                "embedding_model_alias",
                "evaluation_method",
                "evaluation_source",
                "evidence_tier",
                "execution_mode",
                "generation_model_alias",
                "pricing_alias",
                "profile_alias",
                "provider_alias",
                "result_schema",
                "run_alias",
                "runtime_conditions_known",
                "source_result_sha256",
            }
            | ({"generation_cache", "runtime_config_sha256"} if cache_aware else set()),
            {"generation_provenance"} if cache_aware else set(),
        )
        _require_hex64(ro["content_sha256"], "comparison.runs")
        ds_dig = _require_hex64(ro["dataset_match_digest"], "comparison.runs")
        _require_hex64(ro["source_result_sha256"], "comparison.runs")
        r_alias = _require_cell_str(ro["run_alias"], "comparison.runs", limits)
        if (
            not _ALIAS_RUN_RE.fullmatch(r_alias)
            or r_alias != f"run-{idx + 1:03d}"
            or r_alias in run_by_alias
        ):
            raise ReportingError("comparison.runs: invalid or duplicate run_alias")
        if ro["evidence_tier"] not in EVIDENCE_TIERS:
            raise ReportingError("comparison: invalid run evidence_tier")
        if ro["evaluation_method"] not in {"eval-v1", "eval-v2"}:
            raise ReportingError("comparison.runs: invalid evaluation_method")
        if ro["evaluation_source"] not in EVALUATION_SOURCES:
            raise ReportingError("comparison.runs: invalid evaluation_source")
        if ro["execution_mode"] not in EXECUTION_MODES:
            raise ReportingError("comparison.runs: invalid execution_mode")
        if ro["result_schema"] not in RESULT_SCHEMAS:
            raise ReportingError("comparison.runs: invalid result_schema")
        if not cache_aware and ro["result_schema"] == CACHE_SCHEMA:
            raise ReportingError("comparison.runs: cache-aware schema required")
        if cache_aware:
            _require_hex64(ro["runtime_config_sha256"], "comparison.runs")
            _validate_comparison_cache(ro)
        if type(ro["runtime_conditions_known"]) is not bool:
            raise ReportingError("comparison.runs: runtime_conditions_known must be boolean")

        ds_al = _require_cell_str(ro["dataset_alias"], "comparison.runs", limits)
        if ga_lookup["datasets"].get(ds_al) != ds_dig:
            raise ReportingError("comparison.runs: dataset_alias not bound in global_aliases")
        for r_field, ga_cat, pat in (
            ("provider_alias", "providers", _ALIAS_PROVIDER_RE),
            ("generation_model_alias", "generation_models", _ALIAS_MODEL_RE),
        ):
            av = _require_cell_str(ro[r_field], "comparison.runs", limits)
            if not pat.fullmatch(av) or av not in ga_lookup[ga_cat]:
                raise ReportingError(f"comparison.runs: invalid {r_field}")
        for o_field, ga_cat, pat in (
            ("embedding_model_alias", "embedding_models", _ALIAS_EMBED_RE),
            ("pricing_alias", "pricings", _ALIAS_PRICING_RE),
            ("profile_alias", "profiles", _ALIAS_PROFILE_RE),
        ):
            ov = _require_opt_cell_str(ro[o_field], "comparison.runs", limits)
            if ov is not None and (not pat.fullmatch(ov) or ov not in ga_lookup[ga_cat]):
                raise ReportingError(f"comparison.runs: invalid {o_field}")

        if ro["evidence_tier"] == "recorded_inspection" and (
            ro["evaluation_method"] != "eval-v1"
            or ro["evaluation_source"] != "recorded_eval_v1"
            or ro["pricing_alias"] is not None
            or ro["profile_alias"] is not None
        ):
            raise ReportingError("comparison.runs: inconsistent recorded_inspection run summary")
        if ro["evidence_tier"] == "verified_join":
            if (
                ro["evaluation_method"] == "eval-v1"
                and ro["evaluation_source"] != "recomputed_eval_v1"
            ):
                raise ReportingError(
                    "comparison.runs: invalid eval-v1 verified_join evaluation_source"
                )
            if ro["evaluation_method"] == "eval-v2" and (
                ro["evaluation_source"] != "validated_eval_v2" or ro["profile_alias"] is None
            ):
                raise ReportingError(
                    "comparison.runs: invalid eval-v2 verified_join evaluation_source or profile"
                )
        run_by_alias[r_alias] = ro
        run_order.append(r_alias)
    return run_by_alias, run_order


_FAMILY_TREATMENT_SCOPES: Final[dict[str, frozenset[str]]] = {
    "answer_evidence_quality": frozenset(
        {
            "strategy",
            "dataset",
            "question_population",
            "evaluator",
            "profile",
            "generation_model",
            "embedding_model",
            "runtime_config",
            "execution_mode",
        }
    ),
    "retrieval_coverage_rank": frozenset(
        {"strategy", "dataset", "question_population", "embedding_model", "runtime_config"}
    ),
    "execution_status": frozenset(
        {
            "strategy",
            "dataset",
            "question_population",
            "generation_model",
            "embedding_model",
            "runtime_config",
            "execution_mode",
        }
    ),
    "token_usage": frozenset(
        {
            "strategy",
            "dataset",
            "question_population",
            "generation_model",
            "embedding_model",
            "runtime_config",
            "execution_mode",
        }
    ),
    "latency": frozenset(
        {
            "strategy",
            "dataset",
            "question_population",
            "generation_model",
            "embedding_model",
            "runtime_config",
            "execution_mode",
        }
    ),
    "complete_modeled_cost": frozenset(
        {
            "strategy",
            "dataset",
            "question_population",
            "generation_model",
            "embedding_model",
            "pricing",
            "runtime_config",
            "execution_mode",
        }
    ),
    "cost_per_success": frozenset(DECLARED_TREATMENT_FACTORS),
}


def _observable_pair_factors(
    base_ro: Mapping[str, Json],
    cand_ro: Mapping[str, Json],
    *,
    b_strat: str,
    c_strat: str,
    same_pop_pair: bool,
) -> set[str]:
    obs: set[str] = set()
    if b_strat != c_strat:
        obs.add("strategy")
    if base_ro["dataset_match_digest"] != cand_ro["dataset_match_digest"]:
        obs.add("dataset")
    if not same_pop_pair:
        obs.add("question_population")
    if base_ro["evaluation_method"] != cand_ro["evaluation_method"]:
        obs.add("evaluator")
    if base_ro["profile_alias"] != cand_ro["profile_alias"]:
        obs.add("profile")
    if base_ro["generation_model_alias"] != cand_ro["generation_model_alias"]:
        obs.add("generation_model")
    if base_ro["embedding_model_alias"] != cand_ro["embedding_model_alias"]:
        obs.add("embedding_model")
    if base_ro["pricing_alias"] != cand_ro["pricing_alias"]:
        obs.add("pricing")
    if base_ro["execution_mode"] != cand_ro["execution_mode"]:
        obs.add("execution_mode")
    return obs


def _validate_comparison_compat_row(
    item: Json,
    run_by_alias: Mapping[str, Mapping[str, Json]],
    pa: Mapping[str, Json],
    pa_by_run: Mapping[str, tuple[int, int]],
    is_two_run: bool,
    limits: ReportingLimits,
) -> tuple[tuple[str, str], bool, set[str], bool]:
    val_cell_fields = {
        "denominator",
        "origin",
        "reason_code",
        "run_alias",
        "state",
        "unit",
        "value",
    }
    delta_fields = {"reason_code", "state", "unit", "value"}
    co = as_object(item)
    fields(
        co,
        {
            "baseline_run",
            "baseline_strategy",
            "candidate_run",
            "candidate_strategy",
            "classification",
            "comparable",
            "delta",
            "delta_permitted",
            "family",
            "metric",
            "paired_question_count",
            "structural_comparable",
            "suppression_reasons",
            "values",
        },
    )
    fam = co["family"]
    met = co["metric"]
    if fam not in METRIC_FAMILIES or not isinstance(fam, str):
        raise ReportingError("comparison: invalid metric family")
    if not isinstance(met, str) or (
        met not in _VALID_METRIC_NAMES[fam]
        and not (fam == "retrieval_coverage_rank" and _RET_METRIC_AT_K_RE.fullmatch(met))
    ):
        raise ReportingError("comparison: invalid metric name for family")
    if co["classification"] not in COMPARISON_METRIC_CLASSIFICATIONS:
        raise ReportingError("comparison: invalid metric classification")
    b_run = _require_cell_str(co["baseline_run"], "comparison.compat", limits)
    c_run = _require_cell_str(co["candidate_run"], "comparison.compat", limits)
    if b_run not in run_by_alias or c_run not in run_by_alias or b_run == c_run:
        raise ReportingError("comparison.compat: invalid baseline_run or candidate_run")
    if co["baseline_strategy"] not in STRATEGY_IDS or co["candidate_strategy"] not in STRATEGY_IDS:
        raise ReportingError("comparison.compat: invalid strategy identifier")
    paired_cnt = _require_nonbool_int(co["paired_question_count"], "comparison.compat")
    if (
        type(co["structural_comparable"]) is not bool
        or type(co["comparable"]) is not bool
        or type(co["delta_permitted"]) is not bool
    ):
        raise ReportingError("comparison: invalid boolean flag")
    if co["delta_permitted"] != co["comparable"]:
        raise ReportingError("comparison: delta_permitted must match comparable")
    if not co["structural_comparable"] and co["comparable"]:
        raise ReportingError(
            "comparison: comparable cannot be true when structural_comparable is false"
        )
    supps = [
        _require_cell_str(sr, "comparison.suppression_reasons", limits)
        for sr in as_array(co["suppression_reasons"])
    ]
    if any(sr not in COMPARISON_SUPPRESSION_REASONS for sr in supps) or len(set(supps)) != len(
        supps
    ):
        raise ReportingError("comparison: invalid or duplicate suppression_reasons")
    vals = as_array(co["values"])
    if len(vals) != 2:
        raise ReportingError("comparison: values must contain exactly 2 run cells")
    v0 = _validate_measure_node(
        vals[0], "comparison.values", limits, allowed_fields=val_cell_fields
    )
    v1 = _validate_measure_node(
        vals[1], "comparison.values", limits, allowed_fields=val_cell_fields
    )
    if v0["run_alias"] != b_run or v1["run_alias"] != c_run:
        raise ReportingError("comparison: values run_alias mismatch")
    delta_obj = _validate_measure_node(
        co["delta"], "comparison.delta", limits, allowed_fields=delta_fields
    )

    base_ro = run_by_alias[b_run]
    cand_ro = run_by_alias[c_run]
    b_cfg_q, b_unm_q = pa_by_run[b_run]
    c_cfg_q, c_unm_q = pa_by_run[c_run]
    if paired_cnt > min(b_cfg_q, c_cfg_q):
        raise ReportingError(
            "comparison.compat: paired_question_count exceeds configured questions"
        )
    if b_run == pa["baseline_run"]:
        if paired_cnt < int(as_number(pa["paired_question_count"])):
            raise ReportingError(
                "comparison.compat: paired_question_count below population intersection"
            )
        if b_cfg_q + c_cfg_q - 2 * paired_cnt != c_unm_q:
            raise ReportingError(
                "comparison.compat: paired_question_count inconsistent with unmatched_count"
            )

    b_tier = as_string(base_ro["evidence_tier"])
    c_tier = as_string(cand_ro["evidence_tier"])
    if b_tier != c_tier and "different_evidence_tier" not in supps:
        raise ReportingError("comparison: mixed tier pair requires different_evidence_tier")
    if (
        b_tier == "recorded_inspection"
        and c_tier == "recorded_inspection"
        and "recorded_identity_only" not in supps
    ):
        raise ReportingError("comparison: recorded pair requires recorded_identity_only")

    same_dataset = base_ro["dataset_match_digest"] == cand_ro["dataset_match_digest"]
    same_eval = base_ro["evaluation_method"] == cand_ro["evaluation_method"]
    has_v2 = base_ro["evaluation_method"] == "eval-v2" or cand_ro["evaluation_method"] == "eval-v2"
    same_prof = (not has_v2) or (base_ro["profile_alias"] == cand_ro["profile_alias"])
    same_exec = base_ro["execution_mode"] == cand_ro["execution_mode"]
    same_model = base_ro["generation_model_alias"] == cand_ro["generation_model_alias"]
    same_set_pair = (
        b_unm_q == 0
        and c_unm_q == 0
        and paired_cnt == b_cfg_q
        and paired_cnt == c_cfg_q
        and (bool(pa["exact_question_set_match"]) or not is_two_run)
    )
    has_pop_supp = "different_question_population_or_order" in supps
    if (not same_set_pair) or (is_two_run and not pa["exact_question_order_match"]):
        same_pop_pair = False
    else:
        same_pop_pair = not has_pop_supp

    req_supps: set[str] = set()
    req_struct_false = False
    if not same_dataset:
        req_supps.add("different_dataset")
        req_struct_false = True
    if not same_pop_pair:
        req_supps.add("different_question_population_or_order")
        req_struct_false = True

    b_strat = as_string(co["baseline_strategy"])
    c_strat = as_string(co["candidate_strategy"])
    obs_factors = _observable_pair_factors(
        base_ro, cand_ro, b_strat=b_strat, c_strat=c_strat, same_pop_pair=same_pop_pair
    )
    if len(obs_factors & _FAMILY_TREATMENT_SCOPES[fam]) > 1:
        req_supps.add("multi_factor_exploratory")

    if fam == "answer_evidence_quality":
        if not same_eval:
            req_supps.add("different_evaluator")
            req_struct_false = True
        if not same_prof:
            req_supps.add("different_profile")
            req_struct_false = True
        if not same_exec:
            req_supps.add("different_execution_mode")
    elif fam == "retrieval_coverage_rank":
        fc_involved = bool({"full_context", "cag"} & {b_strat, c_strat})
        is_cov = met in {"document_coverage_mean", "passage_coverage_mean"}
        if fc_involved and (not is_cov or "not_applicable" in {v0["state"], v1["state"]}):
            req_supps.add("not_applicable_strategy_rank")
            req_struct_false = True
        if not is_cov:
            if not fc_involved and not same_eval:
                req_supps.add("different_metric_or_denominator")
                req_struct_false = True
            if fc_involved or v0["state"] == "not_applicable" or v1["state"] == "not_applicable":
                req_struct_false = True
        elif "not_applicable" in {v0["state"], v1["state"]}:
            req_struct_false = True
    elif fam == "token_usage":
        if not same_exec:
            req_supps.add("different_execution_mode")
        if not same_model and met != "context_estimated_sum":
            req_supps.add("different_tokenizer_or_scope")
            req_struct_false = True
        if (
            met in {"embedding_preparation_sum", "query_embedding_sum"}
            and v0["state"] in {"known", "partial"}
            and v1["state"] in {"known", "partial"}
            and (v0["origin"] != v1["origin"] or "mixed" in {v0["origin"], v1["origin"]})
        ):
            req_supps.add("different_token_origin")
            req_struct_false = True
    elif fam == "latency":
        if not (base_ro["runtime_conditions_known"] and cand_ro["runtime_conditions_known"]):
            req_supps.add("unknown_runtime_conditions")
            req_struct_false = True
        if not same_exec:
            req_supps.add("different_execution_mode")
            req_struct_false = True
    elif fam in {"complete_modeled_cost", "cost_per_success"}:
        if v0["unit"] is not None and v1["unit"] is not None and v0["unit"] != v1["unit"]:
            req_supps.add("different_currency")
            req_struct_false = True
        if (
            base_ro["pricing_alias"] is not None
            and cand_ro["pricing_alias"] is not None
            and base_ro["pricing_alias"] != cand_ro["pricing_alias"]
        ):
            req_supps.add("different_pricing_basis_or_categories")
            req_struct_false = True
        if v0["state"] in {"partial", "unmodeled"} or v1["state"] in {"partial", "unmodeled"}:
            req_supps.add("incomplete_cost")
        if b_tier != "verified_join" or c_tier != "verified_join":
            req_struct_false = True
        if fam == "cost_per_success":
            if not same_eval:
                req_supps.add("different_evaluator")
                req_struct_false = True
            if not same_prof:
                req_supps.add("different_profile")
                req_struct_false = True
            if v0["state"] == "undefined" or v1["state"] == "undefined":
                req_supps.add("zero_successes_undefined_cps")

    missing_req = req_supps - set(supps)
    if missing_req:
        raise ReportingError(
            f"comparison: missing mandatory suppression_reasons {sorted(missing_req)}"
        )
    if req_struct_false and co["structural_comparable"]:
        raise ReportingError(
            "comparison: structural_comparable cannot be true under incompatible pair conditions"
        )

    if not co["comparable"]:
        if not supps:
            raise ReportingError("comparison: non-comparable metric requires suppression_reasons")
        if co["classification"] == "controlled":
            raise ReportingError(
                "comparison: non-comparable metric cannot carry controlled classification"
            )
        if supps == ["recorded_identity_only"]:
            expected_cls = "recorded_identity"
        elif any(r in _INCOMPAT_SUPPRESSION_TOKENS for r in supps):
            expected_cls = "incompatible"
        else:
            expected_cls = "exploratory"
        if co["classification"] != expected_cls:
            raise ReportingError("comparison: contradictory metric classification for suppressions")
        if delta_obj["value"] is not None or delta_obj["state"] == "known":
            raise ReportingError(
                "comparison: suppressed metric cannot contain known state or numeric delta"
            )
        if "not_applicable" in {v0["state"], v1["state"]}:
            expected_delta_state = "not_applicable"
        elif "zero_successes_undefined_cps" in supps:
            expected_delta_state = "undefined"
        elif v0["state"] in {"unavailable", "unmodeled", "partial"} or v1["state"] in {
            "unavailable",
            "unmodeled",
            "partial",
        }:
            expected_delta_state = "unavailable"
        else:
            expected_delta_state = "suppressed"
        if delta_obj["state"] != expected_delta_state:
            raise ReportingError("comparison: inconsistent suppressed delta state")
        if delta_obj["reason_code"] is None or delta_obj["reason_code"] not in supps:
            raise ReportingError(
                "comparison: suppressed metric delta must cite an active suppression reason_code"
            )
        return (b_run, c_run), has_pop_supp, obs_factors, False

    if supps or co["classification"] != "controlled":
        raise ReportingError(
            "comparison: comparable metric must be controlled with empty suppressions"
        )
    if b_tier != "verified_join" or c_tier != "verified_join":
        raise ReportingError("comparison: comparable metric requires verified_join runs")
    if (
        v0["state"] != "known"
        or v1["state"] != "known"
        or delta_obj["state"] != "known"
        or delta_obj["reason_code"] is not None
    ):
        raise ReportingError("comparison: comparable delta requires known states")
    if v0["unit"] != v1["unit"] or delta_obj["unit"] != v0["unit"]:
        raise ReportingError("comparison: unit mismatch on comparable delta")
    d0 = int(as_number(v0["denominator"]))
    d1 = int(as_number(v1["denominator"]))
    if d0 <= 0 or d1 <= 0 or d0 > b_cfg_q or d1 > c_cfg_q:
        raise ReportingError(
            "comparison: comparable metric has invalid or out-of-range denominator"
        )
    if fam in {"execution_status", "token_usage", "complete_modeled_cost"} and (
        d0 != b_cfg_q or d1 != c_cfg_q or d0 != d1 or d0 != paired_cnt
    ):
        raise ReportingError("comparison: comparable denominator mismatches configured population")
    if fam == "answer_evidence_quality":
        if met == "configured_success_rate" and (d0 != b_cfg_q or d1 != c_cfg_q or d0 != d1):
            raise ReportingError(
                "comparison: configured_success_rate denominator mismatches configured questions"
            )
        if met != "configured_success_rate" and b_strat == c_strat and d0 != d1:
            raise ReportingError(
                "comparison: comparable same-strategy quality metric has mismatched denominators"
            )
    if fam == "token_usage":
        if met in {"prompt_provider_reported_sum", "completion_provider_reported_sum"} and (
            v0["origin"] != "provider_reported" or v1["origin"] != "provider_reported"
        ):
            raise ReportingError("comparison: provider_reported token sum has mismatched origin")
        if met in {
            "prompt_estimated_sum",
            "completion_estimated_sum",
            "context_estimated_sum",
        } and (v0["origin"] != "estimated" or v1["origin"] != "estimated"):
            raise ReportingError("comparison: estimated token sum has mismatched origin")
    if fam in {"complete_modeled_cost", "cost_per_success"} and (
        base_ro["pricing_alias"] is None
        or cand_ro["pricing_alias"] is None
        or base_ro["pricing_alias"] != cand_ro["pricing_alias"]
        or v0["unit"] is None
    ):
        raise ReportingError(
            "comparison: comparable cost or CPS requires matching pricing_alias and unit"
        )
    if fam == "latency" and not (
        base_ro["runtime_conditions_known"] and cand_ro["runtime_conditions_known"]
    ):
        raise ReportingError(
            "comparison: latency cannot be comparable when runtime_conditions_known is false"
        )
    if fam in {"answer_evidence_quality", "cost_per_success"}:
        if base_ro["evaluation_method"] != cand_ro["evaluation_method"]:
            raise ReportingError("comparison: different evaluation_method cannot be comparable")
        if (
            base_ro["evaluation_method"] == "eval-v2"
            and base_ro["profile_alias"] != cand_ro["profile_alias"]
        ):
            raise ReportingError("comparison: different eval-v2 profiles cannot be comparable")
    if (
        fam == "retrieval_coverage_rank"
        and met not in {"document_coverage_mean", "passage_coverage_mean"}
        and bool({"full_context", "cag"} & {b_strat, c_strat})
    ):
        raise ReportingError("comparison: full_context ranking cannot be comparable")
    with decimal.localcontext(_EXACT_DECIMAL_CTX):
        assert (
            isinstance(v0["value"], str)
            and isinstance(v1["value"], str)
            and isinstance(delta_obj["value"], str)
        )
        b_dec = _decimal_from_numeric_json(v0["value"])
        c_dec = _decimal_from_numeric_json(v1["value"])
        d_dec = _decimal_from_numeric_json(delta_obj["value"])
        if c_dec - b_dec != d_dec:
            raise ReportingError("comparison: delta arithmetic mismatch")
    return (b_run, c_run), has_pop_supp, obs_factors, True


def validate_comparison_payload(
    data: Mapping[str, Json],
    *,
    limits: ReportingLimits = DEFAULT_LIMITS,
) -> dict[str, Json]:
    """Strictly validate persisted or built ``contextra.comparison/1`` artifact."""
    try:
        obj = as_object(data)
        cache_aware = obj.get("schema") == CACHE_COMPARISON_SCHEMA
        fields(
            obj,
            {
                "classification",
                "content_sha256",
                "declared_treatment_differences",
                "global_aliases",
                "limitations",
                "metric_compatibility",
                "population_alignment",
                "runs",
                "schema",
                "schema_method",
                "statistical_inference_supported",
            }
            | ({"cache_pairs"} if cache_aware else set()),
        )
        if obj["schema"] not in COMPARISON_SCHEMAS or obj["schema_method"] != (
            CACHE_COMPARISON_METHOD if cache_aware else COMPARISON_METHOD
        ):
            raise ReportingError("comparison: unsupported schema or method")
        if obj["classification"] not in COMPARISON_CLASSIFICATIONS:
            raise ReportingError("comparison: invalid classification")
        if obj["statistical_inference_supported"] is not False:
            raise ReportingError("comparison: statistical_inference_supported must be false")
        expected_hash = _require_hex64(obj["content_sha256"], "comparison")
        if compute_content_sha256(obj) != expected_hash:
            raise ReportingError("comparison: content_sha256 mismatch")

        declared_strs = [
            _require_cell_str(d, "comparison.declared_treatment_differences", limits)
            for d in as_array(obj["declared_treatment_differences"])
        ]
        if any(d not in DECLARED_TREATMENT_FACTORS for d in declared_strs):
            raise ReportingError("comparison: invalid declared_treatment_differences token")
        if len(set(declared_strs)) != len(declared_strs) or declared_strs != sorted(declared_strs):
            raise ReportingError(
                "comparison: declared_treatment_differences must be sorted and unique"
            )

        ga = as_object(obj["global_aliases"])
        ga_specs = (
            ("datasets", _ALIAS_DATASET_RE),
            ("embedding_models", _ALIAS_EMBED_RE),
            ("generation_models", _ALIAS_MODEL_RE),
            ("pricings", _ALIAS_PRICING_RE),
            ("profiles", _ALIAS_PROFILE_RE),
            ("providers", _ALIAS_PROVIDER_RE),
        )
        fields(ga, {k for k, _ in ga_specs})
        ga_lookup: dict[str, dict[str, str]] = {}
        for ga_key, ga_pat in ga_specs:
            seen_ga_aliases: set[str] = set()
            seen_ga_digs: set[str] = set()
            cat_map: dict[str, str] = {}
            for ga_item in as_array(ga[ga_key]):
                gio = as_object(ga_item)
                fields(gio, {"alias", "match_digest"})
                al = _require_cell_str(gio["alias"], f"comparison.global_aliases.{ga_key}", limits)
                dig = _require_hex64(gio["match_digest"], f"comparison.global_aliases.{ga_key}")
                if not ga_pat.fullmatch(al):
                    raise ReportingError(f"comparison.global_aliases.{ga_key}: invalid alias")
                if al in seen_ga_aliases or dig in seen_ga_digs:
                    raise ReportingError(f"comparison.global_aliases.{ga_key}: duplicate identity")
                seen_ga_aliases.add(al)
                seen_ga_digs.add(dig)
                cat_map[al] = dig
            ga_lookup[ga_key] = cat_map

        runs = as_array(obj["runs"])
        if not 2 <= len(runs) <= limits.max_compare_runs:
            raise ReportingError("comparison: run count outside bounds 2..max_compare_runs")
        run_by_alias, run_order = _validate_comparison_runs(
            runs, ga_lookup, limits, cache_aware=cache_aware
        )

        pa = as_object(obj["population_alignment"])
        fields(
            pa,
            {
                "baseline_run",
                "exact_question_order_match",
                "exact_question_set_match",
                "paired_question_count",
                "per_run",
            },
        )
        if pa["baseline_run"] != run_order[0]:
            raise ReportingError("comparison.population_alignment: invalid baseline_run")
        if (
            type(pa["exact_question_order_match"]) is not bool
            or type(pa["exact_question_set_match"]) is not bool
        ):
            raise ReportingError("comparison.population_alignment: invalid boolean match flag")
        if pa["exact_question_order_match"] and not pa["exact_question_set_match"]:
            raise ReportingError(
                "comparison.population_alignment: exact order requires exact set match"
            )
        paired_q = _require_nonbool_int(
            pa["paired_question_count"], "comparison.population_alignment"
        )
        per_run = as_array(pa["per_run"])
        if len(per_run) != len(run_order):
            raise ReportingError("comparison.population_alignment: per_run length mismatch")
        pa_by_run: dict[str, tuple[int, int]] = {}
        base_cfg_q: int | None = None
        missing_from_base_sum = 0
        for idx, pr_item in enumerate(per_run):
            pro = as_object(pr_item)
            fields(pro, {"configured_questions", "run_alias", "unmatched_count"})
            if pro["run_alias"] != run_order[idx]:
                raise ReportingError("comparison.population_alignment: per_run alias mismatch")
            cfg_q = _require_nonbool_int(
                pro["configured_questions"], "comparison.population_alignment"
            )
            unmatched_q = _require_nonbool_int(
                pro["unmatched_count"], "comparison.population_alignment"
            )
            run = run_by_alias[run_order[idx]]
            if run["result_schema"] == CACHE_SCHEMA:
                cache = as_object(run["generation_cache"])
                if any(
                    as_object(summary)["scheduled"] != cfg_q
                    for summary in as_object(cache["summaries"]).values()
                ):
                    raise ReportingError("comparison: cache summary scheduled population mismatch")
            if idx == 0:
                base_cfg_q = cfg_q
                if unmatched_q != 0:
                    raise ReportingError(
                        "comparison.population_alignment: baseline unmatched_count must be 0"
                    )
            assert base_cfg_q is not None
            diff_sum = base_cfg_q + cfg_q - unmatched_q
            if (
                unmatched_q > base_cfg_q + cfg_q
                or unmatched_q < abs(cfg_q - base_cfg_q)
                or diff_sum % 2 != 0
                or paired_q > diff_sum // 2
            ):
                raise ReportingError(
                    "comparison.population_alignment: inconsistent question counts"
                )
            pair_q_idx = diff_sum // 2
            missing_from_base_sum += base_cfg_q - pair_q_idx
            pa_by_run[as_string(pro["run_alias"])] = (cfg_q, unmatched_q)

        assert base_cfg_q is not None
        if paired_q < max(0, base_cfg_q - missing_from_base_sum):
            raise ReportingError(
                "comparison.population_alignment: paired_question_count below intersection bound"
            )
        all_set_match = all(
            unm_q == 0 and cfg_q == base_cfg_q for cfg_q, unm_q in pa_by_run.values()
        )
        if pa["exact_question_set_match"] is True and (not all_set_match or paired_q != base_cfg_q):
            raise ReportingError(
                "comparison.population_alignment: exact_question_set_match contradicts per_run"
            )
        if pa["exact_question_set_match"] is False and all_set_match:
            raise ReportingError(
                "comparison.population_alignment: false exact_question_set_match "
                "with zero unmatched"
            )

        _validate_limitations_list(
            obj["limitations"],
            "comparison.limitations",
            limits,
            required_codes={"controlled_necessary_not_causal_proof"},
        )

        compat = as_array(obj["metric_compatibility"])
        if not compat or len(compat) > limits.max_rows:
            raise ReportingError("comparison: metric_compatibility empty or exceeds row limit")
        tiers_present = {as_string(ro["evidence_tier"]) for ro in run_by_alias.values()}
        if obj["classification"] == "controlled":
            if "recorded_inspection" in tiers_present:
                raise ReportingError(
                    "comparison: recorded_inspection run cannot produce controlled comparison"
                )
            if len(declared_strs) > 1 or not pa["exact_question_order_match"]:
                raise ReportingError(
                    "comparison: controlled classification violated by factors or order"
                )
        if (
            obj["classification"] == "recorded_identity"
            and "recorded_inspection" not in tiers_present
        ):
            raise ReportingError("comparison: recorded_identity requires recorded_inspection tier")

        cache_pairs: dict[tuple[str, str, str, str], dict[str, Json]] = {}
        if cache_aware:
            for raw_pair in as_array(obj["cache_pairs"]):
                pair = as_object(raw_pair)
                key = _cache_pair_key(pair)
                if key in cache_pairs:
                    raise ReportingError("comparison: duplicate cache pair")
                cache_pairs[key] = pair
        seen_cache_pairs: set[tuple[str, str, str, str]] = set()
        is_two_run = len(run_order) == 2
        pair_pop_supp_states: dict[tuple[str, str], set[bool]] = {}
        obs_factor_union: set[str] = set()
        if not pa["exact_question_order_match"] or not pa["exact_question_set_match"]:
            obs_factor_union.add("question_population")
        has_multi_factor_pair = False
        for item in compat:
            row = as_object(item)
            key = _cache_pair_key(row)
            if set(key[2:]) == {"full_context", "cag"}:
                if not cache_aware:
                    raise ReportingError("comparison: cache pair requires cache-aware schema")
                expected_pair = _cache_pair(
                    run_by_alias[key[0]],
                    run_by_alias[key[1]],
                    key[2],
                    key[3],
                    same_pop=(
                        pa["exact_question_order_match"] is True
                        or "different_question_population_or_order"
                        not in as_array(row["suppression_reasons"])
                    ),
                )
                unqualified = expected_pair["qualification"] != "controlled"
                if (
                    cache_pairs.get(key) != expected_pair
                    or unqualified
                    != ("cache_control_unverified" in as_array(row["suppression_reasons"]))
                    or (unqualified and obj["classification"] != "exploratory")
                ):
                    raise ReportingError("comparison: cache qualification mismatch")
                seen_cache_pairs.add(key)
            elif "cache_control_unverified" in as_array(row["suppression_reasons"]):
                raise ReportingError("comparison: unexpected cache suppression")
            rp_key, has_pop_supp, obs_factors, _ = _validate_comparison_compat_row(
                item, run_by_alias, pa, pa_by_run, is_two_run, limits
            )
            pair_pop_supp_states.setdefault(rp_key, set()).add(has_pop_supp)
            obs_factor_union.update(obs_factors)
            if len(obs_factors) > 1:
                has_multi_factor_pair = True

        if seen_cache_pairs != cache_pairs.keys():
            raise ReportingError("comparison: cache pairs disagree with comparison population")

        # Check observable differences across runs[0] vs runs[1:] even if compat omitted a run.
        base_ro = run_by_alias[run_order[0]]
        for cand_alias in run_order[1:]:
            obs_factor_union.update(
                _observable_pair_factors(
                    base_ro,
                    run_by_alias[cand_alias],
                    b_strat="same",
                    c_strat="same",
                    same_pop_pair=pa_by_run[cand_alias][1] == 0
                    and pa_by_run[cand_alias][0] == base_cfg_q,
                )
            )
        if not obs_factor_union <= set(declared_strs):
            raise ReportingError(
                "comparison: declared_treatment_differences omits observable run mismatches"
            )
        for states in pair_pop_supp_states.values():
            if len(states) != 1:
                raise ReportingError(
                    "comparison: inconsistent population/order suppression across same run pair"
                )
        if not pa["exact_question_order_match"] or not pa["exact_question_set_match"]:
            if not any(True in st for st in pair_pop_supp_states.values()):
                raise ReportingError(
                    "comparison: population/order mismatch missing required row suppressions"
                )
            if obj["classification"] != "exploratory":
                raise ReportingError(
                    "comparison: population/order mismatch requires exploratory classification"
                )
        if has_multi_factor_pair and obj["classification"] != "exploratory":
            raise ReportingError(
                "comparison: multi-factor run pair requires exploratory classification"
            )

        _check_canonical_reporting_budget(
            obj,
            "comparison",
            max_bytes=limits.max_artifact_bytes,
            max_depth=limits.max_depth,
            include_lf=True,
        )
        return dict(obj)
    except ReportingError:
        raise
    except (ValueError, TypeError, KeyError, OverflowError):
        raise ReportingError("comparison: invalid canonical comparison artifact") from None


# ---------------------------------------------------------------------------
# Manifest Builder & Strict Validator (US3: contextra.export_bundle/1)
# ---------------------------------------------------------------------------


def build_manifest_payload(
    artifact_schema: str,
    artifact_content_sha256: str,
    evidence_tier: str,
    member_bytes_map: Mapping[str, bytes],
    *,
    limits: ReportingLimits = DEFAULT_LIMITS,
) -> dict[str, Json]:
    """Build exact canonical ``contextra.export_bundle/1`` manifest for 4 bundle files."""
    if artifact_schema not in PROJECTION_SCHEMAS | COMPARISON_SCHEMAS:
        raise ReportingError("manifest: unsupported artifact schema")
    _require_hex64(artifact_content_sha256, "manifest")
    if set(member_bytes_map) != set(BUNDLE_FILE_NAMES):
        raise ReportingError("manifest: member map does not match fixed 4 artifact paths")
    files_list: list[Json] = []
    for name in sorted(BUNDLE_FILE_NAMES):
        raw = member_bytes_map[name]
        files_list.append(
            {
                "media_type": BUNDLE_MEDIA_TYPES[name],
                "path": name,
                "sha256": sha256(raw).hexdigest(),
                "size_bytes": len(raw),
            }
        )
    payload: dict[str, Json] = {
        "artifact_content_sha256": artifact_content_sha256,
        "artifact_schema": artifact_schema,
        "bundle_method": BUNDLE_METHOD,
        "evidence_tier": evidence_tier,
        "files": files_list,
        "integrity_scope": BUNDLE_INTEGRITY_SCOPE,
        "schema": CACHE_BUNDLE_SCHEMA
        if artifact_schema in (CACHE_PROJECTION_SCHEMA, CACHE_COMPARISON_SCHEMA)
        else BUNDLE_SCHEMA,
    }
    validate_manifest_payload(payload, limits=limits)
    return payload


def validate_manifest_payload(
    data: Mapping[str, Json],
    *,
    limits: ReportingLimits = DEFAULT_LIMITS,
) -> dict[str, Json]:
    """Strictly validate ``contextra.export_bundle/1`` manifest inventory rules."""
    try:
        obj = as_object(data)
        fields(
            obj,
            {
                "artifact_content_sha256",
                "artifact_schema",
                "bundle_method",
                "evidence_tier",
                "files",
                "integrity_scope",
                "schema",
            },
        )
        cache_aware = obj["artifact_schema"] in (CACHE_PROJECTION_SCHEMA, CACHE_COMPARISON_SCHEMA)
        if (
            obj["schema"] != (CACHE_BUNDLE_SCHEMA if cache_aware else BUNDLE_SCHEMA)
            or obj["bundle_method"] != BUNDLE_METHOD
        ):
            raise ReportingError("manifest: unsupported bundle schema or method")
        if obj["artifact_schema"] not in PROJECTION_SCHEMAS | COMPARISON_SCHEMAS:
            raise ReportingError("manifest: invalid artifact_schema")
        _require_hex64(obj["artifact_content_sha256"], "manifest")
        if obj["integrity_scope"] != BUNDLE_INTEGRITY_SCOPE:
            raise ReportingError("manifest: invalid integrity_scope")
        if obj["evidence_tier"] not in {
            "recorded_inspection",
            "verified_join",
            "controlled",
            "recorded_identity",
            "exploratory",
        }:
            raise ReportingError("manifest: invalid evidence_tier")
        files_arr = as_array(obj["files"])
        if (
            len(files_arr) != len(BUNDLE_FILE_NAMES)
            or len(files_arr) + 1 != limits.max_bundle_files
        ):
            raise ReportingError("manifest: invalid bundle file inventory count")
        seen_paths: list[str] = []
        for entry in files_arr:
            eo = as_object(entry)
            fields(eo, {"media_type", "path", "sha256", "size_bytes"})
            rel = as_string(eo["path"])
            if (
                len(rel) > limits.max_path_component_chars
                or "/" in rel
                or "\\" in rel
                or ".." in rel
                or "\x00" in rel
                or rel not in BUNDLE_MEDIA_TYPES
            ):
                raise ReportingError("manifest: invalid or unsafe relative bundle path")
            if eo["media_type"] != BUNDLE_MEDIA_TYPES[rel]:
                raise ReportingError("manifest: unexpected media_type for bundle path")
            _require_hex64(eo["sha256"], "manifest.files")
            _require_nonbool_int(eo["size_bytes"], "manifest.files", minimum=0)
            seen_paths.append(rel)
        if seen_paths != sorted(BUNDLE_FILE_NAMES) or len(set(seen_paths)) != len(
            BUNDLE_FILE_NAMES
        ):
            raise ReportingError("manifest: files inventory mismatches canonical sorted paths")
        _check_canonical_reporting_budget(
            obj,
            "manifest",
            max_bytes=limits.max_manifest_bytes,
            max_depth=limits.max_depth,
            include_lf=True,
        )
        return dict(obj)
    except ReportingError:
        raise
    except (ValueError, TypeError, KeyError, OverflowError):
        raise ReportingError("manifest: invalid bundle manifest artifact") from None
