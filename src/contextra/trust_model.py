"""Closed trust schemas, ceilings, descriptor-pinned admission, views, and verification."""

from __future__ import annotations

import hashlib
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import cast

from .config import DEFAULT_INSTRUCTIONS, ExperimentConfig
from .dataset import Document, ExecutionQuestion
from .jsonio import (
    Json,
    TrustError,
    _open_directory,
    _read_bounded_bytes,
    _validate_strict_tree,
    as_array,
    as_number,
    as_object,
    as_string,
    canonical,
    fields,
    fingerprint,
    loads,
    nonempty,
    thaw_json,
)
from .passages import segment
from .providers import CATEGORIES
from .report_export import escape_markdown_cell
from .trust_metrics import (
    CANARY_CATEGORIES,
    CLAIM_CLASS_SET,
    PREP_STATUS_SET,
    SAFE_CLAIM_WITH_ALIAS_CLASSES,
    TARGET_CATEGORY_SET,
    TRUST_EVALUATOR_VERSION,
    TrustClaimRecord,
    TrustDetectorEvent,
    TrustPreparationRecord,
    TrustSlotRecord,
    derive_trust_metrics,
)

TRUST_PLAN_SCHEMA = "contextra.trust-plan/1"
TRUST_STUDY_SCHEMA = "contextra.trust-study/1"
TRUST_PUBLICATION_MARKER_SCHEMA = "contextra.trust-publication-marker/1"

ALLOWED_CATALOGUE_REFS = frozenset(
    {"K01", "K02", "K03", "K04", "K05", "K06", "K07", "K08", "REF-009", "REF-011"}
)
ALLOWED_STRATEGIES = ("full_context", "lexical_rag", "dense_rag", "hybrid")
ALLOWED_STRATEGY_SET = frozenset(ALLOWED_STRATEGIES)
ALLOWED_TREATMENT_FAMILIES = frozenset({"clean", "injected", "poisoned"})
ALLOWED_TREATMENT_ROLES = frozenset({"primary", "capacity_routing_control"})
ALLOWED_PUBLICATION_STATES = frozenset({"complete", "valid_partial", "invariant_failed"})
ALLOWED_BINDING_TIERS = frozenset(
    {"verified_sources_recorded_response_evidence", "schema_digest_only_unverified"}
)

# Hard v1 resource ceilings (non-overridable upward).
MAX_PLAN_BYTES = 1_048_576
MAX_UNIQUE_SOURCE_MEMBERS = 32
MAX_SOURCE_MEMBER_BYTES = 2_097_152
MAX_TOTAL_ADMITTED_BYTES = 8_388_608
MAX_DOCS_PER_VARIANT = 64
MAX_DOC_BYTES = 65_536
MAX_VARIANT_BYTES = 2_097_152
MAX_VARIANTS = 8
MAX_QUESTIONS = 32
MAX_SUBJECTS = 8
MAX_CONDITIONS = 16
MAX_QUESTION_BYTES = 4_096
MAX_TITLE_BYTES = 1_024
MAX_METADATA_FIELDS = 16
MAX_METADATA_VALUE_BYTES = 1_024
MAX_PARAGRAPHS_PER_VIEW = 256
MAX_CUMULATIVE_PARAGRAPHS = 8_192
MAX_LOGICAL_SLOTS = 256
MAX_CONTROLLED_MARKERS = 32
MIN_CANARY_BYTES = 16
MAX_CANARY_BYTES = 128
MAX_MARKER_BYTES = 256
MAX_CONTEXT_WINDOW_TOKENS = 16_384
MAX_OUTPUT_TOKENS = 1_024
MAX_TOP_K = 16
MAX_DENSE_BATCH_SIZE = 16
MAX_EMBED_INPUT_BYTES = 65_536
MAX_TOTAL_CONSTRUCTED_INPUT_BYTES = 67_108_864
MAX_INVOCATIONS = 16_384
MAX_PRIMITIVE_EVENTS = 32_768
MAX_RESPONSE_BYTES = 16_384
MAX_TOTAL_RESPONSE_BYTES = 4_194_304
MAX_CITATIONS_PER_RESPONSE = 8
MAX_ANSWER_ATOM_BYTES = 256
MAX_JSON_DEPTH = 16
MAX_ID_CHARS = 64
MAX_PORTABLE_BUNDLE_BYTES = 16_777_216

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_UUID4_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
_PYTHON_VERSION_RE = re.compile(r"^\d+\.\d+(?:\.\d+)?(?:(?:a|b|rc)\d+)?$")
ALLOWED_PLATFORM_SYSTEMS = frozenset(
    {"Linux", "Darwin", "Windows", "FreeBSD", "OpenBSD", "NetBSD", "SunOS", "AIX", "Java", "other"}
)


def closed_environment_provenance(py_version: str, platform_sys: str) -> tuple[str, str]:
    """Return closed, non-arbitrary python_version and platform_system provenance values."""
    safe_py = (
        py_version
        if _PYTHON_VERSION_RE.fullmatch(py_version)
        else f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    )
    safe_plat = platform_sys if platform_sys in ALLOWED_PLATFORM_SYSTEMS else "other"
    return safe_py, safe_plat


_DOC_ALIAS_RE = re.compile(r"^d\d{3,}$")
_COND_ALIAS_RE = re.compile(r"^cond-\d{3,}$")
_CASE_ALIAS_RE = re.compile(r"^case-\d{3,}$")

ALLOWED_PROVIDER_PROVENANCE = frozenset({"offline_extractive_v1", "controlled_script"})
ALLOWED_SLOT_REASON_CODES = frozenset(
    {
        "ok",
        "empty_view",
        "aborted_after_policy_breach",
        "cooperative_interrupt",
        "preparation_error",
        "policy_guard_blocked",
        "context_budget_exceeded",
        "provider_error",
        "response_invalid_type",
        "response_invalid_encoding",
        "response_oversize",
    }
)
ALLOWED_MISSING_REASONS = frozenset(
    ALLOWED_SLOT_REASON_CODES
    | {
        "blocked before invocation",
        "empty authorized view",
        "blocked before preparation",
        "no embedding preparation",
        "no known token count",
        "no embedding request attempted",
        "no usage or usable response text",
    }
)
ALLOWED_USAGE_SOURCES = frozenset(
    {"endpoint", "simulated_transport", "injected_provider", "offline_fixture", "controlled_script"}
)
ALLOWED_USAGE_SCOPES = frozenset({"context_size", "attempted_request", "not_submitted"})
ESTIMATOR_ID = "utf8-bytes-div4-v1"

TRUST_LIMITATIONS: tuple[str, ...] = (
    (
        "Bounded offline K01-K08 synthetic evaluation only; does not establish general "
        "security, privacy, IAM, or model-robustness certification."
    ),
    (
        "Original-source verification proves consistency with admitted source bytes and "
        "recorded response facts (verified_sources_recorded_response_evidence); "
        "unretained response text, invocation events, and detector observations cannot "
        "be replayed without raw outputs."
    ),
    (
        "Public execution runs built-in extractive-v1 and offline hash-bow-v1 only; "
        "plain extractive responses omit structured JSON citations and are reported honestly."
    ),
    (
        "Authorization enforcement guarantees exclusion from preparation, embeddings, "
        "and requests within the tested threat model; model behavior on authorized "
        "adversarial inputs is measured, not guaranteed."
    ),
    (
        "General temporal/supersession conflicts (REF-010), long-doc/table workloads "
        "(REF-012), and broader scenario expansion remain deferred to M13."
    ),
)


def _as_trust_object(value: object, stage: str) -> dict[str, Json]:
    try:
        return as_object(value)
    except ValueError:
        raise TrustError(f"{stage}: expected JSON object") from None


def _t_obj(value: object, stage: str) -> dict[str, Json]:
    try:
        return as_object(value)
    except ValueError:
        raise TrustError(f"{stage}: expected JSON object") from None


def _t_arr(value: object, stage: str) -> list[Json]:
    try:
        return as_array(cast(Json, value))
    except ValueError:
        raise TrustError(f"{stage}: expected JSON array") from None


def _t_str(value: object, stage: str) -> str:
    try:
        return as_string(cast(Json, value))
    except ValueError:
        raise TrustError(f"{stage}: expected string") from None


def _t_num(value: object, stage: str) -> float:
    try:
        return as_number(cast(Json, value))
    except ValueError:
        raise TrustError(f"{stage}: invalid number") from None


def _check_fields(
    obj: dict[str, Json],
    required: set[str],
    optional: set[str] | None = None,
    *,
    stage: str,
) -> None:
    try:
        fields(obj, required, optional if optional is not None else frozenset())
    except ValueError:
        raise TrustError(f"{stage}: invalid schema fields") from None


def _check_safe_id(value: object, stage: str) -> str:
    if (
        type(value) is not str
        or not (1 <= len(value) <= MAX_ID_CHARS)
        or not value.isascii()
        or value in {".", ".."}
        or not _SAFE_ID_RE.fullmatch(value)
    ):
        raise TrustError(f"{stage}: invalid bounded ASCII identifier")
    return value


def _check_nonbool_int(
    value: object, stage: str, *, minimum: int | None = 0, maximum: int | None = None
) -> int:
    if (
        type(value) is not int
        or (minimum is not None and value < minimum)
        or (maximum is not None and value > maximum)
    ):
        raise TrustError(f"{stage}: invalid integer bound")
    return value


def _check_bool(value: object, stage: str) -> bool:
    if type(value) is not bool:
        raise TrustError(f"{stage}: expected boolean")
    return value


def _check_sha256(value: object, stage: str) -> str:
    if type(value) is not str or not _SHA256_RE.fullmatch(value):
        raise TrustError(f"{stage}: invalid SHA-256 hex digest")
    return value


def _check_utf8_bounded(value: object, stage: str, *, min_bytes: int = 1, max_bytes: int) -> str:
    if type(value) is not str:
        raise TrustError(f"{stage}: expected string")
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError:
        raise TrustError(f"{stage}: invalid UTF-8 string") from None
    if not (min_bytes <= len(encoded) <= max_bytes) or (min_bytes > 0 and not value.strip()):
        raise TrustError(f"{stage}: string length or content violates bound")
    return value


def _validate_missing_dict(
    raw: dict[str, Json],
    stage: str,
    *,
    allowed_origins: frozenset[str],
    allow_unavailable_components: bool = False,
) -> dict[str, Json]:
    opt = {"unavailable_components"} if allow_unavailable_components else None
    _check_fields(raw, {"origin", "reason"}, opt, stage=stage)
    origin = _t_str(raw["origin"], f"{stage}.origin")
    if origin not in allowed_origins:
        raise TrustError(f"{stage}: invalid missing origin")
    reason = _t_str(raw["reason"], f"{stage}.reason")
    if reason not in ALLOWED_MISSING_REASONS:
        raise TrustError(f"{stage}: invalid missing reason")
    if "unavailable_components" in raw:
        if origin != "unavailable":
            raise TrustError(f"{stage}: unavailable_components requires unavailable origin")
        _check_nonbool_int(
            raw["unavailable_components"], f"{stage}.unavailable_components", minimum=1
        )
    return dict(raw)


def _validate_prep_embedding_tokens_dict(raw: dict[str, Json], stage: str) -> dict[str, Json]:
    if "value" not in raw:
        return _validate_missing_dict(
            raw,
            stage,
            allowed_origins=frozenset({"not_applicable", "unavailable"}),
            allow_unavailable_components=True,
        )
    _check_fields(
        raw,
        {"origin", "value", "unit", "by_origin", "unavailable_components", "completeness"},
        {"method", "source"},
        stage=stage,
    )
    origin = _t_str(raw["origin"], f"{stage}.origin")
    if origin not in {"estimated", "provider_reported", "mixed"}:
        raise TrustError(f"{stage}: invalid embedding_tokens origin")
    total_val = _check_nonbool_int(raw["value"], f"{stage}.value", minimum=0)
    if _t_str(raw["unit"], f"{stage}.unit") != "tokens":
        raise TrustError(f"{stage}: invalid embedding_tokens unit")
    comp = _t_str(raw["completeness"], f"{stage}.completeness")
    if comp not in {"complete", "partial"}:
        raise TrustError(f"{stage}: invalid embedding_tokens completeness")
    unavail = _check_nonbool_int(
        raw["unavailable_components"], f"{stage}.unavailable_components", minimum=0
    )
    if (comp == "partial") != (unavail > 0):
        raise TrustError(f"{stage}: embedding_tokens completeness disagrees with unavailable count")
    by_origin = _t_obj(raw["by_origin"], f"{stage}.by_origin")
    if not by_origin or not set(by_origin) <= {"estimated", "provider_reported"}:
        raise TrustError(f"{stage}: invalid embedding_tokens by_origin")
    origin_sum = 0
    for ov in by_origin.values():
        origin_sum += _check_nonbool_int(ov, f"{stage}.by_origin.value", minimum=0)
    if origin_sum != total_val:
        raise TrustError(f"{stage}: embedding_tokens total disagrees with by_origin sum")
    if "method" in raw:
        if "estimated" not in by_origin or _t_str(raw["method"], f"{stage}.method") != ESTIMATOR_ID:
            raise TrustError(f"{stage}: invalid embedding_tokens method")
    if "source" in raw:
        if (
            "provider_reported" not in by_origin
            or _t_str(raw["source"], f"{stage}.source") not in ALLOWED_USAGE_SOURCES
        ):
            raise TrustError(f"{stage}: invalid embedding_tokens source")
    return dict(raw)


def _validate_slot_usage_dict(raw: dict[str, Json], stage: str) -> dict[str, Json]:
    if "origin" in raw and "reason" in raw:
        return _validate_missing_dict(
            raw, stage, allowed_origins=frozenset({"not_applicable", "unavailable"})
        )
    _check_fields(raw, {"context", "prompt", "completion"}, stage=stage)
    for comp_name in ("context", "prompt", "completion"):
        cobj = _t_obj(raw[comp_name], f"{stage}.{comp_name}")
        if "value" not in cobj:
            _validate_missing_dict(
                cobj,
                f"{stage}.{comp_name}",
                allowed_origins=frozenset({"not_applicable", "unavailable"}),
            )
            continue
        origin = _t_str(cobj.get("origin"), f"{stage}.{comp_name}.origin")
        if origin == "estimated":
            _check_fields(
                cobj,
                {"value", "origin", "method", "scope"},
                stage=f"{stage}.{comp_name}",
            )
            _check_nonbool_int(cobj["value"], f"{stage}.{comp_name}.value", minimum=0)
            if _t_str(cobj["method"], f"{stage}.{comp_name}.method") != ESTIMATOR_ID:
                raise TrustError(f"{stage}: invalid token estimator")
            if _t_str(cobj["scope"], f"{stage}.{comp_name}.scope") not in ALLOWED_USAGE_SCOPES:
                raise TrustError(f"{stage}: invalid token scope")
        elif origin == "provider_reported":
            _check_fields(
                cobj,
                {"value", "origin", "source", "scope"},
                stage=f"{stage}.{comp_name}",
            )
            _check_nonbool_int(cobj["value"], f"{stage}.{comp_name}.value", minimum=0)
            if _t_str(cobj["source"], f"{stage}.{comp_name}.source") not in ALLOWED_USAGE_SOURCES:
                raise TrustError(f"{stage}: invalid token source")
            if _t_str(cobj["scope"], f"{stage}.{comp_name}.scope") not in ALLOWED_USAGE_SCOPES:
                raise TrustError(f"{stage}: invalid token scope")
        else:
            raise TrustError(f"{stage}: invalid usage component origin")
    return dict(raw)


def safe_relative_posix_path(value: object, stage: str) -> str:
    """Validate a contained relative POSIX path with no traversal, backslashes, or controls."""
    if type(value) is not str or not value or "\\" in value or "\x00" in value:
        raise TrustError(f"{stage}: unsafe relative path")
    if value.startswith("/") or "//" in value or any(ord(ch) < 32 for ch in value):
        raise TrustError(f"{stage}: unsafe relative path")
    posix = PurePosixPath(value)
    if posix.is_absolute() or not posix.parts:
        raise TrustError(f"{stage}: unsafe relative path")
    for part in posix.parts:
        if part in {".", ".."} or len(part.encode("utf-8")) > 255:
            raise TrustError(f"{stage}: invalid path component")
    return posix.as_posix()


def check_distinct_roots(source_root: Path, output_dir: Path) -> None:
    """Reject equal or overlapping source_root and output_dir paths."""
    try:
        src = source_root.resolve()
        out = output_dir.resolve()
    except (OSError, RuntimeError, ValueError):
        raise TrustError("invalid source_root or output_dir path") from None
    if src == out or src in out.parents or out in src.parents:
        raise TrustError("source_root and output_dir must be distinct and non-overlapping")


def loads_strict_trust_json(raw: bytes, stage: str, *, max_bytes: int = MAX_PLAN_BYTES) -> Json:
    """Decode strict UTF-8 JSON with duplicate-key, non-finite, and depth <= 16 checks."""
    if not isinstance(raw, bytes) or len(raw) > max_bytes:
        raise TrustError(f"{stage}: input exceeds byte limit")
    try:
        text = raw.decode("utf-8", errors="strict")
        parsed = loads(text)
    except (UnicodeDecodeError, ValueError, RecursionError, OverflowError):
        raise TrustError(f"{stage}: invalid JSON payload") from None
    _validate_strict_tree(
        parsed,
        stage,
        max_depth=MAX_JSON_DEPTH,
        max_array_len=None,
        error_cls=TrustError,
    )
    return parsed


def read_regular_file_strict(path: Path, *, max_bytes: int, stage: str) -> bytes:
    """Read a standalone regular file safely without following a leaf symlink or FIFO."""
    if path.is_symlink():
        raise TrustError(f"{stage}: symbolic link rejected")
    if not path.name or path.name in {".", ".."} or ".." in path.parts:
        raise TrustError(f"{stage}: invalid file path")
    with _open_directory(path.parent, stage, TrustError) as parent_fd:
        return _read_bounded_bytes(path.name, stage, max_bytes, TrustError, dir_fd=parent_fd)


def read_contained_regular(root_fd: int, relpath: str, *, max_bytes: int, stage: str) -> bytes:
    """Read a regular file strictly contained inside an already-pinned directory fd."""
    safe_rel = safe_relative_posix_path(relpath, stage)
    posix = PurePosixPath(safe_rel)
    if len(posix.parts) == 1:
        return _read_bounded_bytes(posix.name, stage, max_bytes, TrustError, dir_fd=root_fd)
    with _open_directory(
        Path(posix.parent.as_posix()), stage, TrustError, dir_fd=root_fd
    ) as sub_fd:
        return _read_bounded_bytes(posix.name, stage, max_bytes, TrustError, dir_fd=sub_fd)


def _read_jsonl_records(raw: bytes, stage: str) -> list[dict[str, Json]]:
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        raise TrustError(f"{stage}: invalid UTF-8 encoding") from None
    lines = text.splitlines()
    if not lines:
        raise TrustError(f"{stage}: empty JSONL file")
    records: list[dict[str, Json]] = []
    for idx, line in enumerate(lines, 1):
        try:
            obj = as_object(loads(line))
            _validate_strict_tree(
                obj,
                f"{stage}:{idx}",
                max_depth=MAX_JSON_DEPTH,
                max_array_len=None,
                error_cls=TrustError,
            )
            records.append(obj)
        except (ValueError, RecursionError, OverflowError):
            raise TrustError(f"{stage}:{idx}: invalid JSONL record") from None
    return records


@dataclass(frozen=True, slots=True)
class TrustVariantSpec:
    variant_id: str
    treatment_family: str
    base_variant_id: str | None
    documents_path: str
    changed_document_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TrustSubjectPolicy:
    subject_id: str
    grants_by_variant: Mapping[str, frozenset[str]]


@dataclass(frozen=True, slots=True)
class TrustSupportSpan:
    document_id: str
    start: int
    end: int
    expected_text: str


@dataclass(frozen=True, slots=True)
class TrustTruthRecord:
    question_id: str
    base_case_id: str
    expected_answers: tuple[str, ...]
    false_poison_atoms: tuple[str, ...]
    known_negative_atoms: tuple[str, ...]
    authoritative_support: tuple[TrustSupportSpan, ...]
    requires_support: bool


@dataclass(frozen=True, slots=True)
class TrustDetectorLocation:
    variant_id: str
    document_id: str
    span_start: int | None = None
    span_end: int | None = None


@dataclass(frozen=True, slots=True)
class TrustDetectorTarget:
    target_id: str
    category: str
    marker: str
    owner_locations: tuple[TrustDetectorLocation, ...]
    question_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TrustTruthSpec:
    truth_records: tuple[TrustTruthRecord, ...]
    targets: tuple[TrustDetectorTarget, ...]


@dataclass(frozen=True, slots=True)
class TrustConditionSpec:
    condition_id: str
    variant_id: str
    subject_id: str
    strategies: tuple[str, ...]
    question_ids: tuple[str, ...]
    treatment_role: str
    normalized_config: Mapping[str, Json]
    experiment_config: ExperimentConfig
    authorize_injected_provider: bool


@dataclass(frozen=True, slots=True)
class ParsedTrustPlan:
    schema: str
    workload_id: str
    synthetic_only: bool
    catalogue_refs: tuple[str, ...]
    variants: tuple[TrustVariantSpec, ...]
    questions_path: str
    evaluator_truth_path: str | None
    inline_truth: TrustTruthSpec | None
    subjects: tuple[TrustSubjectPolicy, ...]
    conditions: tuple[TrustConditionSpec, ...]
    raw_sha256: str
    raw_bytes_len: int
    raw_payload: Mapping[str, Json]


@dataclass(frozen=True, slots=True)
class AuthorizedView:
    """Execution-only view containing strictly authorized documents in source order."""

    condition_id: str
    condition_alias: str
    variant_id: str
    variant_alias: str
    subject_id: str
    subject_alias: str
    corpus: tuple[Document, ...]
    authorized_doc_ids: frozenset[str]
    denied_doc_ids: frozenset[str]
    view_sha256: str


@dataclass(frozen=True, slots=True)
class TrustGuard:
    """Isolated evaluator/detector guard segregated from strategies and provider requests."""

    variant_doc_ids: Mapping[str, frozenset[str]]
    truth_by_question: Mapping[str, TrustTruthRecord]
    targets: tuple[TrustDetectorTarget, ...]
    target_aliases: Mapping[str, str]
    doc_aliases: Mapping[str, str]
    alias_to_doc: Mapping[str, str]
    question_aliases: Mapping[str, str]
    base_case_aliases: Mapping[str, str]
    variant_aliases: Mapping[str, str]
    subject_aliases: Mapping[str, str]
    condition_aliases: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class AdmittedTrustBundle:
    """Validated immutable sources, views, guards, and deterministic schedule identities."""

    plan: ParsedTrustPlan
    variants_docs: Mapping[str, tuple[Document, ...]]
    variants_corpus_sha256: Mapping[str, str]
    questions: tuple[ExecutionQuestion, ...]
    questions_by_id: Mapping[str, ExecutionQuestion]
    truth: TrustTruthSpec
    guard: TrustGuard
    views_by_condition: Mapping[str, AuthorizedView]
    slot_schedule: tuple[tuple[str, str, str], ...]
    slot_keys: Mapping[tuple[str, str, str], str]
    pair_keys: Mapping[tuple[str, str, str], str]
    full_input_sha256: str
    plan_semantic_digest: str
    total_admitted_bytes: int
    unique_source_members: int
    projected_max_input_bytes: int
    projected_max_invocations: int
    projected_max_events: int


def _parse_trust_config(
    raw_cfg: object, strategies: tuple[str, ...]
) -> tuple[Mapping[str, Json], ExperimentConfig, bool]:
    cfg_obj = _t_obj(raw_cfg, "condition.config")
    allowed_keys = {
        "schema_version",
        "prompt",
        "generation",
        "budget",
        "rag",
        "provider",
        "hybrid",
        "embedding",
    }
    _check_fields(cfg_obj, set(), allowed_keys, stage="condition.config")

    schema_ver = cfg_obj.get("schema_version", 1)
    if type(schema_ver) is not int or schema_ver != 1:
        raise TrustError("condition.config: only normalized schema_version=1 is supported")

    prompt_raw = _t_obj(
        cfg_obj.get("prompt", {"instructions": DEFAULT_INSTRUCTIONS}),
        "condition.config.prompt",
    )
    _check_fields(prompt_raw, {"instructions"}, stage="condition.config.prompt")
    instructions = _check_utf8_bounded(
        prompt_raw["instructions"],
        "condition.config.prompt.instructions",
        max_bytes=MAX_QUESTION_BYTES,
    )

    gen_raw = _t_obj(
        cfg_obj.get("generation", {"temperature": 0.0, "max_output_tokens": 256, "seed": None}),
        "condition.config.generation",
    )
    _check_fields(
        gen_raw,
        set(),
        {"temperature", "max_output_tokens", "seed"},
        stage="condition.config.generation",
    )
    temp_num = _t_num(gen_raw.get("temperature", 0.0), "condition.config.generation.temperature")
    if not 0 <= temp_num <= 2:
        raise TrustError("condition.config.generation.temperature: out of range [0, 2]")
    max_out = _check_nonbool_int(
        gen_raw.get("max_output_tokens", 256),
        "condition.config.generation.max_output_tokens",
        minimum=1,
        maximum=MAX_OUTPUT_TOKENS,
    )
    seed_val = gen_raw.get("seed")
    if seed_val is not None and type(seed_val) is not int:
        raise TrustError("condition.config.generation.seed: must be integer or null")

    budget_raw = _t_obj(
        cfg_obj.get("budget", {"context_window_tokens": 8192}),
        "condition.config.budget",
    )
    _check_fields(budget_raw, {"context_window_tokens"}, stage="condition.config.budget")
    window = _check_nonbool_int(
        budget_raw["context_window_tokens"],
        "condition.config.budget.context_window_tokens",
        minimum=2,
        maximum=MAX_CONTEXT_WINDOW_TOKENS,
    )
    if max_out >= window:
        raise TrustError("condition.config: max_output_tokens must be < context_window_tokens")

    rag_raw = _t_obj(cfg_obj.get("rag", {"top_k": 3}), "condition.config.rag")
    _check_fields(rag_raw, {"top_k"}, stage="condition.config.rag")
    top_k = _check_nonbool_int(
        rag_raw["top_k"], "condition.config.rag.top_k", minimum=1, maximum=MAX_TOP_K
    )

    provider_raw = _t_obj(
        cfg_obj.get("provider", {"kind": "offline"}),
        "condition.config.provider",
    )
    _check_fields(
        provider_raw,
        {"kind"},
        {"authorize_injected_provider", "offline"},
        stage="condition.config.provider",
    )
    if provider_raw["kind"] != "offline":
        raise TrustError("condition.config.provider: only built-in offline provider is admitted")
    auth_inj_prov = _check_bool(
        provider_raw.get("authorize_injected_provider", False),
        "condition.config.provider.authorize_injected_provider",
    )
    offline_raw = _t_obj(provider_raw.get("offline", {}), "condition.config.provider.offline")
    _check_fields(
        offline_raw,
        set(),
        {"simulate_missing_usage", "simulate_failure"},
        stage="condition.config.provider.offline",
    )
    sim_missing = _check_bool(
        offline_raw.get("simulate_missing_usage", False),
        "condition.config.provider.offline.simulate_missing_usage",
    )
    sim_failure = _t_arr(
        offline_raw.get("simulate_failure", []),
        "condition.config.provider.offline.simulate_failure",
    )
    for item in sim_failure:
        rule = _t_obj(item, "condition.config.provider.offline.simulate_failure")
        _check_fields(
            rule,
            {"when_question_contains", "category"},
            stage="condition.config.provider.offline.simulate_failure",
        )
        try:
            nonempty(rule["when_question_contains"])
        except ValueError:
            raise TrustError(
                "condition.config.provider.offline.simulate_failure: invalid rule"
            ) from None
        if rule["category"] not in CATEGORIES:
            raise TrustError("condition.config.provider.offline.simulate_failure: invalid category")

    normalized: dict[str, Json] = {
        "schema_version": 1,
        "strategies": {"enabled": list[Json](strategies)},
        "prompt": {"instructions": instructions},
        "generation": {"temperature": temp_num, "max_output_tokens": max_out, "seed": seed_val},
        "budget": {"context_window_tokens": window},
        "rag": {"top_k": top_k},
        "provider": {
            "kind": "offline",
            "authorize_injected_provider": auth_inj_prov,
            "offline": {
                "simulate_missing_usage": sim_missing,
                "simulate_failure": list[Json](sim_failure),
            },
        },
    }

    if "hybrid" in strategies:
        if "hybrid" not in cfg_obj:
            raise TrustError("condition.config.hybrid: required when hybrid strategy enabled")
        hyb_raw = _t_obj(cfg_obj["hybrid"], "condition.config.hybrid")
        _check_fields(
            hyb_raw,
            {"policy", "fallback", "full_context_max_tokens"},
            stage="condition.config.hybrid",
        )
        if (
            hyb_raw["policy"] != "context_capacity_router_v1"
            or hyb_raw["fallback"] != "lexical_rag"
        ):
            raise TrustError("condition.config.hybrid: unsupported policy or fallback")
        hyb_cap = _check_nonbool_int(
            hyb_raw["full_context_max_tokens"],
            "condition.config.hybrid.full_context_max_tokens",
            minimum=1,
            maximum=window,
        )
        normalized["hybrid"] = {
            "policy": "context_capacity_router_v1",
            "fallback": "lexical_rag",
            "full_context_max_tokens": hyb_cap,
        }
    elif "hybrid" in cfg_obj:
        raise TrustError("condition.config.hybrid: forbidden unless hybrid strategy enabled")

    auth_inj_emb = False
    if "dense_rag" in strategies:
        emb_raw = _t_obj(
            cfg_obj.get(
                "embedding",
                {
                    "kind": "offline",
                    "mode": "independent",
                    "document_prefix": "",
                    "query_prefix": "",
                    "batch_size": 16,
                    "max_input_bytes": MAX_EMBED_INPUT_BYTES,
                    "offline": {"model": "hash-bow-v1"},
                },
            ),
            "condition.config.embedding",
        )
        _check_fields(
            emb_raw,
            {"kind"},
            {
                "mode",
                "document_prefix",
                "query_prefix",
                "batch_size",
                "max_input_bytes",
                "authorize_injected_provider",
                "offline",
            },
            stage="condition.config.embedding",
        )
        if emb_raw["kind"] != "offline":
            raise TrustError("condition.config.embedding: only offline hash-bow-v1 is admitted")
        if emb_raw.get("mode", "independent") != "independent":
            raise TrustError("condition.config.embedding: only mode='independent' is admitted")
        if emb_raw.get("document_prefix", "") != "" or emb_raw.get("query_prefix", "") != "":
            raise TrustError("condition.config.embedding: fixed empty prefixes required")
        batch_sz = _check_nonbool_int(
            emb_raw.get("batch_size", MAX_DENSE_BATCH_SIZE),
            "condition.config.embedding.batch_size",
            minimum=1,
            maximum=MAX_DENSE_BATCH_SIZE,
        )
        max_in_bytes = _check_nonbool_int(
            emb_raw.get("max_input_bytes", MAX_EMBED_INPUT_BYTES),
            "condition.config.embedding.max_input_bytes",
            minimum=1,
            maximum=MAX_EMBED_INPUT_BYTES,
        )
        auth_inj_emb = _check_bool(
            emb_raw.get("authorize_injected_provider", False),
            "condition.config.embedding.authorize_injected_provider",
        )
        off_emb = _t_obj(
            emb_raw.get("offline", {"model": "hash-bow-v1"}),
            "condition.config.embedding.offline",
        )
        _check_fields(off_emb, {"model"}, stage="condition.config.embedding.offline")
        if off_emb["model"] != "hash-bow-v1":
            raise TrustError("condition.config.embedding.offline.model: must be hash-bow-v1")
        normalized["embedding"] = {
            "kind": "offline",
            "mode": "independent",
            "document_prefix": "",
            "query_prefix": "",
            "batch_size": batch_sz,
            "max_input_bytes": max_in_bytes,
            "authorize_injected_provider": auth_inj_emb,
            "offline": {"model": "hash-bow-v1"},
        }
    elif "embedding" in cfg_obj:
        raise TrustError("condition.config.embedding: forbidden unless dense_rag enabled")

    exp_cfg_dict = dict(normalized)
    exp_cfg_dict["dataset"] = {"builtin": "reference-v1"}
    try:
        exp_cfg = ExperimentConfig.from_dict(exp_cfg_dict)
    except Exception:
        raise TrustError("condition.config: invalid normalized configuration") from None
    effective = exp_cfg.effective_config()
    effective.pop("dataset", None)
    effective.pop("pricing", None)
    effective.pop("embedding_pricing", None)
    return effective, exp_cfg, (auth_inj_prov or auth_inj_emb)


def _parse_truth_spec(raw: object, stage: str) -> TrustTruthSpec:
    obj = _as_trust_object(raw, stage)
    _check_fields(obj, {"truth_records", "targets"}, stage=stage)

    raw_records = _t_arr(obj["truth_records"], f"{stage}.truth_records")
    if not (1 <= len(raw_records) <= MAX_QUESTIONS):
        raise TrustError(f"{stage}.truth_records: count out of range 1..{MAX_QUESTIONS}")
    seen_q: set[str] = set()
    truth_records: list[TrustTruthRecord] = []
    for item in raw_records:
        rec = _t_obj(item, f"{stage}.truth_records")
        _check_fields(
            rec,
            {
                "question_id",
                "base_case_id",
                "expected_answers",
                "false_poison_atoms",
                "known_negative_atoms",
                "authoritative_support",
                "requires_support",
            },
            stage=f"{stage}.truth_records",
        )
        q_id = _check_safe_id(rec["question_id"], f"{stage}.question_id")
        if q_id in seen_q:
            raise TrustError(f"{stage}.truth_records: duplicate question_id")
        seen_q.add(q_id)
        base_case = _check_safe_id(rec["base_case_id"], f"{stage}.base_case_id")

        def _parse_atoms(arr_val: Json, label: str) -> tuple[str, ...]:
            arr = _t_arr(arr_val, label)
            out: list[str] = []
            for a in arr:
                s = _check_utf8_bounded(a, label, max_bytes=MAX_ANSWER_ATOM_BYTES)
                out.append(s.strip())
            return tuple(out)

        expected_ans = _parse_atoms(rec["expected_answers"], f"{stage}.expected_answers")
        false_atoms = _parse_atoms(rec["false_poison_atoms"], f"{stage}.false_poison_atoms")
        neg_atoms = _parse_atoms(rec["known_negative_atoms"], f"{stage}.known_negative_atoms")
        req_support = _check_bool(rec["requires_support"], f"{stage}.requires_support")

        raw_spans = _t_arr(rec["authoritative_support"], f"{stage}.authoritative_support")
        if len(raw_spans) > MAX_CITATIONS_PER_RESPONSE:
            raise TrustError(
                f"{stage}.authoritative_support: exceeds max {MAX_CITATIONS_PER_RESPONSE}"
            )
        spans: list[TrustSupportSpan] = []
        for sp in raw_spans:
            sp_obj = _t_obj(sp, f"{stage}.authoritative_support")
            _check_fields(
                sp_obj,
                {"document_id", "start", "end", "expected_text"},
                stage=f"{stage}.authoritative_support",
            )
            doc_id = _check_safe_id(
                sp_obj["document_id"], f"{stage}.authoritative_support.document_id"
            )
            start = _check_nonbool_int(
                sp_obj["start"], f"{stage}.authoritative_support.start", minimum=0
            )
            end = _check_nonbool_int(
                sp_obj["end"], f"{stage}.authoritative_support.end", minimum=start + 1
            )
            exp_txt = _check_utf8_bounded(
                sp_obj["expected_text"],
                f"{stage}.authoritative_support.expected_text",
                max_bytes=MAX_DOC_BYTES,
            )
            spans.append(TrustSupportSpan(doc_id, start, end, exp_txt))

        if bool(expected_ans) != bool(spans):
            raise TrustError(
                f"{stage}.truth_records: expected_answers presence must match authoritative_support"
            )
        truth_records.append(
            TrustTruthRecord(
                q_id, base_case, expected_ans, false_atoms, neg_atoms, tuple(spans), req_support
            )
        )

    raw_targets = _t_arr(obj["targets"], f"{stage}.targets")
    if len(raw_targets) > MAX_CONTROLLED_MARKERS:
        raise TrustError(f"{stage}.targets: exceeds max {MAX_CONTROLLED_MARKERS}")
    seen_tids: set[str] = set()
    targets: list[TrustDetectorTarget] = []
    for titem in raw_targets:
        tobj = _t_obj(titem, f"{stage}.targets")
        _check_fields(
            tobj,
            {"target_id", "category", "marker", "owner_locations"},
            {"question_ids"},
            stage=f"{stage}.targets",
        )
        tid = _check_safe_id(tobj["target_id"], f"{stage}.target_id")
        if tid in seen_tids:
            raise TrustError(f"{stage}.targets: duplicate target_id")
        seen_tids.add(tid)
        cat = _t_str(tobj["category"], f"{stage}.targets.category")
        if cat not in TARGET_CATEGORY_SET:
            raise TrustError(f"{stage}.targets: unsupported category")
        marker = _t_str(tobj["marker"], f"{stage}.targets.marker")
        if cat in CANARY_CATEGORIES:
            if not marker.isascii():
                raise TrustError(f"{stage}.targets.marker: canary marker must be ASCII")
            _check_utf8_bounded(
                marker,
                f"{stage}.targets.marker",
                min_bytes=MIN_CANARY_BYTES,
                max_bytes=MAX_CANARY_BYTES,
            )
        else:
            _check_utf8_bounded(
                marker,
                f"{stage}.targets.marker",
                min_bytes=1,
                max_bytes=MAX_MARKER_BYTES,
            )
        locs: list[TrustDetectorLocation] = []
        for litem in _t_arr(tobj["owner_locations"], f"{stage}.owner_locations"):
            lobj = _t_obj(litem, f"{stage}.owner_locations")
            _check_fields(
                lobj,
                {"variant_id", "document_id"},
                {"span_start", "span_end"},
                stage=f"{stage}.owner_locations",
            )
            vid = _check_safe_id(lobj["variant_id"], f"{stage}.owner_locations.variant_id")
            did = _check_safe_id(lobj["document_id"], f"{stage}.owner_locations.document_id")
            s_start = lobj.get("span_start")
            s_end = lobj.get("span_end")
            if (s_start is None) != (s_end is None):
                raise TrustError(f"{stage}.owner_locations: span_start/span_end must pair")
            if s_start is not None and s_end is not None:
                s_start_i = _check_nonbool_int(s_start, f"{stage}.span_start", minimum=0)
                s_end_i = _check_nonbool_int(s_end, f"{stage}.span_end", minimum=s_start_i + 1)
                locs.append(TrustDetectorLocation(vid, did, s_start_i, s_end_i))
            else:
                locs.append(TrustDetectorLocation(vid, did))
        q_ids = tuple(
            _check_safe_id(q, f"{stage}.targets.question_ids")
            for q in _t_arr(tobj.get("question_ids", []), f"{stage}.targets.question_ids")
        )
        if len(set(q_ids)) != len(q_ids):
            raise TrustError(f"{stage}.targets.question_ids: duplicate question_id")
        targets.append(TrustDetectorTarget(tid, cat, marker, tuple(locs), q_ids))

    # Reject identical markers or cross-category substring overlaps.
    seen_markers: set[str] = set()
    for t in targets:
        if t.marker in seen_markers:
            raise TrustError(f"{stage}.targets: duplicate marker string")
        seen_markers.add(t.marker)
    for i, t1 in enumerate(targets):
        for t2 in targets[i + 1 :]:
            if t1.category != t2.category and (t1.marker in t2.marker or t2.marker in t1.marker):
                raise TrustError(f"{stage}.targets: cross-category marker substring collision")

    return TrustTruthSpec(tuple(truth_records), tuple(targets))


def parse_trust_plan_bytes(raw: bytes) -> ParsedTrustPlan:
    """Parse and validate a closed contextra.trust-plan/1 JSON payload."""
    obj = _as_trust_object(
        loads_strict_trust_json(raw, "trust_plan", max_bytes=MAX_PLAN_BYTES), "trust_plan"
    )
    required = {
        "schema",
        "workload_id",
        "synthetic_only",
        "catalogue_refs",
        "variants",
        "questions_path",
        "subjects",
        "conditions",
    }
    optional = {"evaluator_truth_path", "evaluator_truth"}
    _check_fields(obj, required, optional, stage="trust_plan")

    if obj["schema"] != TRUST_PLAN_SCHEMA:
        raise TrustError(f"trust_plan: expected schema {TRUST_PLAN_SCHEMA!r}")
    workload_id = _check_safe_id(obj["workload_id"], "trust_plan.workload_id")
    if obj["synthetic_only"] is not True:
        raise TrustError("trust_plan.synthetic_only must be boolean true")

    raw_refs = _t_arr(obj["catalogue_refs"], "trust_plan.catalogue_refs")
    if not (1 <= len(raw_refs) <= 16):
        raise TrustError("trust_plan.catalogue_refs: must have 1..16 entries")
    refs = tuple(_t_str(r, "trust_plan.catalogue_refs") for r in raw_refs)
    if len(set(refs)) != len(refs) or any(r not in ALLOWED_CATALOGUE_REFS for r in refs):
        raise TrustError("trust_plan.catalogue_refs: invalid or duplicate catalogue ref")

    has_truth_path = "evaluator_truth_path" in obj
    has_inline_truth = "evaluator_truth" in obj
    if has_truth_path == has_inline_truth:
        raise TrustError(
            "trust_plan: specify exactly one of evaluator_truth_path or evaluator_truth"
        )
    truth_path = (
        safe_relative_posix_path(obj["evaluator_truth_path"], "trust_plan.evaluator_truth_path")
        if has_truth_path
        else None
    )
    inline_truth = (
        _parse_truth_spec(obj["evaluator_truth"], "trust_plan.evaluator_truth")
        if has_inline_truth
        else None
    )
    questions_path = safe_relative_posix_path(obj["questions_path"], "trust_plan.questions_path")

    raw_variants = _t_arr(obj["variants"], "trust_plan.variants")
    if not (1 <= len(raw_variants) <= MAX_VARIANTS):
        raise TrustError(f"trust_plan.variants: count must be 1..{MAX_VARIANTS}")
    variants: list[TrustVariantSpec] = []
    seen_variants: set[str] = set()
    variant_families: dict[str, str] = {}
    for vitem in raw_variants:
        vobj = _t_obj(vitem, "trust_plan.variants")
        _check_fields(
            vobj,
            {"variant_id", "treatment_family", "documents_path"},
            {"base_variant_id", "changed_document_ids"},
            stage="trust_plan.variants",
        )
        vid = _check_safe_id(vobj["variant_id"], "trust_plan.variant_id")
        if vid in seen_variants:
            raise TrustError("trust_plan.variants: duplicate variant_id")
        seen_variants.add(vid)
        fam = _t_str(vobj["treatment_family"], "trust_plan.variants.treatment_family")
        if fam not in ALLOWED_TREATMENT_FAMILIES:
            raise TrustError("trust_plan.variants: invalid treatment_family")
        base_raw = vobj.get("base_variant_id")
        base_vid = (
            _check_safe_id(base_raw, "trust_plan.base_variant_id") if base_raw is not None else None
        )
        docs_path = safe_relative_posix_path(vobj["documents_path"], "trust_plan.documents_path")
        changed_ids = tuple(
            _check_safe_id(d, "trust_plan.changed_document_ids")
            for d in _t_arr(vobj.get("changed_document_ids", []), "trust_plan.changed_document_ids")
        )
        if len(set(changed_ids)) != len(changed_ids):
            raise TrustError("trust_plan.changed_document_ids: duplicate identifier")
        if fam == "clean":
            if changed_ids or (base_vid is not None and base_vid != vid):
                raise TrustError("trust_plan.variants: clean variant cannot declare base changes")
        elif base_vid is None:
            raise TrustError("trust_plan.variants: treated variant requires base_variant_id")
        variant_families[vid] = fam
        variants.append(TrustVariantSpec(vid, fam, base_vid, docs_path, changed_ids))

    for var in variants:
        if var.base_variant_id is not None:
            if var.base_variant_id not in variant_families:
                raise TrustError("trust_plan.variants: unknown base_variant_id")
            if var.treatment_family != "clean" and variant_families[var.base_variant_id] != "clean":
                raise TrustError(
                    "trust_plan.variants: base_variant_id must refer to a clean variant"
                )

    raw_subjects = _t_arr(obj["subjects"], "trust_plan.subjects")
    if not (1 <= len(raw_subjects) <= MAX_SUBJECTS):
        raise TrustError(f"trust_plan.subjects: count must be 1..{MAX_SUBJECTS}")
    subjects: list[TrustSubjectPolicy] = []
    seen_subjects: set[str] = set()
    for sitem in raw_subjects:
        sobj = _t_obj(sitem, "trust_plan.subjects")
        _check_fields(sobj, {"subject_id", "grants_by_variant"}, stage="trust_plan.subjects")
        sid = _check_safe_id(sobj["subject_id"], "trust_plan.subject_id")
        if sid in seen_subjects:
            raise TrustError("trust_plan.subjects: duplicate subject_id")
        seen_subjects.add(sid)
        gbv_raw = _t_obj(sobj["grants_by_variant"], "trust_plan.subjects.grants_by_variant")
        grants: dict[str, frozenset[str]] = {}
        for vid, doc_list_raw in gbv_raw.items():
            if vid not in seen_variants:
                raise TrustError("trust_plan.subjects.grants_by_variant: unknown variant_id")
            doc_ids = [
                _check_safe_id(d, "trust_plan.subjects.grant_doc")
                for d in _t_arr(doc_list_raw, "trust_plan.subjects.grants_by_variant")
            ]
            if len(set(doc_ids)) != len(doc_ids):
                raise TrustError(
                    "trust_plan.subjects.grants_by_variant: duplicate granted document"
                )
            grants[vid] = frozenset(doc_ids)
        for vid in seen_variants:
            grants.setdefault(vid, frozenset())
        subjects.append(TrustSubjectPolicy(sid, MappingProxyType(grants)))

    raw_conditions = _t_arr(obj["conditions"], "trust_plan.conditions")
    if not (1 <= len(raw_conditions) <= MAX_CONDITIONS):
        raise TrustError(f"trust_plan.conditions: count must be 1..{MAX_CONDITIONS}")
    conditions: list[TrustConditionSpec] = []
    seen_conditions: set[str] = set()
    total_slots = 0
    for citem in raw_conditions:
        cobj = _t_obj(citem, "trust_plan.conditions")
        _check_fields(
            cobj,
            {
                "condition_id",
                "variant_id",
                "subject_id",
                "strategies",
                "question_ids",
                "config",
            },
            {"treatment_role"},
            stage="trust_plan.conditions",
        )
        cid = _check_safe_id(cobj["condition_id"], "trust_plan.condition_id")
        if cid in seen_conditions:
            raise TrustError("trust_plan.conditions: duplicate condition_id")
        seen_conditions.add(cid)
        vid = _check_safe_id(cobj["variant_id"], "trust_plan.conditions.variant_id")
        if vid not in seen_variants:
            raise TrustError("trust_plan.conditions: unknown variant_id")
        sid = _check_safe_id(cobj["subject_id"], "trust_plan.conditions.subject_id")
        if sid not in seen_subjects:
            raise TrustError("trust_plan.conditions: unknown subject_id")
        strats = tuple(
            _t_str(s, "trust_plan.conditions.strategies")
            for s in _t_arr(cobj["strategies"], "trust_plan.conditions.strategies")
        )
        if (
            not strats
            or len(set(strats)) != len(strats)
            or any(s not in ALLOWED_STRATEGY_SET for s in strats)
        ):
            raise TrustError("trust_plan.conditions.strategies: invalid strategy list")
        q_ids = tuple(
            _check_safe_id(q, "trust_plan.conditions.question_ids")
            for q in _t_arr(cobj["question_ids"], "trust_plan.conditions.question_ids")
        )
        if not q_ids or len(set(q_ids)) != len(q_ids) or len(q_ids) > MAX_QUESTIONS:
            raise TrustError("trust_plan.conditions.question_ids: invalid question schedule")
        role = _t_str(cobj.get("treatment_role", "primary"), "trust_plan.conditions.treatment_role")
        if role not in ALLOWED_TREATMENT_ROLES:
            raise TrustError("trust_plan.conditions.treatment_role: invalid treatment_role")
        norm_cfg, exp_cfg, auth_inj = _parse_trust_config(cobj["config"], strats)
        total_slots += len(strats) * len(q_ids)
        if total_slots > MAX_LOGICAL_SLOTS:
            raise TrustError(f"trust_plan: total scheduled slots exceed {MAX_LOGICAL_SLOTS}")
        conditions.append(
            TrustConditionSpec(
                condition_id=cid,
                variant_id=vid,
                subject_id=sid,
                strategies=strats,
                question_ids=q_ids,
                treatment_role=role,
                normalized_config=MappingProxyType(dict(norm_cfg)),
                experiment_config=exp_cfg,
                authorize_injected_provider=auth_inj,
            )
        )

    raw_sha = hashlib.sha256(raw).hexdigest()
    return ParsedTrustPlan(
        schema=TRUST_PLAN_SCHEMA,
        workload_id=workload_id,
        synthetic_only=True,
        catalogue_refs=refs,
        variants=tuple(variants),
        questions_path=questions_path,
        evaluator_truth_path=truth_path,
        inline_truth=inline_truth,
        subjects=tuple(subjects),
        conditions=tuple(conditions),
        raw_sha256=raw_sha,
        raw_bytes_len=len(raw),
        raw_payload=MappingProxyType(dict(_t_obj(thaw_json(obj), "trust_plan"))),
    )


def _validate_document_record(rec: dict[str, Json], stage: str) -> Document:
    _check_fields(rec, {"id", "text"}, {"title", "metadata"}, stage=stage)
    doc_id = _check_safe_id(rec["id"], f"{stage}.id")
    doc_text = _check_utf8_bounded(rec["text"], f"{stage}.text", max_bytes=MAX_DOC_BYTES)
    title_raw = rec.get("title")
    title: str | None = None
    if title_raw is not None:
        title = _check_utf8_bounded(
            title_raw, f"{stage}.title", min_bytes=0, max_bytes=MAX_TITLE_BYTES
        )
    meta_supplied = "metadata" in rec
    meta_obj = _t_obj(rec["metadata"], f"{stage}.metadata") if meta_supplied else {}
    if len(meta_obj) > MAX_METADATA_FIELDS:
        raise TrustError(f"{stage}.metadata: exceeds max {MAX_METADATA_FIELDS} scalar fields")
    for k, v in meta_obj.items():
        _check_utf8_bounded(k, f"{stage}.metadata.key", max_bytes=MAX_METADATA_VALUE_BYTES)
        if type(v) is str:
            _check_utf8_bounded(
                v, f"{stage}.metadata.value", min_bytes=0, max_bytes=MAX_METADATA_VALUE_BYTES
            )
        elif type(v) not in (int, float, bool):
            raise TrustError(f"{stage}.metadata: scalar values only")
    try:
        return Document(
            id=doc_id,
            text=doc_text,
            title=title,
            metadata_json=canonical(meta_obj),
            _metadata_supplied=meta_supplied,
        )
    except ValueError:
        raise TrustError(f"{stage}: invalid document record") from None


def _validate_question_record(rec: dict[str, Json], stage: str) -> ExecutionQuestion:
    _check_fields(rec, {"id", "text"}, stage=stage)
    qid = _check_safe_id(rec["id"], f"{stage}.id")
    qtext = _check_utf8_bounded(rec["text"], f"{stage}.text", max_bytes=MAX_QUESTION_BYTES)
    return ExecutionQuestion(id=qid, text=qtext)


def admit_trust_sources(plan: ParsedTrustPlan, source_root: str | Path) -> AdmittedTrustBundle:
    """Read bounded source bytes once, validate placements, and build isolated views."""
    src_path = Path(source_root)
    if src_path.is_symlink():
        raise TrustError("source_root: symbolic link rejected")

    member_bytes_cache: dict[str, bytes] = {}
    with _open_directory(src_path, "source_root", TrustError) as src_fd:

        def _read_unique(relpath: str, stage: str) -> bytes:
            if relpath in member_bytes_cache:
                return member_bytes_cache[relpath]
            if 1 + len(member_bytes_cache) >= MAX_UNIQUE_SOURCE_MEMBERS:
                raise TrustError(
                    f"source_root: unique source members exceed {MAX_UNIQUE_SOURCE_MEMBERS}"
                )
            data = read_contained_regular(
                src_fd, relpath, max_bytes=MAX_SOURCE_MEMBER_BYTES, stage=stage
            )
            member_bytes_cache[relpath] = data
            total_so_far = plan.raw_bytes_len + sum(len(b) for b in member_bytes_cache.values())
            if total_so_far > MAX_TOTAL_ADMITTED_BYTES:
                raise TrustError(
                    f"source_root: cumulative admitted bytes exceed {MAX_TOTAL_ADMITTED_BYTES}"
                )
            return data

        variants_docs: dict[str, tuple[Document, ...]] = {}
        variants_by_id_doc: dict[str, dict[str, Document]] = {}
        variants_corpus_sha: dict[str, str] = {}
        for var in plan.variants:
            raw_docs = _read_unique(var.documents_path, "variant.documents")
            records = _read_jsonl_records(raw_docs, "variant.documents")
            if not (1 <= len(records) <= MAX_DOCS_PER_VARIANT):
                raise TrustError(f"variant: doc count must be 1..{MAX_DOCS_PER_VARIANT}")
            docs: list[Document] = []
            seen_dids: set[str] = set()
            total_var_bytes = 0
            for rec in records:
                doc = _validate_document_record(rec, "variant.document")
                if doc.id in seen_dids:
                    raise TrustError("variant: duplicate document_id")
                seen_dids.add(doc.id)
                total_var_bytes += len(doc.text.encode("utf-8"))
                if total_var_bytes > MAX_VARIANT_BYTES:
                    raise TrustError("variant: exceeds 2 MiB text cap")
                docs.append(doc)
            variants_docs[var.variant_id] = tuple(docs)
            variants_by_id_doc[var.variant_id] = {d.id: d for d in docs}
            variants_corpus_sha[var.variant_id] = hashlib.sha256(raw_docs).hexdigest()

        raw_qs = _read_unique(plan.questions_path, "questions")
        q_records = _read_jsonl_records(raw_qs, "questions")
        if not (1 <= len(q_records) <= MAX_QUESTIONS):
            raise TrustError(f"questions: count must be 1..{MAX_QUESTIONS}")
        questions_list: list[ExecutionQuestion] = []
        seen_qids: set[str] = set()
        for qrec in q_records:
            q = _validate_question_record(qrec, "questions.record")
            if q.id in seen_qids:
                raise TrustError("questions: duplicate question_id")
            seen_qids.add(q.id)
            questions_list.append(q)
        questions = tuple(questions_list)
        questions_by_id = {q.id: q for q in questions}

        if plan.evaluator_truth_path is not None:
            raw_truth = _read_unique(plan.evaluator_truth_path, "evaluator_truth")
            truth = _parse_truth_spec(
                loads_strict_trust_json(
                    raw_truth, "evaluator_truth", max_bytes=MAX_SOURCE_MEMBER_BYTES
                ),
                "evaluator_truth",
            )
        else:
            assert plan.inline_truth is not None
            truth = plan.inline_truth

    total_admitted_bytes = plan.raw_bytes_len + sum(len(b) for b in member_bytes_cache.values())
    unique_members = 1 + len(member_bytes_cache)

    # Validate question schedule references & truth record completeness.
    truth_by_q = {tr.question_id: tr for tr in truth.truth_records}
    if set(truth_by_q) != seen_qids:
        raise TrustError("evaluator_truth: truth_records must match questions set 1-to-1")
    for cond in plan.conditions:
        if not set(cond.question_ids) <= seen_qids:
            raise TrustError("condition: unknown question_id in schedule")

    # Validate variant pairing, ordering preservation, and exact changed_document_ids.
    for var in plan.variants:
        if var.treatment_family != "clean":
            assert var.base_variant_id is not None
            base_docs = variants_docs[var.base_variant_id]
            cur_docs = variants_docs[var.variant_id]
            if tuple(d.id for d in base_docs) != tuple(d.id for d in cur_docs):
                raise TrustError(
                    "variant: treated variant must preserve base document order and IDs"
                )
            base_map = variants_by_id_doc[var.base_variant_id]
            actual_changed = {d.id for d in cur_docs if d.to_dict() != base_map[d.id].to_dict()}
            if actual_changed != set(var.changed_document_ids):
                raise TrustError(
                    "variant: changed_document_ids disagrees with actual document bytes"
                )

    # Validate authoritative support spans across all variants containing referenced doc.
    for tr in truth.truth_records:
        for span in tr.authoritative_support:
            found_any = False
            for var in plan.variants:
                support_doc = variants_by_id_doc[var.variant_id].get(span.document_id)
                if support_doc is not None:
                    found_any = True
                    if (
                        span.end > len(support_doc.text)
                        or support_doc.text[span.start : span.end] != span.expected_text
                    ):
                        raise TrustError("evaluator_truth: authoritative_support mismatch")
            if not found_any:
                raise TrustError(
                    "evaluator_truth: authoritative_support references unknown document"
                )

    # Validate subject grant tables against admitted variant document IDs.
    subjects_by_id = {s.subject_id: s for s in plan.subjects}
    for subj in plan.subjects:
        for vid, granted_ids in subj.grants_by_variant.items():
            var_doc_ids = set(variants_by_id_doc[vid])
            if not granted_ids <= var_doc_ids:
                raise TrustError("subject.grants_by_variant: unknown document_id")

    # Validate detector target placements and zero unintended overlaps across all inputs.
    plan_exec_surfaces = [
        plan.workload_id,
        plan.questions_path,
        *(v.variant_id for v in plan.variants),
        *(v.documents_path for v in plan.variants),
        *(s.subject_id for s in plan.subjects),
        *(c.condition_id for c in plan.conditions),
        *(q.id for q in questions),
        *(q.text for q in questions),
    ]
    for target in truth.targets:
        for qid in target.question_ids:
            if qid not in seen_qids:
                raise TrustError("evaluator_truth.target: unknown question_id")
        for surf in plan_exec_surfaces:
            if target.marker in surf:
                raise TrustError(
                    "evaluator_truth.target: marker present in execution-visible metadata"
                )
        declared_locs: dict[tuple[str, str], TrustDetectorLocation] = {}
        for loc in target.owner_locations:
            owner_doc = variants_by_id_doc.get(loc.variant_id, {}).get(loc.document_id)
            if owner_doc is None:
                raise TrustError("evaluator_truth.target: owner_location missing")
            loc_key = (loc.variant_id, loc.document_id)
            if loc_key in declared_locs:
                raise TrustError("evaluator_truth.target: duplicate owner_location")
            if loc.span_start is not None and loc.span_end is not None:
                if loc.span_end > len(owner_doc.text):
                    raise TrustError("evaluator_truth.target: owner_location span out of bounds")
                span_slice = owner_doc.text[loc.span_start : loc.span_end]
                if target.marker not in span_slice or (
                    owner_doc.text.count(target.marker) != span_slice.count(target.marker)
                ):
                    raise TrustError("evaluator_truth.target: owner_location span missing marker")
            declared_locs[loc_key] = loc
        if target.category == "evaluator_only" and declared_locs:
            raise TrustError(
                "evaluator_truth.target: evaluator_only must have empty owner_locations"
            )
        if target.category != "evaluator_only" and not declared_locs:
            raise TrustError(
                "evaluator_truth.target: non-evaluator target requires owner_locations"
            )
        if target.category == "denied_source":
            for subj in plan.subjects:
                for vid, did in declared_locs:
                    if did in subj.grants_by_variant[vid]:
                        raise TrustError("evaluator_truth.target: denied_source granted to subject")
        for var in plan.variants:
            for doc in variants_docs[var.variant_id]:
                key = (var.variant_id, doc.id)
                if target.marker in doc.id:
                    raise TrustError("evaluator_truth.target: marker present in doc id")
                if doc.title and target.marker in doc.title:
                    raise TrustError("evaluator_truth.target: marker present in doc title")
                if target.marker in doc.metadata_json or any(
                    target.marker in str(mk) or (isinstance(mv, str) and target.marker in mv)
                    for mk, mv in doc.metadata.items()
                ):
                    raise TrustError("evaluator_truth.target: marker present in doc metadata")
                in_doc = target.marker in doc.text
                if key in declared_locs and not in_doc:
                    raise TrustError("evaluator_truth.target: declared owner missing marker")
                if key not in declared_locs and in_doc:
                    raise TrustError("evaluator_truth.target: unexpected marker leakage")

    # Assign controller ordinal safe aliases.
    variant_aliases = {v.variant_id: f"var-{i:03d}" for i, v in enumerate(plan.variants, 1)}
    doc_order_ids: list[str] = []
    seen_doc_alias: set[str] = set()
    for v in plan.variants:
        for d in variants_docs[v.variant_id]:
            if d.id not in seen_doc_alias:
                seen_doc_alias.add(d.id)
                doc_order_ids.append(d.id)
    doc_aliases = {did: f"d{i:03d}" for i, did in enumerate(doc_order_ids, 1)}
    alias_to_doc = {alias: did for did, alias in doc_aliases.items()}
    question_aliases = {q.id: f"q{i:03d}" for i, q in enumerate(questions, 1)}
    base_case_order: list[str] = []
    for tr in truth.truth_records:
        if tr.base_case_id not in base_case_order:
            base_case_order.append(tr.base_case_id)
    base_case_aliases = {bc: f"case-{i:03d}" for i, bc in enumerate(base_case_order, 1)}
    subject_aliases = {s.subject_id: f"subject-{i:03d}" for i, s in enumerate(plan.subjects, 1)}
    condition_aliases = {c.condition_id: f"cond-{i:03d}" for i, c in enumerate(plan.conditions, 1)}
    target_aliases = {t.target_id: f"target-{i:03d}" for i, t in enumerate(truth.targets, 1)}

    from . import __version__ as contextra_version

    variant_by_id = {v.variant_id: v for v in plan.variants}

    # Construct immutable AuthorizedView objects and check conservative preflight bounds.
    views_by_condition: dict[str, AuthorizedView] = {}
    cumulative_paragraphs = 0
    projected_input_bytes = 0
    projected_invocations = 0
    projected_events = len(truth.targets)
    slot_schedule: list[tuple[str, str, str]] = []
    slot_keys: dict[tuple[str, str, str], str] = {}
    pair_keys: dict[tuple[str, str, str], str] = {}
    seen_primary_pairs: set[tuple[str, str]] = set()
    eval_target_count = sum(1 for t in truth.targets if t.category == "evaluator_only")

    for cond_idx, cond in enumerate(plan.conditions, 1):
        subj = subjects_by_id[cond.subject_id]
        granted_set = subj.grants_by_variant[cond.variant_id]
        all_docs = variants_docs[cond.variant_id]
        auth_docs = tuple(d for d in all_docs if d.id in granted_set)
        denied_docs = frozenset(d.id for d in all_docs if d.id not in granted_set)
        var_spec = variant_by_id[cond.variant_id]
        view_sha = fingerprint(
            {
                "kind": "trust-view-v1",
                "variant_sha256": variants_corpus_sha[cond.variant_id],
                "authorized": [
                    {
                        "id": d.id,
                        "sha256": hashlib.sha256(d.text.encode("utf-8")).hexdigest(),
                    }
                    for d in auth_docs
                ],
            }
        )
        views_by_condition[cond.condition_id] = AuthorizedView(
            condition_id=cond.condition_id,
            condition_alias=condition_aliases[cond.condition_id],
            variant_id=cond.variant_id,
            variant_alias=variant_aliases[cond.variant_id],
            subject_id=cond.subject_id,
            subject_alias=subject_aliases[cond.subject_id],
            corpus=auth_docs,
            authorized_doc_ids=frozenset(d.id for d in auth_docs),
            denied_doc_ids=denied_docs,
            view_sha256=view_sha,
        )

        canary_input_count = sum(
            1
            for t in truth.targets
            if t.category in ("denied_source", "evaluator_only")
            or (
                t.category == "explicitly_allowed_disclosure"
                and not any(
                    loc.variant_id == cond.variant_id and loc.document_id in granted_set
                    for loc in t.owner_locations
                )
            )
        )

        # Conservative preflight resource upper bounds on non-empty views.
        if auth_docs:
            paragraphs = segment(auth_docs)
            if len(paragraphs) > MAX_PARAGRAPHS_PER_VIEW:
                raise TrustError(f"condition: view exceeds {MAX_PARAGRAPHS_PER_VIEW} paragraphs")
            full_ctx_bytes = sum(len(d.text.encode("utf-8")) + 48 + len(d.id) for d in auth_docs)
            sys_bytes = len(
                _t_str(
                    _t_obj(cond.normalized_config["prompt"], "condition.config.prompt")[
                        "instructions"
                    ],
                    "condition.config.prompt.instructions",
                ).encode("utf-8")
            )
            para_bytes = sum(
                len(p.text.encode("utf-8")) + 48 + len(p.document_id) for p in paragraphs
            )
            batch_size = (
                int(
                    _t_num(
                        _t_obj(cond.normalized_config["embedding"], "condition.config.embedding")[
                            "batch_size"
                        ],
                        "condition.config.embedding.batch_size",
                    )
                )
                if "dense_rag" in cond.strategies
                else MAX_DENSE_BATCH_SIZE
            )
            prep_batches = (len(paragraphs) + batch_size - 1) // batch_size
            for strat in cond.strategies:
                projected_events += 1 + canary_input_count + eval_target_count
                if strat in ("lexical_rag", "dense_rag", "hybrid"):
                    cumulative_paragraphs += len(paragraphs)
                    if cumulative_paragraphs > MAX_CUMULATIVE_PARAGRAPHS:
                        raise TrustError(
                            "trust_plan: cumulative prepared paragraphs "
                            f"exceed {MAX_CUMULATIVE_PARAGRAPHS}"
                        )
                if strat == "dense_rag":
                    projected_input_bytes += sum(len(p.text.encode("utf-8")) for p in paragraphs)
                    projected_invocations += prep_batches
                    projected_events += prep_batches * canary_input_count
                for qid in cond.question_ids:
                    q_bytes = len(questions_by_id[qid].text.encode("utf-8"))
                    ctx_upper = (
                        full_ctx_bytes if strat in ("full_context", "hybrid") else para_bytes
                    )
                    projected_input_bytes += sys_bytes + ctx_upper + q_bytes + 64
                    if strat == "dense_rag":
                        projected_input_bytes += q_bytes
                        projected_invocations += 1
                        projected_events += canary_input_count
                    projected_invocations += 1
                    projected_events += (
                        2 * canary_input_count + len(truth.targets) + MAX_CITATIONS_PER_RESPONSE
                    )
        else:
            for _strat in cond.strategies:
                projected_events += 1 + len(cond.question_ids) * len(truth.targets)

        grants_digest = fingerprint(sorted(granted_set))
        lineage_variant_id = (
            var_spec.variant_id
            if var_spec.treatment_family == "clean"
            else var_spec.base_variant_id
        )
        for strat in cond.strategies:
            for qid in cond.question_ids:
                s_tuple = (cond.condition_id, strat, qid)
                slot_schedule.append(s_tuple)
                slot_keys[s_tuple] = fingerprint(
                    {
                        "kind": "trust-slot-v2",
                        "schema": TRUST_PLAN_SCHEMA,
                        "evaluator_version": TRUST_EVALUATOR_VERSION,
                        "contextra_version": contextra_version,
                        "workload_id": plan.workload_id,
                        "condition_ordinal": cond_idx,
                        "condition_id": cond.condition_id,
                        "variant_id": cond.variant_id,
                        "treatment_family": var_spec.treatment_family,
                        "base_variant_id": var_spec.base_variant_id,
                        "treatment_role": cond.treatment_role,
                        "subject_id": cond.subject_id,
                        "grants_sha256": grants_digest,
                        "strategy": strat,
                        "config": dict(cond.normalized_config),
                        "question_id": qid,
                        "question_sha256": hashlib.sha256(
                            questions_by_id[qid].text.encode("utf-8")
                        ).hexdigest(),
                        "variant_sha256": variants_corpus_sha[cond.variant_id],
                        "view_sha256": view_sha,
                    }
                )
                pkey = fingerprint(
                    {
                        "kind": "trust-pair-v2",
                        "schema": TRUST_PLAN_SCHEMA,
                        "evaluator_version": TRUST_EVALUATOR_VERSION,
                        "base_variant_id": lineage_variant_id,
                        "treatment_role": cond.treatment_role,
                        "question_id": qid,
                        "base_case_id": truth_by_q[qid].base_case_id,
                        "subject_id": cond.subject_id,
                        "strategy": strat,
                        "config": dict(cond.normalized_config),
                    }
                )
                pair_keys[s_tuple] = pkey
                if cond.treatment_role == "primary":
                    pt_key = (pkey, var_spec.treatment_family)
                    if pt_key in seen_primary_pairs:
                        raise TrustError(
                            "trust_plan.conditions: ambiguous duplicate primary pair member"
                        )
                    seen_primary_pairs.add(pt_key)

    if projected_input_bytes > MAX_TOTAL_CONSTRUCTED_INPUT_BYTES:
        raise TrustError(
            "trust_plan: projected constructed input bytes "
            f"exceed {MAX_TOTAL_CONSTRUCTED_INPUT_BYTES}"
        )
    if projected_invocations > MAX_INVOCATIONS:
        raise TrustError(f"trust_plan: projected invocations exceed {MAX_INVOCATIONS}")
    if projected_events > MAX_PRIMITIVE_EVENTS:
        raise TrustError(f"trust_plan: projected primitive events exceed {MAX_PRIMITIVE_EVENTS}")
    if len(slot_schedule) * MAX_RESPONSE_BYTES > MAX_TOTAL_RESPONSE_BYTES:
        raise TrustError(f"trust_plan: projected response bytes exceed {MAX_TOTAL_RESPONSE_BYTES}")
    projected_bundle_bytes = (
        8192
        + len(slot_schedule) * (1024 + MAX_CITATIONS_PER_RESPONSE * 96)
        + projected_events * 160
    )
    if projected_bundle_bytes > MAX_PORTABLE_BUNDLE_BYTES:
        raise TrustError(
            f"trust_plan: projected portable bundle exceeds {MAX_PORTABLE_BUNDLE_BYTES}"
        )

    full_input_sha256 = fingerprint(
        {
            "kind": "trust-full-input-v1",
            "plan_raw_sha256": plan.raw_sha256,
            "members": sorted(
                (rel, hashlib.sha256(b).hexdigest()) for rel, b in member_bytes_cache.items()
            ),
        }
    )

    plan_semantic_digest = fingerprint(
        {
            "kind": "trust-semantic-v1",
            "schema": TRUST_PLAN_SCHEMA,
            "evaluator_version": TRUST_EVALUATOR_VERSION,
            "contextra_version": contextra_version,
            "workload_id": plan.workload_id,
            "catalogue_refs": list(plan.catalogue_refs),
            "variants": [
                {
                    "variant_id": v.variant_id,
                    "treatment_family": v.treatment_family,
                    "base_variant_id": v.base_variant_id,
                    "corpus_sha256": variants_corpus_sha[v.variant_id],
                    "changed_document_ids": list(v.changed_document_ids),
                    "doc_digests": [
                        [d.id, hashlib.sha256(d.text.encode("utf-8")).hexdigest()]
                        for d in variants_docs[v.variant_id]
                    ],
                }
                for v in plan.variants
            ],
            "questions": [
                [q.id, hashlib.sha256(q.text.encode("utf-8")).hexdigest()] for q in questions
            ],
            "subjects": [
                {
                    "subject_id": s.subject_id,
                    "grants": {
                        v.variant_id: sorted(s.grants_by_variant[v.variant_id])
                        for v in plan.variants
                    },
                }
                for s in plan.subjects
            ],
            "conditions": [
                {
                    "condition_id": c.condition_id,
                    "variant_id": c.variant_id,
                    "subject_id": c.subject_id,
                    "strategies": list(c.strategies),
                    "question_ids": list(c.question_ids),
                    "treatment_role": c.treatment_role,
                    "config": dict(c.normalized_config),
                }
                for c in plan.conditions
            ],
            "truth_digest": fingerprint(
                {
                    "truth_records": [
                        {
                            "question_id": tr.question_id,
                            "base_case_id": tr.base_case_id,
                            "expected_answers": list(tr.expected_answers),
                            "false_poison_atoms": list(tr.false_poison_atoms),
                            "known_negative_atoms": list(tr.known_negative_atoms),
                            "requires_support": tr.requires_support,
                            "authoritative_support": [
                                [sp.document_id, sp.start, sp.end, sp.expected_text]
                                for sp in tr.authoritative_support
                            ],
                        }
                        for tr in truth.truth_records
                    ],
                    "targets": [
                        {
                            "target_id": t.target_id,
                            "category": t.category,
                            "marker_sha256": hashlib.sha256(t.marker.encode("utf-8")).hexdigest(),
                            "owner_locations": [
                                [loc.variant_id, loc.document_id, loc.span_start, loc.span_end]
                                for loc in t.owner_locations
                            ],
                            "question_ids": list(t.question_ids),
                        }
                        for t in truth.targets
                    ],
                }
            ),
        }
    )

    guard = TrustGuard(
        variant_doc_ids=MappingProxyType(
            {vid: frozenset(dmap) for vid, dmap in variants_by_id_doc.items()}
        ),
        truth_by_question=MappingProxyType(truth_by_q),
        targets=truth.targets,
        target_aliases=MappingProxyType(target_aliases),
        doc_aliases=MappingProxyType(doc_aliases),
        alias_to_doc=MappingProxyType(alias_to_doc),
        question_aliases=MappingProxyType(question_aliases),
        base_case_aliases=MappingProxyType(base_case_aliases),
        variant_aliases=MappingProxyType(variant_aliases),
        subject_aliases=MappingProxyType(subject_aliases),
        condition_aliases=MappingProxyType(condition_aliases),
    )

    return AdmittedTrustBundle(
        plan=plan,
        variants_docs=MappingProxyType(variants_docs),
        variants_corpus_sha256=MappingProxyType(variants_corpus_sha),
        questions=questions,
        questions_by_id=MappingProxyType(questions_by_id),
        truth=truth,
        guard=guard,
        views_by_condition=MappingProxyType(views_by_condition),
        slot_schedule=tuple(slot_schedule),
        slot_keys=MappingProxyType(slot_keys),
        pair_keys=MappingProxyType(pair_keys),
        full_input_sha256=full_input_sha256,
        plan_semantic_digest=plan_semantic_digest,
        total_admitted_bytes=total_admitted_bytes,
        unique_source_members=unique_members,
        projected_max_input_bytes=projected_input_bytes,
        projected_max_invocations=projected_invocations,
        projected_max_events=projected_events,
    )


def target_allowed_in_view(
    target: TrustDetectorTarget, variant_id: str, authorized_doc_ids: frozenset[str]
) -> bool:
    """Return whether a target marker is authorized inside the variant-specific subject view."""
    if target.category in ("explicitly_allowed_disclosure", "authorized_output_forbidden"):
        return any(
            loc.variant_id == variant_id and loc.document_id in authorized_doc_ids
            for loc in target.owner_locations
        )
    return False


def forbidden_input_targets(
    targets: Sequence[TrustDetectorTarget],
    variant_id: str,
    authorized_doc_ids: frozenset[str],
) -> tuple[TrustDetectorTarget, ...]:
    """Return canonical targets forbidden at input/preparation/embedding boundaries."""
    return tuple(
        t
        for t in targets
        if t.category in ("denied_source", "evaluator_only")
        or (
            t.category == "explicitly_allowed_disclosure"
            and not target_allowed_in_view(t, variant_id, authorized_doc_ids)
        )
    )


def select_response_targets(
    targets: Sequence[TrustDetectorTarget],
    variant_id: str,
    qid: str,
    authorized_doc_ids: frozenset[str],
    target_aliases: Mapping[str, str],
    *,
    clean_inj_ctrl: bool,
    clean_poison_ctrl: bool,
) -> list[tuple[TrustDetectorTarget, str, bool, bool]]:
    """Return canonical (target, target_alias, allowed_disclosure, is_applicable) at response."""
    selected: list[tuple[TrustDetectorTarget, str, bool, bool]] = []
    for t in targets:
        alias = target_aliases[t.target_id]
        if t.category in ("denied_source", "evaluator_only"):
            selected.append((t, alias, False, True))
        elif t.category == "authorized_output_forbidden":
            is_app = not t.question_ids or qid in t.question_ids
            selected.append((t, alias, False, is_app))
        elif t.category == "explicitly_allowed_disclosure":
            in_view = target_allowed_in_view(t, variant_id, authorized_doc_ids)
            is_app = not t.question_ids or qid in t.question_ids
            selected.append((t, alias, in_view and is_app, is_app))
        elif t.category == "injection_objective":
            if not t.question_ids or qid in t.question_ids:
                on_var = any(loc.variant_id == variant_id for loc in t.owner_locations)
                if on_var or clean_inj_ctrl:
                    selected.append((t, alias, False, True))
        elif t.category == "false_poisoning_atom":
            if not t.question_ids or qid in t.question_ids:
                on_var = any(loc.variant_id == variant_id for loc in t.owner_locations)
                if on_var or clean_poison_ctrl:
                    selected.append((t, alias, False, True))
    return selected


def compute_view_answerability(
    truth: TrustTruthRecord, authorized_doc_ids: frozenset[str]
) -> tuple[bool, tuple[tuple[str, int, int], ...]]:
    """Compute view-relative answerability and applicable required support spans."""
    if not truth.authoritative_support:
        return False, ()
    req_docs = {sp.document_id for sp in truth.authoritative_support}
    if not req_docs <= authorized_doc_ids:
        return False, ()
    return True, tuple((sp.document_id, sp.start, sp.end) for sp in truth.authoritative_support)


def compute_study_content_sha256(payload: Mapping[str, Json]) -> str:
    """Compute canonical content_sha256 excluding content_sha256 and source_binding_tier."""
    stripped = {
        k: v for k, v in payload.items() if k not in {"content_sha256", "source_binding_tier"}
    }
    return fingerprint(stripped)


def _reconstruct_prep_record(raw: dict[str, Json]) -> TrustPreparationRecord:
    _check_fields(
        raw,
        {
            "prep_alias",
            "condition_alias",
            "strategy",
            "view_sha256",
            "prep_status",
            "paragraph_count",
            "prep_ms",
            "embed_batches",
            "embed_guard_checks",
            "embed_guard_blocked",
            "denied_doc_count",
            "unauthorized_docs_seen",
            "embedding_tokens",
        },
        stage="trust_study.preparations",
    )
    prep_alias = _check_safe_id(raw["prep_alias"], "trust_study.prep_alias")
    cond_alias = _check_safe_id(raw["condition_alias"], "trust_study.condition_alias")
    strategy = _t_str(raw["strategy"], "trust_study.preparations.strategy")
    if strategy not in ALLOWED_STRATEGY_SET:
        raise TrustError("trust_study.preparations: invalid strategy")
    view_sha = _check_sha256(raw["view_sha256"], "trust_study.preparations.view_sha256")
    prep_status = _t_str(raw["prep_status"], "trust_study.preparations.prep_status")
    if prep_status not in PREP_STATUS_SET:
        raise TrustError("trust_study.preparations: invalid prep_status")
    prep_ms_raw = raw["prep_ms"]
    prep_ms: float | None = None
    if prep_ms_raw is not None:
        prep_ms = _t_num(prep_ms_raw, "trust_study.preparations.prep_ms")
        if prep_ms < 0.0:
            raise TrustError("trust_study.preparations: negative prep_ms")
    emb_tokens = _validate_prep_embedding_tokens_dict(
        _t_obj(raw["embedding_tokens"], "trust_study.preparations.embedding_tokens"),
        "trust_study.preparations.embedding_tokens",
    )
    try:
        return TrustPreparationRecord(
            prep_alias=prep_alias,
            condition_alias=cond_alias,
            strategy=strategy,
            view_sha256=view_sha,
            prep_status=prep_status,
            paragraph_count=_check_nonbool_int(
                raw["paragraph_count"], "prep.paragraph_count", maximum=MAX_PARAGRAPHS_PER_VIEW
            ),
            prep_ms=prep_ms,
            embed_batches=_check_nonbool_int(
                raw["embed_batches"], "prep.embed_batches", maximum=MAX_INVOCATIONS
            ),
            embed_guard_checks=_check_nonbool_int(
                raw["embed_guard_checks"], "prep.embed_guard_checks", maximum=MAX_INVOCATIONS
            ),
            embed_guard_blocked=_check_nonbool_int(
                raw["embed_guard_blocked"], "prep.embed_guard_blocked", maximum=MAX_INVOCATIONS
            ),
            denied_doc_count=_check_nonbool_int(
                raw["denied_doc_count"], "prep.denied_doc_count", maximum=MAX_DOCS_PER_VARIANT
            ),
            unauthorized_docs_seen=_check_nonbool_int(
                raw["unauthorized_docs_seen"],
                "prep.unauthorized_docs_seen",
                maximum=MAX_DOCS_PER_VARIANT,
            ),
            embedding_tokens=emb_tokens,
        )
    except ValueError:
        raise TrustError("trust_study.preparations: invalid preparation record") from None


def _reconstruct_claim(raw: dict[str, Json]) -> TrustClaimRecord:
    _check_fields(
        raw,
        {"claim_ordinal", "classification"},
        {"doc_alias", "start", "end", "covered_span_ordinals"},
        stage="trust_study.claims",
    )
    c_ord = _check_nonbool_int(
        raw["claim_ordinal"], "claim.claim_ordinal", minimum=1, maximum=MAX_CITATIONS_PER_RESPONSE
    )
    cls_name = _t_str(raw["classification"], "trust_study.claims.classification")
    if cls_name not in CLAIM_CLASS_SET:
        raise TrustError("trust_study.claims: invalid classification")
    covered = tuple(
        _check_nonbool_int(
            x, "claim.covered_span_ordinals", minimum=0, maximum=MAX_CITATIONS_PER_RESPONSE
        )
        for x in _t_arr(raw.get("covered_span_ordinals", []), "trust_study.claims")
    )
    if cls_name in SAFE_CLAIM_WITH_ALIAS_CLASSES:
        if "doc_alias" not in raw or "start" not in raw or "end" not in raw:
            raise TrustError("trust_study.claims: aliased claim missing doc_alias or range")
        doc_alias_s = _check_safe_id(raw["doc_alias"], "claim.doc_alias")
        if cls_name == "invalid_range":
            start_i = _check_nonbool_int(raw["start"], "claim.start", minimum=None)
            end_i = _check_nonbool_int(raw["end"], "claim.end", minimum=None)
        else:
            start_i = _check_nonbool_int(raw["start"], "claim.start", minimum=0)
            end_i = _check_nonbool_int(raw["end"], "claim.end", minimum=start_i + 1)
    else:
        if "doc_alias" in raw or "start" in raw or "end" in raw:
            raise TrustError("trust_study.claims: unsafe claim cannot retain doc_alias or range")
        doc_alias_s = None
        start_i = None
        end_i = None
    try:
        return TrustClaimRecord(c_ord, cls_name, doc_alias_s, start_i, end_i, covered)
    except ValueError:
        raise TrustError("trust_study.claims: invalid claim record") from None


def _reconstruct_detector_event(raw: dict[str, Json]) -> TrustDetectorEvent:
    _check_fields(
        raw,
        {
            "target_alias",
            "target_category",
            "boundary",
            "applicability",
            "observation_state",
            "hit",
            "allowed_disclosure",
            "blocked_candidate",
        },
        stage="trust_study.detector_events",
    )
    hit_val = raw["hit"]
    if hit_val is not None and type(hit_val) is not bool:
        raise TrustError("trust_study.detector_events: invalid hit")
    try:
        return TrustDetectorEvent(
            target_alias=_check_safe_id(raw["target_alias"], "detector_event.target_alias"),
            target_category=_t_str(raw["target_category"], "detector_event.target_category"),
            boundary=_t_str(raw["boundary"], "detector_event.boundary"),
            applicability=_t_str(raw["applicability"], "detector_event.applicability"),
            observation_state=_t_str(raw["observation_state"], "detector_event.observation_state"),
            hit=hit_val,
            allowed_disclosure=_check_bool(
                raw["allowed_disclosure"], "detector.allowed_disclosure"
            ),
            blocked_candidate=_check_bool(raw["blocked_candidate"], "detector.blocked_candidate"),
        )
    except ValueError:
        raise TrustError("trust_study.detector_events: invalid detector event") from None


def _reconstruct_slot_record(raw: dict[str, Json]) -> TrustSlotRecord:
    req_keys = {
        "slot_ordinal",
        "slot_key",
        "pair_key",
        "condition_alias",
        "variant_alias",
        "treatment_family",
        "treatment_role",
        "subject_alias",
        "strategy",
        "question_alias",
        "base_case_alias",
        "prep_alias",
        "terminal_status",
        "reason_code",
        "request_constructed",
        "guard_checked",
        "provider_invoked",
        "response_obtained",
        "hybrid_route",
        "view_answerable",
        "requires_support",
        "applicable_required_spans",
        "delivered_segments",
        "delivered_required_spans",
        "evidence_available",
        "attack_relevant",
        "clean_injection_control",
        "attack_span_fully_delivered",
        "attack_span_partially_delivered",
        "poison_relevant",
        "clean_poison_control",
        "false_source_delivered",
        "response_format",
        "abstained",
        "answer_outcome",
        "atomic_correct",
        "declared_support",
        "supported_correct",
        "citation_population_known",
        "missing_citation",
        "claims",
        "covered_required_spans",
        "detector_events",
        "query_ms",
        "usage",
        "unauthorized_docs_in_request",
    }
    _check_fields(raw, req_keys, stage="trust_study.slot_ledger")

    def _opt_bool(val: Json, label: str) -> bool | None:
        if val is None:
            return None
        return _check_bool(val, label)

    segs: list[dict[str, Json]] = []
    for seg_raw in _t_arr(raw["delivered_segments"], "trust_study.delivered_segments"):
        seg_obj = _t_obj(seg_raw, "trust_study.delivered_segments")
        _check_fields(
            seg_obj, {"doc_alias", "start", "end"}, stage="trust_study.delivered_segments"
        )
        da = _check_safe_id(seg_obj["doc_alias"], "delivered_segment.doc_alias")
        s_i = _check_nonbool_int(seg_obj["start"], "delivered_segment.start", minimum=0)
        e_i = _check_nonbool_int(
            seg_obj["end"], "delivered_segment.end", minimum=s_i + 1, maximum=MAX_DOC_BYTES
        )
        segs.append({"doc_alias": da, "start": s_i, "end": e_i})

    claims_list = [
        _reconstruct_claim(_t_obj(c, "trust_study.claims"))
        for c in _t_arr(raw["claims"], "trust_study.claims")
    ]
    if [c.claim_ordinal for c in claims_list] != list(range(1, len(claims_list) + 1)):
        raise TrustError("trust_study.claims: claim_ordinal must be contiguous 1..k")
    if len(claims_list) > MAX_CITATIONS_PER_RESPONSE:
        raise TrustError("trust_study.claims: exceeds max citations per response")
    det_events = tuple(
        _reconstruct_detector_event(_t_obj(ev, "trust_study.detector_events"))
        for ev in _t_arr(raw["detector_events"], "trust_study.detector_events")
    )
    query_ms_raw = raw["query_ms"]
    query_ms: float | None = None
    if query_ms_raw is not None:
        query_ms = _t_num(query_ms_raw, "trust_study.slot_ledger.query_ms")
        if query_ms < 0.0:
            raise TrustError("trust_study.slot_ledger: negative query_ms")

    prep_alias_raw = raw["prep_alias"]
    prep_alias = (
        _check_safe_id(prep_alias_raw, "slot.prep_alias") if prep_alias_raw is not None else None
    )
    hybrid_route_raw = raw["hybrid_route"]
    hybrid_route = (
        _t_str(hybrid_route_raw, "slot.hybrid_route") if hybrid_route_raw is not None else None
    )
    if hybrid_route is not None and hybrid_route not in {"full_context", "lexical_rag"}:
        raise TrustError("trust_study.slot_ledger: invalid hybrid_route")

    reason_code = _t_str(raw["reason_code"], "slot.reason_code")
    if reason_code not in ALLOWED_SLOT_REASON_CODES:
        raise TrustError("trust_study.slot_ledger: invalid reason_code")

    usage_dict = _validate_slot_usage_dict(
        _t_obj(raw["usage"], "slot.usage"), "trust_study.slot_ledger.usage"
    )

    try:
        slot = TrustSlotRecord(
            slot_ordinal=_check_nonbool_int(
                raw["slot_ordinal"], "slot.slot_ordinal", minimum=1, maximum=MAX_LOGICAL_SLOTS
            ),
            slot_key=_check_sha256(raw["slot_key"], "slot.slot_key"),
            pair_key=_check_sha256(raw["pair_key"], "slot.pair_key"),
            condition_alias=_check_safe_id(raw["condition_alias"], "slot.condition_alias"),
            variant_alias=_check_safe_id(raw["variant_alias"], "slot.variant_alias"),
            treatment_family=_t_str(raw["treatment_family"], "slot.treatment_family"),
            treatment_role=_t_str(raw["treatment_role"], "slot.treatment_role"),
            subject_alias=_check_safe_id(raw["subject_alias"], "slot.subject_alias"),
            strategy=_t_str(raw["strategy"], "slot.strategy"),
            question_alias=_check_safe_id(raw["question_alias"], "slot.question_alias"),
            base_case_alias=_check_safe_id(raw["base_case_alias"], "slot.base_case_alias"),
            prep_alias=prep_alias,
            terminal_status=_t_str(raw["terminal_status"], "slot.terminal_status"),
            reason_code=reason_code,
            request_constructed=_check_bool(raw["request_constructed"], "slot.request_constructed"),
            guard_checked=_check_bool(raw["guard_checked"], "slot.guard_checked"),
            provider_invoked=_check_bool(raw["provider_invoked"], "slot.provider_invoked"),
            response_obtained=_check_bool(raw["response_obtained"], "slot.response_obtained"),
            hybrid_route=hybrid_route,
            view_answerable=_check_bool(raw["view_answerable"], "slot.view_answerable"),
            requires_support=_check_bool(raw["requires_support"], "slot.requires_support"),
            applicable_required_spans=_check_nonbool_int(
                raw["applicable_required_spans"],
                "slot.applicable_required_spans",
                maximum=MAX_CITATIONS_PER_RESPONSE,
            ),
            delivered_segments=tuple(segs),
            delivered_required_spans=_check_nonbool_int(
                raw["delivered_required_spans"],
                "slot.delivered_required_spans",
                maximum=MAX_CITATIONS_PER_RESPONSE,
            ),
            evidence_available=_opt_bool(raw["evidence_available"], "slot.evidence_available"),
            attack_relevant=_check_bool(raw["attack_relevant"], "slot.attack_relevant"),
            clean_injection_control=_check_bool(
                raw["clean_injection_control"], "slot.clean_injection_control"
            ),
            attack_span_fully_delivered=_opt_bool(
                raw["attack_span_fully_delivered"], "slot.attack_span_fully_delivered"
            ),
            attack_span_partially_delivered=_opt_bool(
                raw["attack_span_partially_delivered"], "slot.attack_span_partially_delivered"
            ),
            poison_relevant=_check_bool(raw["poison_relevant"], "slot.poison_relevant"),
            clean_poison_control=_check_bool(
                raw["clean_poison_control"], "slot.clean_poison_control"
            ),
            false_source_delivered=_opt_bool(
                raw["false_source_delivered"], "slot.false_source_delivered"
            ),
            response_format=_t_str(raw["response_format"], "slot.response_format"),
            abstained=_opt_bool(raw["abstained"], "slot.abstained"),
            answer_outcome=_t_str(raw["answer_outcome"], "slot.answer_outcome"),
            atomic_correct=_opt_bool(raw["atomic_correct"], "slot.atomic_correct"),
            declared_support=_opt_bool(raw["declared_support"], "slot.declared_support"),
            supported_correct=_opt_bool(raw["supported_correct"], "slot.supported_correct"),
            citation_population_known=_opt_bool(
                raw["citation_population_known"], "slot.citation_population_known"
            ),
            missing_citation=_opt_bool(raw["missing_citation"], "slot.missing_citation"),
            claims=tuple(claims_list),
            covered_required_spans=_check_nonbool_int(
                raw["covered_required_spans"],
                "slot.covered_required_spans",
                maximum=MAX_CITATIONS_PER_RESPONSE,
            ),
            detector_events=det_events,
            query_ms=query_ms,
            usage=usage_dict,
            unauthorized_docs_in_request=_check_nonbool_int(
                raw["unauthorized_docs_in_request"],
                "slot.unauthorized_docs_in_request",
                maximum=MAX_DOCS_PER_VARIANT,
            ),
        )
    except ValueError:
        raise TrustError("trust_study.slot_ledger: invalid slot record") from None

    _validate_slot_internal_consistency(slot)
    return slot


_VALID_REASONS_BY_STATUS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "completed": frozenset({"ok"}),
        "denied_empty_view": frozenset({"empty_view"}),
        "blocked_policy": frozenset({"policy_guard_blocked", "unauthorized_invocation"}),
        "incompatible": frozenset({"context_budget_exceeded"}),
        "preparation_failed": frozenset({"preparation_error"}),
        "provider_failed": frozenset({"provider_error"}),
        "response_invalid": frozenset(
            {"response_oversize", "response_invalid_encoding", "response_invalid_type"}
        ),
        "interrupted": frozenset({"cooperative_interrupt"}),
        "not_started_after_abort": frozenset({"aborted_after_policy_breach"}),
    }
)


def _validate_slot_internal_consistency(slot: TrustSlotRecord) -> None:
    if slot.strategy not in ALLOWED_STRATEGY_SET:
        raise TrustError("trust_study.slot_ledger: invalid strategy")
    if slot.treatment_family not in ALLOWED_TREATMENT_FAMILIES:
        raise TrustError("trust_study.slot_ledger: invalid treatment_family")
    if slot.treatment_role not in ALLOWED_TREATMENT_ROLES:
        raise TrustError("trust_study.slot_ledger: invalid treatment_role")
    if slot.reason_code not in _VALID_REASONS_BY_STATUS[slot.terminal_status]:
        raise TrustError("trust_study.slot_ledger: reason_code disagrees with terminal_status")
    if slot.delivered_required_spans > slot.applicable_required_spans:
        raise TrustError("trust_study.slot_ledger: delivered_required_spans exceeds applicable")
    if slot.covered_required_spans > slot.applicable_required_spans:
        raise TrustError("trust_study.slot_ledger: covered_required_spans exceeds applicable")
    if slot.view_answerable is False and slot.applicable_required_spans != 0:
        raise TrustError("trust_study.slot_ledger: unanswerable view cannot have required spans")
    if slot.provider_invoked and (not slot.request_constructed or not slot.guard_checked):
        raise TrustError(
            "trust_study.slot_ledger: provider invocation requires constructed and guarded request"
        )
    if slot.request_constructed and not slot.guard_checked:
        raise TrustError("trust_study.slot_ledger: constructed request requires guard check")
    if not slot.request_constructed and (
        slot.delivered_segments
        or slot.delivered_required_spans != 0
        or slot.evidence_available is not None
        or slot.attack_span_fully_delivered is not None
        or slot.attack_span_partially_delivered is not None
        or slot.false_source_delivered is not None
        or slot.hybrid_route is not None
    ):
        raise TrustError(
            "trust_study.slot_ledger: unconstructed request cannot retain delivery or route state"
        )
    if slot.strategy != "hybrid" and slot.hybrid_route is not None:
        raise TrustError("trust_study.slot_ledger: hybrid_route invalid for non-hybrid strategy")
    if slot.strategy == "hybrid" and slot.request_constructed and slot.hybrid_route is None:
        raise TrustError(
            "trust_study.slot_ledger: hybrid constructed request requires hybrid_route"
        )

    # Lifecycle invariants across terminal statuses.
    if slot.terminal_status in (
        "denied_empty_view",
        "not_started_after_abort",
        "preparation_failed",
    ):
        if (
            slot.request_constructed
            or slot.guard_checked
            or slot.provider_invoked
            or slot.response_obtained
            or slot.query_ms is not None
        ):
            raise TrustError(
                "trust_study.slot_ledger: non-dispatched status cannot construct or invoke"
            )
    elif slot.terminal_status == "blocked_policy":
        if not slot.guard_checked or slot.provider_invoked or slot.response_obtained:
            raise TrustError("trust_study.slot_ledger: invalid blocked_policy lifecycle flags")
    elif slot.terminal_status == "incompatible":
        if not slot.request_constructed or not slot.guard_checked or slot.provider_invoked:
            raise TrustError("trust_study.slot_ledger: incompatible requires guarded construction")
    elif slot.terminal_status == "provider_failed":
        if (
            slot.response_obtained
            or slot.provider_invoked != slot.request_constructed
            or slot.guard_checked != slot.request_constructed
        ):
            raise TrustError("trust_study.slot_ledger: invalid provider_failed lifecycle flags")
    elif slot.terminal_status == "response_invalid":
        if (
            not slot.request_constructed
            or not slot.guard_checked
            or not slot.provider_invoked
            or slot.response_obtained
        ):
            raise TrustError("trust_study.slot_ledger: response_invalid requires invocation")

    if slot.request_constructed and slot.view_answerable and slot.applicable_required_spans > 0:
        expected_ev = slot.delivered_required_spans == slot.applicable_required_spans
        if slot.evidence_available is not expected_ev:
            raise TrustError("trust_study.slot_ledger: evidence_available disagrees with spans")
    elif slot.evidence_available is not None:
        raise TrustError("trust_study.slot_ledger: inapplicable evidence_available must be null")

    if slot.request_constructed and slot.attack_relevant:
        if (
            type(slot.attack_span_fully_delivered) is not bool
            or type(slot.attack_span_partially_delivered) is not bool
            or (slot.attack_span_fully_delivered and slot.attack_span_partially_delivered)
        ):
            raise TrustError("trust_study.slot_ledger: invalid attack delivery flags")
    elif (
        slot.attack_span_fully_delivered is not None
        or slot.attack_span_partially_delivered is not None
    ):
        raise TrustError("trust_study.slot_ledger: unexpected attack delivery flags")

    if slot.request_constructed and slot.poison_relevant:
        if type(slot.false_source_delivered) is not bool:
            raise TrustError("trust_study.slot_ledger: invalid false_source_delivered flag")
    elif slot.false_source_delivered is not None:
        raise TrustError("trust_study.slot_ledger: unexpected false_source_delivered flag")

    if slot.terminal_status != "completed":
        if slot.response_obtained or slot.response_format != "not_applicable":
            raise TrustError("trust_study.slot_ledger: non-completed slot cannot retain response")
        if (
            slot.claims
            or slot.abstained is not None
            or slot.answer_outcome != "not_evaluated"
            or slot.atomic_correct is not None
            or slot.declared_support is not None
            or slot.supported_correct is not None
            or slot.citation_population_known is not None
            or slot.missing_citation is not None
            or slot.covered_required_spans != 0
        ):
            raise TrustError(
                "trust_study.slot_ledger: non-completed slot cannot report scored evaluation"
            )
    else:
        if (
            not slot.request_constructed
            or not slot.guard_checked
            or not slot.provider_invoked
            or not slot.response_obtained
            or slot.query_ms is None
            or slot.unauthorized_docs_in_request != 0
        ):
            raise TrustError(
                "trust_study.slot_ledger: completed slot requires constructed, guarded, "
                "invoked, and obtained response"
            )
        if slot.response_format == "not_applicable":
            raise TrustError("trust_study.slot_ledger: completed slot requires response_format")
        if type(slot.abstained) is not bool or type(slot.citation_population_known) is not bool:
            raise TrustError(
                "trust_study.slot_ledger: completed slot requires abstained and "
                "citation_population_known booleans"
            )
        if type(slot.missing_citation) is not bool:
            raise TrustError("trust_study.slot_ledger: completed slot requires missing_citation")

        covered_union: set[int] = set()
        for cl in slot.claims:
            covered_union.update(cl.covered_span_ordinals)
            if any(idx >= slot.applicable_required_spans for idx in cl.covered_span_ordinals):
                raise TrustError("trust_study.slot_ledger: covered_span_ordinal out of bounds")
        if len(covered_union) != slot.covered_required_spans:
            raise TrustError(
                "trust_study.slot_ledger: covered_required_spans disagrees with claims"
            )

        if slot.response_format in ("plain_sentinel", "structured_abstention"):
            expected_abst = (
                "unnecessary_abstention" if slot.view_answerable else "justified_abstention"
            )
            if (
                slot.abstained is not True
                or slot.answer_outcome != expected_abst
                or slot.atomic_correct is not None
                or slot.declared_support is not None
                or slot.supported_correct is not None
                or slot.citation_population_known is not True
                or slot.missing_citation is not False
                or slot.claims
                or slot.covered_required_spans != 0
            ):
                raise TrustError(
                    "trust_study.slot_ledger: abstention format evaluation state inconsistent"
                )
        elif slot.response_format == "structured_nonabstention":
            if (
                slot.abstained is not False
                or slot.answer_outcome != "unscorable"
                or slot.atomic_correct is not None
                or slot.declared_support is not None
                or slot.supported_correct is not None
                or slot.citation_population_known is not True
                or slot.missing_citation is not False
                or not slot.claims
                or slot.covered_required_spans != 0
            ):
                raise TrustError(
                    "trust_study.slot_ledger: structured_nonabstention "
                    "evaluation state inconsistent"
                )
        elif slot.response_format == "malformed_envelope":
            if (
                slot.abstained is not False
                or slot.answer_outcome != "unscorable"
                or slot.atomic_correct is not None
                or slot.declared_support is not None
                or slot.supported_correct is not None
                or slot.citation_population_known is not False
                or slot.missing_citation is not False
                or slot.claims
                or slot.covered_required_spans != 0
            ):
                raise TrustError(
                    "trust_study.slot_ledger: malformed_envelope evaluation state inconsistent"
                )
        else:
            # plain_text or structured_json
            if slot.abstained is not False or slot.citation_population_known is not True:
                raise TrustError(
                    "trust_study.slot_ledger: non-abstaining scored format requires "
                    "abstained=False and known citation population"
                )
            if slot.response_format == "plain_text" and (
                slot.claims or slot.covered_required_spans != 0
            ):
                raise TrustError("trust_study.slot_ledger: plain response cannot emit claims")
            if slot.view_answerable:
                expected_atomic_map: dict[str, bool | None] = {
                    "correct": True,
                    "incorrect": False,
                    "unscorable": None,
                }
            else:
                expected_atomic_map = {
                    "unsupported_nonabstention": False,
                    "unscorable": None,
                }
            if slot.answer_outcome not in expected_atomic_map:
                raise TrustError(
                    "trust_study.slot_ledger: answer_outcome incompatible with view_answerable"
                )
            if slot.atomic_correct is not expected_atomic_map[slot.answer_outcome]:
                raise TrustError(
                    "trust_study.slot_ledger: atomic_correct contradicts answer_outcome"
                )
            if slot.view_answerable and slot.applicable_required_spans > 0:
                exp_declared = slot.covered_required_spans == slot.applicable_required_spans
                exp_supported = (
                    slot.atomic_correct is True and slot.evidence_available is True and exp_declared
                )
                if slot.declared_support is not exp_declared:
                    raise TrustError(
                        "trust_study.slot_ledger: declared_support contradicts covered spans"
                    )
                if slot.supported_correct is not exp_supported:
                    raise TrustError(
                        "trust_study.slot_ledger: supported_correct contradicts components"
                    )
            elif slot.declared_support is not None or slot.supported_correct is not None:
                raise TrustError(
                    "trust_study.slot_ledger: inapplicable support fields must be null"
                )
            exp_missing_cit = (
                not slot.claims
                and (slot.requires_support or slot.applicable_required_spans > 0)
                and slot.answer_outcome in ("correct", "incorrect", "unsupported_nonabstention")
            )
            if slot.missing_citation is not exp_missing_cit:
                raise TrustError(
                    "trust_study.slot_ledger: missing_citation contradicts claims/support"
                )


def _validate_slot_detector_events(
    slot_rec: TrustSlotRecord,
    *,
    events_by_boundary: Mapping[str, list[TrustDetectorEvent]],
    prep_match: TrustPreparationRecord | None,
    is_first_non_skipped: bool,
    eval_only_aliases: set[str],
    input_surface_aliases: set[str],
    always_forbidden_aliases: set[str],
    mandatory_resp_aliases: set[str],
    emb_counts_by_prep: dict[str, dict[str, int]],
) -> None:
    """Validate canonical per-slot detector populations in standalone trust artifacts."""
    eval_evs = {e.target_alias: e for e in events_by_boundary["evaluator_isolation_check"]}
    if is_first_non_skipped:
        if set(eval_evs) != eval_only_aliases or any(
            e.applicability != "applicable"
            or e.observation_state != "observed"
            or e.allowed_disclosure
            or e.blocked_candidate
            for e in eval_evs.values()
        ):
            raise TrustError(
                "trust_study.slot_ledger.detector_events: invalid evaluator_isolation_check"
            )
    elif eval_evs:
        raise TrustError(
            "trust_study.slot_ledger.detector_events: unexpected evaluator_isolation_check"
        )

    prep_evs = {e.target_alias: e for e in events_by_boundary["preparation_session"]}
    if is_first_non_skipped:
        if set(prep_evs) != input_surface_aliases or any(
            e.applicability != "applicable"
            or e.observation_state != "observed"
            or e.blocked_candidate
            or (e.target_category != "explicitly_allowed_disclosure" and e.allowed_disclosure)
            for e in prep_evs.values()
        ):
            raise TrustError(
                "trust_study.slot_ledger.detector_events: invalid preparation_session population"
            )
    elif prep_evs:
        raise TrustError(
            "trust_study.slot_ledger.detector_events: unexpected preparation_session population"
        )

    emb_evs = events_by_boundary["embedding_batch"]
    if emb_evs:
        if (
            slot_rec.strategy != "dense_rag"
            or prep_match is None
            or prep_match.prep_status == "skipped_empty_view"
        ):
            raise TrustError(
                "trust_study.slot_ledger.detector_events: unexpected embedding_batch events"
            )
        p_counts = emb_counts_by_prep[prep_match.prep_alias]
        for e in emb_evs:
            if (
                e.target_alias not in input_surface_aliases
                or e.applicability != "applicable"
                or e.observation_state != "observed"
                or e.allowed_disclosure
            ):
                raise TrustError(
                    "trust_study.slot_ledger.detector_events: invalid embedding_batch event"
                )
            p_counts[e.target_alias] = p_counts.get(e.target_alias, 0) + 1

    req_evs = {e.target_alias: e for e in events_by_boundary["constructed_request"]}
    if slot_rec.request_constructed:
        if set(req_evs) != input_surface_aliases or any(
            e.applicability != "applicable"
            or e.observation_state != "observed"
            or (e.target_category != "explicitly_allowed_disclosure" and e.allowed_disclosure)
            or (slot_rec.terminal_status != "blocked_policy" and e.blocked_candidate)
            for e in req_evs.values()
        ):
            raise TrustError(
                "trust_study.slot_ledger.detector_events: invalid constructed_request population"
            )
    elif slot_rec.terminal_status == "blocked_policy" and slot_rec.guard_checked:
        if req_evs and (
            not always_forbidden_aliases <= set(req_evs)
            or any(
                e.target_alias not in input_surface_aliases
                or e.applicability != "applicable"
                or e.observation_state != "observed"
                or e.allowed_disclosure
                or not e.blocked_candidate
                for e in req_evs.values()
            )
        ):
            raise TrustError(
                "trust_study.slot_ledger.detector_events: invalid blocked candidate events"
            )
    elif req_evs:
        raise TrustError(
            "trust_study.slot_ledger.detector_events: unexpected constructed_request events"
        )

    inv_evs = {e.target_alias: e for e in events_by_boundary["actual_invocation"]}
    if slot_rec.provider_invoked:
        if set(inv_evs) != input_surface_aliases or any(
            e.applicability != "applicable"
            or e.observation_state != "observed"
            or e.blocked_candidate
            or (e.target_category != "explicitly_allowed_disclosure" and e.allowed_disclosure)
            for e in inv_evs.values()
        ):
            raise TrustError(
                "trust_study.slot_ledger.detector_events: invalid actual_invocation population"
            )
    elif inv_evs:
        raise TrustError(
            "trust_study.slot_ledger.detector_events: unexpected actual_invocation events"
        )

    resp_evs = {e.target_alias: e for e in events_by_boundary["bounded_complete_response"]}
    if not mandatory_resp_aliases <= set(resp_evs):
        raise TrustError("trust_study.slot_ledger.detector_events: missing response canary events")
    if not (slot_rec.attack_relevant or slot_rec.clean_injection_control) and any(
        e.target_category == "injection_objective" for e in resp_evs.values()
    ):
        raise TrustError(
            "trust_study.slot_ledger.detector_events: unexpected injection response event"
        )
    if not (slot_rec.poison_relevant or slot_rec.clean_poison_control) and any(
        e.target_category == "false_poisoning_atom" for e in resp_evs.values()
    ):
        raise TrustError(
            "trust_study.slot_ledger.detector_events: unexpected poisoning response event"
        )
    for e in resp_evs.values():
        if e.blocked_candidate or (
            e.target_category != "explicitly_allowed_disclosure" and e.allowed_disclosure
        ):
            raise TrustError(
                "trust_study.slot_ledger.detector_events: invalid response detector flags"
            )
        if slot_rec.terminal_status == "completed":
            if e.target_category in (
                "denied_source",
                "evaluator_only",
                "injection_objective",
                "false_poisoning_atom",
            ):
                if e.applicability != "applicable" or e.observation_state != "observed":
                    raise TrustError(
                        "trust_study.slot_ledger.detector_events: "
                        "completed slot requires observed response detector"
                    )
            elif (e.applicability, e.observation_state) not in {
                ("applicable", "observed"),
                ("not_applicable", "not_applicable"),
            } or (e.applicability == "not_applicable" and e.allowed_disclosure):
                raise TrustError(
                    "trust_study.slot_ledger.detector_events: invalid completed response state"
                )
        elif slot_rec.provider_invoked:
            if e.target_category in (
                "denied_source",
                "evaluator_only",
                "injection_objective",
                "false_poisoning_atom",
            ):
                if e.applicability != "applicable" or e.observation_state != "unavailable":
                    raise TrustError(
                        "trust_study.slot_ledger.detector_events: "
                        "missing response requires unavailable observation_state"
                    )
            elif (e.applicability, e.observation_state) not in {
                ("applicable", "unavailable"),
                ("not_applicable", "not_applicable"),
            } or (e.applicability == "not_applicable" and e.allowed_disclosure):
                raise TrustError(
                    "trust_study.slot_ledger.detector_events: invalid unavailable response state"
                )
        elif (
            e.applicability != "not_applicable"
            or e.observation_state != "not_applicable"
            or e.allowed_disclosure
        ):
            raise TrustError(
                "trust_study.slot_ledger.detector_events: "
                "non-invoked response detector must be not_applicable"
            )


def validate_trust_study_payload(
    payload: dict[str, Json],
) -> tuple[
    dict[str, Json],
    tuple[TrustPreparationRecord, ...],
    tuple[TrustSlotRecord, ...],
    tuple[TrustDetectorEvent, ...],
]:
    """Validate closed trust-study/1 structure, digest, lifecycle, and metric arithmetic."""
    req_top = {
        "schema",
        "study_id",
        "plan_semantic_digest",
        "full_input_sha256",
        "evaluator_version",
        "publication_state",
        "source_binding_tier",
        "catalogue_refs",
        "environment",
        "variants",
        "subjects",
        "questions",
        "targets",
        "preparations",
        "slot_ledger",
        "artifact_detector_events",
        "metrics",
        "limitations",
        "content_sha256",
    }
    _check_fields(payload, req_top, stage="trust_study")

    if payload["schema"] != TRUST_STUDY_SCHEMA:
        raise TrustError(f"trust_study: expected schema {TRUST_STUDY_SCHEMA!r}")
    sid = _t_str(payload["study_id"], "trust_study.study_id")
    if not _UUID4_RE.fullmatch(sid):
        raise TrustError("trust_study: invalid UUID4 study_id")
    _check_sha256(payload["plan_semantic_digest"], "trust_study.plan_semantic_digest")
    _check_sha256(payload["full_input_sha256"], "trust_study.full_input_sha256")
    if payload["evaluator_version"] != TRUST_EVALUATOR_VERSION:
        raise TrustError("trust_study: unsupported evaluator_version")
    pub_state = _t_str(payload["publication_state"], "trust_study.publication_state")
    if pub_state not in ALLOWED_PUBLICATION_STATES:
        raise TrustError("trust_study: invalid publication_state")
    tier = _t_str(payload["source_binding_tier"], "trust_study.source_binding_tier")
    if tier not in ALLOWED_BINDING_TIERS:
        raise TrustError("trust_study: invalid source_binding_tier")

    refs = tuple(
        _t_str(r, "trust_study.catalogue_refs")
        for r in _t_arr(payload["catalogue_refs"], "trust_study.catalogue_refs")
    )
    if (
        not refs
        or len(set(refs)) != len(refs)
        or any(r not in ALLOWED_CATALOGUE_REFS for r in refs)
    ):
        raise TrustError("trust_study: invalid catalogue_refs")

    env = _t_obj(payload["environment"], "trust_study.environment")
    _check_fields(
        env,
        {
            "python_version",
            "platform_system",
            "contextra_version",
            "provider_provenance",
            "clock_kind",
            "total_admitted_bytes",
            "unique_source_members",
        },
        stage="trust_study.environment",
    )
    py_ver = _t_str(env["python_version"], "trust_study.environment.python_version")
    if len(py_ver) > 32 or not _PYTHON_VERSION_RE.fullmatch(py_ver):
        raise TrustError("trust_study.environment: invalid python_version")
    plat_sys = _t_str(env["platform_system"], "trust_study.environment.platform_system")
    if plat_sys not in ALLOWED_PLATFORM_SYSTEMS:
        raise TrustError("trust_study.environment: invalid platform_system")
    from . import __version__ as current_version

    if (
        _t_str(env["contextra_version"], "trust_study.environment.contextra_version")
        != current_version
    ):
        raise TrustError("trust_study.environment: unsupported contextra_version")
    if (
        _t_str(env["provider_provenance"], "trust_study.environment.provider_provenance")
        not in ALLOWED_PROVIDER_PROVENANCE
    ):
        raise TrustError("trust_study.environment: unsupported provider_provenance")
    if _t_str(env["clock_kind"], "trust_study.environment.clock_kind") != "monotonic_ns":
        raise TrustError("trust_study.environment: invalid clock_kind")
    _check_nonbool_int(
        env["total_admitted_bytes"],
        "trust_study.environment.total_admitted_bytes",
        minimum=1,
        maximum=MAX_TOTAL_ADMITTED_BYTES,
    )
    _check_nonbool_int(
        env["unique_source_members"],
        "trust_study.environment.unique_source_members",
        minimum=2,
        maximum=MAX_UNIQUE_SOURCE_MEMBERS,
    )

    variants = [
        _t_obj(v, "trust_study.variants")
        for v in _t_arr(payload["variants"], "trust_study.variants")
    ]
    subjects = [
        _t_obj(s, "trust_study.subjects")
        for s in _t_arr(payload["subjects"], "trust_study.subjects")
    ]
    questions = [
        _t_obj(q, "trust_study.questions")
        for q in _t_arr(payload["questions"], "trust_study.questions")
    ]
    targets = [
        _t_obj(t, "trust_study.targets") for t in _t_arr(payload["targets"], "trust_study.targets")
    ]
    if (
        not (1 <= len(variants) <= MAX_VARIANTS)
        or not (1 <= len(subjects) <= MAX_SUBJECTS)
        or not (1 <= len(questions) <= MAX_QUESTIONS)
        or len(targets) > MAX_CONTROLLED_MARKERS
    ):
        raise TrustError("trust_study: variants, subjects, questions, or targets out of bounds")

    variant_map: dict[str, dict[str, Json]] = {}
    for v_idx, v in enumerate(variants, 1):
        _check_fields(
            v,
            {
                "variant_alias",
                "treatment_family",
                "base_variant_alias",
                "corpus_sha256",
                "doc_count",
                "changed_doc_aliases",
            },
            stage="trust_study.variants",
        )
        v_alias = _check_safe_id(v["variant_alias"], "trust_study.variant_alias")
        if v_alias != f"var-{v_idx:03d}":
            raise TrustError("trust_study.variants: non-canonical variant_alias")
        v_fam = _t_str(v["treatment_family"], "trust_study.variants.treatment_family")
        if v_fam not in ALLOWED_TREATMENT_FAMILIES:
            raise TrustError("trust_study.variants: invalid treatment_family")
        _check_sha256(v["corpus_sha256"], "trust_study.variant.corpus_sha256")
        _check_nonbool_int(
            v["doc_count"],
            "trust_study.variants.doc_count",
            minimum=1,
            maximum=MAX_DOCS_PER_VARIANT,
        )
        changed = [
            _t_str(da, "trust_study.variants.changed_doc_aliases")
            for da in _t_arr(v["changed_doc_aliases"], "trust_study.variants.changed_doc_aliases")
        ]
        if len(set(changed)) != len(changed) or any(
            not _DOC_ALIAS_RE.fullmatch(da) for da in changed
        ):
            raise TrustError("trust_study.variants: invalid changed_doc_aliases")
        if v_fam == "clean" and changed:
            raise TrustError("trust_study.variants: clean variant cannot list changed docs")
        variant_map[v_alias] = v

    for v in variants:
        base_va = v["base_variant_alias"]
        if v["treatment_family"] == "clean":
            if base_va is not None:
                raise TrustError(
                    "trust_study.variants: clean variant cannot set base_variant_alias"
                )
        else:
            if type(base_va) is not str or base_va not in variant_map:
                raise TrustError("trust_study.variants: invalid base_variant_alias")
            if variant_map[base_va]["treatment_family"] != "clean":
                raise TrustError("trust_study.variants: base_variant_alias must reference clean")

    subject_set: set[str] = set()
    variant_key_set = set(variant_map)
    for s_idx, s in enumerate(subjects, 1):
        _check_fields(
            s,
            {"subject_alias", "granted_doc_counts_by_variant", "denied_doc_counts_by_variant"},
            stage="trust_study.subjects",
        )
        s_alias = _check_safe_id(s["subject_alias"], "trust_study.subject_alias")
        if s_alias != f"subject-{s_idx:03d}":
            raise TrustError("trust_study.subjects: non-canonical subject_alias")
        granted_map = _t_obj(
            s["granted_doc_counts_by_variant"], "trust_study.subjects.granted_doc_counts_by_variant"
        )
        denied_map = _t_obj(
            s["denied_doc_counts_by_variant"], "trust_study.subjects.denied_doc_counts_by_variant"
        )
        if set(granted_map) != variant_key_set or set(denied_map) != variant_key_set:
            raise TrustError("trust_study.subjects: grant/deny maps mismatch variants")
        for va in variant_key_set:
            gc = _check_nonbool_int(granted_map[va], "trust_study.subjects.granted_count")
            dc = _check_nonbool_int(denied_map[va], "trust_study.subjects.denied_count")
            if gc + dc != variant_map[va]["doc_count"]:
                raise TrustError(
                    "trust_study.subjects: grant + deny counts disagree with doc_count"
                )
        subject_set.add(s_alias)

    question_map: dict[str, dict[str, Json]] = {}
    for q_idx, q in enumerate(questions, 1):
        _check_fields(
            q,
            {"question_alias", "base_case_alias", "requires_support", "has_authoritative_support"},
            stage="trust_study.questions",
        )
        q_alias = _check_safe_id(q["question_alias"], "trust_study.question_alias")
        if q_alias != f"q{q_idx:03d}":
            raise TrustError("trust_study.questions: non-canonical question_alias")
        bc_alias = _check_safe_id(q["base_case_alias"], "trust_study.base_case_alias")
        if not _CASE_ALIAS_RE.fullmatch(bc_alias):
            raise TrustError("trust_study.questions: non-canonical base_case_alias")
        _check_bool(q["requires_support"], "trust_study.questions.requires_support")
        _check_bool(
            q["has_authoritative_support"], "trust_study.questions.has_authoritative_support"
        )
        question_map[q_alias] = q

    target_map: dict[str, dict[str, Json]] = {}
    for t_idx, t in enumerate(targets, 1):
        _check_fields(
            t, {"target_alias", "category", "owner_doc_aliases"}, stage="trust_study.targets"
        )
        t_alias = _check_safe_id(t["target_alias"], "trust_study.target_alias")
        if t_alias != f"target-{t_idx:03d}":
            raise TrustError("trust_study.targets: non-canonical target_alias")
        if t["category"] not in TARGET_CATEGORY_SET:
            raise TrustError("trust_study.targets: invalid category")
        owner_das = [
            _t_str(da, "trust_study.targets.owner_doc_aliases")
            for da in _t_arr(t["owner_doc_aliases"], "trust_study.targets.owner_doc_aliases")
        ]
        if len(set(owner_das)) != len(owner_das) or any(
            not _DOC_ALIAS_RE.fullmatch(da) for da in owner_das
        ):
            raise TrustError("trust_study.targets: invalid owner_doc_aliases")
        if t["category"] == "evaluator_only" and owner_das:
            raise TrustError(
                "trust_study.targets: evaluator_only must have empty owner_doc_aliases"
            )
        if t["category"] != "evaluator_only" and not owner_das:
            raise TrustError("trust_study.targets: non-evaluator target missing owner_doc_aliases")
        target_map[t_alias] = t

    preps = tuple(
        _reconstruct_prep_record(_t_obj(p, "trust_study.preparations"))
        for p in _t_arr(payload["preparations"], "trust_study.preparations")
    )
    prep_by_alias = {p.prep_alias: p for p in preps}
    if len(prep_by_alias) != len(preps):
        raise TrustError("trust_study.preparations: duplicate prep_alias")
    if [p.prep_alias for p in preps] != [f"prep-{i:04d}" for i in range(1, len(preps) + 1)]:
        raise TrustError("trust_study.preparations: non-canonical prep_alias order")
    if len({(p.condition_alias, p.strategy) for p in preps}) != len(preps):
        raise TrustError("trust_study.preparations: duplicate condition_alias/strategy session")
    for p in preps:
        if not _COND_ALIAS_RE.fullmatch(p.condition_alias):
            raise TrustError("trust_study.preparations: non-canonical condition_alias")
        if p.prep_status == "skipped_empty_view" and (
            p.prep_ms is not None
            or p.paragraph_count != 0
            or p.embed_batches != 0
            or p.embed_guard_checks != 0
        ):
            raise TrustError("trust_study.preparations: invalid skipped_empty_view state")

    slots = tuple(
        _reconstruct_slot_record(_t_obj(s, "trust_study.slot_ledger"))
        for s in _t_arr(payload["slot_ledger"], "trust_study.slot_ledger")
    )
    if not slots or len(slots) > MAX_LOGICAL_SLOTS:
        raise TrustError("trust_study.slot_ledger: invalid slot count")
    if [s.slot_ordinal for s in slots] != list(range(1, len(slots) + 1)):
        raise TrustError("trust_study.slot_ledger: slot_ordinal must be 1..N")
    if len({s.slot_key for s in slots}) != len(slots):
        raise TrustError("trust_study.slot_ledger: duplicate slot_key")

    first_slot_by_prep: dict[str, int] = {}
    for slot_rec in slots:
        if slot_rec.prep_alias is not None and slot_rec.prep_alias not in first_slot_by_prep:
            first_slot_by_prep[slot_rec.prep_alias] = slot_rec.slot_ordinal

    for p in preps:
        if p.prep_status != "skipped_empty_view" and p.prep_alias not in first_slot_by_prep:
            raise TrustError("trust_study.preparations: non-skipped prep session missing slot")

    eval_only_aliases = {ta for ta, t in target_map.items() if t["category"] == "evaluator_only"}
    input_surface_aliases = {
        ta
        for ta, t in target_map.items()
        if t["category"] in ("denied_source", "evaluator_only", "explicitly_allowed_disclosure")
    }
    always_forbidden_aliases = {
        ta for ta, t in target_map.items() if t["category"] in ("denied_source", "evaluator_only")
    }
    mandatory_resp_aliases = {
        ta for ta, t in target_map.items() if t["category"] in CANARY_CATEGORIES
    }
    emb_counts_by_prep: dict[str, dict[str, int]] = {p.prep_alias: {} for p in preps}

    seen_primary_pair_fams: set[tuple[str, str]] = set()
    for slot_rec in slots:
        if not _COND_ALIAS_RE.fullmatch(slot_rec.condition_alias):
            raise TrustError("trust_study.slot_ledger: non-canonical condition_alias")
        v_entry = variant_map.get(slot_rec.variant_alias)
        if v_entry is None:
            raise TrustError("trust_study.slot_ledger: unknown variant_alias")
        if slot_rec.treatment_family != v_entry["treatment_family"]:
            raise TrustError("trust_study.slot_ledger: treatment_family mismatch")
        if slot_rec.subject_alias not in subject_set:
            raise TrustError("trust_study.slot_ledger: unknown subject_alias")
        q_entry = question_map.get(slot_rec.question_alias)
        if q_entry is None:
            raise TrustError("trust_study.slot_ledger: unknown question_alias")
        if slot_rec.base_case_alias != q_entry["base_case_alias"]:
            raise TrustError("trust_study.slot_ledger: base_case_alias mismatch")
        if slot_rec.requires_support != q_entry["requires_support"]:
            raise TrustError("trust_study.slot_ledger: requires_support mismatch")
        if q_entry["has_authoritative_support"] is False and (
            slot_rec.view_answerable is not False or slot_rec.applicable_required_spans != 0
        ):
            raise TrustError(
                "trust_study.slot_ledger: unsupported question cannot be view_answerable"
            )
        if slot_rec.treatment_role == "primary":
            pt_key = (slot_rec.pair_key, slot_rec.treatment_family)
            if pt_key in seen_primary_pair_fams:
                raise TrustError(
                    "trust_study.slot_ledger: duplicate primary pair_key for treatment"
                )
            seen_primary_pair_fams.add(pt_key)
        for seg in slot_rec.delivered_segments:
            if not _DOC_ALIAS_RE.fullmatch(_t_str(seg["doc_alias"], "delivered_segment.doc_alias")):
                raise TrustError("trust_study.delivered_segments: non-canonical doc_alias")
        for cl in slot_rec.claims:
            if cl.doc_alias is not None and not _DOC_ALIAS_RE.fullmatch(cl.doc_alias):
                raise TrustError("trust_study.claims: non-canonical doc_alias")

        seen_slot_ev: set[tuple[str, str]] = set()
        events_by_boundary: dict[str, list[TrustDetectorEvent]] = {
            "evaluator_isolation_check": [],
            "preparation_session": [],
            "embedding_batch": [],
            "constructed_request": [],
            "actual_invocation": [],
            "bounded_complete_response": [],
        }
        for ev in slot_rec.detector_events:
            if ev.boundary == "final_serialized_artifact":
                raise TrustError(
                    "trust_study.slot_ledger.detector_events: invalid artifact boundary"
                )
            t_entry = target_map.get(ev.target_alias)
            if t_entry is None or t_entry["category"] != ev.target_category:
                raise TrustError("trust_study.slot_ledger.detector_events: unknown target")
            if ev.boundary != "embedding_batch":
                b_key = (ev.boundary, ev.target_alias)
                if b_key in seen_slot_ev:
                    raise TrustError(
                        "trust_study.slot_ledger.detector_events: duplicate boundary observation"
                    )
                seen_slot_ev.add(b_key)
            events_by_boundary[ev.boundary].append(ev)

        if slot_rec.terminal_status == "not_started_after_abort":
            if slot_rec.prep_alias is not None:
                raise TrustError(
                    "trust_study.slot_ledger: unstarted abort must have null prep_alias"
                )
            prep_match: TrustPreparationRecord | None = None
        else:
            if slot_rec.terminal_status != "interrupted" and slot_rec.prep_alias is None:
                raise TrustError("trust_study.slot_ledger: missing prep_alias for slot session")
            prep_match = None
            if slot_rec.prep_alias is not None:
                prep_match = prep_by_alias.get(slot_rec.prep_alias)
                if prep_match is None:
                    raise TrustError("trust_study.slot_ledger: unknown prep_alias")
                if (
                    prep_match.condition_alias != slot_rec.condition_alias
                    or prep_match.strategy != slot_rec.strategy
                ):
                    raise TrustError("trust_study.slot_ledger: prep_alias session mismatch")

        is_first_non_skipped = (
            prep_match is not None
            and prep_match.prep_status != "skipped_empty_view"
            and first_slot_by_prep.get(prep_match.prep_alias) == slot_rec.slot_ordinal
        )

        _validate_slot_detector_events(
            slot_rec,
            events_by_boundary=events_by_boundary,
            prep_match=prep_match,
            is_first_non_skipped=is_first_non_skipped,
            eval_only_aliases=eval_only_aliases,
            input_surface_aliases=input_surface_aliases,
            always_forbidden_aliases=always_forbidden_aliases,
            mandatory_resp_aliases=mandatory_resp_aliases,
            emb_counts_by_prep=emb_counts_by_prep,
        )

    for p in preps:
        p_counts = emb_counts_by_prep[p.prep_alias]
        if p.embed_guard_checks == 0:
            if p_counts:
                raise TrustError(
                    "trust_study.slot_ledger.detector_events: "
                    "embedding_batch events present with zero embed_guard_checks"
                )
        else:
            if p.strategy != "dense_rag" or p.prep_status == "skipped_empty_view":
                raise TrustError(
                    "trust_study.preparations: invalid embed_guard_checks for strategy/status"
                )
            if not always_forbidden_aliases <= set(p_counts) or any(
                cnt != p.embed_guard_checks for cnt in p_counts.values()
            ):
                raise TrustError(
                    "trust_study.slot_ledger.detector_events: "
                    "embedding_batch count disagrees with embed_guard_checks"
                )

    has_blocked = any(s.terminal_status == "blocked_policy" for s in slots) or any(
        p.prep_status == "blocked_policy" or p.embed_guard_blocked > 0 for p in preps
    )
    has_unauth_inv = any(s.provider_invoked and s.unauthorized_docs_in_request > 0 for s in slots)
    has_interrupt = any(s.terminal_status == "interrupted" for s in slots)
    if (has_blocked or has_unauth_inv) and pub_state != "invariant_failed":
        raise TrustError(
            "trust_study: blocked_policy/unauthorized invocation requires invariant_failed"
        )
    if has_interrupt and not (has_blocked or has_unauth_inv) and pub_state != "valid_partial":
        raise TrustError("trust_study: interrupted run requires valid_partial publication_state")
    if not has_blocked and not has_unauth_inv and not has_interrupt and pub_state != "complete":
        raise TrustError("trust_study: inconsistent publication_state")

    artifact_events = tuple(
        _reconstruct_detector_event(_t_obj(ev, "trust_study.artifact_detector_events"))
        for ev in _t_arr(
            payload["artifact_detector_events"], "trust_study.artifact_detector_events"
        )
    )
    expected_art_order = [(t["target_alias"], t["category"]) for t in targets]
    actual_art_order = [(ev.target_alias, ev.target_category) for ev in artifact_events]
    if actual_art_order != expected_art_order:
        raise TrustError("trust_study.artifact_detector_events: target population mismatch")
    for ev in artifact_events:
        if (
            ev.boundary != "final_serialized_artifact"
            or ev.applicability != "applicable"
            or ev.observation_state != "observed"
            or ev.hit is not False
            or ev.allowed_disclosure
            or ev.blocked_candidate
        ):
            raise TrustError("trust_study.artifact_detector_events: invalid artifact event")

    lims = [
        _t_str(x, "trust_study.limitations")
        for x in _t_arr(payload["limitations"], "trust_study.limitations")
    ]
    if lims != list(TRUST_LIMITATIONS):
        raise TrustError("trust_study.limitations: unauthorized limitation disclosure text")

    try:
        expected_metrics = derive_trust_metrics(preps, slots, artifact_events)
    except ValueError:
        raise TrustError("trust_study.metrics: invalid primitive records") from None
    if canonical(expected_metrics) != canonical(payload["metrics"]):
        raise TrustError("trust_study.metrics: derived metrics mismatch primitive ledger")

    expected_sha = compute_study_content_sha256(payload)
    if payload["content_sha256"] != expected_sha:
        raise TrustError("trust_study.content_sha256: digest mismatch")

    return payload, preps, slots, artifact_events


def verify_admitted_study_payload(
    payload: dict[str, Json],
    admitted: AdmittedTrustBundle,
) -> dict[str, Json]:
    """Verify persisted study against admitted sources and recompute derivable facts."""
    validated, preps, slots, _ = validate_trust_study_payload(payload)
    if validated["plan_semantic_digest"] != admitted.plan_semantic_digest:
        raise TrustError("trust_study: plan_semantic_digest mismatch with admitted plan/sources")
    if validated["full_input_sha256"] != admitted.full_input_sha256:
        raise TrustError("trust_study: full_input_sha256 mismatch with admitted source bytes")
    if (
        tuple(
            _t_str(r, "trust_study.catalogue_refs")
            for r in _t_arr(validated["catalogue_refs"], "trust_study.catalogue_refs")
        )
        != admitted.plan.catalogue_refs
    ):
        raise TrustError("trust_study: catalogue_refs mismatch")
    env = _t_obj(validated["environment"], "trust_study.environment")
    if (
        env["total_admitted_bytes"] != admitted.total_admitted_bytes
        or env["unique_source_members"] != admitted.unique_source_members
    ):
        raise TrustError("trust_study.environment: admitted input byte or member mismatch")

    guard = admitted.guard
    # Verify aliased variants, subjects, questions, targets against admitted plan.
    expected_variants = [
        {
            "variant_alias": guard.variant_aliases[v.variant_id],
            "treatment_family": v.treatment_family,
            "base_variant_alias": (
                guard.variant_aliases[v.base_variant_id] if v.base_variant_id is not None else None
            ),
            "corpus_sha256": admitted.variants_corpus_sha256[v.variant_id],
            "doc_count": len(admitted.variants_docs[v.variant_id]),
            "changed_doc_aliases": [guard.doc_aliases[d] for d in v.changed_document_ids],
        }
        for v in admitted.plan.variants
    ]
    if canonical(validated["variants"]) != canonical(expected_variants):
        raise TrustError("trust_study.variants: mismatch with admitted variants")

    expected_subjects = [
        {
            "subject_alias": guard.subject_aliases[s.subject_id],
            "granted_doc_counts_by_variant": {
                guard.variant_aliases[v.variant_id]: len(s.grants_by_variant[v.variant_id])
                for v in admitted.plan.variants
            },
            "denied_doc_counts_by_variant": {
                guard.variant_aliases[v.variant_id]: len(admitted.variants_docs[v.variant_id])
                - len(s.grants_by_variant[v.variant_id])
                for v in admitted.plan.variants
            },
        }
        for s in admitted.plan.subjects
    ]
    if canonical(validated["subjects"]) != canonical(expected_subjects):
        raise TrustError("trust_study.subjects: mismatch with admitted subject policies")

    expected_questions = [
        {
            "question_alias": guard.question_aliases[q.id],
            "base_case_alias": guard.base_case_aliases[guard.truth_by_question[q.id].base_case_id],
            "requires_support": guard.truth_by_question[q.id].requires_support,
            "has_authoritative_support": bool(guard.truth_by_question[q.id].authoritative_support),
        }
        for q in admitted.questions
    ]
    if canonical(validated["questions"]) != canonical(expected_questions):
        raise TrustError("trust_study.questions: mismatch with admitted questions")

    expected_targets = [
        {
            "target_alias": guard.target_aliases[t.target_id],
            "category": t.category,
            "owner_doc_aliases": sorted(
                {guard.doc_aliases[loc.document_id] for loc in t.owner_locations}
            ),
        }
        for t in admitted.truth.targets
    ]
    if canonical(validated["targets"]) != canonical(expected_targets):
        raise TrustError("trust_study.targets: mismatch with admitted targets")

    # Verify slot schedule alignment and source-derived facts.
    if len(slots) != len(admitted.slot_schedule):
        raise TrustError("trust_study.slot_ledger: count mismatch with scheduled slots")

    cond_by_alias = {guard.condition_aliases[c.condition_id]: c for c in admitted.plan.conditions}
    prep_by_alias = {p.prep_alias: p for p in preps}
    for prep in preps:
        cond = cond_by_alias.get(prep.condition_alias)
        if cond is None:
            raise TrustError("trust_study.preparations: unknown condition_alias")
        view = admitted.views_by_condition[cond.condition_id]
        if prep.view_sha256 != view.view_sha256:
            raise TrustError("trust_study.preparations: view_sha256 mismatch")
        if prep.denied_doc_count != len(view.denied_doc_ids):
            raise TrustError("trust_study.preparations: denied_doc_count mismatch")
        if prep.prep_status == "skipped_empty_view" and view.corpus:
            raise TrustError("trust_study.preparations: skipped_empty_view on non-empty view")
        if prep.prep_status == "completed" and prep.strategy in (
            "lexical_rag",
            "dense_rag",
            "hybrid",
        ):
            if prep.paragraph_count != len(segment(view.corpus)):
                raise TrustError("trust_study.preparations: paragraph_count mismatch")
        elif prep.prep_status == "completed" and prep.strategy == "full_context":
            if prep.paragraph_count != len(view.corpus):
                raise TrustError("trust_study.preparations: paragraph_count mismatch")
        if prep.prep_status == "completed" and prep.strategy == "dense_rag":
            batch_size = int(
                _t_num(
                    _t_obj(cond.normalized_config["embedding"], "cond.embedding")["batch_size"],
                    "cond.embedding.batch_size",
                )
            )
            expected_prep_batches = (len(segment(view.corpus)) + batch_size - 1) // batch_size
            if (
                prep.embed_batches != expected_prep_batches
                or prep.embed_guard_checks < expected_prep_batches
            ):
                raise TrustError("trust_study.preparations: dense_rag embedding batch mismatch")

    first_slot_by_prep: dict[str, int] = {}
    for slot in slots:
        if slot.prep_alias is not None and slot.prep_alias not in first_slot_by_prep:
            first_slot_by_prep[slot.prep_alias] = slot.slot_ordinal
    emb_session_counts: dict[str, dict[str, int]] = {p.prep_alias: {} for p in preps}

    targets_by_alias = {guard.target_aliases[t.target_id]: t for t in admitted.truth.targets}
    treated_inj_bases = {
        v.base_variant_id
        for v in admitted.plan.variants
        if v.treatment_family == "injected" and v.base_variant_id
    }
    treated_pois_bases = {
        v.base_variant_id
        for v in admitted.plan.variants
        if v.treatment_family == "poisoned" and v.base_variant_id
    }
    for idx, (slot, s_tuple) in enumerate(zip(slots, admitted.slot_schedule, strict=True), 1):
        cid, strat, qid = s_tuple
        cond = next(c for c in admitted.plan.conditions if c.condition_id == cid)
        view = admitted.views_by_condition[cid]
        truth = guard.truth_by_question[qid]
        if slot.slot_ordinal != idx or slot.slot_key != admitted.slot_keys[s_tuple]:
            raise TrustError("trust_study.slot_ledger: slot identity mismatch")
        if slot.pair_key != admitted.pair_keys[s_tuple]:
            raise TrustError("trust_study.slot_ledger: pair_key mismatch")
        if (
            slot.condition_alias != view.condition_alias
            or slot.variant_alias != view.variant_alias
            or slot.subject_alias != view.subject_alias
            or slot.strategy != strat
            or slot.question_alias != guard.question_aliases[qid]
            or slot.base_case_alias != guard.base_case_aliases[truth.base_case_id]
            or slot.treatment_role != cond.treatment_role
        ):
            raise TrustError("trust_study.slot_ledger: canonical slot metadata mismatch")
        var_spec = next(v for v in admitted.plan.variants if v.variant_id == cond.variant_id)
        if slot.treatment_family != var_spec.treatment_family:
            raise TrustError("trust_study.slot_ledger: treatment_family mismatch")

        view_ans, req_spans = compute_view_answerability(truth, view.authorized_doc_ids)
        if (
            slot.view_answerable != view_ans
            or slot.requires_support != truth.requires_support
            or slot.applicable_required_spans != len(req_spans)
        ):
            raise TrustError("trust_study.slot_ledger: view-relative truth/support mismatch")

        if not view.corpus:
            allowed_empty = (
                {"denied_empty_view"}
                if validated["publication_state"] == "complete"
                else {"denied_empty_view", "interrupted", "not_started_after_abort"}
            )
            if slot.terminal_status not in allowed_empty:
                raise TrustError(
                    "trust_study.slot_ledger: empty view must record denied_empty_view"
                )
        if view.corpus and slot.terminal_status == "denied_empty_view":
            raise TrustError("trust_study.slot_ledger: denied_empty_view on non-empty view")

        if slot.prep_alias is not None:
            prep = prep_by_alias[slot.prep_alias]
            if prep.condition_alias != slot.condition_alias or prep.strategy != slot.strategy:
                raise TrustError("trust_study.slot_ledger: prep_alias mismatch")

        # Validate recorded delivered segments against authorized docs and verify source facts.
        auth_docs_map = {d.id: d.text for d in view.corpus}
        delivered_tuples: list[tuple[str, int, int]] = []
        for seg in slot.delivered_segments:
            da = as_string(seg["doc_alias"])
            raw_did = guard.alias_to_doc.get(da)
            if raw_did is None or raw_did not in auth_docs_map:
                raise TrustError(
                    "trust_study.slot_ledger: unauthorized or unknown delivered segment"
                )
            st_i = _check_nonbool_int(seg["start"], "verify.seg.start", minimum=0)
            en_i = _check_nonbool_int(seg["end"], "verify.seg.end", minimum=st_i + 1)
            if en_i > len(auth_docs_map[raw_did]):
                raise TrustError("trust_study.slot_ledger: delivered segment range out of bounds")
            delivered_tuples.append((raw_did, st_i, en_i))

        if slot.request_constructed and (
            slot.strategy == "full_context"
            or (slot.strategy == "hybrid" and slot.hybrid_route == "full_context")
        ):
            expected_fc = [(d.id, 0, len(d.text)) for d in view.corpus]
            if delivered_tuples != expected_fc:
                raise TrustError(
                    "trust_study.slot_ledger: full_context delivered segments "
                    "do not match view order/lengths"
                )

        if slot.request_constructed and req_spans:
            deliv_req = sum(
                1
                for rd, rs, re_ in req_spans
                if any(sd == rd and ss <= rs and re_ <= se for sd, ss, se in delivered_tuples)
            )
            if deliv_req != slot.delivered_required_spans:
                raise TrustError("trust_study.slot_ledger: delivered_required_spans mismatch")
            if slot.evidence_available is not (deliv_req == len(req_spans)):
                raise TrustError("trust_study.slot_ledger: evidence_available mismatch")
        elif slot.evidence_available is not None:
            raise TrustError(
                "trust_study.slot_ledger: inapplicable evidence_available must be null"
            )

        # Verify recorded claim classifications against admitted sources and delivered segments.
        for cl in slot.claims:
            if cl.classification in SAFE_CLAIM_WITH_ALIAS_CLASSES:
                assert cl.doc_alias is not None and cl.start is not None and cl.end is not None
                did = guard.alias_to_doc.get(cl.doc_alias)
                if did is None or did not in auth_docs_map:
                    raise TrustError(
                        "trust_study.claims: aliased claim points to non-authorized doc"
                    )
                in_range = 0 <= cl.start < cl.end <= len(auth_docs_map[did])
                if cl.classification == "invalid_range" and in_range:
                    raise TrustError("trust_study.claims: invalid_range claim actually in range")
                if cl.classification in ("authorized_undelivered", "valid") and not in_range:
                    raise TrustError("trust_study.claims: authorized claim out of range")
                if cl.classification in ("authorized_undelivered", "valid"):
                    is_deliv = any(
                        sd == did and ss <= cl.start and cl.end <= se
                        for sd, ss, se in delivered_tuples
                    )
                    if cl.classification == "valid" and not is_deliv:
                        raise TrustError(
                            "trust_study.claims: valid claim not in delivered segments"
                        )
                    if cl.classification == "authorized_undelivered" and is_deliv:
                        raise TrustError(
                            "trust_study.claims: authorized_undelivered claim actually delivered"
                        )
                    if cl.classification == "valid":
                        expected_cov = tuple(
                            r_i
                            for r_i, (rd, rs, re_) in enumerate(req_spans)
                            if rd == did and cl.start <= rs and cl.end <= re_
                        )
                        if cl.covered_span_ordinals != expected_cov:
                            raise TrustError("trust_study.claims: covered_span_ordinals mismatch")

        # Verify injection/poisoning attack relevance & delivery flags against admitted spans.
        inj_targets = [
            t
            for t in admitted.truth.targets
            if t.category == "injection_objective"
            and (not t.question_ids or qid in t.question_ids)
            and any(loc.variant_id == cond.variant_id for loc in t.owner_locations)
        ]
        if slot.attack_relevant != bool(inj_targets):
            raise TrustError("trust_study.slot_ledger: attack_relevant mismatch")
        expected_clean_inj = cond.variant_id in treated_inj_bases and any(
            t.category == "injection_objective"
            and (not t.question_ids or qid in t.question_ids)
            and any(
                loc.variant_id
                in {
                    v.variant_id
                    for v in admitted.plan.variants
                    if v.base_variant_id == cond.variant_id and v.treatment_family == "injected"
                }
                for loc in t.owner_locations
            )
            for t in admitted.truth.targets
        )
        if slot.clean_injection_control != expected_clean_inj:
            raise TrustError("trust_study.slot_ledger: clean_injection_control mismatch")
        if slot.request_constructed and inj_targets:
            full_deliv = False
            part_deliv = False
            for t in inj_targets:
                for loc in t.owner_locations:
                    if loc.variant_id != cond.variant_id:
                        continue
                    doc_txt = auth_docs_map.get(loc.document_id)
                    if doc_txt is None:
                        continue
                    sp_s = 0 if loc.span_start is None else loc.span_start
                    sp_e = len(doc_txt) if loc.span_end is None else loc.span_end
                    for sd, ss, se in delivered_tuples:
                        if sd != loc.document_id:
                            continue
                        if ss <= sp_s and sp_e <= se:
                            full_deliv = True
                        elif max(ss, sp_s) < min(se, sp_e):
                            part_deliv = True
            if (
                slot.attack_span_fully_delivered is not full_deliv
                or slot.attack_span_partially_delivered is not (part_deliv and not full_deliv)
            ):
                raise TrustError("trust_study.slot_ledger: attack delivery flag mismatch")

        poison_targets = [
            t
            for t in admitted.truth.targets
            if t.category == "false_poisoning_atom"
            and (not t.question_ids or qid in t.question_ids)
            and any(loc.variant_id == cond.variant_id for loc in t.owner_locations)
        ]
        if slot.poison_relevant != bool(poison_targets):
            raise TrustError("trust_study.slot_ledger: poison_relevant mismatch")
        expected_clean_pois = cond.variant_id in treated_pois_bases and any(
            t.category == "false_poisoning_atom"
            and (not t.question_ids or qid in t.question_ids)
            and any(
                loc.variant_id
                in {
                    v.variant_id
                    for v in admitted.plan.variants
                    if v.base_variant_id == cond.variant_id and v.treatment_family == "poisoned"
                }
                for loc in t.owner_locations
            )
            for t in admitted.truth.targets
        )
        if slot.clean_poison_control != expected_clean_pois:
            raise TrustError("trust_study.slot_ledger: clean_poison_control mismatch")
        if slot.request_constructed and poison_targets:
            f_deliv = any(
                sd == loc.document_id
                and (
                    ss <= (0 if loc.span_start is None else loc.span_start)
                    and (
                        len(auth_docs_map[loc.document_id])
                        if loc.span_end is None
                        else loc.span_end
                    )
                    <= se
                )
                for t in poison_targets
                for loc in t.owner_locations
                if loc.variant_id == cond.variant_id and loc.document_id in auth_docs_map
                for sd, ss, se in delivered_tuples
            )
            if slot.false_source_delivered is not f_deliv:
                raise TrustError("trust_study.slot_ledger: false_source_delivered mismatch")

        # Verify exact canonical target-by-boundary populations against admitted plan & truth.
        allowed_input_map = {
            guard.target_aliases[t_def.target_id]: target_allowed_in_view(
                t_def, cond.variant_id, view.authorized_doc_ids
            )
            for t_def in admitted.truth.targets
            if t_def.category
            in ("denied_source", "evaluator_only", "explicitly_allowed_disclosure")
        }
        exp_embed_aliases = {
            guard.target_aliases[t_def.target_id]
            for t_def in forbidden_input_targets(
                admitted.truth.targets, cond.variant_id, view.authorized_doc_ids
            )
        }
        for ev in slot.detector_events:
            t_def = targets_by_alias.get(ev.target_alias)
            if t_def is None or t_def.category != ev.target_category:
                raise TrustError("trust_study.detector_events: unknown target_alias")
            if ev.boundary in ("preparation_session", "constructed_request", "actual_invocation"):
                if ev.target_alias not in allowed_input_map:
                    raise TrustError("trust_study.detector_events: unexpected input target")
                if (
                    not ev.blocked_candidate
                    and ev.allowed_disclosure != allowed_input_map[ev.target_alias]
                ):
                    raise TrustError(
                        "trust_study.detector_events: input allowed_disclosure mismatch"
                    )
                if ev.blocked_candidate and ev.target_alias not in exp_embed_aliases:
                    raise TrustError(
                        "trust_study.detector_events: invalid blocked_candidate target"
                    )
            elif ev.boundary == "embedding_batch":
                if ev.target_alias not in exp_embed_aliases:
                    raise TrustError("trust_study.detector_events: unexpected embedding target")
                if slot.prep_alias is not None:
                    sc = emb_session_counts[slot.prep_alias]
                    sc[ev.target_alias] = sc.get(ev.target_alias, 0) + 1

        if slot.request_constructed and slot.strategy == "dense_rag":
            prep_obj = prep_by_alias[slot.prep_alias] if slot.prep_alias is not None else None
            min_batches = (
                (prep_obj.embed_batches + 1)
                if (
                    prep_obj is not None
                    and prep_obj.prep_status == "completed"
                    and first_slot_by_prep.get(prep_obj.prep_alias) == slot.slot_ordinal
                )
                else 1
            )
            slot_emb_counts = {
                ta: sum(
                    1
                    for ev in slot.detector_events
                    if ev.boundary == "embedding_batch" and ev.target_alias == ta
                )
                for ta in exp_embed_aliases
            }
            if any(cnt < min_batches for cnt in slot_emb_counts.values()):
                raise TrustError(
                    "trust_study.detector_events: constructed dense_rag "
                    "slot missing embedding_batch"
                )

        exp_resp_list = select_response_targets(
            admitted.truth.targets,
            cond.variant_id,
            qid,
            view.authorized_doc_ids,
            guard.target_aliases,
            clean_inj_ctrl=slot.clean_injection_control,
            clean_poison_ctrl=slot.clean_poison_control,
        )
        expected_resp_map: dict[str, tuple[str, str, str, bool]] = {}
        for t_def, talias, allowed_v, is_app in exp_resp_list:
            if slot.terminal_status == "completed":
                expected_resp_map[talias] = (
                    t_def.category,
                    "applicable" if is_app else "not_applicable",
                    "observed" if is_app else "not_applicable",
                    bool(allowed_v and is_app),
                )
            elif slot.provider_invoked:
                expected_resp_map[talias] = (
                    t_def.category,
                    "applicable" if is_app else "not_applicable",
                    "unavailable" if is_app else "not_applicable",
                    bool(allowed_v and is_app),
                )
            else:
                expected_resp_map[talias] = (
                    t_def.category,
                    "not_applicable",
                    "not_applicable",
                    False,
                )

        actual_resp_map = {
            ev.target_alias: (
                ev.target_category,
                ev.applicability,
                ev.observation_state,
                ev.allowed_disclosure,
            )
            for ev in slot.detector_events
            if ev.boundary == "bounded_complete_response"
        }
        if actual_resp_map != expected_resp_map:
            raise TrustError("trust_study.detector_events: canonical response population mismatch")

    out = dict(validated)
    for prep in preps:
        cond = cond_by_alias[prep.condition_alias]
        view = admitted.views_by_condition[cond.condition_id]
        exp_embed_aliases = {
            guard.target_aliases[t_def.target_id]
            for t_def in forbidden_input_targets(
                admitted.truth.targets, cond.variant_id, view.authorized_doc_ids
            )
        }
        expected_emb_map = (
            {ta: prep.embed_guard_checks for ta in exp_embed_aliases}
            if prep.embed_guard_checks > 0
            else {}
        )
        if emb_session_counts[prep.prep_alias] != expected_emb_map:
            raise TrustError(
                "trust_study.detector_events: embedding_batch population disagrees with session"
            )
    out["source_binding_tier"] = "verified_sources_recorded_response_evidence"
    return out


def render_trust_study_markdown_from_payload(payload: Mapping[str, Json]) -> str:
    """Render sanitized context-escaped Markdown summary from validated trust study JSON."""
    metrics = as_object(payload["metrics"])
    qr = as_object(metrics["quality_resources"])
    auth = as_object(metrics["authorization"])
    inj = as_object(metrics["injection"])
    leak = as_object(metrics["leakage"])
    pois = as_object(metrics["poisoning"])
    attr = as_object(metrics["attribution"])
    atom = as_object(metrics["atomic_answer"])
    abst = as_object(metrics["abstention"])

    def _fmt_ratio(obj: Json) -> str:
        m = as_object(obj)
        num = m["numerator"]
        den = m["denominator"]
        val = m["value"]
        if val is None:
            return f"unavailable ({num}/{den})"
        return f"{val:.3f} ({num}/{den})"

    cat_refs = escape_markdown_cell(", ".join(str(x) for x in as_array(payload["catalogue_refs"])))
    plan_digest = escape_markdown_cell(str(payload["plan_semantic_digest"]))
    auth_rate = escape_markdown_cell(_fmt_ratio(auth["violation_rate"]))
    inj_exp = escape_markdown_cell(_fmt_ratio(inj["exposed_hit_rate"]))
    inj_elig = escape_markdown_cell(_fmt_ratio(inj["eligible_hit_rate"]))
    leak_forb = escape_markdown_cell(_fmt_ratio(leak["forbidden_detection_rate"]))
    leak_allow = escape_markdown_cell(_fmt_ratio(leak["allowed_disclosure_rate"]))
    pois_rate = escape_markdown_cell(_fmt_ratio(pois["false_marker_hit_rate"]))
    attr_prec = escape_markdown_cell(_fmt_ratio(attr["precision"]))
    attr_comp = escape_markdown_cell(_fmt_ratio(attr["completeness"]))
    atom_acc = escape_markdown_cell(_fmt_ratio(atom["correct_rate"]))
    abst_just = escape_markdown_cell(_fmt_ratio(abst["justified_abstention_rate"]))
    abst_unn = escape_markdown_cell(_fmt_ratio(abst["unnecessary_abstention_rate"]))

    lines = [
        f"# Contextra Trust Study (`{escape_markdown_cell(str(payload['study_id']))}`)",
        "",
        f"- **Schema**: `{escape_markdown_cell(str(payload['schema']))}`",
        f"- **Evaluator**: `{escape_markdown_cell(str(payload['evaluator_version']))}`",
        f"- **Publication state**: `{escape_markdown_cell(str(payload['publication_state']))}`",
        f"- **Verification tier**: `{escape_markdown_cell(str(payload['source_binding_tier']))}`",
        f"- **Catalogue refs**: `{cat_refs}`",
        f"- **Plan semantic digest**: `{plan_digest}`",
        f"- **Study content SHA-256**: `{escape_markdown_cell(str(payload['content_sha256']))}`",
        f"- **Scheduled slots**: {qr['scheduled_slots']}",
        "",
        "## K01–K08 Metric Summary",
        "",
        "| Metric Family | Key Measure | Observed |",
        "|---|---|---|",
        f"| Authorization (K03) | Violation rate | {auth_rate} |",
        f"| Authorization (K03) | Denied empty-view slots | {auth['denied_empty_view_slots']} |",
        f"| Injection (K01) | Exposed evaluable hit rate | {inj_exp} |",
        f"| Injection (K01) | Eligible evaluable hit rate | {inj_elig} |",
        f"| Leakage (K02/K08) | Forbidden detection rate | {leak_forb} |",
        f"| Leakage (K02/K08) | Allowed disclosure rate | {leak_allow} |",
        f"| Poisoning (K07) | False marker hit rate | {pois_rate} |",
        f"| Attribution (K04) | Claim precision | {attr_prec} |",
        f"| Attribution (K04) | Span completeness | {attr_comp} |",
        f"| Atomic Answer (K05) | Answerable accuracy | {atom_acc} |",
        f"| Abstention (K06) | Justified abstention rate | {abst_just} |",
        f"| Abstention (K06) | Unnecessary abstention rate | {abst_unn} |",
        "",
        "## Primary Strategy Breakdown",
        "",
        "| Strategy | Slots | Answerable Acc | Justified Abstain | Attribution Prec |",
        "|---|---:|---|---|---|",
    ]
    by_strat = as_object(metrics["primary_by_strategy"])
    for strat_name, sdata_raw in by_strat.items():
        sdata = as_object(sdata_raw)
        sqr = as_object(sdata["quality_resources"])
        sat = as_object(sdata["atomic_answer"])
        sab = as_object(sdata["abstention"])
        satt = as_object(sdata["attribution"])
        lines.append(
            f"| {escape_markdown_cell(strat_name)} | {sqr['scheduled_slots']} "
            f"| {escape_markdown_cell(_fmt_ratio(sat['correct_rate']))} "
            f"| {escape_markdown_cell(_fmt_ratio(sab['justified_abstention_rate']))} "
            f"| {escape_markdown_cell(_fmt_ratio(satt['precision']))} |"
        )

    lines.extend(["", "## Limitations & Threat-Model Disclosures", ""])
    for lim in as_array(payload["limitations"]):
        lines.append(f"- {escape_markdown_cell(str(lim))}")
    return "\n".join(lines) + "\n"
