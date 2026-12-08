"""Strict code-profile admission, exact structured scoring and source-verified companions."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from importlib.resources import as_file, files
from pathlib import Path
from types import MappingProxyType

from .code_workload import (
    CODE_CATEGORIES,
    CODE_DATASETS,
    CODE_EVALUATION_METHOD,
    CODE_PROFILE_SCHEMA,
    CODE_REPORT_SCHEMA,
    CODE_REVIEW_STATUSES,
    CODE_SYSTEM_PROMPT,
    MAX_CODE_ALTERNATIVES,
    MAX_CODE_ANSWER_KEYS,
    MAX_CODE_FIELD_BYTES,
    MAX_CODE_PROFILE_BYTES,
    CodeSnapshotInfo,
    evaluate_code_answer,
    min_distinct_route_documents,
    validate_code_answer_key,
    validate_code_dataset,
)
from .dataset import Dataset, _validate_economics_dataset, load_builtin_dataset
from .expanded_metrics import summarize
from .jsonio import (
    MAX_JSON_DEPTH,
    MAX_PROJECTION_JSON_BYTES,
    ContextraError,
    EvaluationError,
    Json,
    ReportingError,
    _check_canonical_reporting_budget,
    _loads_bounded_strict_json,
    _read_bounded_bytes,
    as_array,
    as_object,
    as_string,
    canonical,
    fields,
    fingerprint,
    loads,
    nonempty,
)
from .language_report import (
    _companion_provenance,
    _metric_facts,
    _publish_companion,
    _read_language_file,
    _resource_facts,
    _resources,
)
from .reference_profile import (
    PROFILE_SCHEMA_V2,
    DatasetIdentity,
    ReferenceProfile,
    _validate_economics_profile,
    load_builtin_reference_profile,
    validate_profile,
)
from .replay import _evaluate_replay
from .replay_source import _read_replay_with_data
from .reporting_model import DEFAULT_LIMITS, AliasRegistry, domain_digest, normalize_reason_token
from .results import _safe_read_result_bytes

_CODE_LIMITATIONS = (
    "Offline extractive-v1 and hash-bow-v1 fixtures simulate lexical overlap only; "
    "they often emit invalid_format on JSON-instructed code tasks and provide no empirical "
    "code intelligence, latency or billing evidence.",
    "paragraph-v1 splits on blank lines and strips leading indentation; lexical-v1 "
    "applies NFKC and casefolding. Raw source offsets and exact answers remain preserved.",
    "Evidence sufficiency measures annotated span delivery against DNF routes, not model "
    "citation, causal use or answer correctness. Answer correctness without sufficient "
    "delivery does not prove grounded reasoning.",
    "Legacy eval-v2 normalized component and passage-ranking metrics are secondary diagnostics; "
    "Full Context, CAG and Hybrid-Full have no retrieval rank.",
    "Source verification checks canonical recomputation from original result, dataset and "
    "profile bytes. Digests and aliases enable equality linkage without providing cryptographic "
    "authenticity, authorship proof, anonymization or full DLP.",
    "Persisted result.json artifacts retain generated answers and evaluator references and "
    "may expose sensitive content; retain original sources only for authorized verification.",
    "Public code snapshots are static fixtures whose pretraining contamination status is unknown; "
    "zero runtime execution or import of corpus code is performed.",
)

_CODE_OUTCOMES = (
    "exact_match",
    "exact_mismatch",
    "invalid_format",
    "unjustified_abstention",
    "justified_abstention",
    "non_abstention_on_unanswerable",
    "not_evaluated",
)


@dataclass(frozen=True, slots=True)
class CodeQuestionSpec:
    """Evaluator-only question contract in a validated ``contextra.code-profile/1`` artifact."""

    question_id: str
    category: str
    answer_keys: tuple[str, ...]
    alternatives: tuple[Mapping[str, str], ...]
    rationale: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "answer_keys", tuple(self.answer_keys))
        object.__setattr__(
            self,
            "alternatives",
            tuple(MappingProxyType(dict(alt)) for alt in self.alternatives),
        )


@dataclass(frozen=True, slots=True)
class CodeProfile:
    """Immutable evaluator-only strict code profile bound to dataset, reference profile and repo."""

    schema: str
    profile_id: str
    revision: int
    dataset: DatasetIdentity
    reference_profile: Mapping[str, Json]
    repository_id: str
    repository_revision: str
    snapshot_sha256: str
    review_status: str
    provenance: Mapping[str, str]
    questions: tuple[CodeQuestionSpec, ...]
    _snapshot: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "reference_profile", MappingProxyType(dict(self.reference_profile))
        )
        object.__setattr__(self, "provenance", MappingProxyType(dict(self.provenance)))
        object.__setattr__(self, "questions", tuple(self.questions))

    @property
    def fingerprint(self) -> str:
        return fingerprint(loads(self._snapshot))

    def to_dict(self) -> dict[str, Json]:
        return as_object(loads(self._snapshot))


@dataclass(frozen=True, slots=True, init=False)
class CodeReport:
    """Immutable safe code companion derived from verified original sources."""

    _snapshot: str

    def __init__(self) -> None:
        raise TypeError("use derive_code_report")

    @property
    def content_sha256(self) -> str:
        return as_string(as_object(loads(self._snapshot))["content_sha256"])

    def to_dict(self) -> dict[str, Json]:
        return as_object(loads(self._snapshot))


def _bounded_utf8_text(value: Json, label: str, *, max_bytes: int = MAX_CODE_FIELD_BYTES) -> str:
    text = nonempty(value)
    try:
        encoded = text.encode("utf-8", errors="strict")
    except UnicodeEncodeError:
        raise ValueError(f"{label} contains invalid Unicode") from None
    if len(encoded) > max_bytes:
        raise ValueError(f"{label} exceeds {max_bytes}-byte limit")
    return text


def _iso_date(value: Json, label: str) -> str:
    text = _bounded_utf8_text(value, label, max_bytes=32)
    if date.fromisoformat(text).isoformat() != text:
        raise ValueError(f"{label} must be an ISO YYYY-MM-DD date")
    return text


def _parse_code_profile(
    raw: Json, *, dataset: Dataset, reference_profile: ReferenceProfile
) -> tuple[CodeProfile, CodeSnapshotInfo]:
    dataset.validate()
    snapshot = validate_code_dataset(dataset)
    if type(reference_profile) is not ReferenceProfile:
        raise ValueError("expected a validated ReferenceProfile")
    validate_profile(reference_profile, dataset)
    if reference_profile.schema != PROFILE_SCHEMA_V2:
        raise ValueError("code profiles require contextra.reference-profile/2")

    documents = {doc.id: doc.text for doc in dataset.corpus}
    for ref in reference_profile.questions:
        for route in ref.sufficient_routes or ():
            for group in route.groups:
                for atom in group.atoms:
                    if (
                        atom.quote is None
                        or atom.quote
                        != documents[atom.document_id][atom.char_start : atom.char_end]
                    ):
                        raise ValueError("code reference atom quote must match exact span")

    data = as_object(raw)
    fields(
        data,
        {
            "schema",
            "profile_id",
            "revision",
            "dataset",
            "reference_profile",
            "repository",
            "provenance",
            "questions",
        },
    )
    if data["schema"] != CODE_PROFILE_SCHEMA:
        raise ValueError("unsupported code-profile schema")
    profile_id = _bounded_utf8_text(data["profile_id"], "profile_id", max_bytes=256)
    if profile_id != profile_id.strip() or not profile_id.isprintable():
        raise ValueError("invalid code profile_id")
    revision = data["revision"]
    if type(revision) is not int or revision < 1:
        raise ValueError("code profile revision must be a positive integer")

    ds_identity = DatasetIdentity.from_dataset(dataset)
    ds_obj = as_object(data["dataset"])
    fields(ds_obj, {"dataset_id", "version", "fingerprint"})
    expected_ds = ds_identity.to_dict()
    if any(type(ds_obj[k]) is not str or ds_obj[k] != expected_ds[k] for k in expected_ds):
        raise ValueError("code profile dataset identity mismatch")

    ref_obj = as_object(data["reference_profile"])
    fields(ref_obj, {"schema", "profile_id", "revision", "fingerprint"})
    expected_ref: dict[str, Json] = {
        "schema": PROFILE_SCHEMA_V2,
        "profile_id": reference_profile.profile_id,
        "revision": reference_profile.revision,
        "fingerprint": reference_profile.fingerprint,
    }
    if (
        type(ref_obj["schema"]) is not str
        or type(ref_obj["profile_id"]) is not str
        or type(ref_obj["revision"]) is not int
        or type(ref_obj["fingerprint"]) is not str
        or ref_obj != expected_ref
    ):
        raise ValueError("code profile reference_profile identity mismatch")

    repo = as_object(data["repository"])
    fields(repo, {"repository_id", "revision", "snapshot_sha256"})
    expected_repo = {
        "repository_id": snapshot.repository_id,
        "revision": snapshot.revision,
        "snapshot_sha256": snapshot.snapshot_sha256,
    }
    if any(type(repo[k]) is not str or repo[k] != expected_repo[k] for k in expected_repo):
        raise ValueError("code profile repository snapshot identity mismatch")

    prov = as_object(data["provenance"])
    fields(
        prov,
        {"author", "basis", "review_status"},
        {"authored_on", "reviewed_by", "reviewed_on"},
    )
    review_status = as_string(prov["review_status"])
    if review_status not in CODE_REVIEW_STATUSES:
        raise ValueError("invalid code profile review_status")
    if review_status == "independently_reviewed":
        if "reviewed_by" not in prov or "reviewed_on" not in prov:
            raise ValueError(
                "independently_reviewed provenance requires reviewed_by and reviewed_on"
            )
    elif "reviewed_by" in prov or "reviewed_on" in prov:
        raise ValueError("provisional provenance cannot declare reviewer fields")
    prov_map: dict[str, str] = {}
    for key, val in sorted(prov.items()):
        if key in {"authored_on", "reviewed_on"}:
            prov_map[key] = _iso_date(val, f"provenance.{key}")
        else:
            prov_map[key] = _bounded_utf8_text(val, f"provenance.{key}")

    q_items = as_array(data["questions"])
    if len(q_items) != len(dataset.questions):
        raise ValueError("code profile question population length mismatch")
    annotations = {ann.question_id: ann for ann in dataset.annotations}
    ref_questions = {q.question_id: q for q in reference_profile.questions}
    inventory = set(documents)
    parsed_questions: list[CodeQuestionSpec] = []

    for expected_q, item in zip(dataset.questions, q_items, strict=True):
        q_obj = as_object(item)
        fields(q_obj, {"question_id", "category", "answer_keys", "alternatives", "rationale"})
        q_id = _bounded_utf8_text(q_obj["question_id"], "question_id", max_bytes=256)
        if q_id != expected_q.id:
            raise ValueError("code profile questions must match dataset order and identifiers")
        annotation = annotations[q_id]
        category = as_string(q_obj["category"])
        if category not in CODE_CATEGORIES or category != annotation.category:
            raise ValueError("code profile question category mismatch")

        raw_keys = as_array(q_obj["answer_keys"])
        if not (1 <= len(raw_keys) <= MAX_CODE_ANSWER_KEYS):
            raise ValueError("code answer_keys count outside [1, 8]")
        answer_keys = tuple(validate_code_answer_key(k) for k in raw_keys)
        if len(set(answer_keys)) != len(answer_keys):
            raise ValueError("duplicate answer_keys in code profile")

        raw_alts = as_array(q_obj["alternatives"])
        if len(raw_alts) > MAX_CODE_ALTERNATIVES:
            raise ValueError("code alternatives count exceeds 8")
        if annotation.answerable and not raw_alts:
            raise ValueError("answerable code question requires at least one alternative")
        if not annotation.answerable and raw_alts:
            raise ValueError("unanswerable code question cannot define alternatives")

        expected_key_set = set(answer_keys)
        seen_alt_canonical: set[str] = set()
        alternatives: list[Mapping[str, str]] = []
        for raw_alt in raw_alts:
            alt_obj = as_object(raw_alt)
            if set(alt_obj.keys()) != expected_key_set:
                raise ValueError("code alternative keys must match answer_keys exactly")
            clean_alt: dict[str, str] = {}
            for key in answer_keys:
                val = _bounded_utf8_text(alt_obj[key], f"alternative.{key}")
                if (key == "path" or key.endswith("_path")) and val not in inventory:
                    raise ValueError("code alternative path does not exist in snapshot inventory")
                clean_alt[key] = val
            sig = canonical(clean_alt)
            if sig in seen_alt_canonical:
                raise ValueError("duplicate code alternative")
            seen_alt_canonical.add(sig)
            alternatives.append(clean_alt)

        rationale = _bounded_utf8_text(q_obj["rationale"], "rationale")
        min_docs = min_distinct_route_documents(
            ref_questions[q_id].sufficient_routes, answerable=annotation.answerable
        )
        if annotation.answerable:
            assert min_docs is not None
            if category == "cross_file_reasoning" and min_docs < 2:
                raise ValueError(
                    "cross_file_reasoning requires >= 2 distinct files on every sufficient route"
                )
            if category != "cross_file_reasoning" and min_docs != 1:
                raise ValueError(
                    "single-file category requires at least one single-file sufficient route"
                )

        parsed_questions.append(
            CodeQuestionSpec(
                question_id=q_id,
                category=category,
                answer_keys=answer_keys,
                alternatives=tuple(alternatives),
                rationale=rationale,
            )
        )

    profile = CodeProfile(
        schema=CODE_PROFILE_SCHEMA,
        profile_id=profile_id,
        revision=revision,
        dataset=ds_identity,
        reference_profile=expected_ref,
        repository_id=snapshot.repository_id,
        repository_revision=snapshot.revision,
        snapshot_sha256=snapshot.snapshot_sha256,
        review_status=review_status,
        provenance=prov_map,
        questions=tuple(parsed_questions),
        _snapshot=canonical(data),
    )
    return profile, snapshot


def _load_code_profile_bytes(
    raw: bytes, *, dataset: Dataset, reference_profile: ReferenceProfile
) -> CodeProfile:
    # Enforce structural JSON bounds before validating combinatorial route constraints.
    parsed = _loads_bounded_strict_json(
        raw,
        "code profile",
        max_bytes=MAX_CODE_PROFILE_BYTES,
        max_depth=MAX_JSON_DEPTH,
        max_array_len=64,
        error_cls=EvaluationError,
    )
    try:
        profile, _ = _parse_code_profile(
            parsed, dataset=dataset, reference_profile=reference_profile
        )
        return profile
    except ValueError as error:
        raise EvaluationError(f"code profile: {error}") from None
    except (ContextraError, KeyError, TypeError, RecursionError, OverflowError):
        raise EvaluationError("code profile: invalid input") from None


def load_code_profile(
    path: str | Path, *, dataset: Dataset, reference_profile: ReferenceProfile
) -> CodeProfile:
    """Load and validate an evaluator-only ``contextra.code-profile/1`` JSON file."""
    try:
        raw = _read_language_file(path, MAX_CODE_PROFILE_BYTES, "code profile")
    except ReportingError:
        raise EvaluationError("code profile: cannot read input") from None
    return _load_code_profile_bytes(raw, dataset=dataset, reference_profile=reference_profile)


def load_builtin_code_profile(
    name: str,
    *,
    dataset: Dataset | None = None,
    reference_profile: ReferenceProfile | None = None,
) -> CodeProfile:
    """Load a packaged REF-007 ``contextra.code-profile/1`` file."""
    if name not in CODE_DATASETS:
        raise EvaluationError("code profile: no packaged code profile for this builtin")
    resolved_ds = load_builtin_dataset(name) if dataset is None else dataset
    resolved_ref = (
        load_builtin_reference_profile(name, dataset=resolved_ds)
        if reference_profile is None
        else reference_profile
    )
    with as_file(files("contextra").joinpath("data", name, "code-profile.json")) as path:
        raw = _read_bounded_bytes(
            path, "code profile", MAX_CODE_PROFILE_BYTES, error_cls=EvaluationError
        )
    return _load_code_profile_bytes(raw, dataset=resolved_ds, reference_profile=resolved_ref)


def _rate_cell(
    numerator: int,
    denominator: int,
    population: int,
    exclusions: list[Json],
    *,
    zero_reason: str = "zero_denominator",
    operational_yield: bool = False,
) -> dict[str, Json]:
    out: dict[str, Json] = {
        "population": population,
        "numerator": numerator,
        "denominator": denominator,
        "exclusions": exclusions,
    }
    if operational_yield:
        out["operational_yield"] = True
    if denominator > 0:
        out["state"] = "measured"
        out["value"] = numerator / denominator
    else:
        out["state"] = "unavailable"
        out["reason"] = zero_reason
    return out


def _exclusions_list(counts: Counter[tuple[str, str]]) -> list[Json]:
    return [
        {"state": state, "reason": reason, "count": count}
        for (state, reason), count in sorted(counts.items())
    ]


def _summarize_code_rows(
    group: list[dict[str, Json]],
    *,
    strategy_id: str,
    effective_route: str | None,
    category: str | None,
) -> dict[str, Json]:
    status_counts = Counter(as_string(r["status"]) for r in group)
    outcome_counts = Counter(as_string(r["code_outcome"]) for r in group)
    format_counts = Counter(as_string(r["format_state"]) for r in group)

    answerable_rows = [r for r in group if r["answerable"] is True]
    unanswerable_rows = [r for r in group if r["answerable"] is False]
    comp_ans = [r for r in answerable_rows if r["status"] == "completed"]
    comp_unans = [r for r in unanswerable_rows if r["status"] == "completed"]
    non_sentinel = [r for r in group if r["format_state"] in {"valid", "invalid_format"}]

    ans_non_completed: Counter[tuple[str, str]] = Counter(
        ("not_evaluated", f"status_{as_string(r['status'])}")
        for r in answerable_rows
        if r["status"] != "completed"
    )
    unans_non_completed: Counter[tuple[str, str]] = Counter(
        ("not_evaluated", f"status_{as_string(r['status'])}")
        for r in unanswerable_rows
        if r["status"] != "completed"
    )
    fmt_excl: Counter[tuple[str, str]] = Counter()
    for r in group:
        if r["status"] != "completed":
            fmt_excl[("not_evaluated", f"status_{as_string(r['status'])}")] += 1
        elif r["format_state"] == "sentinel":
            fmt_excl[("not_applicable", "sentinel")] += 1

    exact_hits = sum(r["code_outcome"] == "exact_match" for r in comp_ans)
    justified_abst = sum(r["code_outcome"] == "justified_abstention" for r in comp_unans)
    fmt_invalid_total = format_counts["invalid_format"]
    fmt_invalid_ans = sum(r["format_state"] == "invalid_format" for r in comp_ans)
    fmt_invalid_unans = sum(r["format_state"] == "invalid_format" for r in comp_unans)

    suf_measured = 0
    suf_true = 0
    suf_excl: Counter[tuple[str, str]] = Counter()
    joint_counts = {
        "exact_correct_sufficient": 0,
        "exact_correct_insufficient": 0,
        "exact_incorrect_sufficient": 0,
        "exact_incorrect_insufficient": 0,
    }
    joint_excl: Counter[tuple[str, str]] = Counter()
    for r in answerable_rows:
        suf = as_object(as_object(r["legacy_metrics"])["sufficiency"])
        if suf["state"] == "measured":
            suf_measured += 1
            is_suf = suf["sufficient"] is True
            if is_suf:
                suf_true += 1
            if r["status"] == "completed":
                is_exact = r["code_outcome"] == "exact_match"
                key = (
                    ("exact_correct_sufficient" if is_suf else "exact_correct_insufficient")
                    if is_exact
                    else (
                        "exact_incorrect_sufficient" if is_suf else "exact_incorrect_insufficient"
                    )
                )
                joint_counts[key] += 1
            else:
                joint_excl[("not_evaluated", f"status_{as_string(r['status'])}")] += 1
        else:
            suf_excl[(as_string(suf["state"]), as_string(suf["reason"]))] += 1
            joint_excl[(as_string(suf["state"]), as_string(suf["reason"]))] += 1

    joint_denom = sum(joint_counts.values())
    legacy_inputs = [
        as_object(r["legacy_metrics"])
        | {
            "question_id": r["question_alias"],
            "strategy_id": as_string(r["strategy_id"]),
            "status": r["status"],
            "outcome": r["legacy_outcome"],
            "effective_route": r["effective_route"],
        }
        for r in group
    ]
    ans_aliases = {as_string(r["question_alias"]) for r in answerable_rows}
    legacy_summary = as_object(
        summarize(legacy_inputs, (strategy_id,), ans_aliases, include_sufficiency=True)[0]
    )

    out: dict[str, Json] = {
        "strategy_id": strategy_id,
        "effective_route": effective_route,
        "category": category,
        "population": {
            "scheduled": len(group),
            "completed": status_counts["completed"],
            "failed": status_counts["failed"],
            "incompatible": status_counts["incompatible"],
            "skipped": status_counts["skipped"],
            "interrupted": status_counts["interrupted"],
            "attempted": sum(r["request_attempted"] is True for r in group),
            "answerable": len(answerable_rows),
            "unanswerable": len(unanswerable_rows),
            "completed_answerable": len(comp_ans),
            "completed_unanswerable": len(comp_unans),
            "completed_non_sentinel": len(non_sentinel),
            "outcome_counts": {k: outcome_counts[k] for k in _CODE_OUTCOMES},
            "format_counts": {
                "valid": format_counts["valid"],
                "invalid_format": fmt_invalid_total,
                "invalid_format_answerable": fmt_invalid_ans,
                "invalid_format_unanswerable": fmt_invalid_unans,
                "sentinel": format_counts["sentinel"],
                "not_evaluated": format_counts["not_evaluated"],
            },
        },
        "rates": {
            "completed_answerable_exact_accuracy": _rate_cell(
                exact_hits, len(comp_ans), len(answerable_rows), _exclusions_list(ans_non_completed)
            ),
            "scheduled_answerable_success": _rate_cell(
                exact_hits,
                len(answerable_rows),
                len(answerable_rows),
                [],
                operational_yield=True,
            ),
            "completed_unanswerable_abstention_rate": _rate_cell(
                justified_abst,
                len(comp_unans),
                len(unanswerable_rows),
                _exclusions_list(unans_non_completed),
            ),
            "scheduled_unanswerable_success": _rate_cell(
                justified_abst,
                len(unanswerable_rows),
                len(unanswerable_rows),
                [],
                operational_yield=True,
            ),
            "format_invalid_rate": _rate_cell(
                fmt_invalid_total,
                len(non_sentinel),
                len(group),
                _exclusions_list(fmt_excl),
            ),
            "sufficiency_rate": _rate_cell(
                suf_true,
                suf_measured,
                len(answerable_rows),
                _exclusions_list(suf_excl),
            ),
            "joint_exact_sufficient_rate": _rate_cell(
                joint_counts["exact_correct_sufficient"],
                joint_denom,
                len(answerable_rows),
                _exclusions_list(joint_excl),
            ),
        },
        "joint_exact_sufficiency": {
            "population": len(answerable_rows),
            "denominator": joint_denom,
            "exclusions": _exclusions_list(joint_excl),
            "counts": dict[str, Json](joint_counts),
        },
        "legacy_eval_v2": {
            "note": "normalized legacy eval-v2 diagnostics only; not exact code scoring",
            "rates": legacy_summary["rates"],
            "ranking": legacy_summary["ranking"],
            "evidence": legacy_summary["evidence"],
            "delivery_comparison": legacy_summary["delivery_comparison"],
            "sufficiency": legacy_summary["sufficiency"],
        },
        "resources": _resources(group),
    }
    return out


def derive_code_report(
    source: str | Path,
    *,
    dataset: Dataset,
    reference_profile: ReferenceProfile,
    code_profile: CodeProfile,
) -> CodeReport:
    """Derive a deterministic, source-verified ``contextra.code-report/1`` companion."""
    try:
        raw = _safe_read_result_bytes(source, "source", ReportingError)
    except ReportingError:
        raise
    return _derive_code_report_from_bytes(
        raw, dataset=dataset, reference_profile=reference_profile, code_profile=code_profile
    )


def _derive_code_report_from_bytes(
    raw: bytes,
    *,
    dataset: Dataset,
    reference_profile: ReferenceProfile,
    code_profile: CodeProfile,
) -> CodeReport:
    """Derive ``contextra.code-report/1`` directly from validated child bytes."""
    try:
        _validate_economics_dataset(dataset)
        _validate_economics_profile(reference_profile, dataset)
        if type(code_profile) is not CodeProfile:
            raise ReportingError("code report: expected a validated CodeProfile")
        re_parsed, snapshot = _parse_code_profile(
            loads(code_profile._snapshot),
            dataset=dataset,
            reference_profile=reference_profile,
        )
        if re_parsed != code_profile:
            raise ReportingError("code report: inconsistent code profile")
        replay, result = _read_replay_with_data(
            raw, dataset, economics_mode=True, allow_v5=True, max_entries=DEFAULT_LIMITS.max_rows
        )
        artifact = _evaluate_replay(replay, dataset, reference_profile, "eval-v2")
    except ReportingError:
        raise
    except (ContextraError, ValueError, TypeError, RecursionError, OverflowError):
        raise ReportingError(
            "code report: invalid or mismatched dataset, profiles or result"
        ) from None

    ref_by_q = {q.question_id: q for q in reference_profile.questions}
    code_by_q = {q.question_id: q for q in code_profile.questions}
    min_files_by_q: dict[str, int | None] = {
        q.id: min_distinct_route_documents(
            ref_by_q[q.id].sufficient_routes,
            answerable=bool(code_by_q[q.id].alternatives),
        )
        for q in dataset.questions
    }

    manifest = dataset.manifest.to_dict()
    candidate_id = as_string(manifest["dataset_id"])
    builtin_dataset = (
        candidate_id
        if candidate_id in CODE_DATASETS
        and replay.dataset.fingerprint == load_builtin_dataset(candidate_id).fingerprint
        else None
    )

    aliases = AliasRegistry()
    dataset_alias = aliases.alias_dataset(replay.dataset.to_dict())
    dataset_digest = domain_digest("dataset", replay.dataset.to_dict())
    source_rows = [as_object(row) for row in as_array(result["observations"])]
    source_index = {(row["question_id"], row["strategy_id"]): row for row in source_rows}
    evaluation = artifact.to_dict()

    rows: list[dict[str, Json]] = []
    for obs, eval_raw in zip(replay.observations, as_array(evaluation["rows"]), strict=True):
        question_id, strategy_id = obs.key
        eval_row = as_object(eval_raw)
        raw_row = source_index[obs.key]
        q_spec = code_by_q[question_id]
        q_alias, q_digest = aliases.alias_question(question_id)
        score = evaluate_code_answer(
            obs.status,
            obs.answer,
            answerable=obs.annotation.answerable,
            answer_keys=q_spec.answer_keys,
            alternatives=q_spec.alternatives,
        )
        rows.append(
            {
                "question_alias": q_alias,
                "question_match_digest": q_digest,
                "category": q_spec.category,
                "minimum_distinct_files": min_files_by_q[question_id],
                "strategy_id": strategy_id,
                "effective_route": obs.effective_route,
                "answerable": obs.annotation.answerable,
                "status": obs.status,
                "reason_code": normalize_reason_token(raw_row.get("reason")),
                "request_attempted": obs.request_attempted,
                "code_outcome": score.outcome,
                "format_state": score.format_state,
                "legacy_outcome": eval_row["outcome"],
                "legacy_metrics": _metric_facts(eval_row),
                "resources": _resource_facts(raw_row),
            }
        )

    experiment = as_object(result["experiment"])
    effective_config = as_object(experiment["effective_config"])
    prompt_text = as_string(as_object(effective_config["prompt"])["instructions"])
    prompt_aligned = prompt_text == CODE_SYSTEM_PROMPT

    cat_q_counts: dict[str, dict[str, int]] = {}
    cat_min_files: dict[str, dict[str, int | None]] = {}
    for cat in CODE_CATEGORIES:
        cat_specs = [q for q in code_profile.questions if q.category == cat]
        ans_specs = [q for q in cat_specs if q.alternatives]
        cat_q_counts[cat] = {
            "total": len(cat_specs),
            "answerable": len(ans_specs),
            "unanswerable": len(cat_specs) - len(ans_specs),
        }
        mins = [min_files_by_q[q.question_id] for q in ans_specs]
        valid_mins = [m for m in mins if m is not None]
        cat_min_files[cat] = {
            "min": min(valid_mins) if valid_mins else None,
            "max": max(valid_mins) if valid_mins else None,
        }

    answerable_q_count = sum(bool(q.alternatives) for q in code_profile.questions)
    unanswerable_q_count = len(code_profile.questions) - answerable_q_count

    strategy_summaries: list[Json] = []
    hybrid_route_summaries: list[Json] = []
    category_summaries: list[Json] = []
    for strategy_id in replay.strategies:
        strat_rows = [r for r in rows if r["strategy_id"] == strategy_id]
        strategy_summaries.append(
            _summarize_code_rows(
                strat_rows,
                strategy_id=strategy_id,
                effective_route=None,
                category=None,
            )
        )
        if strategy_id == "hybrid":
            for route in ("full_context", "lexical_rag"):
                routed = [r for r in strat_rows if r["effective_route"] == route]
                if routed:
                    hybrid_route_summaries.append(
                        _summarize_code_rows(
                            routed,
                            strategy_id=strategy_id,
                            effective_route=route,
                            category=None,
                        )
                    )
        for cat in CODE_CATEGORIES:
            cat_rows = [r for r in strat_rows if r["category"] == cat]
            if cat_rows:
                category_summaries.append(
                    _summarize_code_rows(
                        cat_rows,
                        strategy_id=strategy_id,
                        effective_route=None,
                        category=cat,
                    )
                )

    est_tokens = sum((len(doc.text.encode("utf-8")) + 3) // 4 for doc in dataset.corpus)
    scope: dict[str, Json] = {
        "builtin_dataset": builtin_dataset,
        "dataset_alias": dataset_alias,
        "repository_match_digest": domain_digest("code-repository", code_profile.repository_id),
        "revision_match_digest": domain_digest(
            "code-revision", [code_profile.repository_id, code_profile.repository_revision]
        ),
        "programming_languages": list[Json](snapshot.programming_languages),
        "review_status": code_profile.review_status,
        "prompt_alignment": "canonical" if prompt_aligned else "unverified",
        "corpus_summary": {
            "file_count": len(dataset.corpus),
            "utf8_bytes": snapshot.total_utf8_bytes,
            "code_points": snapshot.total_code_points,
            "lines": snapshot.total_lines,
            "paragraphs": snapshot.total_paragraphs,
            "estimated_tokens_utf8_bytes_div4": est_tokens,
            "by_programming_language": {
                k: dict[str, Json](v) for k, v in snapshot.by_language.items()
            },
            "by_file_role": {k: dict[str, Json](v) for k, v in snapshot.by_role.items()},
        },
    }

    payload: dict[str, Json] = {
        "schema": CODE_REPORT_SCHEMA,
        "method": CODE_EVALUATION_METHOD,
        "source_verification": "verified_original_source_join",
        "scope": scope,
        "provenance": _companion_provenance(result, source_rows, provider_domain="code-provider"),
        "bindings": {
            "result_sha256": replay.identity.sha256,
            "result_schema": replay.identity.schema,
            "deterministic_content_sha256": replay.identity.deterministic_content_sha256,
            "dataset_fingerprint": replay.dataset.fingerprint,
            "dataset_identity_sha256": dataset_digest,
            "config_fingerprint": experiment["config_fingerprint"],
            "experiment_fingerprint": experiment["experiment_fingerprint"],
            "reference_profile_schema": reference_profile.schema,
            "reference_profile_revision": reference_profile.revision,
            "reference_profile_fingerprint": reference_profile.fingerprint,
            "reference_profile_identity_sha256": domain_digest(
                "reference-profile", reference_profile.fingerprint
            ),
            "code_profile_schema": code_profile.schema,
            "code_profile_revision": code_profile.revision,
            "code_profile_fingerprint": code_profile.fingerprint,
            "code_profile_identity_sha256": domain_digest("code-profile", code_profile.fingerprint),
            "snapshot_sha256": code_profile.snapshot_sha256,
            "evaluation_method": "eval-v2",
            "evaluation_content_sha256": evaluation["content_sha256"],
            "evaluation_methods": evaluation["methods"],
            "execution_methods": experiment["methods"],
            "code_evaluation_method": CODE_EVALUATION_METHOD,
        },
        "population": {
            "question_count": len(dataset.questions),
            "scheduled": len(rows),
            "answerable": answerable_q_count * len(replay.strategies),
            "unanswerable": unanswerable_q_count * len(replay.strategies),
            "category_question_counts": {k: dict[str, Json](v) for k, v in cat_q_counts.items()},
            "category_min_distinct_files": {
                k: dict[str, Json](v) for k, v in cat_min_files.items()
            },
        },
        "strategies": list[Json](replay.strategies),
        "rows": list[Json](rows),
        "strategy_summaries": strategy_summaries,
        "hybrid_route_summaries": hybrid_route_summaries,
        "category_summaries": category_summaries,
        "limitations": list[Json](_CODE_LIMITATIONS),
    }
    payload["content_sha256"] = fingerprint(payload)
    encoded = _check_canonical_reporting_budget(
        payload, "code report", max_bytes=MAX_PROJECTION_JSON_BYTES
    )
    report = object.__new__(CodeReport)
    object.__setattr__(report, "_snapshot", encoded[:-1].decode("utf-8"))
    return report


def verify_code_report(
    report: str | Path | CodeReport,
    source: str | Path,
    *,
    dataset: Dataset,
    reference_profile: ReferenceProfile,
    code_profile: CodeProfile,
) -> CodeReport:
    """Recompute ``contextra.code-report/1`` from sources and require canonical equality."""
    if isinstance(report, CodeReport):
        snapshot = report._snapshot
        candidate = loads(snapshot)
    else:
        try:
            candidate = _loads_bounded_strict_json(
                _read_language_file(report, MAX_PROJECTION_JSON_BYTES, "code report"),
                "code report",
                max_bytes=MAX_PROJECTION_JSON_BYTES,
            )
            snapshot = canonical(candidate)
        except ReportingError:
            raise
        except (ValueError, TypeError, RecursionError, OverflowError):
            raise ReportingError("code report: invalid companion") from None

    if (
        not isinstance(candidate, dict)
        or candidate.get("schema") != CODE_REPORT_SCHEMA
        or candidate.get("content_sha256")
        != fingerprint({k: v for k, v in candidate.items() if k != "content_sha256"})
    ):
        raise ReportingError("code report: invalid companion or content hash mismatch")

    expected = derive_code_report(
        source,
        dataset=dataset,
        reference_profile=reference_profile,
        code_profile=code_profile,
    )
    if snapshot != expected._snapshot:
        raise ReportingError("code report: artifact contradicts verified original sources")
    return expected


def _fmt_rate(cell: Mapping[str, Json]) -> str:
    val = cell.get("value")
    shown = f"{val:.6g}" if isinstance(val, (int, float)) else str(cell["state"])
    return f"{shown} ({cell['numerator']}/{cell['denominator']}; pop {cell['population']})"


def _render_code_markdown(report: dict[str, Json]) -> str:
    scope = as_object(report["scope"])
    corpus = as_object(scope["corpus_summary"])
    lines = [
        "# Code workload companion report",
        "",
        f"Dataset **{scope['builtin_dataset'] or scope['dataset_alias']}**. "
        f"Languages {', '.join(map(as_string, as_array(scope['programming_languages'])))}. "
        f"Files {corpus['file_count']}, UTF-8 bytes {corpus['utf8_bytes']}, "
        f"lines {corpus['lines']}, paragraphs {corpus['paragraphs']}.",
        f"Prompt alignment `{scope['prompt_alignment']}`. "
        f"Review status `{scope['review_status']}`.",
        "",
        "## Strategy outcomes and denominators",
        "",
        "| Strategy | Route | Scheduled | Completed | Failed | Incompatible | "
        "Exact accuracy | Scheduled yield | Unanswerable abstention | "
        "Format-invalid rate | Sufficiency | Joint exact+suf |",
        "|---|---|---:|---:|---:|---:|---|---|---|---|---|---|",
    ]
    all_summaries = [
        *as_array(report["strategy_summaries"]),
        *as_array(report["hybrid_route_summaries"]),
    ]
    for raw_item in all_summaries:
        item = as_object(raw_item)
        pop = as_object(item["population"])
        rates = as_object(item["rates"])
        route = item["effective_route"] or "all"
        lines.append(
            f"| {item['strategy_id']} | {route} | {pop['scheduled']} | {pop['completed']} | "
            f"{pop['failed']} | {pop['incompatible']} | "
            f"{_fmt_rate(as_object(rates['completed_answerable_exact_accuracy']))} | "
            f"{_fmt_rate(as_object(rates['scheduled_answerable_success']))} | "
            f"{_fmt_rate(as_object(rates['completed_unanswerable_abstention_rate']))} | "
            f"{_fmt_rate(as_object(rates['format_invalid_rate']))} | "
            f"{_fmt_rate(as_object(rates['sufficiency_rate']))} | "
            f"{_fmt_rate(as_object(rates['joint_exact_sufficient_rate']))} |"
        )

    lines.extend(["", "## Per-category breakdown", ""])
    lines.extend(
        [
            (
                "| Strategy | Category | Exact accuracy | Unanswerable abstention "
                "| Format-invalid rate | Sufficiency |"
            ),
            "|---|---|---|---|---|---|",
        ]
    )
    for raw_item in as_array(report["category_summaries"]):
        item = as_object(raw_item)
        rates = as_object(item["rates"])
        lines.append(
            f"| {item['strategy_id']} | {item['category']} | "
            f"{_fmt_rate(as_object(rates['completed_answerable_exact_accuracy']))} | "
            f"{_fmt_rate(as_object(rates['completed_unanswerable_abstention_rate']))} | "
            f"{_fmt_rate(as_object(rates['format_invalid_rate']))} | "
            f"{_fmt_rate(as_object(rates['sufficiency_rate']))} |"
        )

    lines.extend(["", "## Legacy eval-v2 diagnostics and resources", ""])
    for raw_item in as_array(report["strategy_summaries"]):
        item = as_object(raw_item)
        legacy = as_object(item["legacy_eval_v2"])
        ranking = as_object(legacy["ranking"])
        lines.append(f"### {item['strategy_id']}")
        lines.append("")
        if not as_array(ranking["by_cutoff"]):
            lines.append(
                f"- Legacy ranking: {ranking['state']} (0 of {ranking['population']} eligible)."
            )
        else:
            for cutoff in map(as_object, as_array(ranking["by_cutoff"])):
                mrr = as_object(cutoff["mrr"])
                rec = as_object(cutoff["mean_recall"])
                mrr_s = (
                    f"{mrr['value']:.6g}"
                    if isinstance(mrr.get("value"), (int, float))
                    else str(mrr["state"])
                )
                rec_s = (
                    f"{rec['value']:.6g}"
                    if isinstance(rec.get("value"), (int, float))
                    else str(rec["state"])
                )
                lines.append(f"- Legacy ranking@{cutoff['k']}: recall {rec_s}, MRR {mrr_s}.")
        for name, summary in sorted(as_object(item["resources"]).items()):
            res = as_object(summary)
            groups = as_array(res["known_groups"])
            if not groups:
                lines.append(f"- {name}: 0 of {res['population']} known.")
            for grp in map(as_object, groups):
                origin = grp["source"] or grp["method"] or grp["origin"]
                lines.append(
                    f"- {name} ({origin}): {grp['count']} of {res['population']} known, "
                    f"sum {grp['sum']}, mean {grp['mean']} {grp['unit']}."
                )
        lines.append("")

    lines.extend(["## Limitations", ""])
    lines.extend(f"- {lim}" for lim in as_array(report["limitations"]))
    return "\n".join(lines) + "\n"


def write_code_report(report: CodeReport, output_dir: str | Path) -> Path:
    """Publish ``code-report.json`` and ``code-report.md`` atomically into a new directory."""
    if type(report) is not CodeReport:
        raise ReportingError("code report: expected a derived companion")
    data = report.to_dict()
    return _publish_companion(
        data,
        _render_code_markdown(data),
        output_dir,
        "code-report",
        stage="code report",
        temp_name=".code-report.tmp",
    )
