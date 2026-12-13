"""Source-verified M13 catalogue-profile admission, exact evaluation, and companion reports."""

from __future__ import annotations

import html
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.resources import as_file, files
from pathlib import Path
from types import MappingProxyType

from .catalogue_schema import validate_report_schema
from .catalogue_workload import (
    CATALOGUE_ANSWER_FORMATS,
    CATALOGUE_DATASETS,
    CATALOGUE_EVALUATION_METHOD,
    CATALOGUE_PROFILE_SCHEMA,
    CATALOGUE_REPORT_SCHEMA,
    CATALOGUE_REVIEW_STATUSES,
    CATALOGUE_SYSTEM_PROMPTS,
    MAX_CATALOGUE_ALT_BYTES,
    MAX_CATALOGUE_ALTERNATIVES,
    MAX_CATALOGUE_CONTEXT_WINDOW,
    MAX_CATALOGUE_INPUT_ARTIFACT_BYTES,
    MAX_CATALOGUE_OUTPUT_TOKENS,
    MAX_CATALOGUE_PROFILE_BYTES,
    MAX_CATALOGUE_QUESTIONS,
    MAX_CATALOGUE_SCHEDULED_SLOTS,
    REF006_SCENARIO,
    REF010_SCENARIO,
    REF012_SCENARIO,
    check_aggregate_catalogue_source_bytes,
    compute_exact_success_cost,
    compute_population_summary,
    evaluate_catalogue_answer,
    layout_fingerprint,
    parse_temporal_question_params,
    parse_two_hop_response,
    rate_cell,
    resolve_temporal_query,
    validate_bounded_id,
    validate_catalogue_dataset_bounds,
    validate_catalogue_reference_profile,
    validate_iso_date,
    validate_lf_utf8_text,
    validate_table_layout,
    validate_temporal_layout,
    validate_two_hop_routes,
)
from .dataset import (
    Dataset,
    QuestionAnnotation,
    _validate_economics_dataset,
    load_builtin_dataset,
)
from .economics import EconomicsArtifact, derive_economics
from .expanded_metrics import summarize
from .jsonio import (
    MAX_JSON_DEPTH,
    MAX_MARKDOWN_BYTES,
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
from .pricing import PricingModel
from .reference_profile import (
    PROFILE_SCHEMA_V2,
    DatasetIdentity,
    QuestionReference,
    ReferenceProfile,
    _validate_economics_profile,
    load_builtin_reference_profile,
    validate_profile,
)
from .replay import _evaluate_replay
from .replay_source import _read_replay_with_data
from .reporting_model import (
    DEFAULT_LIMITS,
    AliasRegistry,
    domain_digest,
    normalize_reason_token,
)
from .results import _safe_read_result_bytes
from .scenarios import get_scenario

_CATALOGUE_SCENARIOS = (REF010_SCENARIO, REF012_SCENARIO, REF006_SCENARIO)

_CATALOGUE_LIMITATIONS = (
    "Offline extractive-v1 and hash-bow-v1 fixtures verify software contracts only; they do not "
    "understand temporal policies, tables, or multi-hop chains and provide no empirical model "
    "quality, latency, or billing evidence.",
    "Legacy eval-v1/eval-v2 normalized containment and passage-ranking metrics are secondary "
    "diagnostics only; they are never used as catalogue-exact-v1 success outcomes or routed "
    "into M10 statistical inference.",
    "Full Context and Hybrid full-context routes have no retrieval ranking (not_applicable); "
    "evidence sufficiency measures annotated DNF span delivery rather than model citation or "
    "causal reasoning.",
    "Standalone load_catalogue_report performs schema and internal digest checks only "
    "(schema_digest_only); source-bound verification recomputes from admitted source bytes "
    "without re-running providers or strategies.",
    "All packaged REF-010, REF-012, and REF-006 fixtures carry provisional AI-authored review "
    "status; independent human scientific review remains pending alongside REF-004 A05 and "
    "REF-007.",
)

_CATALOGUE_OUTCOMES = (
    "exact_match",
    "exact_mismatch",
    "justified_abstention",
    "unjustified_abstention",
    "non_abstention_on_unanswerable",
    "not_evaluated",
)


@dataclass(frozen=True, slots=True)
class CatalogueQuestionSpec:
    """Evaluator-only question contract inside a validated ``contextra.catalogue-profile/1``."""

    question_id: str
    category: str
    answerable: bool
    answer_format: str
    alternatives: tuple[str, ...]
    rationale: str
    cell_target: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "alternatives", tuple(self.alternatives))
        if self.cell_target is not None:
            object.__setattr__(self, "cell_target", MappingProxyType(dict(self.cell_target)))


@dataclass(frozen=True, slots=True)
class CatalogueProfile:
    """Immutable evaluator-only catalogue profile bound to dataset, ref profile, and layout."""

    schema: str
    profile_id: str
    revision: int
    scenario_id: str
    scenario_revision: str
    method: str
    dataset: DatasetIdentity
    reference_profile: Mapping[str, Json]
    layout_sha256: str | None
    review_status: str
    provenance: Mapping[str, str]
    questions: tuple[CatalogueQuestionSpec, ...]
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
class CatalogueReport:
    """Immutable safe companion derived from or inspected for ``contextra.catalogue-report/1``."""

    _snapshot: str

    def __init__(self) -> None:
        raise TypeError("use derive_catalogue_report or load_catalogue_report")

    @property
    def content_sha256(self) -> str:
        return as_string(as_object(loads(self._snapshot))["content_sha256"])

    @property
    def verification_tier(self) -> str:
        return as_string(as_object(loads(self._snapshot))["source_verification"])

    def to_dict(self) -> dict[str, Json]:
        return as_object(loads(self._snapshot))


def _load_builtin_layout(name: str) -> dict[str, Json] | None:
    if name not in {"ref010-temporal-v1", "ref012-long-table-v1"}:
        return None
    with as_file(files("contextra").joinpath("data", name, "layout.json")) as path:
        raw = _read_bounded_bytes(
            path, "catalogue layout", MAX_CATALOGUE_PROFILE_BYTES, error_cls=EvaluationError
        )
    parsed = _loads_bounded_strict_json(
        raw,
        "catalogue layout",
        max_bytes=MAX_CATALOGUE_PROFILE_BYTES,
        max_depth=MAX_JSON_DEPTH,
        error_cls=EvaluationError,
    )
    return as_object(parsed)


def _resolve_layout_for_dataset(
    dataset: Dataset, layout: Mapping[str, Json] | None
) -> dict[str, Json] | None:
    if layout is not None:
        return as_object(loads(canonical(dict(layout))))
    ds_id = as_string(dataset.manifest.to_dict()["dataset_id"])
    if (
        ds_id in CATALOGUE_DATASETS
        and dataset.fingerprint == load_builtin_dataset(ds_id).fingerprint
    ):
        return _load_builtin_layout(ds_id)
    return None


_DATASET_SCENARIOS = {
    "ref010-temporal-v1": REF010_SCENARIO,
    "ref012-long-table-v1": REF012_SCENARIO,
    "ref006-two-hop-v1": REF006_SCENARIO,
}


def _validate_exact_alternatives(
    scenario_id: str,
    q_id: str,
    ann: QuestionAnnotation,
    ref_q: QuestionReference,
    alternatives: tuple[str, ...],
    docs: Mapping[str, str],
) -> None:
    """Bind every exact alternative to annotations, reference components, and source text."""
    if not ann.answerable:
        if ref_q.components or ann.expected_answers:
            raise ValueError(f"{q_id} unanswerable question carries reference answer components")
        return
    components = ref_q.components
    if scenario_id == REF006_SCENARIO:
        if len(components) != 2 or any(len(c.variants) != 1 for c in components):
            raise ValueError(f"{q_id} two-hop reference requires bridge and final components")
        bridge, final = components[0].variants[0], components[1].variants[0]
        canonical_alt = f"bridge={bridge}; final={final}"
        expected_facts: tuple[str, ...] = (bridge, final)
    else:
        if len(components) != 1 or len(components[0].variants) != 1:
            raise ValueError(f"{q_id} requires exactly one single-variant reference component")
        canonical_alt = components[0].variants[0]
        expected_facts = (canonical_alt,)
    if alternatives != (canonical_alt,):
        raise ValueError(f"{q_id} exact alternatives disagree with reference components")
    if tuple(ann.expected_answers) != expected_facts:
        raise ValueError(f"{q_id} reference components disagree with annotation expected answers")
    atoms = [
        atom
        for route in ref_q.sufficient_routes or ()
        for grp in route.groups
        for atom in grp.atoms
    ]
    if not atoms:
        raise ValueError(f"{q_id} answerable question requires sufficient-route evidence")
    slices = [(a.document_id, docs[a.document_id][a.char_start : a.char_end]) for a in atoms]
    if scenario_id == REF010_SCENARIO:
        return  # Source facts are enforced by the temporal oracle over exact records.
    for fact in expected_facts:
        if not any(fact in text for _, text in slices):
            raise ValueError(f"{q_id} exact answer {fact!r} is absent from its evidence slices")
    if scenario_id == REF006_SCENARIO:
        bridge_docs = {doc for doc, text in slices if expected_facts[0] in text}
        if len(bridge_docs) < 2:
            raise ValueError(f"{q_id} bridge entity must be supported by two documents")


def _parse_catalogue_profile(
    raw: Json,
    *,
    dataset: Dataset,
    reference_profile: ReferenceProfile,
    layout: Mapping[str, Json] | None = None,
) -> CatalogueProfile:
    dataset.validate()
    validate_catalogue_dataset_bounds(dataset)
    if type(reference_profile) is not ReferenceProfile:
        raise ValueError("expected a validated ReferenceProfile")
    validate_profile(reference_profile, dataset)
    if reference_profile.schema != PROFILE_SCHEMA_V2:
        raise ValueError("catalogue profiles require contextra.reference-profile/2")
    validate_catalogue_reference_profile(reference_profile, dataset)

    data = as_object(raw)
    total_source_bytes = (
        sum(len(doc.text.encode("utf-8")) for doc in dataset.corpus)
        + sum(len(q.text.encode("utf-8")) for q in dataset.questions)
        + len(canonical(dataset.manifest.to_dict()).encode("utf-8"))
        + len(canonical(reference_profile._snapshot).encode("utf-8"))
        + len(canonical(data).encode("utf-8"))
        + (len(canonical(dict(layout)).encode("utf-8")) if layout is not None else 0)
    )
    check_aggregate_catalogue_source_bytes(total_source_bytes)
    fields(
        data,
        {
            "schema",
            "profile_id",
            "revision",
            "scenario_id",
            "scenario_revision",
            "method",
            "dataset",
            "reference_profile",
            "layout_sha256",
            "provenance",
            "questions",
        },
    )
    if data["schema"] != CATALOGUE_PROFILE_SCHEMA:
        raise ValueError("unsupported catalogue-profile schema")
    profile_id = validate_bounded_id(data["profile_id"], "profile_id")
    revision = data["revision"]
    if type(revision) is not int or revision < 1:
        raise ValueError("catalogue profile revision must be a positive integer")
    scenario_id = as_string(data["scenario_id"])
    if scenario_id not in _CATALOGUE_SCENARIOS:
        raise ValueError(f"unsupported catalogue scenario_id {scenario_id!r}")
    scenario_revision = validate_bounded_id(data["scenario_revision"], "scenario_revision")
    if scenario_revision != get_scenario(scenario_id).version:
        raise ValueError("catalogue profile scenario_revision does not match the scenario")
    expected_scenario = _DATASET_SCENARIOS.get(as_string(dataset.manifest.to_dict()["dataset_id"]))
    if expected_scenario is not None and expected_scenario != scenario_id:
        raise ValueError("catalogue profile scenario_id does not match the bound dataset")
    if data["method"] != CATALOGUE_EVALUATION_METHOD:
        raise ValueError("catalogue profile requires method 'catalogue-exact-v1'")

    ds_identity = DatasetIdentity.from_dataset(dataset)
    ds_obj = as_object(data["dataset"])
    fields(ds_obj, {"dataset_id", "version", "fingerprint"})
    expected_ds = ds_identity.to_dict()
    if any(type(ds_obj[k]) is not str or ds_obj[k] != expected_ds[k] for k in expected_ds):
        raise ValueError("catalogue profile dataset identity mismatch")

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
        raise ValueError("catalogue profile reference_profile identity mismatch")

    raw_layout_sha = data["layout_sha256"]
    resolved_layout = _resolve_layout_for_dataset(dataset, layout)
    if scenario_id == REF006_SCENARIO:
        if raw_layout_sha is not None:
            raise ValueError("REF-006 catalogue profile must set layout_sha256 to null")
        bound_layout_sha: str | None = None
    else:
        if type(raw_layout_sha) is not str or len(raw_layout_sha) != 64:
            raise ValueError("temporal/table catalogue profiles require 64-hex layout_sha256")
        if resolved_layout is None:
            raise ValueError("temporal/table catalogue profiles require matching source layout")
        actual_layout_sha = layout_fingerprint(resolved_layout)
        if actual_layout_sha != raw_layout_sha:
            raise ValueError("catalogue profile layout_sha256 mismatch")
        bound_layout_sha = actual_layout_sha

    temporal_state: tuple[str, tuple[str, ...], tuple[object, ...]] | None = None
    table_cells: dict[tuple[str, str, str, str, str], dict[str, Json]] | None = None
    if scenario_id == REF010_SCENARIO:
        assert resolved_layout is not None
        temporal_state = validate_temporal_layout(resolved_layout, dataset)
    elif scenario_id == REF012_SCENARIO:
        assert resolved_layout is not None
        table_cells = validate_table_layout(resolved_layout, dataset, require_long_doc_band=True)

    prov = as_object(data["provenance"])
    fields(
        prov,
        {"author", "basis", "review_status"},
        {"authored_on", "reviewed_by", "reviewed_on"},
    )
    review_status = as_string(prov["review_status"])
    if review_status not in CATALOGUE_REVIEW_STATUSES:
        raise ValueError("invalid catalogue profile review_status")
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
            prov_map[key] = validate_iso_date(val, f"provenance.{key}")
        else:
            prov_map[key] = nonempty(val)

    q_items = as_array(data["questions"])
    if len(q_items) != len(dataset.questions):
        raise ValueError("catalogue profile question count mismatch")
    annotations = {ann.question_id: ann for ann in dataset.annotations}
    ref_questions = {q.question_id: q for q in reference_profile.questions}
    parsed_questions: list[CatalogueQuestionSpec] = []

    for expected_q, item in zip(dataset.questions, q_items, strict=True):
        q_obj = as_object(item)
        fields(
            q_obj,
            {"question_id", "category", "answerable", "answer_format", "alternatives", "rationale"},
            {"cell_target"},
        )
        q_id = validate_bounded_id(q_obj["question_id"], "question.question_id")
        if q_id != expected_q.id:
            raise ValueError("catalogue profile questions must match dataset order and IDs")
        ann = annotations[q_id]
        category = nonempty(q_obj["category"])
        if category != ann.category:
            raise ValueError("catalogue profile question category mismatch")
        if type(q_obj["answerable"]) is not bool or q_obj["answerable"] != ann.answerable:
            raise ValueError("catalogue profile answerable flag mismatch")
        answer_format = as_string(q_obj["answer_format"])
        if answer_format not in CATALOGUE_ANSWER_FORMATS:
            raise ValueError(f"unsupported answer_format {answer_format!r}")
        if scenario_id == REF006_SCENARIO and answer_format != "two_hop_bridge_final_v1":
            raise ValueError("REF-006 questions require answer_format 'two_hop_bridge_final_v1'")

        raw_alts = as_array(q_obj["alternatives"])
        if len(raw_alts) > MAX_CATALOGUE_ALTERNATIVES:
            raise ValueError("question alternatives exceed limit of 8")
        if ann.answerable and not raw_alts:
            raise ValueError("answerable question requires at least one exact alternative")
        if not ann.answerable and raw_alts:
            raise ValueError("unanswerable question cannot define alternatives")

        seen_alts: set[str] = set()
        clean_alts: list[str] = []
        for raw_alt in raw_alts:
            validate_lf_utf8_text(raw_alt, f"{q_id}.alternative", max_bytes=MAX_CATALOGUE_ALT_BYTES)
            alt = as_string(raw_alt)
            if alt != alt.strip(" \t\n\r\x0b\x0c"):
                raise ValueError("catalogue alternative must not contain outer ASCII whitespace")
            if answer_format == "two_hop_bridge_final_v1" and parse_two_hop_response(alt) is None:
                raise ValueError("two-hop alternative must match 'bridge=<entity>; final=<value>'")
            if alt in seen_alts:
                raise ValueError("duplicate catalogue alternative")
            seen_alts.add(alt)
            clean_alts.append(alt)

        rationale = nonempty(q_obj["rationale"])
        _validate_exact_alternatives(
            scenario_id,
            q_id,
            ann,
            ref_questions[q_id],
            tuple(clean_alts),
            {doc.id: doc.text for doc in dataset.corpus},
        )

        # Workload-specific cross-validation against source layout & reference routes.
        cell_target_map: dict[str, str] | None = None
        if "cell_target" in q_obj:
            if scenario_id != REF012_SCENARIO or not ann.answerable:
                raise ValueError("cell_target only allowed on answerable REF-012 questions")
            ct_obj = as_object(q_obj["cell_target"])
            fields(ct_obj, {"document_id", "section_id", "table_id", "row_id", "column_id"})
            cell_target_map = {
                k: validate_bounded_id(ct_obj[k], f"cell_target.{k}") for k in ct_obj
            }
            coord = (
                cell_target_map["document_id"],
                cell_target_map["section_id"],
                cell_target_map["table_id"],
                cell_target_map["row_id"],
                cell_target_map["column_id"],
            )
            assert table_cells is not None
            cell_entry = table_cells.get(coord)
            if cell_entry is None:
                raise ValueError(f"{q_id} cell_target {coord!r} does not exist in table layout")
            if cell_entry["missing"] is True:
                raise ValueError(f"{q_id} cell_target points to a missing cell")
            cell_val = as_string(cell_entry["value"])
            if not any(alt == cell_val for alt in clean_alts):
                raise ValueError(f"{q_id} exact alternative disagrees with cell value {cell_val!r}")
            # Require at least one evidence atom covering the exact target cell slice.
            c_start = int(cell_entry["char_start"])  # type: ignore[arg-type]
            c_end = int(cell_entry["char_end"])  # type: ignore[arg-type]
            routes = ref_questions[q_id].sufficient_routes or ()
            if not routes or not all(
                any(
                    atom.document_id == coord[0]
                    and atom.char_start <= c_start
                    and c_end <= atom.char_end
                    for grp in route.groups
                    for atom in grp.atoms
                )
                for route in routes
            ):
                raise ValueError(f"{q_id} reference route does not cover exact cell_target span")

        if scenario_id == REF010_SCENARIO:
            assert temporal_state is not None
            _, auth_order, records = temporal_state
            rk, vat, cut, mode, rev = parse_temporal_question_params(expected_q.text)
            resolved = resolve_temporal_query(
                records,  # type: ignore[arg-type]
                auth_order,
                record_key=rk,
                valid_at=vat,
                cutoff=cut,
                mode=mode,
                explicit_revision=rev,
            )
            if resolved.answerable != ann.answerable:
                raise ValueError(f"{q_id} answerability disagrees with temporal oracle")
            if ann.answerable and resolved.answer not in clean_alts:
                raise ValueError(f"{q_id} temporal oracle answer missing from alternatives")

        if scenario_id == REF006_SCENARIO:
            min_docs = validate_two_hop_routes(
                ref_questions[q_id].sufficient_routes, answerable=ann.answerable
            )
            if ann.answerable and (min_docs is None or min_docs < 2):
                raise ValueError(f"{q_id} must require at least 2 distinct documents")

        parsed_questions.append(
            CatalogueQuestionSpec(
                question_id=q_id,
                category=category,
                answerable=ann.answerable,
                answer_format=answer_format,
                alternatives=tuple(clean_alts),
                rationale=rationale,
                cell_target=cell_target_map,
            )
        )

    return CatalogueProfile(
        schema=CATALOGUE_PROFILE_SCHEMA,
        profile_id=profile_id,
        revision=revision,
        scenario_id=scenario_id,
        scenario_revision=scenario_revision,
        method=CATALOGUE_EVALUATION_METHOD,
        dataset=ds_identity,
        reference_profile=expected_ref,
        layout_sha256=bound_layout_sha,
        review_status=review_status,
        provenance=prov_map,
        questions=tuple(parsed_questions),
        _snapshot=canonical(data),
    )


def _load_catalogue_profile_bytes(
    raw: bytes,
    *,
    dataset: Dataset,
    reference_profile: ReferenceProfile,
    layout: Mapping[str, Json] | None = None,
) -> CatalogueProfile:
    parsed = _loads_bounded_strict_json(
        raw,
        "catalogue profile",
        max_bytes=MAX_CATALOGUE_PROFILE_BYTES,
        max_depth=MAX_JSON_DEPTH,
        max_array_len=MAX_CATALOGUE_QUESTIONS,
        error_cls=EvaluationError,
    )
    try:
        return _parse_catalogue_profile(
            parsed, dataset=dataset, reference_profile=reference_profile, layout=layout
        )
    except ValueError as error:
        raise EvaluationError(f"catalogue profile: {error}") from None
    except (ContextraError, KeyError, TypeError, RecursionError, OverflowError):
        raise EvaluationError("catalogue profile: invalid input") from None


def load_catalogue_profile(
    path: str | Path,
    *,
    dataset: Dataset,
    reference_profile: ReferenceProfile,
    layout: Mapping[str, Json] | None = None,
) -> CatalogueProfile:
    """Load and validate an evaluator-only ``contextra.catalogue-profile/1`` file."""
    try:
        raw = _read_language_file(path, MAX_CATALOGUE_PROFILE_BYTES, "catalogue profile")
    except ReportingError:
        raise EvaluationError("catalogue profile: cannot read input") from None
    return _load_catalogue_profile_bytes(
        raw, dataset=dataset, reference_profile=reference_profile, layout=layout
    )


def load_builtin_catalogue_profile(
    name: str,
    *,
    dataset: Dataset | None = None,
    reference_profile: ReferenceProfile | None = None,
) -> CatalogueProfile:
    """Load a packaged ``contextra.catalogue-profile/1`` file."""
    if name not in CATALOGUE_DATASETS:
        raise EvaluationError("catalogue profile: no packaged profile for this builtin")
    resolved_ds = load_builtin_dataset(name) if dataset is None else dataset
    resolved_ref = (
        load_builtin_reference_profile(name, dataset=resolved_ds)
        if reference_profile is None
        else reference_profile
    )
    layout = _load_builtin_layout(name)
    with as_file(files("contextra").joinpath("data", name, "catalogue-profile.json")) as path:
        raw = _read_bounded_bytes(
            path,
            "catalogue profile",
            MAX_CATALOGUE_PROFILE_BYTES,
            error_cls=EvaluationError,
        )
    return _load_catalogue_profile_bytes(
        raw, dataset=resolved_ds, reference_profile=resolved_ref, layout=layout
    )


def _summarize_group(
    group: list[dict[str, Json]],
    *,
    strategy_id: str,
    effective_route: str | None,
    category: str | None,
    two_hop_mode: bool,
    cell_mode: bool,
    slot_costs: list[tuple[str | None, str | None]],
    cost_scope_label: str = "preparation_and_attempted_inference",
) -> dict[str, Json]:
    pop_summary = compute_population_summary(group)
    counts = as_object(pop_summary["counts"])
    rates = as_object(pop_summary["rates"])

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
    ans_aliases = {as_string(r["question_alias"]) for r in group if r["answerable"] is True}
    legacy_summary = as_object(
        summarize(legacy_inputs, (strategy_id,), ans_aliases, include_sufficiency=True)[0]
    )

    out: dict[str, Json] = {
        "strategy_id": strategy_id,
        "effective_route": effective_route,
        "category": category,
        "population": counts,
        "rates": rates,
        "evidence_sufficiency": pop_summary["evidence_sufficiency"],
        "legacy_eval_v2": {
            "note": "normalized legacy eval-v2 diagnostics only; not exact catalogue-exact-v1",
            "rates": legacy_summary["rates"],
            "ranking": legacy_summary["ranking"],
            "evidence": legacy_summary["evidence"],
            "delivery_comparison": legacy_summary["delivery_comparison"],
            "sufficiency": legacy_summary["sufficiency"],
        },
        "resources": _resources(group),
        "exact_success_cost": compute_exact_success_cost(
            slot_costs,
            exact_successes=int(counts["exact_successes"]),  # type: ignore[arg-type]
            scope_label=cost_scope_label,
        ),
    }

    if two_hop_mode:
        ans_comp = [r for r in group if r["answerable"] is True and r["status"] == "completed"]
        valid_two_hop = [r for r in ans_comp if r["format_state"] == "valid"]
        inter_hits = sum(1 for r in valid_two_hop if r["intermediate_match"] is True)
        final_hits = sum(1 for r in valid_two_hop if r["final_match"] is True)
        out["two_hop_diagnostics"] = {
            "completed_answerable": len(ans_comp),
            "valid_two_field_responses": len(valid_two_hop),
            "malformed_responses": len(ans_comp) - len(valid_two_hop),
            "intermediate_match_rate": rate_cell(
                inter_hits, len(valid_two_hop), len(ans_comp), zero_reason="no_valid_two_field"
            ),
            "final_match_rate": rate_cell(
                final_hits, len(valid_two_hop), len(ans_comp), zero_reason="no_valid_two_field"
            ),
        }

    if cell_mode:
        cell_rows = [r for r in group if r["has_cell_target"] is True]
        cell_comp = [r for r in cell_rows if r["status"] == "completed"]
        cell_exact = sum(1 for r in cell_comp if r["catalogue_outcome"] == "exact_match")
        cell_suf_elig = [
            r
            for r in cell_rows
            if as_object(as_object(r["legacy_metrics"])["sufficiency"])["state"] == "measured"
        ]
        cell_suf_true = sum(
            1
            for r in cell_suf_elig
            if as_object(as_object(r["legacy_metrics"])["sufficiency"])["sufficient"] is True
        )
        out["cell_diagnostics"] = {
            "scheduled_cell_rows": len(cell_rows),
            "completed_cell_rows": len(cell_comp),
            "cell_exact_rate": rate_cell(cell_exact, len(cell_comp), len(cell_rows)),
            "cell_support_coverage_rate": rate_cell(
                cell_suf_true, len(cell_suf_elig), len(cell_rows)
            ),
        }

    return out


def _extract_preparation_summary(result: dict[str, Json]) -> dict[str, Json]:
    prep_ms = as_object(result.get("strategy_preparation_ms", {}))
    out: dict[str, Json] = {"strategy_preparation_ms": prep_ms}
    if "embedding_preparation" in result:
        out["embedding_preparation"] = result["embedding_preparation"]
    if "embedding_preparation_timings" in result:
        out["embedding_preparation_timings"] = result["embedding_preparation_timings"]
    return out


def _extract_economics_costs(
    economics_dict: dict[str, Json] | None,
    row_keys: list[tuple[str, str]],
    strategies: tuple[str, ...],
) -> tuple[
    dict[tuple[str, str], tuple[str | None, str | None]],
    dict[str, tuple[str | None, str | None]],
]:
    if economics_dict is None:
        return {k: (None, None) for k in row_keys}, {s: (None, None) for s in strategies}
    pricing_obj = as_object(economics_dict["pricing"])
    curr_str = as_string(pricing_obj["currency"])

    by_key: dict[tuple[str, str], tuple[str | None, str | None]] = {}
    for raw_obs in as_array(economics_dict.get("rows", [])):
        obs = as_object(raw_obs)
        key = (as_string(obs["question_id"]), as_string(obs["strategy_id"]))
        cost_obj = as_object(obs["cost"])
        total_val = cost_obj.get("complete_total")
        if (
            cost_obj.get("state") == "known"
            and isinstance(total_val, (int, float, str))
            and type(total_val) is not bool
        ):
            by_key[key] = (str(total_val), curr_str)
        else:
            by_key[key] = (None, curr_str)

    by_strategy: dict[str, tuple[str | None, str | None]] = {}
    for raw_sum in as_array(economics_dict.get("summaries", [])):
        summ = as_object(raw_sum)
        if summ.get("effective_route") is not None:
            continue
        sid = as_string(summ["strategy_id"])
        cost_obj = as_object(summ["cost"])
        total_val = cost_obj.get("complete_total")
        if (
            cost_obj.get("state") == "known"
            and isinstance(total_val, (int, float, str))
            and type(total_val) is not bool
        ):
            by_strategy[sid] = (str(total_val), curr_str)
        else:
            by_strategy[sid] = (None, curr_str)

    return (
        {k: by_key.get(k, (None, curr_str)) for k in row_keys},
        {s: by_strategy.get(s, (None, curr_str)) for s in strategies},
    )


def derive_catalogue_report(
    source: str | Path,
    *,
    dataset: Dataset,
    reference_profile: ReferenceProfile,
    catalogue_profile: CatalogueProfile,
    layout: Mapping[str, Json] | None = None,
    pricing: PricingModel | None = None,
    economics: EconomicsArtifact | None = None,
) -> CatalogueReport:
    """Derive a deterministic, source-verified ``contextra.catalogue-report/1`` companion."""
    raw = _safe_read_result_bytes(source, "source", ReportingError)
    if len(raw) > MAX_CATALOGUE_INPUT_ARTIFACT_BYTES:
        raise ReportingError("catalogue report: source result exceeds 16 MiB input limit")
    return _derive_catalogue_report_from_bytes(
        raw,
        source_path=source,
        dataset=dataset,
        reference_profile=reference_profile,
        catalogue_profile=catalogue_profile,
        layout=layout,
        pricing=pricing,
        economics=economics,
    )


def _derive_catalogue_report_from_bytes(
    raw: bytes,
    *,
    source_path: str | Path,
    dataset: Dataset,
    reference_profile: ReferenceProfile,
    catalogue_profile: CatalogueProfile,
    layout: Mapping[str, Json] | None = None,
    pricing: PricingModel | None = None,
    economics: EconomicsArtifact | None = None,
) -> CatalogueReport:
    try:
        _validate_economics_dataset(dataset)
        validate_catalogue_dataset_bounds(dataset)
        _validate_economics_profile(reference_profile, dataset)
        if type(catalogue_profile) is not CatalogueProfile:
            raise ReportingError("catalogue report: expected a validated CatalogueProfile")
        resolved_layout = _resolve_layout_for_dataset(dataset, layout)
        re_parsed = _parse_catalogue_profile(
            loads(catalogue_profile._snapshot),
            dataset=dataset,
            reference_profile=reference_profile,
            layout=resolved_layout,
        )
        if re_parsed != catalogue_profile:
            raise ReportingError("catalogue report: inconsistent catalogue profile")
        replay, result = _read_replay_with_data(
            raw,
            dataset,
            economics_mode=True,
            allow_v5=False,
            max_entries=DEFAULT_LIMITS.max_rows,
        )
        if len(replay.observations) > MAX_CATALOGUE_SCHEDULED_SLOTS:
            raise ReportingError("catalogue report: observations exceed 120-slot bound")
        exp_cfg = as_object(as_object(result["experiment"])["effective_config"])
        exp_budget = as_object(exp_cfg["budget"])
        exp_gen = as_object(exp_cfg["generation"])
        win_tok = exp_budget.get("context_window_tokens")
        out_tok = exp_gen.get("max_output_tokens")
        if (
            type(win_tok) is not int
            or win_tok > MAX_CATALOGUE_CONTEXT_WINDOW
            or type(out_tok) is not int
            or out_tok > MAX_CATALOGUE_OUTPUT_TOKENS
        ):
            raise ReportingError("catalogue report: result exceeds M13 context or output budget")
        artifact = _evaluate_replay(replay, dataset, reference_profile, "eval-v2")
    except ReportingError:
        raise
    except (ContextraError, ValueError, TypeError, RecursionError, OverflowError) as error:
        raise ReportingError(
            f"catalogue report: invalid or mismatched dataset, profiles, or result ({error})"
        ) from None

    econ_dict: dict[str, Json] | None = None
    if economics is not None and type(economics) is not EconomicsArtifact:
        raise ReportingError("catalogue report: invalid EconomicsArtifact")
    if economics is not None and pricing is None:
        raise ReportingError(
            "catalogue report: supplied economics requires the matching pricing for "
            "complete source-bound recomputation"
        )
    if pricing is not None:
        try:
            econ_art = derive_economics(
                source_path,
                dataset=dataset,
                pricing=pricing,
                evaluator="eval-v2",
                profile=reference_profile,
                evaluation=artifact,
            )
            econ_dict = econ_art.to_dict()
        except ContextraError as error:
            raise ReportingError(f"catalogue report: economics error ({error})") from None
        if economics is not None and economics.to_dict() != econ_dict:
            raise ReportingError(
                "catalogue report: supplied economics does not match the recomputation "
                "from the bound source, dataset, profile, and pricing"
            )

    manifest = dataset.manifest.to_dict()
    candidate_id = as_string(manifest["dataset_id"])
    builtin_dataset = (
        candidate_id
        if candidate_id in CATALOGUE_DATASETS
        and replay.dataset.fingerprint == load_builtin_dataset(candidate_id).fingerprint
        else None
    )

    cat_by_q = {q.question_id: q for q in catalogue_profile.questions}
    aliases = AliasRegistry()
    dataset_alias = aliases.alias_dataset(replay.dataset.to_dict())
    dataset_digest = domain_digest("dataset", replay.dataset.to_dict())
    source_rows = [as_object(row) for row in as_array(result["observations"])]
    source_index = {(row["question_id"], row["strategy_id"]): row for row in source_rows}
    evaluation = artifact.to_dict()

    row_keys = [obs.key for obs in replay.observations]
    cost_by_key, cost_by_strategy = _extract_economics_costs(econ_dict, row_keys, replay.strategies)

    rows: list[dict[str, Json]] = []
    for obs, eval_raw in zip(replay.observations, as_array(evaluation["rows"]), strict=True):
        question_id, strategy_id = obs.key
        eval_row = as_object(eval_raw)
        raw_row = source_index[obs.key]
        q_spec = cat_by_q[question_id]
        q_alias, q_digest = aliases.alias_question(question_id)
        score = evaluate_catalogue_answer(
            obs.status,
            obs.answer,
            answerable=obs.annotation.answerable,
            answer_format=q_spec.answer_format,
            alternatives=q_spec.alternatives,
        )
        rows.append(
            {
                "question_alias": q_alias,
                "question_match_digest": q_digest,
                "category": q_spec.category,
                "answer_format": q_spec.answer_format,
                "has_cell_target": q_spec.cell_target is not None,
                "strategy_id": strategy_id,
                "effective_route": obs.effective_route,
                "answerable": obs.annotation.answerable,
                "status": obs.status,
                "reason_code": normalize_reason_token(raw_row.get("reason")),
                "request_attempted": obs.request_attempted,
                "catalogue_outcome": score.outcome,
                "format_state": score.format_state,
                "intermediate_match": score.intermediate_match,
                "final_match": score.final_match,
                "legacy_outcome": eval_row["outcome"],
                "legacy_metrics": _metric_facts(eval_row),
                "resources": _resource_facts(raw_row),
            }
        )

    experiment = as_object(result["experiment"])
    effective_config = as_object(experiment["effective_config"])
    prompt_text = as_string(as_object(effective_config["prompt"])["instructions"])
    expected_prompt = CATALOGUE_SYSTEM_PROMPTS.get(builtin_dataset or "", "")
    prompt_aligned = bool(expected_prompt and prompt_text == expected_prompt)
    budget_cfg = as_object(effective_config["budget"])
    window_tokens = int(budget_cfg["context_window_tokens"])  # type: ignore[arg-type]

    two_hop_mode = catalogue_profile.scenario_id == REF006_SCENARIO
    cell_mode = any(q.cell_target is not None for q in catalogue_profile.questions)

    row_cost_map = {
        (r["question_alias"], as_string(r["strategy_id"])): cost_by_key[obs.key]
        for r, obs in zip(rows, replay.observations, strict=True)
    }

    strategy_summaries: list[Json] = []
    hybrid_route_summaries: list[Json] = []
    category_summaries: list[Json] = []
    categories = tuple(dict.fromkeys(q.category for q in catalogue_profile.questions))
    for strategy_id in replay.strategies:
        strat_rows = [r for r in rows if r["strategy_id"] == strategy_id]
        strat_costs = [cost_by_strategy[strategy_id]]
        strategy_summaries.append(
            _summarize_group(
                strat_rows,
                strategy_id=strategy_id,
                effective_route=None,
                category=None,
                two_hop_mode=two_hop_mode,
                cell_mode=cell_mode,
                slot_costs=strat_costs,
            )
        )
        if strategy_id == "hybrid":
            for route in ("full_context", "lexical_rag"):
                routed = [r for r in strat_rows if r["effective_route"] == route]
                if routed:
                    routed_costs = [
                        row_cost_map[(as_string(r["question_alias"]), strategy_id)] for r in routed
                    ]
                    hybrid_route_summaries.append(
                        _summarize_group(
                            routed,
                            strategy_id=strategy_id,
                            effective_route=route,
                            category=None,
                            two_hop_mode=two_hop_mode,
                            cell_mode=cell_mode,
                            slot_costs=routed_costs,
                            cost_scope_label="observation_only_excludes_shared_preparation",
                        )
                    )
        for cat in categories:
            cat_rows = [r for r in strat_rows if r["category"] == cat]
            if cat_rows:
                cat_costs = [
                    row_cost_map[(as_string(r["question_alias"]), strategy_id)] for r in cat_rows
                ]
                category_summaries.append(
                    _summarize_group(
                        cat_rows,
                        strategy_id=strategy_id,
                        effective_route=None,
                        category=cat,
                        two_hop_mode=two_hop_mode,
                        cell_mode=cell_mode,
                        slot_costs=cat_costs,
                        cost_scope_label="observation_only_excludes_shared_preparation",
                    )
                )

    hybrid_rows = [r for r in rows if r["strategy_id"] == "hybrid"]
    hybrid_dist: dict[str, Json] = {
        "eligible": len(hybrid_rows),
        "full_context_count": sum(1 for r in hybrid_rows if r["effective_route"] == "full_context"),
        "lexical_rag_count": sum(1 for r in hybrid_rows if r["effective_route"] == "lexical_rag"),
    }

    overall_costs = [cost_by_strategy[s] for s in replay.strategies]
    overall_summary = compute_population_summary(rows)
    overall_counts = as_object(overall_summary["counts"])
    overall_exact_cost = compute_exact_success_cost(
        overall_costs,
        exact_successes=int(overall_counts["exact_successes"]),  # type: ignore[arg-type]
    )

    scope: dict[str, Json] = {
        "builtin_dataset": builtin_dataset,
        "dataset_alias": dataset_alias,
        "scenario_id": catalogue_profile.scenario_id,
        "scenario_revision": catalogue_profile.scenario_revision,
        "context_window_tokens": window_tokens,
        "review_status": catalogue_profile.review_status,
        "prompt_alignment": "canonical" if prompt_aligned else "custom_or_unaligned",
        "corpus_summary": {
            "document_count": len(dataset.corpus),
            "question_count": len(dataset.questions),
            "utf8_bytes": sum(len(doc.text.encode("utf-8")) for doc in dataset.corpus),
        },
    }

    bindings: dict[str, Json] = {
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
        "catalogue_profile_schema": catalogue_profile.schema,
        "catalogue_profile_revision": catalogue_profile.revision,
        "catalogue_profile_fingerprint": catalogue_profile.fingerprint,
        "layout_sha256": catalogue_profile.layout_sha256,
        "evaluation_method": "eval-v2",
        "evaluation_content_sha256": evaluation["content_sha256"],
        "catalogue_evaluation_method": CATALOGUE_EVALUATION_METHOD,
    }

    payload: dict[str, Json] = {
        "schema": CATALOGUE_REPORT_SCHEMA,
        "method": CATALOGUE_EVALUATION_METHOD,
        "source_verification": "verified_original_source_join",
        "scope": scope,
        "provenance": _companion_provenance(
            result, source_rows, provider_domain="catalogue-provider"
        ),
        "bindings": bindings,
        "preparation": _extract_preparation_summary(result),
        "population": overall_counts,
        "rates": overall_summary["rates"],
        "evidence_sufficiency": overall_summary["evidence_sufficiency"],
        "exact_success_cost": overall_exact_cost,
        "hybrid_route_distribution": hybrid_dist,
        "strategies": list[Json](replay.strategies),
        "rows": list[Json](rows),
        "strategy_summaries": strategy_summaries,
        "hybrid_route_summaries": hybrid_route_summaries,
        "category_summaries": category_summaries,
        "limitations": list[Json](_CATALOGUE_LIMITATIONS),
    }
    if econ_dict is not None:
        econ_pricing = as_object(econ_dict["pricing"])
        payload["legacy_eval_v2_economics"] = {
            "note": "legacy eval-v2 containment economics scope; distinct from catalogue-exact-v1",
            "economics_content_sha256": econ_dict["content_sha256"],
            "currency": econ_pricing["currency"],
            "basis_kind": econ_pricing["basis_kind"],
            "excluded_categories": econ_pricing["excluded_categories"],
            "summaries": econ_dict.get("summaries", []),
        }

    payload["content_sha256"] = fingerprint(payload)
    encoded = _check_canonical_reporting_budget(
        payload, "catalogue report", max_bytes=MAX_PROJECTION_JSON_BYTES
    )
    report = object.__new__(CatalogueReport)
    object.__setattr__(report, "_snapshot", encoded[:-1].decode("utf-8"))
    return report


def load_catalogue_report(path: str | Path) -> CatalogueReport:
    """Standalone inspection of a ``contextra.catalogue-report/1`` file (schema/digest only)."""
    raw = _read_language_file(path, MAX_CATALOGUE_INPUT_ARTIFACT_BYTES, "catalogue report")
    candidate = _loads_bounded_strict_json(
        raw,
        "catalogue report",
        max_bytes=MAX_CATALOGUE_INPUT_ARTIFACT_BYTES,
        max_depth=MAX_JSON_DEPTH,
        error_cls=ReportingError,
    )
    if not isinstance(candidate, dict):
        raise ReportingError("catalogue report: expected JSON object")
    validate_report_schema(candidate)
    expected_hash = fingerprint({k: v for k, v in candidate.items() if k != "content_sha256"})
    if candidate.get("content_sha256") != expected_hash:
        raise ReportingError("catalogue report: content_sha256 mismatch")

    standalone = dict(candidate)
    standalone["source_verification"] = "schema_digest_only"
    snap = canonical(standalone)
    report = object.__new__(CatalogueReport)
    object.__setattr__(report, "_snapshot", snap)
    return report


def verify_catalogue_report(
    report: str | Path | CatalogueReport,
    source: str | Path,
    *,
    dataset: Dataset,
    reference_profile: ReferenceProfile,
    catalogue_profile: CatalogueProfile,
    layout: Mapping[str, Json] | None = None,
    pricing: PricingModel | None = None,
    economics: EconomicsArtifact | None = None,
) -> CatalogueReport:
    """Recompute ``contextra.catalogue-report/1`` from original sources and require exact match."""
    if isinstance(report, CatalogueReport):
        candidate = loads(report._snapshot)
        if (
            isinstance(candidate, dict)
            and candidate.get("source_verification") == "schema_digest_only"
        ):
            raise ReportingError(
                "catalogue report: pass original artifact path or source-verified object to verify"
            )
        snapshot = report._snapshot
    else:
        raw = _read_language_file(report, MAX_CATALOGUE_INPUT_ARTIFACT_BYTES, "catalogue report")
        candidate = _loads_bounded_strict_json(
            raw,
            "catalogue report",
            max_bytes=MAX_CATALOGUE_INPUT_ARTIFACT_BYTES,
            max_depth=MAX_JSON_DEPTH,
            error_cls=ReportingError,
        )
        snapshot = canonical(candidate)

    if (
        not isinstance(candidate, dict)
        or candidate.get("schema") != CATALOGUE_REPORT_SCHEMA
        or candidate.get("content_sha256")
        != fingerprint({k: v for k, v in candidate.items() if k != "content_sha256"})
    ):
        raise ReportingError("catalogue report: invalid companion or content hash mismatch")
    validate_report_schema(candidate)

    expected = derive_catalogue_report(
        source,
        dataset=dataset,
        reference_profile=reference_profile,
        catalogue_profile=catalogue_profile,
        layout=layout,
        pricing=pricing,
        economics=economics,
    )
    if snapshot != expected._snapshot:
        raise ReportingError("catalogue report: artifact contradicts verified original sources")
    return expected


def _md_cell(value: object) -> str:
    return html.escape(str(value)).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def _fmt_rate(cell: Mapping[str, Json]) -> str:
    val = cell.get("value")
    shown = f"{val:.6g}" if isinstance(val, (int, float)) else str(cell["state"])
    return _md_cell(
        f"{shown} ({cell['numerator']}/{cell['denominator']}; pop {cell['population']})"
    )


def render_catalogue_report_markdown(report: CatalogueReport | Mapping[str, Json]) -> str:
    """Render safe escaped Markdown summary for a ``contextra.catalogue-report/1`` artifact."""
    data = report.to_dict() if isinstance(report, CatalogueReport) else dict(report)
    scope = as_object(data["scope"])
    pop = as_object(data["population"])
    rates = as_object(data["rates"])
    h_dist = as_object(data["hybrid_route_distribution"])
    lines = [
        "# Catalogue workload companion report",
        "",
        f"Dataset **{_md_cell(scope['builtin_dataset'] or scope['dataset_alias'])}** "
        f"(`{_md_cell(scope['scenario_id'])}` rev `{_md_cell(scope['scenario_revision'])}`).",
        f"Context window: `{_md_cell(scope['context_window_tokens'])}` tokens. "
        f"Verification tier: `{_md_cell(data['source_verification'])}`. "
        f"Review status: `{_md_cell(scope['review_status'])}`.",
        "",
        f"Population: scheduled={pop['S']}, attempted={pop['A']}, completed={pop['C']} "
        f"(SA={pop['SA']}, SU={pop['SU']}, CA={pop['CA']}, CU={pop['CU']}). "
        f"End-to-end exact success (scheduled): "
        f"{_fmt_rate(as_object(rates['end_to_end_exact_success_scheduled']))}.",
        f"Hybrid route distribution: "
        f"full_context={h_dist['full_context_count']}/{h_dist['eligible']}, "
        f"lexical_rag={h_dist['lexical_rag_count']}/{h_dist['eligible']}.",
        "",
        "## Strategy outcomes and denominators",
        "",
        "| Strategy | Route | S | A | C | Exact (CA) | Justified Abst (CU) | "
        "Scheduled Exact | Sufficiency | Exact-Success Cost |",
        "|---|---|---:|---:|---:|---|---|---|---|---|",
    ]
    all_summaries = [
        *as_array(data["strategy_summaries"]),
        *as_array(data["hybrid_route_summaries"]),
    ]
    for raw_item in all_summaries:
        item = as_object(raw_item)
        sp = as_object(item["population"])
        sr = as_object(item["rates"])
        sc = as_object(item["exact_success_cost"])
        route = item["effective_route"] or "all"
        cost_str = (
            f"{sc['cost_per_exact_success']:.6g} {sc['unit']}"
            if sc.get("state") == "measured"
            else f"{sc.get('state')} ({sc.get('reason')})"
        )
        lines.append(
            f"| {_md_cell(item['strategy_id'])} | {_md_cell(route)} | "
            f"{sp['S']} | {sp['A']} | {sp['C']} | "
            f"{_fmt_rate(as_object(sr['answerable_exact_rate']))} | "
            f"{_fmt_rate(as_object(sr['justified_abstention_rate']))} | "
            f"{_fmt_rate(as_object(sr['end_to_end_exact_success_scheduled']))} | "
            f"{_fmt_rate(as_object(sr['sufficient_delivery_rate']))} | "
            f"{_md_cell(cost_str)} |"
        )

    lines.extend(["", "## Limitations", ""])
    for lim in as_array(data["limitations"]):
        lines.append(f"- {_md_cell(lim)}")
    return "\n".join(lines) + "\n"


def catalogue_report_serialized_bytes(report: CatalogueReport) -> int:
    """Return the exact UTF-8 byte length of ``catalogue-report.json`` plus ``.md``."""
    if type(report) is not CatalogueReport:
        raise ReportingError("catalogue report: expected a derived companion")
    data = report.to_dict()
    if data.get("source_verification") != "verified_original_source_join":
        raise ReportingError("catalogue report: cannot publish standalone unverified inspection")
    raw = _check_canonical_reporting_budget(
        data, "catalogue report", max_bytes=MAX_PROJECTION_JSON_BYTES
    )
    text = render_catalogue_report_markdown(data).encode("utf-8")
    if len(text) > MAX_MARKDOWN_BYTES:
        raise ReportingError("catalogue report: Markdown exceeds byte limit")
    return len(raw) + len(text)


def write_catalogue_report(report: CatalogueReport, output_dir: str | Path) -> Path:
    """Publish ``catalogue-report.json`` and ``catalogue-report.md`` atomically in a new dir."""
    if type(report) is not CatalogueReport:
        raise ReportingError("catalogue report: expected a derived companion")
    data = report.to_dict()
    if data.get("source_verification") != "verified_original_source_join":
        raise ReportingError("catalogue report: cannot publish standalone unverified inspection")
    return _publish_companion(
        data,
        render_catalogue_report_markdown(data),
        output_dir,
        "catalogue-report",
        stage="catalogue report",
        temp_name=".catalogue-report.tmp",
    )
