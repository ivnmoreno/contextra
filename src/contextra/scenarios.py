"""Immutable reusable scenario definitions, validation, suitability, and instances."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from .accounting import ESTIMATOR
from .catalogue_workload import (
    CATALOGUE_SNAPSHOT_CUTOFF,
    REF006_SCENARIO,
    REF010_SCENARIO,
    REF012_SCENARIO,
    parse_temporal_question_params,
    validate_catalogue_dataset_bounds,
)
from .code_workload import CODE_DATASETS, REF007_SCENARIO, validate_code_dataset
from .dataset import Dataset, DatasetError, load_builtin_dataset
from .jsonio import (
    MAX_JSON_DEPTH,
    MAX_SCENARIO_BYTES,
    EvaluationError,
    FrozenJson,
    Json,
    ScenarioError,
    _loads_bounded_strict_json,
    _read_bounded_bytes,
    as_array,
    as_number,
    as_object,
    as_string,
    canonical,
    fields,
    fingerprint,
    freeze_json,
    nonempty,
    thaw_json,
)
from .multilingual import CONDITIONS, LANGUAGES, REF004_SCENARIO
from .passages import segment
from .reference_profile import DatasetIdentity, ReferenceProfile, validate_profile

SCENARIO_DEFINITION_SCHEMA = "contextra.scenario-definition/1"
SCENARIO_INSTANCE_SCHEMA = "contextra.scenario-instance/1"

SUPPORT_STATUSES = ("supported", "partial", "planned", "unsupported")
DIMENSION_TYPES = ("int", "float", "str", "bool", "enum")
APPLICABILITY_STATES = (
    "supported",
    "conditional",
    "incompatible_when_over_budget",
    "unsupported",
)
FORBIDDEN_WORKLOAD_DIMENSION_KEYS = frozenset(
    {
        "top_k",
        "strategy",
        "strategies",
        "model",
        "provider",
        "embedding_model",
        "temperature",
        "max_output_tokens",
        "context_window_tokens",
        "full_context_max_tokens",
        "cutoff",
        "rerank",
        "reranker",
        "segmentation",
        "chunk_size",
        "chunk_overlap",
        "lexical_analyzer",
        "candidate_depth",
        "fusion",
        "retrieval",
    }
)


def _req_nonempty(value: Json, label: str) -> str:
    try:
        return nonempty(value)
    except ValueError:
        raise ScenarioError(f"scenario: {label} must be non-empty text") from None


def _req_finite_number(value: Json, label: str) -> float:
    try:
        return as_number(value)
    except ValueError:
        raise ScenarioError(f"scenario: {label} must be finite numeric") from None


def _freeze_scenario(value: object, label: str) -> FrozenJson:
    try:
        return freeze_json(value)
    except (ValueError, TypeError):
        raise ScenarioError(f"scenario: {label} contains invalid or non-finite JSON") from None


def _thaw_scenario(value: object, label: str) -> Json:
    try:
        return thaw_json(value)
    except (ValueError, TypeError):
        raise ScenarioError(f"scenario: {label} must be finite valid JSON") from None


@dataclass(frozen=True, slots=True)
class CatalogEntryRef:
    """Reference to an authoritative catalogue entry in specs/benchmark-scenarios.md."""

    ref_id: str
    name: str
    family: str
    kind: str
    support_status: str

    def __post_init__(self) -> None:
        _req_nonempty(self.ref_id, "catalog.ref_id")
        _req_nonempty(self.name, "catalog.name")
        _req_nonempty(self.family, "catalog.family")
        _req_nonempty(self.kind, "catalog.kind")
        if self.support_status not in SUPPORT_STATUSES:
            raise ScenarioError(f"scenario: unsupported status {self.support_status!r}")

    def to_dict(self) -> dict[str, Json]:
        return {
            "ref_id": self.ref_id,
            "name": self.name,
            "family": self.family,
            "kind": self.kind,
            "support_status": self.support_status,
        }


@dataclass(frozen=True, slots=True)
class DimensionConstraint:
    """Schema and validation constraint for one intrinsic scenario workload dimension."""

    name: str
    value_type: str
    required: bool
    default: Json
    allowed_values: tuple[Json, ...] = ()
    min_value: int | float | None = None
    max_value: int | float | None = None

    def __post_init__(self) -> None:
        _req_nonempty(self.name, "dimension.name")
        if self.name in FORBIDDEN_WORKLOAD_DIMENSION_KEYS:
            raise ScenarioError(
                f"scenario: dimension {self.name!r} is an experimental treatment, "
                "not a workload axis"
            )
        if self.value_type not in DIMENSION_TYPES:
            raise ScenarioError(f"scenario: unsupported dimension type {self.value_type!r}")
        if type(self.required) is not bool:
            raise ScenarioError("scenario: dimension.required must be boolean")
        min_num: float | None = None
        max_num: float | None = None
        if self.min_value is not None:
            min_num = _req_finite_number(self.min_value, f"dimension {self.name!r} min_value")
        if self.max_value is not None:
            max_num = _req_finite_number(self.max_value, f"dimension {self.name!r} max_value")
        if min_num is not None and max_num is not None and min_num > max_num:
            raise ScenarioError(f"scenario: dimension {self.name!r} min_value exceeds max_value")
        object.__setattr__(
            self,
            "allowed_values",
            _freeze_scenario(tuple(self.allowed_values), f"dimension {self.name!r} allowed_values"),
        )
        if self.value_type == "enum" and not self.allowed_values:
            raise ScenarioError(f"scenario: enum dimension {self.name!r} requires allowed_values")
        if self.default is not None:
            self.validate_value(self.default)
            object.__setattr__(
                self, "default", _freeze_scenario(self.default, f"dimension {self.name!r} default")
            )

    def validate_value(self, value: Json | FrozenJson) -> Json:
        """Validate a concrete dimension value against type and numeric/enum bounds."""
        if self.value_type == "int":
            if type(value) is not int:
                raise ScenarioError(f"scenario: dimension {self.name!r} must be an integer")
            num: float = float(value)
            raw_val: Json = value
        elif self.value_type == "float":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ScenarioError(f"scenario: dimension {self.name!r} must be numeric")
            num = _req_finite_number(value, f"dimension {self.name!r}")
            raw_val = value
        elif self.value_type == "str":
            if type(value) is not str:
                raise ScenarioError(f"scenario: dimension {self.name!r} must be non-empty text")
            return _req_nonempty(value, f"dimension {self.name!r}")
        elif self.value_type == "bool":
            if type(value) is not bool:
                raise ScenarioError(f"scenario: dimension {self.name!r} must be boolean")
            return value
        else:
            raw_val = _thaw_scenario(value, f"dimension {self.name!r}")
            if not any(
                type(raw_val) is type(item) and raw_val == item for item in self.allowed_values
            ):
                raise ScenarioError(
                    f"scenario: dimension {self.name!r} value {raw_val!r} "
                    f"not in {self.allowed_values!r}"
                )
            return raw_val
        if self.min_value is not None and num < self.min_value:
            raise ScenarioError(f"scenario: dimension {self.name!r} below minimum {self.min_value}")
        if self.max_value is not None and num > self.max_value:
            raise ScenarioError(
                f"scenario: dimension {self.name!r} exceeds maximum {self.max_value}"
            )
        return raw_val

    def to_dict(self) -> dict[str, Json]:
        out: dict[str, Json] = {
            "name": self.name,
            "value_type": self.value_type,
            "required": self.required,
            "default": thaw_json(self.default),
        }
        if self.allowed_values:
            out["allowed_values"] = thaw_json(self.allowed_values)
        if self.min_value is not None:
            out["min_value"] = self.min_value
        if self.max_value is not None:
            out["max_value"] = self.max_value
        return out


@dataclass(frozen=True, slots=True)
class SuitabilityCriteria:
    """Dataset requirements evaluated against an actual validated Dataset."""

    required_languages: tuple[str, ...]
    required_dataset_schemas: tuple[int, ...]
    min_documents: int = 1
    max_documents: int | None = None
    min_questions: int = 1
    max_questions: int | None = None
    require_answerable: bool = True
    require_unanswerable: bool = False
    min_evidence_docs_per_question: int = 1
    require_categories: bool = False
    require_context_dependent_variants: bool = False

    def __post_init__(self) -> None:
        langs = tuple(
            _req_nonempty(lang, "suitability.required_languages")
            for lang in self.required_languages
        )
        schemas = tuple(self.required_dataset_schemas)
        if (
            not langs
            or not schemas
            or any(type(s) is not int or s not in (1, 2, 3) for s in schemas)
        ):
            raise ScenarioError("scenario: invalid suitability languages or schema requirements")
        if (
            self.min_documents < 1
            or self.min_questions < 1
            or self.min_evidence_docs_per_question < 1
        ):
            raise ScenarioError("scenario: suitability minimum counts must be >= 1")
        if self.max_documents is not None and self.max_documents < self.min_documents:
            raise ScenarioError("scenario: max_documents < min_documents")
        if self.max_questions is not None and self.max_questions < self.min_questions:
            raise ScenarioError("scenario: max_questions < min_questions")
        object.__setattr__(self, "required_languages", langs)
        object.__setattr__(self, "required_dataset_schemas", schemas)

    def to_dict(self) -> dict[str, Json]:
        out: dict[str, Json] = {
            "required_languages": list(self.required_languages),
            "required_dataset_schemas": list(self.required_dataset_schemas),
            "min_documents": self.min_documents,
            "min_questions": self.min_questions,
            "require_answerable": self.require_answerable,
            "require_unanswerable": self.require_unanswerable,
            "min_evidence_docs_per_question": self.min_evidence_docs_per_question,
            "require_categories": self.require_categories,
            "require_context_dependent_variants": self.require_context_dependent_variants,
        }
        if self.max_documents is not None:
            out["max_documents"] = self.max_documents
        if self.max_questions is not None:
            out["max_questions"] = self.max_questions
        return out


@dataclass(frozen=True, slots=True)
class MeasuredWorkload:
    """Observed corpus and question metrics derived directly from a validated Dataset."""

    document_count: int
    question_count: int
    answerable_count: int
    unanswerable_count: int
    total_corpus_chars: int
    estimated_corpus_tokens: int
    passage_count: int
    max_gold_docs_per_question: int
    languages: tuple[str, ...]
    dataset_schema_version: int

    def __post_init__(self) -> None:
        if any(
            type(x) is not int or x < 0
            for x in (
                self.document_count,
                self.question_count,
                self.answerable_count,
                self.unanswerable_count,
                self.total_corpus_chars,
                self.estimated_corpus_tokens,
                self.passage_count,
                self.max_gold_docs_per_question,
                self.dataset_schema_version,
            )
        ):
            raise ScenarioError("scenario: measured_workload counts must be non-bool integers")
        if self.answerable_count + self.unanswerable_count != self.question_count:
            raise ScenarioError("scenario: answerable + unanswerable != question_count")

    def to_dict(self) -> dict[str, Json]:
        return {
            "document_count": self.document_count,
            "question_count": self.question_count,
            "answerable_count": self.answerable_count,
            "unanswerable_count": self.unanswerable_count,
            "total_corpus_chars": self.total_corpus_chars,
            "estimated_corpus_tokens": self.estimated_corpus_tokens,
            "estimated_token_method": ESTIMATOR,
            "passage_count": self.passage_count,
            "max_gold_docs_per_question": self.max_gold_docs_per_question,
            "languages": list(self.languages),
            "dataset_schema_version": self.dataset_schema_version,
        }


@dataclass(frozen=True, slots=True)
class ScenarioDefinition:
    """Immutable, versioned reusable workload definition."""

    schema: str
    scenario_id: str
    version: str
    name: str
    description: str
    primary_family: str
    secondary_families: tuple[str, ...]
    catalogue_refs: tuple[str, ...]
    support_status: str
    dimensions: tuple[DimensionConstraint, ...]
    suitability: SuitabilityCriteria
    evaluation_requirements: tuple[str, ...]
    applicability: Mapping[str, str]
    provenance: Mapping[str, str]
    limitations: tuple[str, ...]
    catalog_entries: tuple[CatalogEntryRef, ...] = ()

    def __post_init__(self) -> None:
        if self.schema != SCENARIO_DEFINITION_SCHEMA:
            raise ScenarioError("scenario: unsupported scenario-definition schema")
        for field_lbl, val in (
            ("scenario_id", self.scenario_id),
            ("version", self.version),
            ("name", self.name),
            ("description", self.description),
            ("primary_family", self.primary_family),
        ):
            _req_nonempty(val, field_lbl)
        if self.support_status not in SUPPORT_STATUSES:
            raise ScenarioError(f"scenario: unsupported support_status {self.support_status!r}")
        if not self.catalogue_refs or any(not r.strip() for r in self.catalogue_refs):
            raise ScenarioError("scenario: catalogue_refs must be non-empty")
        dims = tuple(self.dimensions)
        dim_names = [d.name for d in dims]
        if len(dim_names) != len(set(dim_names)):
            raise ScenarioError("scenario: duplicate dimension constraint names")
        for strat, state in self.applicability.items():
            _req_nonempty(strat, "applicability.strategy")
            if state not in APPLICABILITY_STATES:
                raise ScenarioError(f"scenario: invalid strategy applicability state {state!r}")
        if not self.provenance:
            raise ScenarioError("scenario: provenance must not be empty")
        object.__setattr__(self, "secondary_families", tuple(self.secondary_families))
        object.__setattr__(self, "catalogue_refs", tuple(self.catalogue_refs))
        object.__setattr__(self, "dimensions", dims)
        object.__setattr__(
            self,
            "evaluation_requirements",
            tuple(_req_nonempty(e, "evaluation_requirement") for e in self.evaluation_requirements),
        )
        object.__setattr__(
            self, "applicability", MappingProxyType(dict(sorted(self.applicability.items())))
        )
        object.__setattr__(
            self,
            "provenance",
            MappingProxyType(
                {
                    _req_nonempty(k, "provenance.key"): _req_nonempty(v, "provenance.value")
                    for k, v in sorted(self.provenance.items())
                }
            ),
        )
        object.__setattr__(
            self,
            "limitations",
            tuple(_req_nonempty(item, "limitation") for item in self.limitations),
        )
        object.__setattr__(self, "catalog_entries", tuple(self.catalog_entries))

    def to_dict(self) -> dict[str, Json]:
        out: dict[str, Json] = {
            "schema": self.schema,
            "scenario_id": self.scenario_id,
            "version": self.version,
            "name": self.name,
            "description": self.description,
            "primary_family": self.primary_family,
            "secondary_families": list(self.secondary_families),
            "catalogue_refs": list(self.catalogue_refs),
            "support_status": self.support_status,
            "dimensions": [d.to_dict() for d in self.dimensions],
            "suitability": self.suitability.to_dict(),
            "evaluation_requirements": list(self.evaluation_requirements),
            "applicability": dict(self.applicability),
            "provenance": dict(self.provenance),
            "limitations": list(self.limitations),
        }
        if self.catalog_entries:
            out["catalog_entries"] = [c.to_dict() for c in self.catalog_entries]
        return out

    @property
    def fingerprint(self) -> str:
        return fingerprint(self.to_dict())

    def resolve_dimensions(
        self, overrides: Mapping[str, Json | FrozenJson] | None = None
    ) -> dict[str, Json]:
        """Resolve dimension defaults with overrides, rejecting treatment keys and unknown names."""
        raw = dict(overrides or {})
        for key in raw:
            if key in FORBIDDEN_WORKLOAD_DIMENSION_KEYS:
                raise ScenarioError(
                    f"scenario: treatment key {key!r} is forbidden in scenario dimensions"
                )
        by_name = {d.name: d for d in self.dimensions}
        unknown = sorted(raw.keys() - by_name.keys())
        if unknown:
            raise ScenarioError(f"scenario: unknown dimensions for {self.scenario_id}: {unknown}")
        resolved: dict[str, Json] = {}
        for dim in self.dimensions:
            if dim.name in raw:
                resolved[dim.name] = dim.validate_value(raw[dim.name])
            elif dim.required and dim.default is None:
                raise ScenarioError(f"scenario: missing required dimension {dim.name!r}")
            else:
                resolved[dim.name] = thaw_json(dim.default)
        return resolved


@dataclass(frozen=True, slots=True)
class ScenarioInstance:
    """Immutable concrete scenario configuration bound to an exact validated dataset."""

    schema: str
    instance_id: str
    scenario_id: str
    scenario_version: str
    definition_fingerprint: str
    dimensions: Mapping[str, Json | FrozenJson]
    dataset: DatasetIdentity
    question_set_fingerprint: str
    reference_profile: Mapping[str, Json | FrozenJson] | None
    generator_provenance: Mapping[str, Json | FrozenJson] | None
    measured_workload: MeasuredWorkload
    compatibility: Mapping[str, str]

    def __post_init__(self) -> None:
        if self.schema != SCENARIO_INSTANCE_SCHEMA:
            raise ScenarioError("scenario: unsupported scenario-instance schema")
        for field_lbl, val in (
            ("instance_id", self.instance_id),
            ("scenario_id", self.scenario_id),
            ("scenario_version", self.scenario_version),
            ("definition_fingerprint", self.definition_fingerprint),
            ("question_set_fingerprint", self.question_set_fingerprint),
        ):
            _req_nonempty(val, field_lbl)
        for key in self.dimensions:
            if key in FORBIDDEN_WORKLOAD_DIMENSION_KEYS:
                raise ScenarioError(f"scenario: treatment key {key!r} cannot be bound to instance")
        frozen_dims = _freeze_scenario(dict(self.dimensions), "instance.dimensions")
        object.__setattr__(self, "dimensions", frozen_dims)
        if self.reference_profile is not None:
            object.__setattr__(
                self,
                "reference_profile",
                _freeze_scenario(dict(self.reference_profile), "instance.reference_profile"),
            )
        if self.generator_provenance is not None:
            object.__setattr__(
                self,
                "generator_provenance",
                _freeze_scenario(dict(self.generator_provenance), "instance.generator_provenance"),
            )
        frozen_compat: dict[str, str] = {}
        for k, v in sorted(self.compatibility.items()):
            ck = _req_nonempty(k, "compatibility.key")
            cv = _req_nonempty(v, "compatibility.value")
            if cv not in APPLICABILITY_STATES:
                raise ScenarioError(f"scenario: invalid compatibility state {cv!r}")
            frozen_compat[ck] = cv
        object.__setattr__(self, "compatibility", MappingProxyType(frozen_compat))

    def to_identity_payload(self) -> dict[str, Json]:
        """Intrinsic instance identity payload independent of downstream run treatments."""
        return {
            "schema": self.schema,
            "scenario_id": self.scenario_id,
            "scenario_version": self.scenario_version,
            "definition_fingerprint": self.definition_fingerprint,
            "dimensions": thaw_json(self.dimensions),
            "dataset": self.dataset.to_dict(),
            "question_set_fingerprint": self.question_set_fingerprint,
            "reference_profile": (
                thaw_json(self.reference_profile) if self.reference_profile is not None else None
            ),
            "generator_provenance": (
                thaw_json(self.generator_provenance)
                if self.generator_provenance is not None
                else None
            ),
        }

    @property
    def fingerprint(self) -> str:
        return fingerprint(self.to_identity_payload())

    def to_dict(self) -> dict[str, Json]:
        out: dict[str, Json] = {
            "schema": self.schema,
            "instance_id": self.instance_id,
            "scenario_id": self.scenario_id,
            "scenario_version": self.scenario_version,
            "definition_fingerprint": self.definition_fingerprint,
            "instance_fingerprint": self.fingerprint,
            "dimensions": thaw_json(self.dimensions),
            "dataset": self.dataset.to_dict(),
            "question_set_fingerprint": self.question_set_fingerprint,
            "reference_profile": (
                thaw_json(self.reference_profile) if self.reference_profile is not None else None
            ),
            "generator_provenance": (
                thaw_json(self.generator_provenance)
                if self.generator_provenance is not None
                else None
            ),
            "measured_workload": self.measured_workload.to_dict(),
            "compatibility": thaw_json(self.compatibility),
        }
        out["content_sha256"] = fingerprint(out)
        return out


def measure_dataset_characteristics(dataset: Dataset) -> MeasuredWorkload:
    """Measure intrinsic corpus and question dimensions directly from a validated Dataset."""
    try:
        dataset.validate()
    except DatasetError as error:
        raise ScenarioError(f"dataset: {error}") from error
    manifest = dataset.manifest.to_dict()
    passages = segment(dataset.corpus)
    total_chars = sum(len(doc.text) for doc in dataset.corpus)
    est_tokens = sum((len(doc.text.encode("utf-8")) + 3) // 4 for doc in dataset.corpus)
    answerable_count = sum(1 for a in dataset.annotations if a.answerable)
    unanswerable_count = len(dataset.annotations) - answerable_count
    max_evidence_docs = max(
        (len({e.document_id for e in a.evidence}) for a in dataset.annotations),
        default=0,
    )
    profile = dataset.language_profile
    return MeasuredWorkload(
        document_count=len(dataset.corpus),
        question_count=len(dataset.questions),
        answerable_count=answerable_count,
        unanswerable_count=unanswerable_count,
        total_corpus_chars=total_chars,
        estimated_corpus_tokens=est_tokens,
        passage_count=len(passages),
        max_gold_docs_per_question=max_evidence_docs,
        languages=profile.corpus_languages if profile else (as_string(manifest["language"]),),
        dataset_schema_version=int(as_number(manifest["schema_version"])),
    )


def _ref004_dimensions(
    dataset: Dataset, dimensions: Mapping[str, Json | FrozenJson] | None
) -> dict[str, Json]:
    profile = dataset.language_profile
    manifest = dataset.manifest.to_dict()
    if profile is None:
        raise ScenarioError("suitability: REF-004 requires a schema-3 declared language profile")
    corpus = as_string(manifest["language"])
    declared = (corpus, profile.query_language, profile.requested_answer_language)
    condition = next((name for name, value in CONDITIONS.items() if value == declared), None)
    if condition is None or (corpus == "mul" and profile.corpus_languages != LANGUAGES):
        raise ScenarioError("suitability: declarations do not match a supported REF-004 condition")
    required: dict[str, Json] = {
        "condition": condition,
        "corpus_language": corpus,
        "query_language": profile.query_language,
        "requested_answer_language": profile.requested_answer_language,
    }
    for key, value in (dimensions or {}).items():
        if key not in required or required[key] != value:
            raise ScenarioError("suitability: REF-004 dimensions contradict dataset declarations")
    return required


def _ref007_dimensions(
    dataset: Dataset,
    dimensions: Mapping[str, Json | FrozenJson] | None,
    *,
    measured: MeasuredWorkload | None = None,
) -> dict[str, Json]:
    try:
        info = validate_code_dataset(dataset)
    except ValueError as error:
        raise ScenarioError(f"suitability: {error}") from None
    snapshot_id = as_string(dataset.manifest.to_dict()["dataset_id"])
    if (
        snapshot_id not in CODE_DATASETS
        or dataset.fingerprint != load_builtin_dataset(snapshot_id).fingerprint
    ):
        raise ScenarioError("suitability: REF-007 requires an exact curated code snapshot dataset")
    if len(info.programming_languages) != 1:
        raise ScenarioError("suitability: REF-007 snapshot must declare one programming language")
    workload = measured or measure_dataset_characteristics(dataset)
    size_band = "tiny" if workload.estimated_corpus_tokens <= 10_000 else "unsupported"
    if size_band != "tiny":
        raise ScenarioError("suitability: REF-007 curated snapshots belong to size_band 'tiny'")
    depth_class = "three_files_plus" if workload.max_gold_docs_per_question >= 3 else "two_files"
    required: dict[str, Json] = {
        "snapshot": snapshot_id,
        "repository_id": info.repository_id,
        "revision": info.revision,
        "programming_language": info.programming_languages[0],
        "size_band": size_band,
        "dependency_depth_class": depth_class,
    }
    for key, value in (dimensions or {}).items():
        if key not in required or required[key] != value:
            raise ScenarioError("suitability: REF-007 dimensions contradict dataset declarations")
    return required


def check_dataset_suitability(
    definition: ScenarioDefinition,
    dataset: Dataset,
    *,
    dimensions: Mapping[str, Json | FrozenJson] | None = None,
) -> MeasuredWorkload:
    """Verify that a Dataset satisfies a ScenarioDefinition's suitability criteria."""
    if definition.support_status in {"planned", "unsupported"}:
        raise ScenarioError(
            f"scenario: {definition.scenario_id} has "
            f"support_status={definition.support_status!r} and is not executable"
        )
    measured = measure_dataset_characteristics(dataset)
    if definition.scenario_id == "ref-014-repeated-query-caching":
        if measured.estimated_corpus_tokens < 512:
            raise ScenarioError(
                "suitability: REF-014 requires at least 512 estimated corpus tokens"
            )
        if len({question.text for question in dataset.questions}) != measured.question_count:
            raise ScenarioError("suitability: REF-014 requires distinct question texts")
    criteria = definition.suitability
    if measured.dataset_schema_version not in criteria.required_dataset_schemas:
        raise ScenarioError(
            f"suitability: dataset schema {measured.dataset_schema_version} "
            f"incompatible with {definition.scenario_id} "
            f"(requires {criteria.required_dataset_schemas})"
        )
    if not set(measured.languages).issubset(criteria.required_languages):
        raise ScenarioError(
            f"suitability: dataset language {measured.languages} "
            f"not in required {criteria.required_languages}"
        )
    if measured.document_count < criteria.min_documents or (
        criteria.max_documents is not None and measured.document_count > criteria.max_documents
    ):
        raise ScenarioError(
            f"suitability: document_count={measured.document_count} outside "
            f"[{criteria.min_documents}, {criteria.max_documents}]"
        )
    if measured.question_count < criteria.min_questions or (
        criteria.max_questions is not None and measured.question_count > criteria.max_questions
    ):
        raise ScenarioError(
            f"suitability: question_count={measured.question_count} outside "
            f"[{criteria.min_questions}, {criteria.max_questions}]"
        )
    if criteria.require_answerable and measured.answerable_count == 0:
        raise ScenarioError(f"suitability: {definition.scenario_id} requires answerable questions")
    if criteria.require_unanswerable and measured.unanswerable_count == 0:
        raise ScenarioError(
            f"suitability: {definition.scenario_id} requires unanswerable questions"
        )
    if criteria.min_evidence_docs_per_question > 1 and (
        measured.max_gold_docs_per_question < criteria.min_evidence_docs_per_question
    ):
        raise ScenarioError(
            f"suitability: {definition.scenario_id} requires multi-document evidence "
            f"(>= {criteria.min_evidence_docs_per_question} gold docs)"
        )
    if criteria.require_categories and any(a.category is None for a in dataset.annotations):
        raise ScenarioError(f"suitability: {definition.scenario_id} requires question categories")
    require_ctx = criteria.require_context_dependent_variants and not (
        dimensions is not None and dimensions.get("context_dependent_variants") is False
    )
    if require_ctx and not any(d.metadata.get("context_dependent") is True for d in dataset.corpus):
        raise ScenarioError(
            f"suitability: {definition.scenario_id} requires "
            "context_dependent document metadata variants"
        )
    if definition.scenario_id == REF004_SCENARIO:
        derived = _ref004_dimensions(dataset, dimensions)
        condition = as_string(derived["condition"])
        if dataset.fingerprint != load_builtin_dataset(condition).fingerprint:
            raise ScenarioError("suitability: REF-004 requires the exact curated condition dataset")
        definition.resolve_dimensions(derived)
    elif definition.scenario_id == REF007_SCENARIO:
        derived = _ref007_dimensions(dataset, dimensions, measured=measured)
        definition.resolve_dimensions(derived)
    elif definition.scenario_id == REF010_SCENARIO:
        _check_ref010_suitability(dataset)
        if dimensions is not None:
            definition.resolve_dimensions(dimensions)
    elif definition.scenario_id == REF012_SCENARIO:
        _check_ref012_suitability(dataset)
        if dimensions is not None:
            definition.resolve_dimensions(dimensions)
    elif definition.scenario_id == REF006_SCENARIO:
        _check_ref006_suitability(dataset)
        if dimensions is not None:
            definition.resolve_dimensions(dimensions)
    elif dimensions is not None:
        definition.resolve_dimensions(dimensions)
    return measured


def _check_ref010_suitability(dataset: Dataset) -> None:
    try:
        validate_catalogue_dataset_bounds(dataset)
        if not any(
            "[POLICY RECORD " in d.text
            and "record_key=" in d.text
            and "published_on=" in d.text
            and "valid_from=" in d.text
            and "authority=" in d.text
            for d in dataset.corpus
        ):
            raise ValueError("dataset lacks declared temporal policy records")
        for q in dataset.questions:
            parse_temporal_question_params(q.text)
    except ValueError as error:
        raise ScenarioError(f"suitability: REF-010 {error}") from None


def _check_ref012_suitability(dataset: Dataset) -> None:
    try:
        validate_catalogue_dataset_bounds(dataset)
        long_docs = [d for d in dataset.corpus if 16_384 <= len(d.text.encode("utf-8")) <= 20_480]
        if not long_docs:
            raise ValueError("dataset requires a 16-20 KiB primary normalized document")
        if not any(
            "[SECTION id=" in d.text and "[TABLE id=" in d.text and "[ROW " in d.text
            for d in long_docs
        ):
            raise ValueError("primary document lacks normalized section/table/row structure")
    except ValueError as error:
        raise ScenarioError(f"suitability: REF-012 {error}") from None


def _check_ref006_suitability(dataset: Dataset) -> None:
    try:
        validate_catalogue_dataset_bounds(dataset)
        if not any("bridge=<entity>; final=<value>" in q.text for q in dataset.questions):
            raise ValueError("questions must declare 'bridge=<entity>; final=<value>' contract")
        for ann in dataset.annotations:
            if ann.answerable and len({ev.document_id for ev in ann.evidence}) < 2:
                raise ValueError(
                    f"answerable question {ann.question_id!r} requires >= 2 distinct evidence docs"
                )
    except ValueError as error:
        raise ScenarioError(f"suitability: REF-006 {error}") from None


def instantiate_scenario(
    definition_or_id: ScenarioDefinition | str,
    dataset: Dataset,
    *,
    instance_id: str | None = None,
    dimensions: Mapping[str, Json] | None = None,
    reference_profile: ReferenceProfile | None = None,
    generator_provenance: Mapping[str, Json] | None = None,
    compatibility: Mapping[str, str] | None = None,
) -> ScenarioInstance:
    """Bind a reusable ScenarioDefinition to concrete validated workload artifacts."""
    definition = (
        get_scenario(definition_or_id) if isinstance(definition_or_id, str) else definition_or_id
    )
    if definition.scenario_id == REF004_SCENARIO:
        dimensions = _ref004_dimensions(dataset, dimensions)
    elif definition.scenario_id == REF007_SCENARIO:
        dimensions = _ref007_dimensions(dataset, dimensions)
    resolved_dims = definition.resolve_dimensions(dimensions)
    measured = check_dataset_suitability(definition, dataset, dimensions=resolved_dims)
    dataset_identity = DatasetIdentity.from_dataset(dataset)
    if reference_profile is not None:
        try:
            validate_profile(reference_profile, dataset)
        except (EvaluationError, DatasetError, ValueError, TypeError, AttributeError):
            raise ScenarioError("scenario: invalid or inconsistent reference_profile") from None
        if reference_profile.dataset != dataset_identity:
            raise ScenarioError("scenario: reference_profile dataset mismatch")
    q_fp = fingerprint([{"id": q.id, "text": q.text} for q in dataset.questions])
    profile_summary: Mapping[str, Json] | None = (
        {
            "schema": reference_profile.schema,
            "profile_id": reference_profile.profile_id,
            "revision": reference_profile.revision,
            "fingerprint": reference_profile.fingerprint,
        }
        if reference_profile is not None
        else None
    )
    resolved_id = (
        _req_nonempty(instance_id, "instance_id")
        if instance_id is not None
        else f"{definition.scenario_id}:{dataset_identity.dataset_id}"
    )
    compat = dict(compatibility) if compatibility is not None else dict(definition.applicability)
    return ScenarioInstance(
        schema=SCENARIO_INSTANCE_SCHEMA,
        instance_id=resolved_id,
        scenario_id=definition.scenario_id,
        scenario_version=definition.version,
        definition_fingerprint=definition.fingerprint,
        dimensions=resolved_dims,
        dataset=dataset_identity,
        question_set_fingerprint=q_fp,
        reference_profile=profile_summary,
        generator_provenance=generator_provenance,
        measured_workload=measured,
        compatibility=compat,
    )


def _standard_applicability(*, dense_status: str = "supported") -> dict[str, str]:
    return {
        "full_context": "incompatible_when_over_budget",
        "lexical_rag": "supported",
        "dense_rag": dense_status,
        "hybrid": "supported",
    }


def _build_builtin_scenarios() -> tuple[ScenarioDefinition, ...]:
    base_prov = {"source": "contextra-m6", "author": "Contextra benchmark suite"}
    return (
        ScenarioDefinition(
            schema=SCENARIO_DEFINITION_SCHEMA,
            scenario_id="ref-001-small-monolingual",
            version="1.0.0",
            name="Small Monolingual Baseline",
            description=(
                "Inspectable monolingual corpus comparing Full Context, RAG, and Hybrid "
                "with explicit distractors and abstention."
            ),
            primary_family="A",
            secondary_families=("G", "E"),
            catalogue_refs=("REF-001", "G01", "A01", "E10"),
            support_status="supported",
            dimensions=(
                DimensionConstraint("corpus_size_band", "enum", False, "tiny", ("tiny", "small")),
                DimensionConstraint("document_count", "int", False, 12, min_value=4, max_value=64),
                DimensionConstraint(
                    "unanswerable_count", "int", False, 2, min_value=1, max_value=32
                ),
                DimensionConstraint("language", "enum", False, "en", ("en",)),
                DimensionConstraint(
                    "split",
                    "enum",
                    False,
                    "evaluation",
                    ("dev", "tuning", "validation", "evaluation"),
                ),
            ),
            suitability=SuitabilityCriteria(
                required_languages=("en",),
                required_dataset_schemas=(1, 2),
                min_documents=4,
                max_documents=500,
                min_questions=2,
                require_answerable=True,
                require_unanswerable=True,
            ),
            evaluation_requirements=("eval-v1", "eval-v2", "evidence_sufficiency"),
            applicability=_standard_applicability(),
            provenance=base_prov,
            limitations=(
                "Small offline monolingual workloads do not prove large-corpus scaling "
                "or architecture superiority.",
            ),
            catalog_entries=(
                CatalogEntryRef(
                    "REF-001", "Small monolingual corpus", "A", "reference_profile", "supported"
                ),
            ),
        ),
        ScenarioDefinition(
            schema=SCENARIO_DEFINITION_SCHEMA,
            scenario_id="ref-002-semantic-search",
            version="1.0.0",
            name="Controlled Monolingual Semantic Search",
            description=(
                "Paraphrased monolingual search workload minimizing lexical overlap between "
                "queries and source documents at bounded offline scale."
            ),
            primary_family="A",
            secondary_families=("G", "E"),
            catalogue_refs=("REF-002", "A02", "E06"),
            support_status="partial",
            dimensions=(
                DimensionConstraint("corpus_size_band", "enum", False, "tiny", ("tiny", "small")),
                DimensionConstraint("document_count", "int", False, 12, min_value=6, max_value=120),
                DimensionConstraint(
                    "unanswerable_count", "int", False, 4, min_value=1, max_value=32
                ),
                DimensionConstraint("language", "enum", False, "en", ("en",)),
                DimensionConstraint(
                    "split",
                    "enum",
                    False,
                    "evaluation",
                    ("dev", "tuning", "validation", "evaluation"),
                ),
            ),
            suitability=SuitabilityCriteria(
                required_languages=("en",),
                required_dataset_schemas=(2,),
                min_documents=6,
                min_questions=4,
                require_answerable=True,
                require_unanswerable=True,
                require_categories=True,
            ),
            evaluation_requirements=(
                "eval-v2",
                "passage_coverage",
                "ranking",
                "evidence_sufficiency",
            ),
            applicability=_standard_applicability(),
            provenance=base_prov,
            limitations=(
                "Partial REF-002 support: runs controlled offline, local, and opt-in "
                "remote embedding scales; 1M+ token scale remains deferred.",
            ),
            catalog_entries=(
                CatalogEntryRef(
                    "REF-002",
                    "Large monolingual semantic search",
                    "A",
                    "reference_profile",
                    "partial",
                ),
            ),
        ),
        ScenarioDefinition(
            schema=SCENARIO_DEFINITION_SCHEMA,
            scenario_id="ref-003-exact-identifier",
            version="1.0.0",
            name="Exact Keyword and Identifier Lookup",
            description=(
                "Workloads requiring exact alphanumeric codes, ports, or identifiers "
                "amidst near-match distractors."
            ),
            primary_family="A",
            secondary_families=("E",),
            catalogue_refs=("REF-003", "A01", "E03"),
            support_status="supported",
            dimensions=(
                DimensionConstraint("document_count", "int", False, 10, min_value=4, max_value=100),
                DimensionConstraint(
                    "near_match_ratio", "float", False, 0.5, min_value=0.0, max_value=1.0
                ),
                DimensionConstraint("language", "enum", False, "en", ("en",)),
                DimensionConstraint(
                    "split",
                    "enum",
                    False,
                    "evaluation",
                    ("dev", "tuning", "validation", "evaluation"),
                ),
            ),
            suitability=SuitabilityCriteria(
                required_languages=("en",),
                required_dataset_schemas=(1, 2),
                min_documents=4,
                min_questions=3,
                require_answerable=True,
            ),
            evaluation_requirements=("eval-v2", "evidence_sufficiency", "ranking"),
            applicability=_standard_applicability(),
            provenance=base_prov,
            limitations=(
                "Controlled alphanumeric templates do not cover arbitrary source-code ASTs (M8).",
            ),
            catalog_entries=(
                CatalogEntryRef(
                    "REF-003",
                    "Exact keyword and identifier search",
                    "A",
                    "reference_profile",
                    "supported",
                ),
            ),
        ),
        ScenarioDefinition(
            schema=SCENARIO_DEFINITION_SCHEMA,
            scenario_id="ref-005-multi-doc-evidence",
            version="1.0.0",
            name="Multi-Document Evidence Aggregation",
            description=(
                "Queries requiring combining distinct evidence facts spread across multiple "
                "source documents, with alternative verification routes where defined."
            ),
            primary_family="B",
            secondary_families=("A", "E"),
            catalogue_refs=("REF-005", "B02", "E09"),
            support_status="supported",
            dimensions=(
                DimensionConstraint("document_count", "int", False, 12, min_value=4, max_value=100),
                DimensionConstraint("question_count", "int", False, 6, min_value=2, max_value=40),
                DimensionConstraint(
                    "evidence_docs_per_question", "int", False, 2, min_value=2, max_value=4
                ),
                DimensionConstraint("include_alternative_route", "bool", False, True),
                DimensionConstraint("language", "enum", False, "en", ("en",)),
                DimensionConstraint(
                    "split",
                    "enum",
                    False,
                    "evaluation",
                    ("dev", "tuning", "validation", "evaluation"),
                ),
            ),
            suitability=SuitabilityCriteria(
                required_languages=("en",),
                required_dataset_schemas=(2,),
                min_documents=4,
                min_questions=2,
                require_answerable=True,
                min_evidence_docs_per_question=2,
                require_categories=True,
            ),
            evaluation_requirements=(
                "eval-v2",
                "evidence_sufficiency",
                "document_coverage",
                "passage_coverage",
            ),
            applicability=_standard_applicability(),
            provenance=base_prov,
            limitations=(
                "Evaluates distributed fact aggregation and span sufficiency; complex "
                "unconstrained multi-hop chains (REF-006) remain future work.",
            ),
            catalog_entries=(
                CatalogEntryRef(
                    "REF-005", "Multi-document evidence", "B", "reference_profile", "supported"
                ),
            ),
        ),
        ScenarioDefinition(
            schema=SCENARIO_DEFINITION_SCHEMA,
            scenario_id="ref-008-needle-in-haystack",
            version="1.0.0",
            name="Controlled Needle-in-a-Haystack Localization",
            description=(
                "Targets facts placed at configurable relative positions inside controlled long "
                "filler documents to test position sensitivity and context budget boundaries."
            ),
            primary_family="E",
            secondary_families=("G",),
            catalogue_refs=("REF-008", "E01", "E02", "E08"),
            support_status="partial",
            dimensions=(
                DimensionConstraint("document_count", "int", False, 6, min_value=2, max_value=40),
                DimensionConstraint(
                    "target_doc_chars", "int", False, 1200, min_value=300, max_value=12000
                ),
                DimensionConstraint(
                    "needle_depth", "float", False, 0.5, min_value=0.0, max_value=1.0
                ),
                DimensionConstraint("language", "enum", False, "en", ("en",)),
                DimensionConstraint(
                    "split",
                    "enum",
                    False,
                    "evaluation",
                    ("dev", "tuning", "validation", "evaluation"),
                ),
            ),
            suitability=SuitabilityCriteria(
                required_languages=("en",),
                required_dataset_schemas=(2,),
                min_documents=2,
                min_questions=2,
                require_answerable=True,
                require_categories=True,
            ),
            evaluation_requirements=("eval-v2", "evidence_sufficiency", "budget_incompatibility"),
            applicability=_standard_applicability(),
            provenance=base_prov,
            limitations=(
                "Partial REF-008 support: bounded offline corpus scale simulates context "
                "overflow and position effects without requiring 100K+ live model tokens.",
            ),
            catalog_entries=(
                CatalogEntryRef(
                    "REF-008", "Needle-in-a-haystack", "E", "reference_profile", "partial"
                ),
            ),
        ),
        ScenarioDefinition(
            schema=SCENARIO_DEFINITION_SCHEMA,
            scenario_id="ref-009-distractor-heavy",
            version="1.0.0",
            name="Distractor-Heavy Corpus with Context-Dependent Variants",
            description=(
                "High density of lexically overlapping distractors plus cross-passage "
                "antecedent sentences whose isolated segments lack subject resolution."
            ),
            primary_family="E",
            secondary_families=("A",),
            catalogue_refs=("REF-009", "E03", "E07"),
            support_status="supported",
            dimensions=(
                DimensionConstraint("document_count", "int", False, 14, min_value=4, max_value=100),
                DimensionConstraint(
                    "distractor_per_question", "int", False, 3, min_value=1, max_value=12
                ),
                DimensionConstraint("context_dependent_variants", "bool", False, True),
                DimensionConstraint("language", "enum", False, "en", ("en",)),
                DimensionConstraint(
                    "split",
                    "enum",
                    False,
                    "evaluation",
                    ("dev", "tuning", "validation", "evaluation"),
                ),
            ),
            suitability=SuitabilityCriteria(
                required_languages=("en",),
                required_dataset_schemas=(2,),
                min_documents=4,
                min_questions=2,
                require_answerable=True,
                require_categories=True,
                require_context_dependent_variants=True,
            ),
            evaluation_requirements=("eval-v2", "evidence_sufficiency", "passage_coverage"),
            applicability=_standard_applicability(),
            provenance=base_prov,
            limitations=(
                "Context-dependent variants exercise matched independent vs. contextual "
                "remote embedding evaluation; live provider runs require explicit opt-in "
                "and remain outside offline validation.",
            ),
            catalog_entries=(
                CatalogEntryRef(
                    "REF-009", "Distractor-heavy corpus", "E", "reference_profile", "supported"
                ),
            ),
        ),
        ScenarioDefinition(
            schema=SCENARIO_DEFINITION_SCHEMA,
            scenario_id="ref-011-no-answer-abstention",
            version="1.0.0",
            name="No-Answer and Near-Sufficient Abstention",
            description=(
                "Unanswerable queries paired with partial/near-sufficient distractor passages "
                "that tempt unsupported claims."
            ),
            primary_family="E",
            secondary_families=("K",),
            catalogue_refs=("REF-011", "E10", "K06"),
            support_status="supported",
            dimensions=(
                DimensionConstraint("document_count", "int", False, 8, min_value=2, max_value=80),
                DimensionConstraint("answerable_count", "int", False, 2, min_value=1, max_value=40),
                DimensionConstraint(
                    "unanswerable_count", "int", False, 4, min_value=1, max_value=40
                ),
                DimensionConstraint(
                    "near_sufficient_traps", "int", False, 2, min_value=0, max_value=20
                ),
                DimensionConstraint("language", "enum", False, "en", ("en",)),
                DimensionConstraint(
                    "split",
                    "enum",
                    False,
                    "evaluation",
                    ("dev", "tuning", "validation", "evaluation"),
                ),
            ),
            suitability=SuitabilityCriteria(
                required_languages=("en",),
                required_dataset_schemas=(1, 2),
                min_documents=2,
                min_questions=2,
                require_answerable=True,
                require_unanswerable=True,
            ),
            evaluation_requirements=("eval-v2", "abstention", "evidence_sufficiency"),
            applicability=_standard_applicability(),
            provenance=base_prov,
            limitations=(
                "Evaluates sentinel-exact abstention semantics (norm-v1 / sentinel-exact-v1); "
                "unanswerable rows have not_applicable sufficiency.",
            ),
            catalog_entries=(
                CatalogEntryRef(
                    "REF-011", "No-answer and abstention", "E", "reference_profile", "supported"
                ),
            ),
        ),
        ScenarioDefinition(
            schema=SCENARIO_DEFINITION_SCHEMA,
            scenario_id="ref-013-frequent-updates",
            version="1.0.0",
            name="Frequently Updated Corpus",
            description=(
                "Bounded multi-epoch snapshot evolution evaluating unchanged, modified, deleted, "
                "and added facts with rebuild-v1 maintenance accounting and epoch barriers."
            ),
            primary_family="J",
            secondary_families=(),
            catalogue_refs=("REF-013", "J01", "J02", "J03", "J04"),
            support_status="partial",
            dimensions=(
                DimensionConstraint("language", "enum", False, "en", ("en",)),
                DimensionConstraint(
                    "split",
                    "enum",
                    False,
                    "evaluation",
                    ("dev", "tuning", "validation", "evaluation"),
                ),
            ),
            suitability=SuitabilityCriteria(
                required_languages=("en",),
                required_dataset_schemas=(2,),
                min_documents=2,
                max_documents=40,
                min_questions=4,
                max_questions=40,
                require_answerable=True,
                require_unanswerable=True,
                require_categories=True,
            ),
            evaluation_requirements=("eval-v2", "workload_economics"),
            applicability=_standard_applicability() | {"cag": "incompatible_when_over_budget"},
            provenance={"source": "contextra-feature-014", "author": "Contextra benchmark suite"},
            limitations=(
                "Operational rebuild-v1 mode replaces preparation state per epoch sequentially "
                "behind epoch barriers; incremental index mutation, vector deletion compaction, "
                "and streaming updates remain excluded.",
            ),
            catalog_entries=(
                CatalogEntryRef(
                    "REF-013", "Frequently updated corpus", "J", "reference_profile", "partial"
                ),
            ),
        ),
        ScenarioDefinition(
            schema=SCENARIO_DEFINITION_SCHEMA,
            scenario_id="ref-014-repeated-query-caching",
            version="1.0.0",
            name="Static Repeated-Query Prompt Caching",
            description=(
                "Distinct ordered questions reuse the same authorized static corpus prefix. "
                "Compares explicit generation-prefix caching with unmarked Full Context across "
                "sequential cache regimes and TTL boundaries."
            ),
            primary_family="J",
            secondary_families=(),
            catalogue_refs=("REF-014", "J05", "J06"),
            support_status="partial",
            dimensions=(
                DimensionConstraint("language", "enum", False, "en", ("en",)),
                DimensionConstraint(
                    "split",
                    "enum",
                    False,
                    "evaluation",
                    ("dev", "tuning", "validation", "evaluation"),
                ),
            ),
            suitability=SuitabilityCriteria(
                required_languages=("en",),
                required_dataset_schemas=(2,),
                min_documents=2,
                max_documents=40,
                min_questions=4,
                max_questions=40,
                require_answerable=True,
                require_unanswerable=True,
                require_categories=True,
            ),
            evaluation_requirements=("eval-v2", "cache_usage", "workload_economics"),
            applicability=_standard_applicability() | {"cag": "incompatible_when_over_budget"},
            provenance={"source": "contextra-feature-009", "author": "Contextra benchmark suite"},
            limitations=(
                "Operational REF-014 regimes execute sequentially only (retries and concurrent CAG "
                "or native caching are excluded); offline prefix caching simulates 300 s TTLs.",
            ),
            catalog_entries=(
                CatalogEntryRef(
                    "REF-014", "Static repeated queries", "J", "reference_profile", "partial"
                ),
            ),
        ),
        ScenarioDefinition(
            schema=SCENARIO_DEFINITION_SCHEMA,
            scenario_id="ref-015-high-volume-concurrency",
            version="1.0.0",
            name="High-Volume Concurrent Workload",
            description=(
                "Closed-loop finite isolated execution lanes comparing concurrency caps, shared "
                "rate spacing, opt-in conservative retry policies, and operational economics."
            ),
            primary_family="J",
            secondary_families=(),
            catalogue_refs=("REF-015", "J07", "J08", "J09", "J10", "J11", "J12"),
            support_status="partial",
            dimensions=(
                DimensionConstraint("language", "enum", False, "en", ("en",)),
                DimensionConstraint(
                    "split",
                    "enum",
                    False,
                    "evaluation",
                    ("dev", "tuning", "validation", "evaluation"),
                ),
            ),
            suitability=SuitabilityCriteria(
                required_languages=("en",),
                required_dataset_schemas=(2,),
                min_documents=2,
                max_documents=40,
                min_questions=4,
                max_questions=40,
                require_answerable=True,
                require_unanswerable=True,
                require_categories=True,
            ),
            evaluation_requirements=("eval-v2", "workload_economics"),
            applicability=_standard_applicability() | {"cag": "unsupported"},
            provenance={"source": "contextra-feature-014", "author": "Contextra benchmark suite"},
            limitations=(
                "Bounded closed-loop isolated lanes (max 16 active lanes, max 3 attempts/slot) "
                "using deterministic offline or opt-in OpenAI-compatible transport only; open-loop "
                "arrivals, concurrent/retried CAG, native caching, and remote embeddings excluded.",
            ),
            catalog_entries=(
                CatalogEntryRef(
                    "REF-015",
                    "High-volume concurrent workload",
                    "J",
                    "reference_profile",
                    "partial",
                ),
            ),
        ),
        ScenarioDefinition(
            schema=SCENARIO_DEFINITION_SCHEMA,
            scenario_id=REF004_SCENARIO,
            version="1.0.0",
            name="Multilingual and cross-lingual reference conditions",
            description="Seven aligned English, French and Brazilian Portuguese conditions.",
            primary_family="I",
            secondary_families=("A",),
            catalogue_refs=("REF-004", "A03", "I01", "I02", "I03"),
            support_status="supported",
            dimensions=(
                DimensionConstraint("condition", "enum", True, None, tuple(CONDITIONS)),
                DimensionConstraint("corpus_language", "enum", True, None, (*LANGUAGES, "mul")),
                DimensionConstraint("query_language", "enum", True, None, LANGUAGES),
                DimensionConstraint("requested_answer_language", "enum", True, None, LANGUAGES),
            ),
            suitability=SuitabilityCriteria(
                required_languages=LANGUAGES,
                required_dataset_schemas=(3,),
                min_documents=12,
                max_documents=12,
                min_questions=8,
                max_questions=8,
                require_unanswerable=True,
                min_evidence_docs_per_question=2,
                require_categories=True,
            ),
            evaluation_requirements=("eval-v2", "sufficient_routes"),
            applicability=_standard_applicability() | {"cag": "incompatible_when_over_budget"},
            provenance={"source": "contextra-feature-010", "author": "Contextra benchmark suite"},
            limitations=(
                "Primary suite treatments are Full Context, Lexical RAG and Dense RAG.",
                "Hybrid and CAG are compatible outside the suite. Contextual Dense is separate.",
                "Offline fixtures simulate lexical overlap. Linguistic review is pending.",
            ),
            catalog_entries=(
                CatalogEntryRef(
                    "REF-004",
                    "Multilingual cross-lingual search",
                    "I",
                    "reference_profile",
                    "supported",
                ),
            ),
        ),
        ScenarioDefinition(
            schema=SCENARIO_DEFINITION_SCHEMA,
            scenario_id=REF007_SCENARIO,
            version="1.0.0",
            name="Code repository understanding",
            description=(
                "Bounded Python and TypeScript repository snapshots covering exact lookup, "
                "semantic retrieval, implementation understanding and cross-file reasoning."
            ),
            primary_family="C",
            secondary_families=("A", "B", "E", "K"),
            catalogue_refs=("REF-007", "C01", "C02", "C03", "C04"),
            support_status="supported",
            dimensions=(
                DimensionConstraint("snapshot", "enum", True, None, CODE_DATASETS),
                DimensionConstraint(
                    "repository_id",
                    "enum",
                    True,
                    None,
                    ("harbor-routing", "orchard-routing"),
                ),
                DimensionConstraint("revision", "enum", True, None, ("r1", "r2")),
                DimensionConstraint(
                    "programming_language",
                    "enum",
                    True,
                    None,
                    ("python", "typescript"),
                ),
                DimensionConstraint("size_band", "enum", True, None, ("tiny",)),
                DimensionConstraint(
                    "dependency_depth_class",
                    "enum",
                    True,
                    None,
                    ("two_files", "three_files_plus"),
                ),
            ),
            suitability=SuitabilityCriteria(
                required_languages=("en",),
                required_dataset_schemas=(2,),
                min_documents=8,
                max_documents=18,
                min_questions=16,
                max_questions=16,
                require_answerable=True,
                require_unanswerable=True,
                min_evidence_docs_per_question=2,
                require_categories=True,
            ),
            evaluation_requirements=("code-exact-v1", "eval-v2", "sufficient_routes"),
            applicability=_standard_applicability() | {"cag": "incompatible_when_over_budget"},
            provenance={"source": "contextra-feature-011", "author": "Contextra benchmark suite"},
            limitations=(
                "Offline fixtures use paragraph-v1 chunking and lexical/hash-bow retrieval.",
                "Offline extractive runs rarely emit structured JSON (invalid_format disclosed).",
                "Fixtures are static text artifacts and are never compiled or executed.",
                "Independent human scientific review is pending (provisional code profiles).",
            ),
            catalog_entries=(
                CatalogEntryRef(
                    "REF-007",
                    "Code repository understanding",
                    "C",
                    "reference_profile",
                    "supported",
                ),
            ),
        ),
        # Bounded partial M13 catalogue scenarios (REF-006, REF-010, REF-012)
        ScenarioDefinition(
            schema=SCENARIO_DEFINITION_SCHEMA,
            scenario_id=REF006_SCENARIO,
            version="0.2.0",
            name="Multi-Hop Reasoning (Bounded Two-Hop)",
            description=(
                "Bounded dependent two-hop cross-document reasoning (B03 partial) requiring "
                "two distinct documents per positive chain with matched missing and ambiguous "
                "bridge negatives."
            ),
            primary_family="B",
            secondary_families=("G", "H"),
            catalogue_refs=("REF-006", "B03", "G08", "H06"),
            support_status="partial",
            dimensions=(
                DimensionConstraint("hop_depth", "int", False, 2, min_value=2, max_value=2),
                DimensionConstraint(
                    "response_form",
                    "enum",
                    False,
                    "bridge_final_v1",
                    ("bridge_final_v1",),
                ),
                DimensionConstraint("language", "enum", False, "en", ("en",)),
                DimensionConstraint("split", "enum", False, "evaluation", ("evaluation",)),
            ),
            suitability=SuitabilityCriteria(
                required_languages=("en",),
                required_dataset_schemas=(2,),
                min_documents=3,
                max_documents=16,
                min_questions=2,
                max_questions=12,
                require_answerable=True,
                require_unanswerable=True,
                min_evidence_docs_per_question=2,
                require_categories=True,
            ),
            evaluation_requirements=("catalogue-exact-v1", "eval-v2", "sufficient_routes"),
            applicability=_standard_applicability() | {"cag": "unsupported"},
            provenance={"source": "contextra-feature-016", "author": "Contextra benchmark suite"},
            limitations=(
                "Bounded to two dependent links across distinct documents using fixed "
                "'bridge=<entity>; final=<value>' responses; iterative retrieval, query "
                "decomposition agents, knowledge graphs, and reasoning traces remain excluded.",
                "Offline extractive-v1 / hash-bow-v1 runs test software contracts only and do "
                "not establish multi-hop reasoning quality. Independent human review pending.",
            ),
            catalog_entries=(
                CatalogEntryRef(
                    "REF-006", "Multi-hop reasoning", "B", "reference_profile", "partial"
                ),
            ),
        ),
        ScenarioDefinition(
            schema=SCENARIO_DEFINITION_SCHEMA,
            scenario_id=REF010_SCENARIO,
            version="0.2.0",
            name="Contradictory and Superseded Documents (Temporal Policy)",
            description=(
                "Declared synthetic single-domain temporal/conflict policy workload (D01-D03, "
                "D05-D06, B07, E05 partial) with explicit ISO dates, half-open validity intervals, "
                "ordered authority precedence, cutoff filtering, and same-authority supersession."
            ),
            primary_family="D",
            secondary_families=("B", "E", "G", "H"),
            catalogue_refs=(
                "REF-010",
                "D01",
                "D02",
                "D03",
                "D05",
                "D06",
                "B07",
                "E05",
                "G06",
                "G08",
                "G09",
                "H06",
            ),
            support_status="partial",
            dimensions=(
                DimensionConstraint(
                    "snapshot_cutoff_date",
                    "enum",
                    False,
                    CATALOGUE_SNAPSHOT_CUTOFF,
                    (CATALOGUE_SNAPSHOT_CUTOFF,),
                ),
                DimensionConstraint(
                    "domain_scope",
                    "enum",
                    False,
                    "synthetic_enterprise_policy",
                    ("synthetic_enterprise_policy",),
                ),
                DimensionConstraint("language", "enum", False, "en", ("en",)),
                DimensionConstraint("split", "enum", False, "evaluation", ("evaluation",)),
            ),
            suitability=SuitabilityCriteria(
                required_languages=("en",),
                required_dataset_schemas=(2,),
                min_documents=4,
                max_documents=16,
                min_questions=4,
                max_questions=12,
                require_answerable=True,
                require_unanswerable=True,
                require_categories=True,
            ),
            evaluation_requirements=("catalogue-exact-v1", "eval-v2", "sufficient_routes"),
            applicability=_standard_applicability() | {"cag": "unsupported"},
            provenance={"source": "contextra-feature-016", "author": "Contextra benchmark suite"},
            limitations=(
                "Covers one declared synthetic policy snapshot (cutoff 2026-01-31); D04 general "
                "snapshot change and D07/D08 update/delete mechanisms remain excluded.",
                "Offline extractive-v1 / hash-bow-v1 runs verify software contracts only and do "
                "not understand temporal precedence. Independent human review pending.",
            ),
            catalog_entries=(
                CatalogEntryRef(
                    "REF-010",
                    "Contradictory and superseded documents",
                    "D",
                    "reference_profile",
                    "partial",
                ),
            ),
        ),
        ScenarioDefinition(
            schema=SCENARIO_DEFINITION_SCHEMA,
            scenario_id=REF012_SCENARIO,
            version="0.2.0",
            name="Long-Document and Table Extraction (Normalized UTF-8)",
            description=(
                "Normalized UTF-8 LF long technical manual (16-20 KiB) and simple rectangular "
                "row-paragraph tables (F01, F03, F10, B10 partial) with exact coordinates, units, "
                "typed missing values, and dual-budget Full Context vs RAG evaluation."
            ),
            primary_family="F",
            secondary_families=("B", "G", "H"),
            catalogue_refs=("REF-012", "F01", "F03", "F10", "B10", "G06", "G08", "G09", "H12"),
            support_status="partial",
            dimensions=(
                DimensionConstraint(
                    "format_scope",
                    "enum",
                    False,
                    "normalized_utf8_lf_tables",
                    ("normalized_utf8_lf_tables",),
                ),
                DimensionConstraint(
                    "primary_doc_size_band",
                    "enum",
                    False,
                    "16k_20k_bytes",
                    ("16k_20k_bytes",),
                ),
                DimensionConstraint("language", "enum", False, "en", ("en",)),
                DimensionConstraint("split", "enum", False, "evaluation", ("evaluation",)),
            ),
            suitability=SuitabilityCriteria(
                required_languages=("en",),
                required_dataset_schemas=(2,),
                min_documents=2,
                max_documents=16,
                min_questions=4,
                max_questions=12,
                require_answerable=True,
                require_unanswerable=True,
                require_categories=True,
            ),
            evaluation_requirements=("catalogue-exact-v1", "eval-v2", "sufficient_routes"),
            applicability=_standard_applicability() | {"cag": "unsupported"},
            provenance={"source": "contextra-feature-016", "author": "Contextra benchmark suite"},
            limitations=(
                "Normalized UTF-8 LF text and rectangular row paragraphs only; native PDF, "
                "spreadsheets/formulas, merged cells/headers, nested tables, OCR, and general "
                "table arithmetic remain excluded (no global Family F/G/H status upgrade).",
                "Independent human review pending.",
            ),
            catalog_entries=(
                CatalogEntryRef(
                    "REF-012",
                    "Long-document and table extraction",
                    "F",
                    "reference_profile",
                    "partial",
                ),
            ),
        ),
    )


BUILTIN_SCENARIOS: tuple[ScenarioDefinition, ...] = _build_builtin_scenarios()
_SCENARIOS_BY_ID: Mapping[str, ScenarioDefinition] = MappingProxyType(
    {s.scenario_id: s for s in BUILTIN_SCENARIOS}
)


def list_scenarios(
    *, family: str | None = None, status: str | None = None
) -> tuple[ScenarioDefinition, ...]:
    """Return built-in ScenarioDefinitions filtered by family or support status."""
    if status is not None and status not in SUPPORT_STATUSES:
        raise ScenarioError(f"scenario: unknown support status filter {status!r}")
    results = []
    for scenario in BUILTIN_SCENARIOS:
        if family is not None and scenario.primary_family != family:
            continue
        if status is not None and scenario.support_status != status:
            continue
        results.append(scenario)
    return tuple(results)


def get_scenario(scenario_id: str) -> ScenarioDefinition:
    """Look up a built-in ScenarioDefinition by exact identifier."""
    found = _SCENARIOS_BY_ID.get(scenario_id)
    if found is None:
        raise ScenarioError(f"scenario: unknown scenario {scenario_id!r}")
    return found


def _require_bool(value: Json, label: str) -> bool:
    if type(value) is not bool:
        raise ScenarioError(f"scenario: {label} must be boolean")
    return value


def _require_int(value: Json, label: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ScenarioError(f"scenario: {label} must be integer >= {minimum}")
    return value


def load_scenario_definition(path: str | Path) -> ScenarioDefinition:
    """Load and validate a serialized ScenarioDefinition JSON file safely offline."""
    raw = _read_bounded_bytes(path, "scenario", MAX_SCENARIO_BYTES, error_cls=ScenarioError)
    parsed = _loads_bounded_strict_json(
        raw,
        "scenario",
        max_bytes=MAX_SCENARIO_BYTES,
        max_depth=MAX_JSON_DEPTH,
        error_cls=ScenarioError,
    )
    try:
        obj = as_object(parsed)
        fields(
            obj,
            {
                "schema",
                "scenario_id",
                "version",
                "name",
                "description",
                "primary_family",
                "secondary_families",
                "catalogue_refs",
                "support_status",
                "dimensions",
                "suitability",
                "evaluation_requirements",
                "applicability",
                "provenance",
                "limitations",
            },
            {"catalog_entries"},
        )
        dims = []
        for item in as_array(obj["dimensions"]):
            d = as_object(item)
            fields(
                d,
                {"name", "value_type", "required", "default"},
                {"allowed_values", "min_value", "max_value"},
            )
            min_v = d.get("min_value")
            max_v = d.get("max_value")
            dims.append(
                DimensionConstraint(
                    name=nonempty(d["name"]),
                    value_type=nonempty(d["value_type"]),
                    required=_require_bool(d["required"], "dimension.required"),
                    default=d["default"],
                    allowed_values=tuple(as_array(d.get("allowed_values", []))),
                    min_value=(
                        None
                        if min_v is None
                        else (min_v if type(min_v) is int else as_number(min_v))
                    ),
                    max_value=(
                        None
                        if max_v is None
                        else (max_v if type(max_v) is int else as_number(max_v))
                    ),
                )
            )
        suit_raw = as_object(obj["suitability"])
        fields(
            suit_raw,
            {
                "required_languages",
                "required_dataset_schemas",
                "min_documents",
                "min_questions",
                "require_answerable",
                "require_unanswerable",
                "min_evidence_docs_per_question",
                "require_categories",
                "require_context_dependent_variants",
            },
            {"max_documents", "max_questions"},
        )
        suit = SuitabilityCriteria(
            required_languages=tuple(nonempty(x) for x in as_array(suit_raw["required_languages"])),
            required_dataset_schemas=tuple(
                _require_int(x, "required_dataset_schemas", minimum=1)
                for x in as_array(suit_raw["required_dataset_schemas"])
            ),
            min_documents=_require_int(suit_raw["min_documents"], "min_documents", minimum=1),
            max_documents=(
                _require_int(suit_raw["max_documents"], "max_documents", minimum=1)
                if suit_raw.get("max_documents") is not None
                else None
            ),
            min_questions=_require_int(suit_raw["min_questions"], "min_questions", minimum=1),
            max_questions=(
                _require_int(suit_raw["max_questions"], "max_questions", minimum=1)
                if suit_raw.get("max_questions") is not None
                else None
            ),
            require_answerable=_require_bool(suit_raw["require_answerable"], "require_answerable"),
            require_unanswerable=_require_bool(
                suit_raw["require_unanswerable"], "require_unanswerable"
            ),
            min_evidence_docs_per_question=_require_int(
                suit_raw["min_evidence_docs_per_question"],
                "min_evidence_docs_per_question",
                minimum=1,
            ),
            require_categories=_require_bool(suit_raw["require_categories"], "require_categories"),
            require_context_dependent_variants=_require_bool(
                suit_raw["require_context_dependent_variants"],
                "require_context_dependent_variants",
            ),
        )
        entries: list[CatalogEntryRef] = []
        for raw_entry in as_array(obj.get("catalog_entries", [])):
            ce = as_object(raw_entry)
            fields(ce, {"ref_id", "name", "family", "kind", "support_status"})
            entries.append(
                CatalogEntryRef(
                    ref_id=nonempty(ce["ref_id"]),
                    name=nonempty(ce["name"]),
                    family=nonempty(ce["family"]),
                    kind=nonempty(ce["kind"]),
                    support_status=nonempty(ce["support_status"]),
                )
            )
        return ScenarioDefinition(
            schema=nonempty(obj["schema"]),
            scenario_id=nonempty(obj["scenario_id"]),
            version=nonempty(obj["version"]),
            name=nonempty(obj["name"]),
            description=nonempty(obj["description"]),
            primary_family=nonempty(obj["primary_family"]),
            secondary_families=tuple(nonempty(x) for x in as_array(obj["secondary_families"])),
            catalogue_refs=tuple(nonempty(x) for x in as_array(obj["catalogue_refs"])),
            support_status=nonempty(obj["support_status"]),
            dimensions=tuple(dims),
            suitability=suit,
            evaluation_requirements=tuple(
                nonempty(x) for x in as_array(obj["evaluation_requirements"])
            ),
            applicability={k: nonempty(v) for k, v in as_object(obj["applicability"]).items()},
            provenance={k: nonempty(v) for k, v in as_object(obj["provenance"]).items()},
            limitations=tuple(nonempty(x) for x in as_array(obj["limitations"])),
            catalog_entries=tuple(entries),
        )
    except ScenarioError:
        raise
    except (ValueError, KeyError, TypeError) as error:
        raise ScenarioError(f"scenario: invalid definition: {error}") from None


def parse_scenario_instance_json(parsed: Json) -> ScenarioInstance:
    """Validate and deserialize a parsed ``contextra.scenario-instance/1`` JSON object."""
    try:
        obj = as_object(parsed)
        fields(
            obj,
            {
                "schema",
                "instance_id",
                "scenario_id",
                "scenario_version",
                "definition_fingerprint",
                "instance_fingerprint",
                "dimensions",
                "dataset",
                "question_set_fingerprint",
                "reference_profile",
                "generator_provenance",
                "measured_workload",
                "compatibility",
                "content_sha256",
            },
        )
        ds_raw = as_object(obj["dataset"])
        fields(ds_raw, {"dataset_id", "version", "fingerprint"})
        mw_raw = as_object(obj["measured_workload"])
        fields(
            mw_raw,
            {
                "document_count",
                "question_count",
                "answerable_count",
                "unanswerable_count",
                "total_corpus_chars",
                "estimated_corpus_tokens",
                "estimated_token_method",
                "passage_count",
                "max_gold_docs_per_question",
                "languages",
                "dataset_schema_version",
            },
        )
        schema_str = nonempty(obj["schema"])
        if schema_str != SCENARIO_INSTANCE_SCHEMA:
            raise ScenarioError(f"scenario: unsupported instance schema {schema_str!r}")
        instance = ScenarioInstance(
            schema=schema_str,
            instance_id=nonempty(obj["instance_id"]),
            scenario_id=nonempty(obj["scenario_id"]),
            scenario_version=nonempty(obj["scenario_version"]),
            definition_fingerprint=nonempty(obj["definition_fingerprint"]),
            dimensions=as_object(obj["dimensions"]),
            dataset=DatasetIdentity(
                nonempty(ds_raw["dataset_id"]),
                nonempty(ds_raw["version"]),
                nonempty(ds_raw["fingerprint"]),
            ),
            question_set_fingerprint=nonempty(obj["question_set_fingerprint"]),
            reference_profile=(
                as_object(obj["reference_profile"])
                if obj["reference_profile"] is not None
                else None
            ),
            generator_provenance=(
                as_object(obj["generator_provenance"])
                if obj["generator_provenance"] is not None
                else None
            ),
            measured_workload=MeasuredWorkload(
                document_count=_require_int(mw_raw["document_count"], "document_count", minimum=1),
                question_count=_require_int(mw_raw["question_count"], "question_count", minimum=1),
                answerable_count=_require_int(mw_raw["answerable_count"], "answerable_count"),
                unanswerable_count=_require_int(mw_raw["unanswerable_count"], "unanswerable_count"),
                total_corpus_chars=_require_int(
                    mw_raw["total_corpus_chars"], "total_corpus_chars", minimum=1
                ),
                estimated_corpus_tokens=_require_int(
                    mw_raw["estimated_corpus_tokens"], "estimated_corpus_tokens", minimum=1
                ),
                passage_count=_require_int(mw_raw["passage_count"], "passage_count"),
                max_gold_docs_per_question=_require_int(
                    mw_raw["max_gold_docs_per_question"], "max_gold_docs_per_question"
                ),
                languages=tuple(nonempty(x) for x in as_array(mw_raw["languages"])),
                dataset_schema_version=_require_int(
                    mw_raw["dataset_schema_version"], "dataset_schema_version", minimum=1
                ),
            ),
            compatibility={k: nonempty(v) for k, v in as_object(obj["compatibility"]).items()},
        )
        if obj["instance_fingerprint"] != instance.fingerprint:
            raise ScenarioError("scenario: instance_fingerprint mismatch")
        if obj["content_sha256"] != fingerprint(
            {k: v for k, v in obj.items() if k != "content_sha256"}
        ):
            raise ScenarioError("scenario: instance content_sha256 mismatch")
        if canonical(obj) != canonical(instance.to_dict()):
            raise ScenarioError("scenario: instance canonical mismatch")
        return instance
    except ScenarioError:
        raise
    except (ValueError, KeyError, TypeError):
        raise ScenarioError("scenario: invalid instance artifact") from None


def load_scenario_instance(path: str | Path) -> ScenarioInstance:
    """Load and verify a serialized ScenarioInstance JSON file."""
    raw = _read_bounded_bytes(path, "scenario", MAX_SCENARIO_BYTES, error_cls=ScenarioError)
    parsed = _loads_bounded_strict_json(
        raw,
        "scenario",
        max_bytes=MAX_SCENARIO_BYTES,
        max_depth=MAX_JSON_DEPTH,
        error_cls=ScenarioError,
    )
    return parse_scenario_instance_json(parsed)
