"""Validated evaluator-only references with authored, canonical identity."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path

from .dataset import Dataset, DatasetError, normalize
from .jsonio import (
    MAX_ECONOMIC_ID_CHARS,
    MAX_JSON_DEPTH,
    MAX_LEDGER_ENTRIES,
    MAX_PROFILE_BYTES,
    EconomicsError,
    EvaluationError,
    Json,
    _check_economic_id,
    _loads_bounded_economics_json,
    _read_bounded_bytes,
    as_array,
    as_object,
    canonical,
    evaluation_json,
    fields,
    fingerprint,
    loads,
    nonempty,
)

PROFILE_SCHEMA = "contextra.reference-profile/1"


@dataclass(frozen=True, slots=True)
class DatasetIdentity:
    dataset_id: str
    version: str
    fingerprint: str

    @classmethod
    def from_dataset(cls, dataset: Dataset) -> "DatasetIdentity":
        manifest = dataset.manifest.to_dict()
        return cls(
            nonempty(manifest["dataset_id"]), nonempty(manifest["version"]), dataset.fingerprint
        )

    def to_dict(self) -> dict[str, Json]:
        return {
            "dataset_id": self.dataset_id,
            "version": self.version,
            "fingerprint": self.fingerprint,
        }


@dataclass(frozen=True, slots=True)
class RequiredComponent:
    component_id: str
    variants: tuple[str, ...]
    gold_refs: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class QuestionReference:
    question_id: str
    components: tuple[RequiredComponent, ...]


@dataclass(frozen=True, slots=True)
class ReferenceProfile:
    schema: str
    profile_id: str
    revision: int
    dataset: DatasetIdentity
    provenance: tuple[tuple[str, str], ...]
    questions: tuple[QuestionReference, ...]
    _snapshot: str

    @property
    def fingerprint(self) -> str:
        return fingerprint(loads(self._snapshot))


def _contains(phrase: str, other: str) -> bool:
    return f" {other} " in f" {phrase} "


def _positive(value: Json) -> int:
    if type(value) is not int or value < 1:
        raise ValueError("expected a positive integer")
    return value


def _components(raw: Json, gold_count: int) -> tuple[RequiredComponent, ...]:
    components: list[RequiredComponent] = []
    identifiers: set[str] = set()
    prior: list[str] = []
    for item in as_array(raw):
        entry = as_object(item)
        fields(entry, {"component_id", "variants"}, {"gold_refs"})
        key = nonempty(entry["component_id"])
        variants = tuple(nonempty(v) for v in as_array(entry["variants"]))
        choices = tuple(normalize(v) for v in variants)
        if key in identifiers or not choices or "" in choices or len(set(choices)) != len(choices):
            raise ValueError("invalid component")
        if any(_contains(x, y) or _contains(y, x) for x in choices for y in prior):
            raise ValueError("cross-component containment")
        refs = tuple(_positive(i) for i in as_array(entry.get("gold_refs", [])))
        if (
            ("gold_refs" in entry and not refs)
            or len(set(refs)) != len(refs)
            or any(i > gold_count for i in refs)
        ):
            raise ValueError("invalid gold references")
        identifiers.add(key)
        prior.extend(choices)
        components.append(RequiredComponent(key, variants, refs))
    return tuple(components)


def _parse_profile(raw: Json, dataset: Dataset) -> ReferenceProfile:
    data = as_object(raw)
    fields(data, {"schema", "profile_id", "revision", "dataset", "provenance", "questions"})
    identity = DatasetIdentity.from_dataset(dataset)
    if data["schema"] != PROFILE_SCHEMA or data["dataset"] != identity.to_dict():
        raise ValueError("unsupported schema or dataset identity")
    provenance = as_object(data["provenance"])
    fields(provenance, {"author", "basis"}, {"reviewed_by", "reviewed_on"})
    provenance_fields = tuple((k, nonempty(v)) for k, v in sorted(provenance.items()))
    if "reviewed_on" in provenance:
        reviewed = nonempty(provenance["reviewed_on"])
        if date.fromisoformat(reviewed).isoformat() != reviewed:
            raise ValueError("invalid review date")
    annotations = {a.question_id: a for a in dataset.annotations}
    questions: list[QuestionReference] = []
    for item in as_array(data["questions"]):
        entry = as_object(item)
        fields(entry, {"question_id", "components"})
        key = nonempty(entry["question_id"])
        annotation = annotations.pop(key, None)
        if annotation is None:
            raise ValueError("unknown or duplicate question")
        components = _components(entry["components"], len(annotation.evidence))
        if bool(components) != annotation.answerable:
            raise ValueError("invalid component population")
        questions.append(QuestionReference(key, components))
    if annotations:
        raise ValueError("incomplete question population")
    return ReferenceProfile(
        PROFILE_SCHEMA,
        nonempty(data["profile_id"]),
        _positive(data["revision"]),
        identity,
        provenance_fields,
        tuple(questions),
        canonical(data),
    )


def load_reference_profile(path: str | Path, *, dataset: Dataset) -> ReferenceProfile:
    """Load a complete reference profile bound to the exact original dataset."""
    raw = evaluation_json(path, "profile")
    try:
        dataset.validate()
        return _parse_profile(raw, dataset)
    except (ValueError, KeyError, TypeError, RecursionError, OverflowError):
        raise EvaluationError("profile: invalid input") from None


def validate_profile(profile: ReferenceProfile, dataset: Dataset) -> None:
    try:
        if type(profile) is not ReferenceProfile:
            raise ValueError("expected a reference profile")
        dataset.validate()
        parsed = _parse_profile(loads(profile._snapshot), dataset)
        if profile != parsed:
            raise ValueError("inconsistent profile")
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError, OverflowError):
        raise EvaluationError("profile: invalid input") from None


def _load_bounded_reference_profile(
    path: str | Path,
    *,
    dataset: Dataset,
    max_bytes: int = MAX_PROFILE_BYTES,
    max_depth: int = MAX_JSON_DEPTH,
    max_questions: int = MAX_LEDGER_ENTRIES,
    max_components: int = MAX_LEDGER_ENTRIES,
    max_id_chars: int = MAX_ECONOMIC_ID_CHARS,
) -> ReferenceProfile:
    raw = _read_bounded_bytes(path, "profile", max_bytes, error_cls=EconomicsError)
    parsed = _loads_bounded_economics_json(
        raw,
        "profile",
        max_depth=max_depth,
        max_array_len=max(max_questions, max_components),
    )
    try:
        obj = as_object(parsed)
        questions_arr = as_array(obj["questions"])
        if len(questions_arr) > max_questions:
            raise EconomicsError("profile: invalid input")
        total_components = 0
        for item in questions_arr:
            comps = as_array(as_object(item)["components"])
            total_components += len(comps)
            if total_components > max_components:
                raise EconomicsError("profile: invalid input")
        dataset.validate()
        profile = _parse_profile(obj, dataset)
    except EconomicsError:
        raise
    except (DatasetError, ValueError, KeyError, TypeError, RecursionError, OverflowError):
        raise EconomicsError("profile: invalid input") from None
    _check_economic_id(profile.profile_id, "profile", max_chars=max_id_chars)
    return profile


def _validate_economics_profile(
    profile: ReferenceProfile,
    dataset: Dataset,
    *,
    max_bytes: int = MAX_PROFILE_BYTES,
    max_depth: int = MAX_JSON_DEPTH,
    max_questions: int = MAX_LEDGER_ENTRIES,
    max_components: int = MAX_LEDGER_ENTRIES,
    max_id_chars: int = MAX_ECONOMIC_ID_CHARS,
) -> None:
    if type(profile) is not ReferenceProfile or not isinstance(
        getattr(profile, "_snapshot", None), str
    ):
        raise EconomicsError("profile: invalid input")
    try:
        validate_profile(profile, dataset)
    except (EvaluationError, DatasetError, ValueError, TypeError, AttributeError):
        raise EconomicsError("profile: invalid input") from None
    if len(profile.questions) > max_questions:
        raise EconomicsError("profile: invalid input")
    if sum(len(q.components) for q in profile.questions) > max_components:
        raise EconomicsError("profile: invalid input")
    _check_economic_id(profile.profile_id, "profile", max_chars=max_id_chars)
    snap_bytes = profile._snapshot.encode("utf-8")
    if len(snap_bytes) > max_bytes:
        raise EconomicsError("profile: input exceeds byte limit")
    _loads_bounded_economics_json(
        snap_bytes,
        "profile",
        max_depth=max_depth,
        max_array_len=max(max_questions, max_components),
    )
