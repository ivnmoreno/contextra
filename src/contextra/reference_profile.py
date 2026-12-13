"""Validated evaluator-only references with authored, canonical identity."""

from dataclasses import dataclass
from datetime import date
from importlib.resources import as_file, files
from pathlib import Path

from .catalogue_workload import CATALOGUE_DATASETS
from .code_workload import CODE_DATASETS
from .dataset import Dataset, DatasetError, load_builtin_dataset, normalize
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
from .multilingual import CONDITIONS
from .passages import Passage, segment

PROFILE_SCHEMA = "contextra.reference-profile/1"
PROFILE_SCHEMA_V2 = "contextra.reference-profile/2"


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
class EvidenceAtom:
    atom_id: str
    document_id: str
    char_start: int
    char_end: int
    passage_id: str | None = None
    quote: str | None = None


@dataclass(frozen=True, slots=True)
class EvidenceGroup:
    group_id: str
    atoms: tuple[EvidenceAtom, ...]


@dataclass(frozen=True, slots=True)
class SufficientRoute:
    route_id: str
    groups: tuple[EvidenceGroup, ...]


@dataclass(frozen=True, slots=True)
class QuestionReference:
    question_id: str
    components: tuple[RequiredComponent, ...]
    sufficient_routes: tuple[SufficientRoute, ...] | None = None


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


def _parse_sufficient_routes(
    raw: Json,
    answerable: bool,
    documents: dict[str, str],
    passages: dict[str, Passage],
    *,
    exact_quotes: bool = False,
) -> tuple[SufficientRoute, ...] | None:
    if raw is None:
        return None
    if not answerable:
        raise ValueError("unanswerable question cannot define sufficient_routes")
    route_items = as_array(raw)
    if not route_items:
        raise ValueError("sufficient_routes cannot be empty when present")
    routes: list[SufficientRoute] = []
    seen_route_ids: set[str] = set()
    seen_route_sigs: set[frozenset[frozenset[tuple[str, int, int]]]] = set()
    for raw_route in route_items:
        route_obj = as_object(raw_route)
        fields(route_obj, {"route_id", "groups"})
        route_id = nonempty(route_obj["route_id"])
        if route_id in seen_route_ids:
            raise ValueError("duplicate route_id")
        seen_route_ids.add(route_id)
        group_items = as_array(route_obj["groups"])
        if not group_items:
            raise ValueError("route groups cannot be empty")
        groups: list[EvidenceGroup] = []
        seen_group_ids: set[str] = set()
        seen_group_sigs: set[frozenset[tuple[str, int, int]]] = set()
        for raw_group in group_items:
            group_obj = as_object(raw_group)
            fields(group_obj, {"group_id", "atoms"})
            group_id = nonempty(group_obj["group_id"])
            if group_id in seen_group_ids:
                raise ValueError("duplicate group_id")
            seen_group_ids.add(group_id)
            atom_items = as_array(group_obj["atoms"])
            if not atom_items:
                raise ValueError("group atoms cannot be empty")
            atoms: list[EvidenceAtom] = []
            seen_atom_ids: set[str] = set()
            seen_spans: set[tuple[str, int, int]] = set()
            for raw_atom in atom_items:
                atom_obj = as_object(raw_atom)
                fields(
                    atom_obj,
                    {"atom_id", "document_id", "char_start", "char_end"},
                    {"passage_id", "quote"},
                )
                atom_id = nonempty(atom_obj["atom_id"])
                if atom_id in seen_atom_ids:
                    raise ValueError("duplicate atom_id")
                seen_atom_ids.add(atom_id)
                doc_id = nonempty(atom_obj["document_id"])
                doc_text = documents.get(doc_id)
                if doc_text is None:
                    raise ValueError("unknown document_id in evidence atom")
                start = atom_obj["char_start"]
                end = atom_obj["char_end"]
                if (
                    type(start) is not int
                    or type(end) is not int
                    or not (0 <= start < end <= len(doc_text))
                ):
                    raise ValueError("invalid character span coordinates")
                excerpt = doc_text[start:end]
                if not excerpt.strip():
                    raise ValueError("empty whitespace span in evidence atom")
                passage_id = (
                    nonempty(atom_obj["passage_id"])
                    if atom_obj.get("passage_id") is not None
                    else None
                )
                if passage_id is not None:
                    passage = passages.get(passage_id)
                    if (
                        passage is None
                        or passage.document_id != doc_id
                        or not (passage.char_start <= start < end <= passage.char_end)
                    ):
                        raise ValueError("evidence atom span escapes declared passage")
                quote = nonempty(atom_obj["quote"]) if atom_obj.get("quote") is not None else None
                if quote is not None:
                    matches = (
                        quote == excerpt
                        if exact_quotes
                        else " ".join(quote.split()) == " ".join(excerpt.split())
                    )
                    if not matches:
                        raise ValueError("evidence atom quote contradicts document span")
                span = (doc_id, start, end)
                if span in seen_spans:
                    raise ValueError("duplicate evidence atom span in group")
                seen_spans.add(span)
                atoms.append(EvidenceAtom(atom_id, doc_id, start, end, passage_id, quote))
            group_sig = frozenset(seen_spans)
            if group_sig in seen_group_sigs:
                raise ValueError("duplicate evidence group in route")
            seen_group_sigs.add(group_sig)
            groups.append(EvidenceGroup(group_id, tuple(atoms)))
        route_sig = frozenset(seen_group_sigs)
        if route_sig in seen_route_sigs:
            raise ValueError("duplicate sufficient route in question")
        seen_route_sigs.add(route_sig)
        routes.append(SufficientRoute(route_id, tuple(groups)))
    return tuple(routes)


def _parse_profile(raw: Json, dataset: Dataset) -> ReferenceProfile:
    data = as_object(raw)
    fields(data, {"schema", "profile_id", "revision", "dataset", "provenance", "questions"})
    identity = DatasetIdentity.from_dataset(dataset)
    schema = data["schema"]
    if schema not in (PROFILE_SCHEMA, PROFILE_SCHEMA_V2) or data["dataset"] != identity.to_dict():
        raise ValueError("unsupported schema or dataset identity")
    provenance = as_object(data["provenance"])
    fields(provenance, {"author", "basis"}, {"reviewed_by", "reviewed_on"})
    provenance_fields = tuple((k, nonempty(v)) for k, v in sorted(provenance.items()))
    if "reviewed_on" in provenance:
        reviewed = nonempty(provenance["reviewed_on"])
        if date.fromisoformat(reviewed).isoformat() != reviewed:
            raise ValueError("invalid review date")
    annotations = {a.question_id: a for a in dataset.annotations}
    documents = {d.id: d.text for d in dataset.corpus}
    passages = (
        {p.passage_id: p for p in segment(dataset.corpus)} if schema == PROFILE_SCHEMA_V2 else {}
    )
    exact_quotes = dataset.manifest.to_dict()["schema_version"] == 3
    questions: list[QuestionReference] = []
    for item in as_array(data["questions"]):
        entry = as_object(item)
        if schema == PROFILE_SCHEMA:
            fields(entry, {"question_id", "components"})
        else:
            fields(entry, {"question_id", "components"}, {"sufficient_routes"})
        key = nonempty(entry["question_id"])
        annotation = annotations.pop(key, None)
        if annotation is None:
            raise ValueError("unknown or duplicate question")
        components = _components(entry["components"], len(annotation.evidence))
        if bool(components) != annotation.answerable:
            raise ValueError("invalid component population")
        routes = (
            _parse_sufficient_routes(
                entry.get("sufficient_routes"),
                annotation.answerable,
                documents,
                passages,
                exact_quotes=exact_quotes,
            )
            if schema == PROFILE_SCHEMA_V2
            else None
        )
        questions.append(QuestionReference(key, components, routes))
    if annotations:
        raise ValueError("incomplete question population")
    return ReferenceProfile(
        str(schema),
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


def load_builtin_reference_profile(
    name: str, *, dataset: Dataset | None = None
) -> ReferenceProfile:
    """Load a packaged REF-004, REF-007, or REF-013 profile with exact original evidence spans."""
    from .dataset import REF013_DATASETS

    if (
        name not in CONDITIONS
        and name not in CODE_DATASETS
        and name not in REF013_DATASETS
        and name not in CATALOGUE_DATASETS
    ):
        raise EvaluationError("profile: no packaged profile for this builtin")
    if dataset is None:
        dataset = load_builtin_dataset(name)
    with as_file(files("contextra").joinpath("data", name, "profile.json")) as path:
        profile = _load_bounded_reference_profile(path, dataset=dataset)
    documents = {doc.id: doc.text for doc in dataset.corpus}
    for ref in profile.questions:
        for route in ref.sufficient_routes or ():
            for group in route.groups:
                for atom in group.atoms:
                    if atom.quote != documents[atom.document_id][atom.char_start : atom.char_end]:
                        raise EvaluationError(
                            "profile: packaged evidence quote must match its exact span"
                        )
    return profile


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
    return _bounded_reference_profile_bytes(
        raw,
        dataset=dataset,
        max_depth=max_depth,
        max_questions=max_questions,
        max_components=max_components,
        max_id_chars=max_id_chars,
    )


def _bounded_reference_profile_bytes(
    raw: bytes,
    *,
    dataset: Dataset,
    max_depth: int = MAX_JSON_DEPTH,
    max_questions: int = MAX_LEDGER_ENTRIES,
    max_components: int = MAX_LEDGER_ENTRIES,
    max_id_chars: int = MAX_ECONOMIC_ID_CHARS,
) -> ReferenceProfile:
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
            q_obj = as_object(item)
            comps = as_array(q_obj["components"])
            total_components += len(comps)
            raw_routes = q_obj.get("sufficient_routes")
            if raw_routes is not None:
                for raw_route in as_array(raw_routes):
                    for raw_group in as_array(as_object(raw_route)["groups"]):
                        total_components += len(as_array(as_object(raw_group)["atoms"]))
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
    total_items = sum(
        len(q.components) + sum(len(g.atoms) for r in (q.sufficient_routes or ()) for g in r.groups)
        for q in profile.questions
    )
    if total_items > max_components:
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
