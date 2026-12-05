import json
from dataclasses import replace
from itertools import product
from pathlib import Path
from shutil import copytree

import pytest
from hypothesis import given
from hypothesis import strategies as st

from contextra import Dataset, DatasetError, load_builtin_dataset, load_dataset
from contextra.dataset import DatasetManifest, _read_bounded_dataset, normalize
from contextra.jsonio import ContextraError, EconomicsError, Json, as_object, canonical
from contextra.multilingual import LanguageProfile, evidence_relation
from contextra.passages import segment
from contextra.reference_profile import EvidenceAtom, EvidenceGroup, SufficientRoute
from contextra.retrieval import tokenize

DATA = Path(__file__).resolve().parents[2] / "src/contextra/data"
MIXED = "ref004-mul-en-en-v1"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("extra", True),
        ("method", "detected"),
        ("query_language", "fr-FR"),
        ("requested_answer_language", "mul"),
        ("query_language", "EN"),
        ("requested_answer_language", "und"),
        ("query_language", "es"),
        ("document_languages", {"d01": "en"}),
        ("case_ids", {"q01": "c01"}),
        ("provenance", {}),
        ("query_language", "\ud800"),
    ],
)
def test_language_profile_rejects_bad_shape_in_memory(field: str, value: Json) -> None:
    dataset = load_builtin_dataset(MIXED)
    manifest = dataset.manifest.to_dict()
    as_object(manifest["language_profile"])[field] = value
    with pytest.raises(DatasetError):
        replace(dataset, manifest=DatasetManifest(json.dumps(manifest)))


def test_schema3_bound_identity_and_detachment(tmp_path: Path) -> None:
    folder = copytree(DATA / MIXED, tmp_path / "data")
    original = load_dataset(folder)
    assert original.fingerprint == _read_bounded_dataset(folder).fingerprint
    languages = original.language_profile
    assert languages is not None
    assert languages.corpus_languages == ("en", "fr", "pt")
    assert set(languages.document_languages) == {document.id for document in original.corpus}
    original_manifest = original.manifest.to_dict()
    profile = as_object(original_manifest["language_profile"])
    assert profile["query_language"] == "en"
    cases = as_object(profile["case_ids"])
    cases["q01"] = "case-revised"
    changed = replace(original, manifest=DatasetManifest(canonical(original_manifest)))
    assert original.fingerprint != changed.fingerprint
    assert languages.case_ids["q01"] == "c01"
    cases["q01"] = cases["q02"]
    with pytest.raises(DatasetError):
        replace(original, manifest=DatasetManifest(canonical(original_manifest)))
    cases["q01"] = "c01"
    for field, update in (
        ("query_language", "fr"),
        ("requested_answer_language", "pt"),
        ("provenance", as_object(profile["provenance"]) | {"tool_version": "revised"}),
        ("document_languages", as_object(profile["document_languages"]) | {"d01": "fr"}),
    ):
        updated = original_manifest | {"language_profile": profile | {field: update}}
        assert (
            replace(original, manifest=DatasetManifest(canonical(updated))).fingerprint
            != original.fingerprint
        )
    with pytest.raises(EconomicsError):
        _read_bounded_dataset(folder, max_records=7)
    with pytest.raises(EconomicsError):
        _read_bounded_dataset(folder, max_id_chars=2)
    original_manifest["language"] = "en"
    (folder / "manifest.json").write_text(canonical(original_manifest))
    with pytest.raises(DatasetError):
        load_dataset(folder)
    with pytest.raises(EconomicsError):
        _read_bounded_dataset(folder)


@pytest.mark.parametrize(
    "extra",
    ['"id":"shadow",', '"shadow":1e999,', '"shadow":"\\ud800",', '"shadow":null,'],
)
def test_strict_schema3_jsonl(tmp_path: Path, extra: str) -> None:
    folder = copytree(DATA / MIXED, tmp_path / "data")
    document_file = folder / "documents.jsonl"
    document_file.write_text("{" + extra + document_file.read_text()[1:])
    with pytest.raises(DatasetError):
        load_dataset(folder)
    with pytest.raises(EconomicsError):
        _read_bounded_dataset(folder)


def test_schema3_unicode_and_contained_record_paths(tmp_path: Path) -> None:
    folder = copytree(DATA / MIXED, tmp_path / "data")
    original = load_dataset(folder)
    document_file = folder / "documents.jsonl"
    document_file.write_text(
        document_file.read_text().replace("during inspections.", "during\u2028inspections.")
    )
    loaded = _read_bounded_dataset(folder)
    assert loaded == load_dataset(folder)
    assert "\u2028" in loaded.corpus[0].text
    assert loaded.fingerprint != original.fingerprint
    passage = segment(loaded.corpus)[1]
    assert passage.text.startswith("🛟 E\u0301clat")
    assert passage.char_end == len(passage.text)
    assert tokenize("E\u0301clat d’élan") == tokenize("Éclat d'élan")
    assert normalize("E\u0301clat") == "éclat"
    assert normalize("Éclat") != normalize("Eclat")
    manifest = loaded.manifest.to_dict()
    as_object(manifest["files"])["documents"] = "../documents.jsonl"
    (folder / "manifest.json").write_text(canonical(manifest))
    with pytest.raises(DatasetError, match="relative filename"):
        load_dataset(folder)
    with pytest.raises(DatasetError):
        Dataset(
            DatasetManifest(canonical(manifest)),
            loaded.corpus,
            loaded.questions,
            loaded.annotations,
        )


def _routes(groups: list[set[str]]) -> SufficientRoute:
    return SufficientRoute(
        "route",
        tuple(
            EvidenceGroup(str(i), tuple(EvidenceAtom(lang, lang, 0, 1) for lang in sorted(choices)))
            for i, choices in enumerate(groups)
        ),
    )


def test_route_relation_boundaries() -> None:
    profile = LanguageProfile({tag: tag for tag in ("en", "fr", "pt")}, "en", "pt", {})
    evidence = evidence_relation(profile, (_routes([{"en", "fr"}, {"pt"}]),), answerable=True)
    assert evidence.feasible_sets == (("en", "pt"), ("fr", "pt"))
    assert evidence.relation == "mixed_required"
    assert evidence.cross_language_required is True
    assert (
        evidence_relation(profile, (_routes([{"en", "fr"}]),), answerable=True).relation
        == "same_available_alternative"
    )
    assert (
        evidence_relation(profile, (_routes([{"fr", "pt"}]),), answerable=True).relation
        == "cross_only"
    )
    assert (
        evidence_relation(
            profile, (_routes([{"fr"}]), _routes([{"fr"}, {"en"}])), answerable=True
        ).relation
        == "cross_or_mixed"
    )
    assert evidence_relation(profile, (_routes([{"en"}]),), answerable=True).relation == "same_only"
    assert evidence_relation(profile, None, answerable=False).cross_language_required is None
    with pytest.raises(ValueError, match="requires explicit"):
        evidence_relation(profile, None, answerable=True)
    with pytest.raises(ValueError, match="absent"):
        evidence_relation(profile, (_routes([{"en"}]),), answerable=False)
    invalid_groups: tuple[list[set[str]], ...] = ([], [set()], [{"es"}])
    for groups in invalid_groups:
        with pytest.raises(ValueError):
            evidence_relation(profile, (_routes(groups),), answerable=True)


@given(st.lists(st.sets(st.sampled_from(("en", "fr", "pt")), min_size=1), min_size=1, max_size=5))
def test_language_set_dp_matches_independent_group_choice_enumeration(
    groups: list[set[str]],
) -> None:
    profile = LanguageProfile({tag: tag for tag in ("en", "fr", "pt")}, "en", "en", {})
    expected = tuple(sorted({tuple(sorted(set(choice))) for choice in product(*groups)}))
    relation = evidence_relation(profile, (_routes(groups),), answerable=True)
    assert relation.feasible_sets == expected
    assert len(relation.feasible_sets) <= 7
    assert relation.cross_language_required is (("en",) not in expected)


@pytest.mark.parametrize("depth", [25, 10_000])
def test_in_memory_manifest_bounds_return_sanitized_error(depth: int) -> None:
    dataset = load_builtin_dataset(MIXED)
    raw = '{"schema_version":3,"private-canary":' + "[" * depth + "0" + "]" * depth + "}"
    with pytest.raises(DatasetError, match=r"^manifest\.json: invalid input$"):
        replace(dataset, manifest=DatasetManifest(raw))


@pytest.mark.parametrize("bounded", [False, True])
def test_schema3_rejects_contained_manifest_and_record_symlinks(
    tmp_path: Path, bounded: bool
) -> None:
    reader = _read_bounded_dataset if bounded else load_dataset
    for name in ("manifest.json", "questions.jsonl"):
        directory = copytree(DATA / MIXED, tmp_path / name)
        original = directory / name
        original.rename(directory / "real.json")
        original.symlink_to("real.json")
        with pytest.raises(ContextraError):
            reader(directory)
