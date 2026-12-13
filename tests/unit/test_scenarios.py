"""Unit and contract tests for reusable scenario definitions, suitability, and instances."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from contextra.dataset import (
    Corpus,
    Dataset,
    DatasetManifest,
    Document,
    Evidence,
    ExecutionQuestion,
    QuestionAnnotation,
    load_builtin_dataset,
)
from contextra.jsonio import ScenarioError, as_array, as_object, canonical
from contextra.scenarios import (
    SCENARIO_DEFINITION_SCHEMA,
    CatalogEntryRef,
    DimensionConstraint,
    ScenarioDefinition,
    SuitabilityCriteria,
    check_dataset_suitability,
    get_scenario,
    instantiate_scenario,
    list_scenarios,
    load_scenario_definition,
    load_scenario_instance,
    measure_dataset_characteristics,
)


def test_discovery_labels_priority_and_unsupported_entries() -> None:
    all_scenarios = list_scenarios()
    ids = {s.scenario_id: s for s in all_scenarios}
    assert {
        "ref-001-small-monolingual",
        "ref-002-semantic-search",
        "ref-003-exact-identifier",
        "ref-005-multi-doc-evidence",
        "ref-008-needle-in-haystack",
        "ref-009-distractor-heavy",
        "ref-011-no-answer-abstention",
    } <= ids.keys()
    assert ids["ref-001-small-monolingual"].support_status == "supported"
    assert ids["ref-002-semantic-search"].support_status == "partial"
    assert ids["ref-008-needle-in-haystack"].support_status == "partial"
    assert ids["ref-004-multilingual"].support_status == "supported"
    assert ids["ref-007-code-understanding"].support_status == "supported"
    assert ids["ref-013-frequent-updates"].support_status == "partial"
    assert ids["ref-014-repeated-query-caching"].support_status == "partial"
    assert ids["ref-015-high-volume-concurrency"].support_status == "partial"

    by_fam = list_scenarios(family="E")
    assert all(s.primary_family == "E" for s in by_fam)
    by_status = list_scenarios(status="partial")
    assert {s.scenario_id for s in by_status} == {
        "ref-002-semantic-search",
        "ref-006-multi-hop-reasoning",
        "ref-008-needle-in-haystack",
        "ref-010-temporal-conflict",
        "ref-012-long-doc-table",
        "ref-013-frequent-updates",
        "ref-014-repeated-query-caching",
        "ref-015-high-volume-concurrency",
    }
    with pytest.raises(ScenarioError, match="support status"):
        list_scenarios(status="invalid")
    with pytest.raises(ScenarioError, match="unknown scenario"):
        get_scenario("missing-scenario")


def test_definition_rejects_treatment_parameters_and_bad_constraints() -> None:
    with pytest.raises(ScenarioError, match="experimental treatment"):
        DimensionConstraint("top_k", "int", True, 3, min_value=1, max_value=10)
    scn = get_scenario("ref-001-small-monolingual")
    with pytest.raises(ScenarioError, match="treatment key"):
        scn.resolve_dimensions({"top_k": 5})
    with pytest.raises(ScenarioError, match="treatment key"):
        scn.resolve_dimensions({"model": "gpt-test"})
    with pytest.raises(ScenarioError, match="unknown dimensions"):
        scn.resolve_dimensions({"unknown_dim": 1})
    with pytest.raises(ScenarioError, match="exceeds maximum"):
        scn.resolve_dimensions({"document_count": 9999})
    with pytest.raises(ScenarioError, match="not in"):
        scn.resolve_dimensions({"corpus_size_band": True})


def test_instantiate_curated_datasets_and_identity_separation() -> None:
    ref = load_builtin_dataset("reference-v1")
    sem = load_builtin_dataset("semantic-v1")

    inst1 = instantiate_scenario(
        "ref-001-small-monolingual", ref, dimensions={"document_count": 12}
    )
    inst2 = instantiate_scenario(
        "ref-001-small-monolingual", ref, dimensions={"document_count": 20}
    )
    assert inst1.definition_fingerprint == inst2.definition_fingerprint
    assert inst1.fingerprint != inst2.fingerprint
    assert inst1.measured_workload.document_count == 12
    assert inst2.measured_workload.document_count == 12  # Measured vs requested kept separate.

    sem_inst = instantiate_scenario("ref-002-semantic-search", sem)
    assert sem_inst.measured_workload.document_count == 12
    assert sem_inst.measured_workload.question_count == 20
    assert sem_inst.measured_workload.unanswerable_count == 4


def test_suitability_rejects_incompatible_and_unsupported_workloads() -> None:
    ref = load_builtin_dataset("reference-v1")
    # REF-002 requires dataset schema 2 with categories.
    with pytest.raises(ScenarioError, match="suitability"):
        check_dataset_suitability(get_scenario("ref-002-semantic-search"), ref)
    # REF-005 requires multi-doc evidence (>= 2 docs per question).
    single_manifest = DatasetManifest(
        canonical(
            {
                "schema_version": 2,
                "dataset_id": "single-doc-s2",
                "version": "1.0.0",
                "title": "Single doc schema 2",
                "description": "Single doc schema 2",
                "license": "Apache-2.0",
                "provenance": "Synthetic unit test",
                "language": "en",
                "files": {
                    "documents": "documents.jsonl",
                    "questions": "questions.jsonl",
                    "annotations": "annotations.jsonl",
                },
            }
        )
    )
    single_ds = Dataset(
        single_manifest,
        tuple(Document(f"d-{i}", f"Alpha fact {i} is ready.") for i in range(4)),
        (
            ExecutionQuestion("q-1", "What is Alpha fact 0?"),
            ExecutionQuestion("q-2", "What is Alpha fact 1?"),
        ),
        (
            QuestionAnnotation(
                "q-1",
                True,
                ("ready",),
                (Evidence("d-0", "Alpha fact 0 is ready.", "d-0#1"),),
                category="single_fact",
            ),
            QuestionAnnotation(
                "q-2",
                True,
                ("ready",),
                (Evidence("d-1", "Alpha fact 1 is ready.", "d-1#1"),),
                category="single_fact",
            ),
        ),
    )
    with pytest.raises(ScenarioError, match="multi-document evidence"):
        check_dataset_suitability(get_scenario("ref-005-multi-doc-evidence"), single_ds)
    # REF-004 requires identity-bound language declarations.
    sem = load_builtin_dataset("semantic-v1")
    with pytest.raises(ScenarioError, match=r"requires \(3,\)"):
        check_dataset_suitability(get_scenario("ref-004-multilingual"), sem)
    # REF-009 requires context-dependent variants.
    with pytest.raises(ScenarioError, match="context_dependent"):
        check_dataset_suitability(get_scenario("ref-009-distractor-heavy"), sem)


def test_measure_dataset_and_roundtrip_serialization(tmp_path: Path) -> None:
    ref = load_builtin_dataset("reference-v1")
    measured = measure_dataset_characteristics(ref)
    assert measured.document_count == 12
    assert measured.answerable_count == 10
    assert measured.unanswerable_count == 2

    scn = get_scenario("ref-001-small-monolingual")
    def_path = tmp_path / "scenario.json"
    def_path.write_text(canonical(scn.to_dict()), encoding="utf-8")
    loaded_def = load_scenario_definition(def_path)
    assert loaded_def.fingerprint == scn.fingerprint

    inst = instantiate_scenario(scn, ref, instance_id="smoke-ref-001")
    inst_path = tmp_path / "instance.json"
    inst_path.write_text(canonical(inst.to_dict()), encoding="utf-8")
    loaded_inst = load_scenario_instance(inst_path)
    assert loaded_inst.fingerprint == inst.fingerprint

    # Tampered instance fingerprint rejected cleanly.
    bad = inst.to_dict()
    bad["instance_fingerprint"] = "0" * 64
    bad_path = tmp_path / "bad_instance.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ScenarioError, match="instance_fingerprint mismatch"):
        load_scenario_instance(bad_path)


def test_language_mismatch_rejected() -> None:
    manifest = DatasetManifest(
        canonical(
            {
                "schema_version": 1,
                "dataset_id": "fr-mini",
                "version": "1.0.0",
                "title": "FR",
                "description": "FR",
                "license": "Apache-2.0",
                "provenance": "Synthetic",
                "language": "fr",
                "files": {
                    "documents": "documents.jsonl",
                    "questions": "questions.jsonl",
                    "annotations": "annotations.jsonl",
                },
            }
        )
    )
    corpus: Corpus = tuple(Document(f"d-{i}", f"Fact {i} value is {i}.") for i in range(4))
    qs = (
        ExecutionQuestion("q-1", "Value 1?"),
        ExecutionQuestion("q-2", "Missing?"),
    )
    anns = (
        QuestionAnnotation("q-1", True, ("1",), (Evidence("d-1", "value is 1."),)),
        QuestionAnnotation("q-2", False, (), ()),
    )
    ds = Dataset(manifest, corpus, qs, anns)
    with pytest.raises(ScenarioError, match="language"):
        check_dataset_suitability(get_scenario("ref-001-small-monolingual"), ds)

    custom = ScenarioDefinition(
        schema=SCENARIO_DEFINITION_SCHEMA,
        scenario_id="custom-scn",
        version="1.0.0",
        name="Custom",
        description="Custom test definition",
        primary_family="A",
        secondary_families=(),
        catalogue_refs=("REF-001",),
        support_status="supported",
        dimensions=(),
        suitability=SuitabilityCriteria(required_languages=("fr",), required_dataset_schemas=(1,)),
        evaluation_requirements=("eval-v1",),
        applicability={"full_context": "supported"},
        provenance={"source": "unit-test"},
        limitations=("Synthetic test only.",),
        catalog_entries=(CatalogEntryRef("REF-001", "Small", "A", "reference", "supported"),),
    )
    inst = instantiate_scenario(custom, ds)
    assert inst.measured_workload.languages == ("fr",)


def test_dimension_constraint_bounds_and_non_finite_raises_scenario_error() -> None:
    with pytest.raises(ScenarioError, match="min_value exceeds max_value"):
        DimensionConstraint("bad_range", "int", False, None, min_value=10, max_value=2)
    with pytest.raises(ScenarioError, match="finite numeric"):
        DimensionConstraint("bad_bound", "float", False, None, max_value=float("nan"))
    dim = DimensionConstraint("depth", "float", False, 0.5, min_value=0.0, max_value=1.0)
    with pytest.raises(ScenarioError, match="finite numeric"):
        dim.validate_value(float("inf"))
    s_dim = DimensionConstraint("label", "str", False, "ok")
    with pytest.raises(ScenarioError, match="non-empty"):
        s_dim.validate_value("   ")
    with pytest.raises(ScenarioError, match="instance_id"):
        instantiate_scenario(
            "ref-001-small-monolingual", load_builtin_dataset("reference-v1"), instance_id="  "
        )


def test_instance_deep_immutability_content_sha256_and_profile_validation(tmp_path: Path) -> None:
    from contextra.generators import generate_scenario_dataset

    workload = generate_scenario_dataset("ref-005-multi-doc-evidence", seed=3)
    inst = workload.scenario_instance
    orig_fp = inst.fingerprint

    # Deep freeze: nested structures are tuples/MappingProxyTypes; exported dicts are detached
    gp = inst.generator_provenance
    assert gp is not None
    assert isinstance(gp["limitations"], tuple)
    exported = inst.to_dict()
    gen_exp = as_object(exported["generator_provenance"])
    lims_exp = as_array(gen_exp["limitations"])
    lims_exp.append("tamper")
    assert inst.fingerprint == orig_fp
    assert "tamper" not in as_array(
        as_object(inst.to_dict()["generator_provenance"])["limitations"]
    )

    # Intrinsic instance_fingerprint stays unchanged across derived compatibility/workload metadata,
    # while persisted content_sha256 rejects any modification to measured_workload or compatibility.
    for key in ("measured_workload", "compatibility"):
        tampered = inst.to_dict()
        assert "content_sha256" in tampered
        sub = as_object(tampered[key])
        if key == "measured_workload":
            sub["document_count"] = 999
        else:
            sub["full_context"] = "bogus"
        bad_file = tmp_path / f"bad_{key}.json"
        bad_file.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(ScenarioError):
            load_scenario_instance(bad_file)

    # Inconsistent reference_profile (even with matching dataset_id) rejected completely
    bad_prof = replace(workload.reference_profile, revision=workload.reference_profile.revision + 1)
    with pytest.raises(ScenarioError, match="reference_profile"):
        instantiate_scenario(
            "ref-005-multi-doc-evidence", workload.dataset, reference_profile=bad_prof
        )

    # Empty suitability language raises ScenarioError (not bare ValueError)
    with pytest.raises(ScenarioError, match="required_languages"):
        SuitabilityCriteria(required_languages=("  ",), required_dataset_schemas=(1,))
