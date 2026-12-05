"""Unit tests for deterministic offline scenario generators and materialization."""

from pathlib import Path

import pytest

from contextra import (
    evaluate_result,
    load_config,
    load_dataset,
    load_reference_profile,
    run_experiment,
)
from contextra.generators import (
    SUPPORTED_SPLITS,
    GeneratedWorkload,
    generate_scenario_dataset,
    list_generators,
    write_generated_dataset,
)
from contextra.jsonio import MAX_GENERATED_CORPUS_BYTES, MAX_GENERATED_DOCS, ScenarioError
from contextra.reference_profile import PROFILE_SCHEMA_V2, validate_profile
from contextra.scenarios import (
    check_dataset_suitability,
    get_scenario,
    load_scenario_instance,
)


def test_list_generators_and_all_supported_scenarios_validate() -> None:
    gens = list_generators()
    assert gens == (
        "ref-001-small-monolingual",
        "ref-002-semantic-search",
        "ref-003-exact-identifier",
        "ref-005-multi-doc-evidence",
        "ref-008-needle-in-haystack",
        "ref-009-distractor-heavy",
        "ref-011-no-answer-abstention",
        "ref-014-repeated-query-caching",
    )
    for sid in gens:
        w1 = generate_scenario_dataset(sid, seed=42, split="evaluation")
        w2 = generate_scenario_dataset(sid, seed=42, split="evaluation")
        w3 = generate_scenario_dataset(sid, seed=43, split="evaluation")
        assert isinstance(w1, GeneratedWorkload)
        assert w1.dataset.fingerprint == w2.dataset.fingerprint
        assert w1.reference_profile.fingerprint == w2.reference_profile.fingerprint
        assert w1.scenario_instance.fingerprint == w2.scenario_instance.fingerprint
        assert w1.dataset.fingerprint != w3.dataset.fingerprint
        assert w1.reference_profile.schema == PROFILE_SCHEMA_V2
        validate_profile(w1.reference_profile, w1.dataset)
        definition = get_scenario(sid)
        check_dataset_suitability(
            definition, w1.dataset, dimensions=w1.scenario_instance.dimensions
        )
        assert "synthetic_offline_workload" in w1.limitations


def test_ref_005_multi_doc_routes_and_alternative_toggle() -> None:
    w_alt = generate_scenario_dataset(
        "ref-005-multi-doc-evidence",
        seed=7,
        dimensions={"document_count": 8, "question_count": 3, "evidence_docs_per_question": 3},
    )
    q0_routes = w_alt.reference_profile.questions[0].sufficient_routes
    assert q0_routes is not None
    assert [r.route_id for r in q0_routes] == ["split_route", "consolidated_route"]
    assert len(q0_routes[0].groups) == 3
    assert len({a.document_id for g in q0_routes[0].groups for a in g.atoms}) == 3

    w_no_alt = generate_scenario_dataset(
        "ref-005-multi-doc-evidence",
        seed=7,
        dimensions={"include_alternative_route": False},
    )
    q0_no_alt = w_no_alt.reference_profile.questions[0].sufficient_routes
    assert q0_no_alt is not None
    assert [r.route_id for r in q0_no_alt] == ["split_route"]


def test_ref_008_needle_depth_and_target_chars() -> None:
    w_start = generate_scenario_dataset(
        "ref-008-needle-in-haystack",
        seed=1,
        dimensions={"document_count": 2, "target_doc_chars": 1000, "needle_depth": 0.0},
    )
    w_end = generate_scenario_dataset(
        "ref-008-needle-in-haystack",
        seed=1,
        dimensions={"document_count": 2, "target_doc_chars": 1000, "needle_depth": 1.0},
    )
    d_start = w_start.dataset.corpus[0].text
    d_end = w_end.dataset.corpus[0].text
    q_start = w_start.dataset.annotations[0].evidence[0].quote
    q_end = w_end.dataset.annotations[0].evidence[0].quote
    assert d_start.index(q_start) == 0
    assert d_end.index(q_end) > len(d_end) // 2
    assert len(d_start) >= 900 and len(d_end) >= 900


def test_ref_009_context_dependent_variants_toggle() -> None:
    w_ctx = generate_scenario_dataset(
        "ref-009-distractor-heavy",
        seed=2,
        dimensions={"context_dependent_variants": True, "document_count": 8},
    )
    assert any(d.metadata.get("context_dependent") is True for d in w_ctx.dataset.corpus)
    assert len(w_ctx.reference_profile.questions[0].sufficient_routes[0].groups) == 2  # type: ignore[index]

    w_plain = generate_scenario_dataset(
        "ref-009-distractor-heavy",
        seed=2,
        dimensions={"context_dependent_variants": False, "document_count": 8},
    )
    assert not any(d.metadata.get("context_dependent") is True for d in w_plain.dataset.corpus)


def test_ref_011_abstention_traps_and_unanswerable_routes() -> None:
    w = generate_scenario_dataset(
        "ref-011-no-answer-abstention",
        seed=5,
        dimensions={"answerable_count": 2, "unanswerable_count": 3, "near_sufficient_traps": 2},
    )
    assert sum(1 for a in w.dataset.annotations if not a.answerable) == 3
    for q_ann, q_ref in zip(w.dataset.annotations, w.reference_profile.questions, strict=True):
        if not q_ann.answerable:
            assert q_ref.components == ()
            assert q_ref.sufficient_routes is None
    assert any("_trap_" in d.id for d in w.dataset.corpus)


def test_split_isolation_disjoint_pools_across_all_splits() -> None:
    for sid in ("ref-001-small-monolingual", "ref-005-multi-doc-evidence"):
        by_split = {
            sp: generate_scenario_dataset(sid, seed=11, split=sp) for sp in SUPPORTED_SPLITS
        }
        seen_docs: set[str] = set()
        seen_qs: set[str] = set()
        seen_ans: set[str] = set()
        for sp, w in by_split.items():
            assert w.split == sp
            assert w.scenario_instance.generator_provenance is not None
            assert w.scenario_instance.generator_provenance["split"] == sp
            docs_txt = {d.text for d in w.dataset.corpus}
            qs_txt = {q.text for q in w.dataset.questions}
            ans_txt = {ans for a in w.dataset.annotations for ans in a.expected_answers}
            assert not (seen_docs & docs_txt)
            assert not (seen_qs & qs_txt)
            assert not (seen_ans & ans_txt)
            seen_docs |= docs_txt
            seen_qs |= qs_txt
            seen_ans |= ans_txt


def test_generator_validation_and_bounds_rejections() -> None:
    assert MAX_GENERATED_DOCS >= 100 and MAX_GENERATED_CORPUS_BYTES >= 1_000_000
    with pytest.raises(ScenarioError, match="seed"):
        generate_scenario_dataset("ref-001-small-monolingual", seed=-1)
    with pytest.raises(ScenarioError, match="seed"):
        generate_scenario_dataset("ref-001-small-monolingual", seed=True)
    with pytest.raises(ScenarioError, match="split"):
        generate_scenario_dataset("ref-001-small-monolingual", split="test")
    with pytest.raises(ScenarioError, match="conflicts"):
        generate_scenario_dataset(
            "ref-001-small-monolingual", split="dev", dimensions={"split": "tuning"}
        )
    with pytest.raises(ScenarioError, match="offline generator"):
        generate_scenario_dataset("ref-004-multilingual")
    with pytest.raises(ScenarioError, match="unknown scenario"):
        generate_scenario_dataset("ref-999-nonexistent")
    with pytest.raises(ScenarioError, match="treatment key"):
        generate_scenario_dataset("ref-001-small-monolingual", dimensions={"top_k": 5})


def test_write_generated_dataset_roundtrip_and_exclusive_dir(tmp_path: Path) -> None:
    workload = generate_scenario_dataset("ref-005-multi-doc-evidence", seed=9, split="validation")
    out_dir = tmp_path / "gen_out"
    written = write_generated_dataset(workload, out_dir)
    assert written == out_dir

    ds = load_dataset(out_dir)
    prof = load_reference_profile(out_dir / "reference_profile.json", dataset=ds)
    inst = load_scenario_instance(out_dir / "scenario_instance.json")
    cfg = load_config(out_dir / "config.toml")
    assert ds.fingerprint == workload.dataset.fingerprint
    assert prof.fingerprint == workload.reference_profile.fingerprint
    assert inst.fingerprint == workload.scenario_instance.fingerprint

    runs_dir = tmp_path / "runs"
    run_experiment(cfg, output_dir=runs_dir)
    res_path = next(runs_dir.glob("*/result.json"))
    ev = evaluate_result(res_path, dataset=ds, profile=prof, evaluator="eval-v2")
    assert ev.to_dict()["schema"] == "contextra.evaluation/2"

    # Exclusive publication refuses existing directory
    with pytest.raises(ScenarioError, match="already exists"):
        write_generated_dataset(workload, out_dir)

    # Pre-directory config validation prevents leaving empty dirs on invalid window
    bad_dir = tmp_path / "should_not_exist"
    with pytest.raises(ScenarioError, match="context_window_tokens"):
        write_generated_dataset(workload, bad_dir, context_window_tokens=200)
    assert not bad_dir.exists()


def test_upper_bound_generation_question_uniqueness_and_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Verify high-count dimensions never produce duplicate question texts
    for sid, dims in (
        ("ref-003-exact-identifier", {"document_count": 80, "near_match_ratio": 0.4}),
        ("ref-005-multi-doc-evidence", {"document_count": 12, "question_count": 35}),
        (
            "ref-011-no-answer-abstention",
            {
                "document_count": 40,
                "answerable_count": 30,
                "unanswerable_count": 30,
                "near_sufficient_traps": 5,
            },
        ),
    ):
        wl = generate_scenario_dataset(sid, seed=13, split="tuning", dimensions=dims)
        texts = [q.text for q in wl.dataset.questions]
        assert len(texts) == len(set(texts))

    # Persisted generator_provenance includes revision and template_revision + limitations
    sample = generate_scenario_dataset("ref-001-small-monolingual", seed=1, split="dev")
    gp = sample.scenario_instance.generator_provenance
    assert gp is not None
    assert gp["generator_revision"] == "1.0.0"
    assert gp["template_revision"] == "1.0.0"
    assert isinstance(gp["limitations"], tuple)
    assert "synthetic_offline_workload" in gp["limitations"]
    assert "shared_prose_templates_across_splits" in gp["limitations"]

    # Infeasible generator dimension combinations reject explicitly without silent clamping
    for sid, bad_dims in (
        (
            "ref-003-exact-identifier",
            {"document_count": 4, "near_match_ratio": 0.9},
        ),
        (
            "ref-005-multi-doc-evidence",
            {
                "document_count": 4,
                "evidence_docs_per_question": 4,
                "include_alternative_route": True,
            },
        ),
        (
            "ref-009-distractor-heavy",
            {"document_count": 4, "distractor_per_question": 12},
        ),
        (
            "ref-011-no-answer-abstention",
            {"document_count": 8, "unanswerable_count": 1, "near_sufficient_traps": 20},
        ),
    ):
        with pytest.raises(ScenarioError, match="generator:"):
            generate_scenario_dataset(sid, seed=0, dimensions=bad_dims)

    # Feasible requested near_sufficient_traps emits exact requested count
    traps_ok = generate_scenario_dataset(
        "ref-011-no-answer-abstention",
        seed=0,
        dimensions={"document_count": 25, "unanswerable_count": 1, "near_sufficient_traps": 20},
    )
    assert sum(d.text.count("final pin issuance") for d in traps_ok.dataset.corpus) == 20

    # Bounded corpus/doc/question caps raise ScenarioError when exceeded
    monkeypatch.setattr("contextra.generators.MAX_GENERATED_QUESTIONS", 2)
    with pytest.raises(ScenarioError, match="MAX_GENERATED_QUESTIONS"):
        generate_scenario_dataset("ref-001-small-monolingual", seed=0)
