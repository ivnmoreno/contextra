"""Integration tests for Feature 006 Python API: project_run, load_projection, compare_runs."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from contextra import (
    evaluate_result,
    load_builtin_dataset,
    load_config,
    load_dataset,
    load_economics,
    load_pricing,
    load_reference_profile,
    run_experiment,
)
from contextra.jsonio import ReportingError, as_array, as_number, as_object, canonical
from contextra.reporting import (
    ComparisonArtifact,
    ReportingProjection,
    compare_runs,
    load_comparison,
    load_projection,
    project_run,
)
from tests.helpers_reporting import block_network_sockets

ROOT = Path(__file__).parents[2]
M1_PIN = ROOT / "tests/fixtures/results/m1-offline-v1.json"
M2_PIN = ROOT / "tests/fixtures/results/m2-offline-v2.json"
EVAL_DEMO = ROOT / "examples/evaluation-demo"
PRICING_DEMO = ROOT / "examples/economics-demo/pricing.json"


def test_snapshot_classes_prevent_direct_init_and_detach_dicts(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        ReportingProjection()
    with pytest.raises(TypeError):
        ComparisonArtifact()

    proj = project_run(M1_PIN)
    assert proj.schema == "contextra.reporting_projection/1"
    assert proj.evidence_tier == "recorded_inspection"
    copy1 = proj.to_dict()
    as_object(copy1["aliases"])["run"] = "mutated-run"
    assert as_object(proj.to_dict()["aliases"])["run"] == "run-001"

    # Forged object.__new__ instance rejects cleanly
    forged = object.__new__(ReportingProjection)
    with pytest.raises((ReportingError, AttributeError)):
        forged.to_dict()


def test_evidence_tiers_m2_gap_and_no_silent_downgrade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    m1_bytes = M1_PIN.read_bytes()
    m2_bytes = M2_PIN.read_bytes()

    with block_network_sockets(monkeypatch):
        # Recorded tier succeeds cleanly on both pinned M1 and M2 without dataset
        p1 = project_run(M1_PIN)
        p2 = project_run(M2_PIN)
        assert p1.evidence_tier == "recorded_inspection"
        assert p2.evidence_tier == "recorded_inspection"

        # M2 verified join rejects because original external dataset is unavailable
        sem_ds = load_builtin_dataset("semantic-v1")
        with pytest.raises(ReportingError):
            project_run(M2_PIN, dataset=sem_ds)

        # Partial optional args reject without silent downgrade
        ref_ds = load_builtin_dataset("reference-v1")
        profile = load_reference_profile(EVAL_DEMO / "reference-v1-profile.json", dataset=ref_ds)
        pricing = load_pricing(PRICING_DEMO)

        with pytest.raises(ReportingError):
            project_run(M1_PIN, evaluator="eval-v2")
        with pytest.raises(ReportingError):
            project_run(M1_PIN, dataset=ref_ds, evaluator="eval-v2", profile=profile)
        with pytest.raises(ReportingError):
            project_run(M1_PIN, dataset=ref_ds, evaluator="eval-v1", profile=profile)
        with pytest.raises(ReportingError):
            project_run(M1_PIN, economics=tmp_path / "missing.json", pricing=pricing)

    assert M1_PIN.read_bytes() == m1_bytes
    assert M2_PIN.read_bytes() == m2_bytes


def test_verified_eval_demo_known_values_and_deterministic_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = load_dataset(EVAL_DEMO / "dataset")
    cfg = load_config(EVAL_DEMO / "config.toml")
    res = run_experiment(cfg)
    src_path = tmp_path / "eval-demo-result.json"
    src_path.write_text(canonical(res.to_dict()) + "\n", encoding="utf-8")
    src_sha = hashlib.sha256(src_path.read_bytes()).hexdigest()

    profile = load_reference_profile(EVAL_DEMO / "profile.json", dataset=ds)
    ev = evaluate_result(src_path, dataset=ds, profile=profile, evaluator="eval-v2")
    pricing = load_pricing(PRICING_DEMO)

    with block_network_sockets(monkeypatch):
        proj_v1 = project_run(src_path, dataset=ds, evaluator="eval-v1", pricing=pricing)
        proj_v2 = project_run(
            src_path,
            dataset=ds,
            evaluator="eval-v2",
            profile=profile,
            evaluation=ev,
            pricing=pricing,
        )

    assert proj_v1.evidence_tier == "verified_join"
    assert proj_v2.evidence_tier == "verified_join"

    s_v1 = {
        str(as_object(s)["strategy_id"]): as_object(s)
        for s in as_array(proj_v1.to_dict()["strategies"])
    }
    s_v2 = {
        str(as_object(s)["strategy_id"]): as_object(s)
        for s in as_array(proj_v2.to_dict()["strategies"])
    }

    assert (
        as_object(as_object(s_v1["full_context"]["economics"])["complete_total"])["value"]
        == "0.000268"
    )
    assert as_object(as_object(s_v1["full_context"]["economics"])["cps"])["value"] == "0.000268"
    assert (
        as_object(as_object(s_v1["lexical_rag"]["economics"])["complete_total"])["value"]
        == "0.00024"
    )
    assert as_object(as_object(s_v1["lexical_rag"]["economics"])["cps"])["value"] == "0.00024"

    assert (
        as_object(as_object(s_v2["full_context"]["economics"])["complete_total"])["value"]
        == "0.000268"
    )
    assert as_object(as_object(s_v2["full_context"]["economics"])["cps"])["value"] == "0.000134"
    assert (
        as_object(as_object(s_v2["lexical_rag"]["economics"])["complete_total"])["value"]
        == "0.00024"
    )
    assert as_object(as_object(s_v2["lexical_rag"]["economics"])["cps"])["value"] == "0.00012"

    # Strict persisted load_projection / load_comparison round-trips and tamper detection
    p_file = tmp_path / "proj_v2.json"
    p_file.write_text(canonical(proj_v2.to_dict()) + "\n", encoding="utf-8")
    assert load_projection(p_file).content_sha256 == proj_v2.content_sha256

    cmp_sens = compare_runs([proj_v1, proj_v2])
    c_file = tmp_path / "cmp.json"
    c_file.write_text(canonical(cmp_sens.to_dict()) + "\n", encoding="utf-8")
    assert load_comparison(c_file).content_sha256 == cmp_sens.content_sha256
    sens_by = {
        (
            as_object(r)["family"],
            as_object(r)["metric"],
            as_object(r)["baseline_strategy"],
        ): as_object(r)
        for r in as_array(cmp_sens.to_dict()["metric_compatibility"])
    }
    assert (
        sens_by[("complete_modeled_cost", "complete_total", "full_context")]["delta_permitted"]
        is True
    )
    assert (
        as_object(sens_by[("complete_modeled_cost", "complete_total", "full_context")]["delta"])[
            "value"
        ]
        == "0"
    )
    assert sens_by[("cost_per_success", "cps", "full_context")]["delta_permitted"] is False
    assert "different_evaluator" in as_array(
        sens_by[("cost_per_success", "cps", "full_context")]["suppression_reasons"]
    )

    cmp_ctrl = compare_runs([proj_v2, proj_v2], strategy_pairs=[("full_context", "lexical_rag")])
    assert cmp_ctrl.classification == "controlled"
    assert cmp_ctrl.to_dict()["declared_treatment_differences"] == ["strategy"]
    ctrl_by = {
        (as_object(r)["family"], as_object(r)["metric"]): as_object(r)
        for r in as_array(cmp_ctrl.to_dict()["metric_compatibility"])
    }
    assert ctrl_by[("cost_per_success", "cps")]["delta_permitted"] is True
    assert as_object(ctrl_by[("cost_per_success", "cps")]["delta"])["value"] == "-0.000014"

    # Persisted tamper fails
    tampered = proj_v2.to_dict()
    as_object(tampered["workload"])["configured_question_count"] = 999
    p_tamper = tmp_path / "tampered.json"
    p_tamper.write_text(canonical(tampered) + "\n", encoding="utf-8")
    with pytest.raises(ReportingError):
        load_projection(p_tamper)

    # Relocated identical bytes yield identical content_sha256
    reloc_dir = tmp_path / "relocated"
    reloc_dir.mkdir()
    reloc_src = reloc_dir / "copy-result.json"
    reloc_src.write_bytes(src_path.read_bytes())
    reloc_proj = project_run(
        reloc_src, dataset=ds, evaluator="eval-v2", profile=profile, evaluation=ev, pricing=pricing
    )
    assert reloc_proj.content_sha256 == proj_v2.content_sha256
    assert hashlib.sha256(src_path.read_bytes()).hexdigest() == src_sha

    # Explicitly test load_economics integration consistency too
    from contextra import derive_economics, write_economics

    econ_dir = tmp_path / "econ"
    write_economics(
        derive_economics(
            src_path,
            dataset=ds,
            pricing=pricing,
            evaluator="eval-v2",
            profile=profile,
            evaluation=ev,
        ),
        econ_dir,
    )
    loaded_econ = load_economics(
        econ_dir / "economics.json",
        source=src_path,
        dataset=ds,
        pricing=pricing,
        evaluator="eval-v2",
        profile=profile,
        evaluation=ev,
    )
    proj_with_econ = project_run(
        src_path,
        dataset=ds,
        evaluator="eval-v2",
        profile=profile,
        evaluation=ev,
        pricing=pricing,
        economics=loaded_econ,
    )
    assert proj_with_econ.content_sha256 != ""


def test_hybrid_shared_prep_unreached_routes_and_no_execution_spy_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contextra.embeddings as emb_mod
    import contextra.providers as prov_mod
    from contextra import verify_bundle, write_export_bundle

    hybrid_cfg = load_config(ROOT / "examples/hybrid-offline/config.toml")
    res = run_experiment(hybrid_cfg)
    hybrid_res = tmp_path / "hybrid-result.json"
    hybrid_res.write_text(canonical(res.to_dict()) + "\n", encoding="utf-8")

    ref_ds = load_builtin_dataset("reference-v1")
    pricing = load_pricing(PRICING_DEMO)

    def _boom(*args: object, **kwargs: object) -> object:
        raise AssertionError("Reporting layer must never trigger provider or embedding execution")

    monkeypatch.setattr(prov_mod.OfflineProvider, "generate", _boom)
    monkeypatch.setattr(emb_mod.OfflineEmbeddingProvider, "embed", _boom)

    with block_network_sockets(monkeypatch):
        proj = project_run(hybrid_res, dataset=ref_ds, evaluator="eval-v1", pricing=pricing)
        assert proj.evidence_tier == "verified_join"
        doc = proj.to_dict()
        assert as_object(doc["provenance"])["result_schema"] == "contextra.result/3"
        by_strat_route = {
            (str(as_object(s)["strategy_id"]), as_object(s)["effective_route"]): as_object(s)
            for s in as_array(doc["strategies"])
        }
        assert ("hybrid", None) in by_strat_route
        assert ("hybrid", "full_context") in by_strat_route
        assert ("hybrid", "lexical_rag") in by_strat_route
        assert as_number(as_object(doc["workload"])["configured_question_count"]) > 0

        # Comparing hybrid against lexical_rag and full_context validates all pairs cleanly
        cmp_art = compare_runs(
            [proj, proj],
            strategy_pairs=[("hybrid", "full_context"), ("hybrid", "lexical_rag")],
        )
        assert cmp_art.classification == "controlled"
        bundle = tmp_path / "hybrid-bundle"
        write_export_bundle(proj, bundle)
        assert verify_bundle(bundle).evidence_tier == "verified_join"

        # Invalid API object guards reject cleanly without implicit network or downgrade
        with pytest.raises(ReportingError):
            project_run(hybrid_res, dataset="not-a-dataset")  # type: ignore[arg-type]
        with pytest.raises(ReportingError):
            compare_runs([proj])
        with pytest.raises(ReportingError):
            compare_runs(42)  # type: ignore[arg-type]
        with pytest.raises(ReportingError):
            compare_runs([proj, proj], dataset=ref_ds)
        with pytest.raises(ReportingError):
            compare_runs([123, proj])  # type: ignore[list-item]
        p_json = tmp_path / "proj.json"
        p_json.write_text(canonical(doc) + "\n", encoding="utf-8")
        with pytest.raises(ReportingError):
            compare_runs([p_json, p_json], dataset=ref_ds)
