"""Integration tests preserving exact M1-M5 evaluation and replay contracts."""

import hashlib
from pathlib import Path

from contextra import (
    load_builtin_dataset,
    load_config,
    load_dataset,
    load_result,
    render_report,
    run_experiment,
)
from contextra.economics import derive_economics
from contextra.jsonio import as_array, as_object
from contextra.pricing import load_pricing
from contextra.reference_profile import load_reference_profile
from contextra.replay import evaluate_result, load_evaluation, write_evaluation
from contextra.report import render_evaluation_report
from contextra.reporting import project_run

ROOT = Path(__file__).parents[2]
FIXTURES = ROOT / "tests/fixtures/results"
EVAL_DEMO = ROOT / "examples/evaluation-demo"
PRICING_DEMO = ROOT / "examples/economics-demo/pricing.json"
M1_RESULT = FIXTURES / "m1-offline-v1.json"
M2_RESULT = FIXTURES / "m2-offline-v2.json"
M2_REPORT = FIXTURES / "m2-offline-v2-report.md"
M1_PROFILE = EVAL_DEMO / "reference-v1-profile.json"


def test_pinned_m1_reference_profile_v1_preserves_evaluation_v1(tmp_path: Path) -> None:
    dataset = load_builtin_dataset("reference-v1")
    profile = load_reference_profile(M1_PROFILE, dataset=dataset)
    assert profile.schema == "contextra.reference-profile/1"
    for q in profile.questions:
        assert q.sufficient_routes is None

    m1_bytes_before = M1_RESULT.read_bytes()
    artifact = evaluate_result(M1_RESULT, dataset=dataset, profile=profile, evaluator="eval-v2")
    data = artifact.to_dict()
    assert data["schema"] == "contextra.evaluation/1"
    assert "sufficiency" not in as_object(data["methods"])
    assert "sufficiency_is_annotated_evidence_not_causality" not in as_array(data["limitations"])
    for row in as_array(data["rows"]):
        assert "sufficiency" not in as_object(row)
    for summary in as_array(data["summaries"]):
        assert "sufficiency" not in as_object(summary)

    report = render_evaluation_report(artifact)
    assert "evidence sufficiency rate" not in report

    dest = tmp_path / "m1-eval"
    eval_path = write_evaluation(artifact, dest)
    reloaded = load_evaluation(
        eval_path, source=M1_RESULT, dataset=dataset, profile=profile, evaluator="eval-v2"
    )
    assert reloaded == artifact
    assert (
        hashlib.sha256(M1_RESULT.read_bytes()).hexdigest()
        == hashlib.sha256(m1_bytes_before).hexdigest()
    )


def test_pinned_m2_and_demo_v1_profile_compatible_with_economics_and_reporting(
    tmp_path: Path,
) -> None:
    result_obj = load_result(M2_RESULT)
    assert result_obj.to_dict()["schema"] == "contextra.result/2"
    assert render_report(result_obj) == M2_REPORT.read_text()
    m2_proj = project_run(M2_RESULT)
    assert m2_proj.schema == "contextra.reporting_projection/1"

    demo_ds = load_dataset(EVAL_DEMO / "dataset")
    demo_prof = load_reference_profile(EVAL_DEMO / "profile.json", dataset=demo_ds)
    run_res = run_experiment(load_config(EVAL_DEMO / "config.toml"), output_dir=tmp_path / "runs")
    res_path = next((tmp_path / "runs").glob("*/result.json"))
    assert run_res.to_dict()["schema"] == "contextra.result/2"

    eval_art = evaluate_result(res_path, dataset=demo_ds, profile=demo_prof, evaluator="eval-v2")
    assert eval_art.to_dict()["schema"] == "contextra.evaluation/1"
    pricing = load_pricing(PRICING_DEMO)
    econ = derive_economics(
        res_path,
        dataset=demo_ds,
        pricing=pricing,
        evaluator="eval-v2",
        profile=demo_prof,
        evaluation=eval_art,
    )
    assert econ.to_dict()["schema"] == "contextra.economics/1"
    proj = project_run(
        res_path,
        dataset=demo_ds,
        evaluator="eval-v2",
        profile=demo_prof,
        evaluation=eval_art,
        pricing=pricing,
        economics=econ,
    )
    assert proj.to_dict()["evidence_tier"] == "verified_join"
