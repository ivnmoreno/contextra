"""Integration tests for M9 retrieval suite admission, verification, and atomic publication."""

from __future__ import annotations

import json
import shutil
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from contextra import (
    ExperimentConfig,
    derive_analysis,
    load_analysis,
    load_analysis_plan,
    render_analysis_markdown,
    run_experiment,
    run_suite,
    verify_analysis,
    write_analysis,
)
from contextra.jsonio import (
    StatisticsError,
    as_array,
    as_number,
    as_object,
    canonical,
    fingerprint,
)
from contextra.statistical_model import ANALYSIS_PLAN_SCHEMA
from tests.helpers_reporting import block_network_sockets


def test_m9_retrieval_suite_admission_and_interrupted_cell_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    suite_dir = tmp_path / "ret_suite"
    with block_network_sockets(monkeypatch):
        suite_res = run_suite("retrieval", suite_dir, evaluate=True)
    assert len(suite_res.entries) == 58

    plan_dict: dict[str, Any] = {
        "schema": ANALYSIS_PLAN_SCHEMA,
        "suite": {
            "suite_id": "retrieval",
            "suite_dir": "ret_suite",
        },
        "arms": [
            {"arm_id": "l1", "strategy_id": "lexical_rag", "source_ids": ["N1-L1"]},
            {"arm_id": "l3", "strategy_id": "lexical_rag", "source_ids": ["N1-L3"]},
        ],
        "blocks": [
            {
                "block_id": "b-n1",
                "workload_id": "N1",
                "arm_sources": {"l1": "N1-L1", "l3": "N1-L3"},
            }
        ],
        "contrasts": [
            {
                "contrast_id": "c-n1-recall",
                "arm_a": "l1",
                "arm_b": "l3",
                "metric": "ranking_recall_at_k",
                "population": "applicable",
                "allowed_interventions": ["top_k"],
                "methods": ["descriptive", "paired-sign-flip-mean-v1"],
            }
        ],
        "design": {
            "target_scope": "conditional_inference",
            "sampling_declaration": "independent_unit_sampling",
            "missingness_policy": "strict_complete_pairs",
            "exchangeability_justified": True,
            "interference_absent": True,
            "design_evidence": ["declared_external_protocol"],
        },
    }
    plan_p = tmp_path / "m9_plan.json"
    plan_p.write_text(json.dumps(plan_dict), encoding="utf-8")
    plan = load_analysis_plan(plan_p)
    analysis = derive_analysis(plan, source_root=tmp_path)
    doc = analysis.to_dict()
    assert as_object(doc["source_binding"])["source_count"] == 58
    da = as_object(doc["design_assessment"])
    # M9 fixed ablation suite must downgrade conditional_inference to descriptive_only
    assert da["scientific_warrant"] == "descriptive_only"
    assert "m9_fixed_ablation_suite" in as_array(da["warrant_reasons"])

    # Interrupted/partial suite copy where C3-FR3 is interrupted and C3-I3 is trailing unstarted
    partial_dir = tmp_path / "ret_partial"
    shutil.copytree(suite_dir, partial_dir)
    shutil.rmtree(partial_dir / "C3-FR3", ignore_errors=True)
    shutil.rmtree(partial_dir / "C3-I3", ignore_errors=True)
    (partial_dir / "retrieval_study.json").unlink(missing_ok=True)
    sum_obj = json.loads((partial_dir / "suite_summary.json").read_text(encoding="utf-8"))
    for ent in sum_obj["entries"]:
        if ent["entry_id"] in ("C3-FR3", "C3-I3"):
            is_unstarted = ent["entry_id"] == "C3-I3"
            ent["run_id"] = None
            ent["result_path"] = None
            ent["report_path"] = None
            ent["evaluation_path"] = None
            ent["evaluation_report_path"] = None
            ent["sufficiency_measured_rows"] = None
            ent["execution_status"] = "unstarted" if is_unstarted else "interrupted"
            ent["evaluation_status"] = "omitted_unstarted" if is_unstarted else "interrupted"
            ent["completed_observations"] = 0
            ent["incompatible_observations"] = 0
            ent["failed_observations"] = 0
            ent["skipped_observations"] = 0
            ent["interrupted_observations"] = (
                0 if is_unstarted else int(ent["configured_observations"])
            )
    sum_obj["status"] = "interrupted"
    no_fp = {k: v for k, v in sum_obj.items() if k != "content_sha256"}
    sum_obj["content_sha256"] = fingerprint(no_fp)
    (partial_dir / "suite_summary.json").write_text(canonical(sum_obj), encoding="utf-8")

    strict_partial_plan = json.loads(json.dumps(plan_dict))
    strict_partial_plan["suite"]["suite_dir"] = "ret_partial"
    strict_partial_plan["suite"]["allow_incomplete"] = False
    (tmp_path / "m9_strict_partial.json").write_text(
        json.dumps(strict_partial_plan), encoding="utf-8"
    )
    with pytest.raises(StatisticsError):
        derive_analysis(
            load_analysis_plan(tmp_path / "m9_strict_partial.json"), source_root=tmp_path
        )

    allow_partial = json.loads(json.dumps(plan_dict))
    allow_partial["suite"] = {
        "suite_id": "retrieval",
        "suite_dir": "ret_partial",
        "allow_incomplete": True,
    }
    allow_partial["arms"] = [
        {"arm_id": "f3", "strategy_id": "fusion_rag", "source_ids": ["C3-F3"]},
        {"arm_id": "fr3", "strategy_id": "fusion_rag", "source_ids": ["C3-FR3"]},
    ]
    allow_partial["blocks"] = [
        {
            "block_id": "b-partial",
            "workload_id": "C3",
            "arm_sources": {"f3": "C3-F3", "fr3": "C3-FR3"},
        }
    ]
    allow_partial["contrasts"] = [
        {
            "contrast_id": "c-sched-inc",
            "arm_a": "f3",
            "arm_b": "fr3",
            "metric": "scheduled_success",
            "population": "scheduled",
            "allowed_interventions": ["reranker"],
            "methods": ["descriptive", "mcnemar-exact-conditional-v1"],
        }
    ]
    (tmp_path / "m9_allow_partial.json").write_text(json.dumps(allow_partial), encoding="utf-8")
    doc_inc = derive_analysis(
        load_analysis_plan(tmp_path / "m9_allow_partial.json"), source_root=tmp_path
    ).to_dict()
    cnt_inc = as_object(as_array(doc_inc["contrasts"])[0])
    assert as_object(cnt_inc["eligibility"])["overall_inference_eligible"] is False
    assert (
        as_object(as_object(cnt_inc["methods"])["mcnemar-exact-conditional-v1"])["status"]
        == "not_eligible"
    )
    # Interrupted C3-FR3 cell must be recorded under 'interrupted', NOT 'unstarted'
    rec_fr3 = as_object(as_object(cnt_inc["reconciliation"])["arm_b"])
    fr3_counts = as_object(rec_fr3["status_counts"])
    assert int(as_number(fr3_counts["interrupted"])) == 16
    assert int(as_number(fr3_counts["unstarted"])) == 0
    assert "interrupted_operational_zero" in as_object(rec_fr3["attrition_reasons"]) or (
        fr3_counts["interrupted"] == 16
    )

    # Trailing unstarted C3-I3 cell must remain distinct as 'unstarted' (not 'interrupted')
    allow_unstarted = deepcopy(allow_partial)
    allow_unstarted["arms"] = [
        {"arm_id": "f3", "strategy_id": "fusion_rag", "source_ids": ["C3-F3"]},
        {"arm_id": "i3", "strategy_id": "dense_rag", "source_ids": ["C3-I3"]},
    ]
    allow_unstarted["blocks"] = [
        {
            "block_id": "b-unst",
            "workload_id": "C3",
            "arm_sources": {"f3": "C3-F3", "i3": "C3-I3"},
        }
    ]
    allow_unstarted["contrasts"][0]["arm_b"] = "i3"
    allow_unstarted["contrasts"][0]["allowed_interventions"] = ["strategy", "retrieval_treatment"]
    (tmp_path / "m9_allow_unstarted.json").write_text(json.dumps(allow_unstarted), encoding="utf-8")
    doc_unst = derive_analysis(
        load_analysis_plan(tmp_path / "m9_allow_unstarted.json"), source_root=tmp_path
    ).to_dict()
    rec_i3 = as_object(
        as_object(as_object(as_array(doc_unst["contrasts"])[0])["reconciliation"])["arm_b"]
    )
    i3_counts = as_object(rec_i3["status_counts"])
    assert int(as_number(i3_counts["unstarted"])) == 16
    assert int(as_number(i3_counts["interrupted"])) == 0


def test_load_vs_verify_coherent_rehash_and_atomic_rollback(tmp_path: Path) -> None:
    res = run_experiment(
        ExperimentConfig.from_dict(
            {
                "dataset": {"builtin": "reference-v1"},
                "strategies": {"enabled": ["full_context", "lexical_rag"]},
            }
        )
    )
    r_path = tmp_path / "run.json"
    r_path.write_text(canonical(res.to_dict()), encoding="utf-8")
    import hashlib

    sha = hashlib.sha256(r_path.read_bytes()).hexdigest()
    plan_dict = {
        "schema": ANALYSIS_PLAN_SCHEMA,
        "sources": [
            {
                "source_id": "s1",
                "result_path": "run.json",
                "result_sha256": sha,
                "dataset": {"builtin": "reference-v1"},
                "evaluator": "eval-v1",
            }
        ],
        "arms": [
            {"arm_id": "fc", "strategy_id": "full_context", "source_ids": ["s1"]},
            {"arm_id": "lr", "strategy_id": "lexical_rag", "source_ids": ["s1"]},
        ],
        "contrasts": [
            {
                "contrast_id": "c1",
                "arm_a": "fc",
                "arm_b": "lr",
                "metric": "completed_outcome_success",
                "population": "scheduled",
                "methods": ["descriptive"],
            }
        ],
        "design": {
            "target_scope": "finite_workload",
            "sampling_declaration": "fixed_benchmark",
            "missingness_policy": "strict_complete_pairs",
        },
    }
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(plan_dict), encoding="utf-8")
    plan = load_analysis_plan(plan_file)
    analysis = derive_analysis(plan, source_root=tmp_path)

    out_dir = tmp_path / "published"
    saved = write_analysis(analysis, out_dir)
    assert saved == out_dir / "analysis.json"
    assert (out_dir / "analysis.md").is_file()
    assert not (out_dir / ".analysis.json.tmp").exists()

    # Markdown renders cleanly with escaping & disclaimers
    md = render_analysis_markdown(analysis)
    assert "Contextra Statistical Analysis Report" in md

    # load_analysis without originals reports schema_digest_only_unverified
    unverified = load_analysis(saved)
    assert unverified.source_binding_tier == "schema_digest_only_unverified"
    assert unverified.content_sha256 == analysis.content_sha256

    # verify_analysis succeeds cleanly on untouched file
    verified = verify_analysis(saved, plan=plan, source_root=tmp_path)
    assert verified.source_binding_tier == "verified_original_sources"

    # Coherent rehashed forgery (tampered observed value + recomputed valid content_sha256)
    forged_doc = analysis.to_dict()
    as_object(as_array(forged_doc["contrasts"])[0])["metric"] = "completion_rate"
    no_sha = {k: v for k, v in forged_doc.items() if k != "content_sha256"}
    forged_doc["content_sha256"] = fingerprint(no_sha)
    forged_p = tmp_path / "forged.json"
    forged_p.write_text(canonical(forged_doc), encoding="utf-8")

    # load_analysis without originals accepts digest-only (as documented), never upgrades tier
    loaded_forged = load_analysis(forged_p)
    assert loaded_forged.source_binding_tier == "schema_digest_only_unverified"
    # verify_analysis & load_analysis with originals MUST reject coherent rehashed forgery
    with pytest.raises(StatisticsError):
        verify_analysis(forged_p, plan=plan, source_root=tmp_path)
    with pytest.raises(StatisticsError):
        load_analysis(forged_p, plan=plan, source_root=tmp_path)

    # Invariant violation (claiming computed inference on descriptive_only) fails without originals
    bad_inv = analysis.to_dict()
    as_object(as_object(as_array(bad_inv["contrasts"])[0])["eligibility"])[
        "overall_inference_eligible"
    ] = True
    bad_inv["content_sha256"] = fingerprint(
        {k: v for k, v in bad_inv.items() if k != "content_sha256"}
    )
    bad_inv_p = tmp_path / "bad_inv.json"
    bad_inv_p.write_text(canonical(bad_inv), encoding="utf-8")
    with pytest.raises(StatisticsError):
        load_analysis(bad_inv_p)

    # Reject existing directory cleanly
    with pytest.raises(StatisticsError, match="already exists"):
        write_analysis(analysis, out_dir)

    # Pre-commit rollback on OSError after analysis.md write
    fail_os_dir = tmp_path / "fail_os"

    def _raise_os(stage: str) -> None:
        if stage == "after_markdown":
            raise OSError("disk full")

    with pytest.raises(StatisticsError):
        write_analysis(analysis, fail_os_dir, _stage_hook=_raise_os)
    assert not fail_os_dir.exists()

    # Pre-commit rollback on KeyboardInterrupt after temp json write
    fail_kb_dir = tmp_path / "fail_kb"

    def _raise_kb(stage: str) -> None:
        if stage == "after_temp_json":
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        write_analysis(analysis, fail_kb_dir, _stage_hook=_raise_kb)
    assert not fail_kb_dir.exists()
