"""Unit tests for Feature 013 plan validation, invariants, bounds, and API surface."""

from __future__ import annotations

import hashlib
import json
import tomllib
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

import contextra
from contextra.jsonio import Json, StatisticsError, canonical, fingerprint
from contextra.statistical_methods import MAX_RESAMPLES, MIN_RESAMPLES
from contextra.statistical_model import (
    ANALYSIS_PLAN_SCHEMA,
    MAX_ARMS,
    MAX_CONTRASTS,
    MAX_HYPOTHESES,
    MAX_NORMALIZED_ROWS,
    MAX_PLAN_BYTES,
    MAX_SOURCES,
    MAX_STAT_JSON_DEPTH,
    STATISTICAL_ANALYSIS_SCHEMA,
    parse_analysis_plan,
    validate_statistical_analysis_payload,
)
from contextra.statistics import (
    AnalysisPlan,
    StatisticalAnalysis,
    derive_analysis,
    load_analysis,
    load_analysis_plan,
    verify_analysis,
)

_DUMMY_SHA = "0" * 64


def _base_plan() -> dict[str, Any]:
    return {
        "schema": ANALYSIS_PLAN_SCHEMA,
        "sources": [
            {
                "source_id": "src-main",
                "result_path": "result.json",
                "result_sha256": _DUMMY_SHA,
                "dataset": {"builtin": "reference-v1"},
                "evaluator": "eval-v1",
            }
        ],
        "arms": [
            {
                "arm_id": "fc",
                "strategy_id": "full_context",
                "source_ids": ["src-main"],
            },
            {
                "arm_id": "lrag",
                "strategy_id": "lexical_rag",
                "source_ids": ["src-main"],
            },
        ],
        "contrasts": [
            {
                "contrast_id": "c-main",
                "arm_a": "fc",
                "arm_b": "lrag",
                "metric": "completed_outcome_success",
                "population": "scheduled",
                "methods": ["descriptive", "mcnemar-exact-conditional-v1"],
            }
        ],
        "design": {
            "target_scope": "finite_workload",
            "sampling_declaration": "fixed_benchmark",
            "missingness_policy": "strict_complete_pairs",
        },
    }


def test_zero_mandatory_runtime_dependencies_and_public_exports() -> None:
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    deps = data["project"].get("dependencies", [])
    assert deps == []

    for sym in (
        "AnalysisPlan",
        "StatisticalAnalysis",
        "StatisticsError",
        "derive_analysis",
        "load_analysis",
        "load_analysis_plan",
        "render_analysis_markdown",
        "verify_analysis",
        "write_analysis",
    ):
        assert sym in contextra.__all__
        assert hasattr(contextra, sym)


def test_constructors_blocked_and_plan_roundtrip_immutable(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        AnalysisPlan(parsed=None, canonical_json="{}")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        StatisticalAnalysis(canonical_json="{}", content_sha256=_DUMMY_SHA, source_binding_tier="x")

    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(_base_plan()), encoding="utf-8")
    plan = load_analysis_plan(plan_path)
    assert plan.schema == ANALYSIS_PLAN_SCHEMA
    assert len(plan.plan_semantic_digest) == 64

    d1 = plan.to_dict()
    d1["schema"] = "tampered"
    assert plan.to_dict()["schema"] == ANALYSIS_PLAN_SCHEMA

    with pytest.raises(StatisticsError):
        derive_analysis("not-a-plan", source_root=tmp_path)  # type: ignore[arg-type]
    with pytest.raises(StatisticsError):
        verify_analysis(tmp_path / "missing.json", plan=plan, source_root=tmp_path)
    with pytest.raises(StatisticsError):
        load_analysis(tmp_path / "missing.json", plan=plan, source_root=None)
    with pytest.raises(StatisticsError):
        load_analysis(tmp_path / "missing.json", plan=None, source_root=tmp_path)


def test_load_analysis_plan_rejects_duplicate_keys_nonfinite_and_oversize(tmp_path: Path) -> None:
    p = tmp_path / "dup.json"
    p.write_text('{"schema": "a", "schema": "b"}', encoding="utf-8")
    with pytest.raises(StatisticsError):
        load_analysis_plan(p)

    nan_p = tmp_path / "nan.json"
    raw = _base_plan()
    raw["resampling"] = {"confidence": 0.95, "iterations": 1000, "seed": 0}
    text = json.dumps(raw).replace("0.95", "NaN")
    nan_p.write_text(text, encoding="utf-8")
    with pytest.raises(StatisticsError):
        load_analysis_plan(nan_p)

    inf_p = tmp_path / "inf.json"
    inf_p.write_text(json.dumps(raw).replace("0.95", "Infinity"), encoding="utf-8")
    with pytest.raises(StatisticsError):
        load_analysis_plan(inf_p)

    big_p = tmp_path / "big.json"
    big_p.write_bytes(b"{" + b" " * MAX_PLAN_BYTES + b"}")
    with pytest.raises(StatisticsError):
        load_analysis_plan(big_p)

    deep_p = tmp_path / "deep.json"
    nested: Any = "leaf"
    for _ in range(MAX_STAT_JSON_DEPTH + 3):
        nested = [nested]
    deep_p.write_text(json.dumps(nested), encoding="utf-8")
    with pytest.raises(StatisticsError):
        load_analysis_plan(deep_p)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d.update({"schema": STATISTICAL_ANALYSIS_SCHEMA}),
        lambda d: d.update({"unexpected_top_key": 1}),
        lambda d: d.pop("sources"),
        lambda d: d.update(
            {
                "suite": {
                    "suite_id": "retrieval",
                    "suite_dir": "suite_out",
                }
            }
        ),
        lambda d: d["sources"][0].update({"result_path": "../escape.json"}),
        lambda d: d["sources"][0].update({"result_path": "/abs/path.json"}),
        lambda d: d["sources"][0].update({"result_sha256": "xyz"}),
        lambda d: d["sources"][0].update({"unexecuted": True}),
        lambda d: d["sources"][0].update({"unexecuted": "true"}),
        lambda d: d["sources"][0].update({"evaluator": "eval-v2"}),
        lambda d: d["sources"][0].update({"economics_path": "ec.json"}),
        lambda d: d["arms"][0].update({"effective_route": "lexical_rag"}),
        lambda d: d["contrasts"][0].update({"arm_b": "fc"}),
        lambda d: d["contrasts"][0].update({"metric": "invented_metric"}),
        lambda d: d["contrasts"][0].update({"population": "invalid_pop"}),
        lambda d: d["contrasts"][0].update({"methods": []}),
        lambda d: d["contrasts"][0].update({"methods": ["descriptive", "descriptive"]}),
        lambda d: d["contrasts"][0].update({"unit_policy": "bad_policy"}),
        lambda d: d.update({"resampling": {"seed": True}}),
        lambda d: d.update({"resampling": {"seed": -1}}),
        lambda d: d.update({"resampling": {"iterations": MIN_RESAMPLES - 1}}),
        lambda d: d.update({"resampling": {"iterations": MAX_RESAMPLES + 1}}),
        lambda d: d.update({"resampling": {"confidence": 0.5}}),
        lambda d: d.update({"resampling": {"confidence": True}}),
        lambda d: d.update(
            {
                "families": [
                    {
                        "family_id": "f1",
                        "claim_mode": "predeclared",
                        "hypotheses": [
                            {
                                "hypothesis_id": "h1",
                                "contrast_id": "c-main",
                                "method_id": "mcnemar-exact-conditional-v1",
                            }
                        ],
                    }
                ]
            }
        ),
        lambda d: d["design"].update({"unit_mapping_provenance": "declared_cluster_map"}),
    ],
)
def test_plan_validation_rejects_all_invalid_mutations(mutator: Any) -> None:
    raw = _base_plan()
    mutator(raw)
    with pytest.raises(StatisticsError):
        parse_analysis_plan(raw)


def test_plan_bounds_enforced_for_sources_contrasts_and_hypotheses() -> None:
    raw = _base_plan()
    raw["sources"] = [
        {
            "source_id": f"s-{i}",
            "unexecuted": True,
            "dataset": {"builtin": "reference-v1"},
            "evaluator": "eval-v1",
        }
        for i in range(MAX_SOURCES + 1)
    ]
    with pytest.raises(StatisticsError):
        parse_analysis_plan(raw)

    raw2 = _base_plan()
    raw2["contrasts"] = [
        {
            "contrast_id": f"c-{i}",
            "arm_a": "fc",
            "arm_b": "lrag",
            "metric": "completed_outcome_success",
            "population": "scheduled",
            "methods": ["descriptive"],
        }
        for i in range(MAX_CONTRASTS + 1)
    ]
    with pytest.raises(StatisticsError):
        parse_analysis_plan(raw2)

    raw3 = _base_plan()
    raw3["families"] = [
        {
            "family_id": "f-big",
            "claim_mode": "exploratory",
            "hypotheses": [
                {
                    "hypothesis_id": f"h-{i}",
                    "contrast_id": "c-main",
                    "method_id": "mcnemar-exact-conditional-v1",
                }
                for i in range(MAX_HYPOTHESES + 1)
            ],
        }
    ]
    with pytest.raises(StatisticsError):
        parse_analysis_plan(raw3)


def test_parse_valid_unexecuted_and_predeclared_plan() -> None:
    raw: dict[str, Json] = {
        "schema": ANALYSIS_PLAN_SCHEMA,
        "sources": [
            {
                "source_id": "s-unexec",
                "unexecuted": True,
                "dataset": {"builtin": "reference-v1"},
                "evaluator": "eval-v2",
                "reference_profile": {"builtin": "reference-v1"},
            }
        ],
        "arms": [
            {"arm_id": "a", "strategy_id": "full_context", "source_ids": ["s-unexec"]},
            {"arm_id": "b", "strategy_id": "lexical_rag", "source_ids": ["s-unexec"]},
        ],
        "contrasts": [
            {
                "contrast_id": "c1",
                "arm_a": "a",
                "arm_b": "b",
                "metric": "component_coverage",
                "population": "applicable",
                "methods": ["descriptive", "paired-sign-flip-mean-v1"],
            }
        ],
        "design": {
            "target_scope": "finite_workload",
            "sampling_declaration": "fixed_benchmark",
            "missingness_policy": "strict_complete_pairs",
        },
        "families": [
            {
                "family_id": "f-pre",
                "claim_mode": "predeclared",
                "alpha": 0.05,
                "predeclaration_evidence": {
                    "protocol_digest": _DUMMY_SHA,
                    "declaration_note": "user_declared_pre_outcome",
                },
                "hypotheses": [
                    {
                        "hypothesis_id": "h1",
                        "contrast_id": "c1",
                        "method_id": "paired-sign-flip-mean-v1",
                    }
                ],
            }
        ],
    }
    parsed = parse_analysis_plan(raw)
    assert parsed.families[0].claim_mode == "predeclared"
    assert len(parsed.semantic_digest) == 64


def test_ir013_01_standalone_closed_nested_schema_and_invariants_rejected(tmp_path: Path) -> None:
    from contextra import ExperimentConfig, run_experiment

    res = run_experiment(
        ExperimentConfig.from_dict(
            {
                "dataset": {"builtin": "reference-v1"},
                "strategies": {"enabled": ["full_context", "lexical_rag"]},
            }
        )
    )
    r_path = tmp_path / "result.json"
    r_raw = canonical(res.to_dict()).encode("utf-8")
    r_path.write_bytes(r_raw)
    import hashlib

    r_sha = hashlib.sha256(r_raw).hexdigest()
    plan_dict = _base_plan()
    plan_dict["sources"][0]["result_sha256"] = r_sha
    plan_dict["contrasts"][0]["methods"] = [
        "descriptive",
        "mcnemar-exact-conditional-v1",
        "paired-unit-percentile-v1",
    ]
    plan_dict["contrasts"][0]["practical_threshold"] = 0.05
    plan_dict["families"] = [
        {
            "family_id": "f-v",
            "claim_mode": "exploratory",
            "hypotheses": [
                {
                    "hypothesis_id": "h-v1",
                    "contrast_id": "c-main",
                    "method_id": "mcnemar-exact-conditional-v1",
                }
            ],
        }
    ]
    plan_dict["pareto"] = [
        {
            "pareto_id": "p-v",
            "arm_ids": ["fc", "lrag"],
            "objectives": [{"metric": "completed_outcome_success", "direction": "maximize"}],
        }
    ]
    plan_dict["economics"] = {
        "break_even_pairs": [{"pair_id": "be-v", "arm_a": "fc", "arm_b": "lrag", "horizons": [10]}]
    }
    p_path = tmp_path / "plan.json"
    p_path.write_text(json.dumps(plan_dict), encoding="utf-8")
    analysis = derive_analysis(load_analysis_plan(p_path), source_root=tmp_path)
    base_doc = analysis.to_dict()

    def _mut_nested_unknown(d: dict[str, Any]) -> None:
        d["contrasts"][0]["unexpected_nested"] = 1

    def _mut_src_unknown(d: dict[str, Any]) -> None:
        d["source_binding"]["sources"][0]["raw_secret"] = "leak"

    def _mut_src_unexec_alias(d: dict[str, Any]) -> None:
        d["source_binding"]["sources"][0]["unexecuted"] = True

    def _mut_negative_slots(d: dict[str, Any]) -> None:
        d["contrasts"][0]["reconciliation"]["arm_a"]["scheduled_slots"] = -1

    def _mut_status_sum(d: dict[str, Any]) -> None:
        d["contrasts"][0]["reconciliation"]["arm_a"]["status_counts"]["completed"] += 1

    def _mut_attrition_sum(d: dict[str, Any]) -> None:
        d["contrasts"][0]["reconciliation"]["arm_a"]["attrition_reasons"]["bogus"] = 2

    def _mut_bs_bounds(d: dict[str, Any]) -> None:
        d["contrasts"][0]["binary_sensitivity_bounds"]["arm_a_upper"] = 1.5

    def _mut_incompat_delta(d: dict[str, Any]) -> None:
        d["contrasts"][0]["comparability_manifest"]["comparable_for_inference"] = False
        d["contrasts"][0]["comparability_manifest"]["blockers"] = ["incompatible_ranking_cutoffs"]
        d["contrasts"][0]["eligibility"]["technical_eligible"] = False
        d["contrasts"][0]["eligibility"]["overall_inference_eligible"] = False
        d["contrasts"][0]["eligibility"]["reasons"] = ["incompatible_ranking_cutoffs"]

    def _mut_warrant_claim(d: dict[str, Any]) -> None:
        d["design_assessment"]["scientific_warrant"] = "conditional_inference"

    def _mut_resampling_conf(d: dict[str, Any]) -> None:
        d["resampling"]["confidence"] = 0.5

    def _mut_methods_ver(d: dict[str, Any]) -> None:
        d["methods"]["rng"] = "wrong-rng"

    def _mut_family_planned(d: dict[str, Any]) -> None:
        d["families"][0]["planned_m"] = 99

    def _mut_family_p(d: dict[str, Any]) -> None:
        d["families"][0]["hypotheses"][0]["raw_p"] = 0.1

    def _mut_breakeven_status(d: dict[str, Any]) -> None:
        d["break_even"][0]["status"] = "bogus"

    def _mut_pareto_dir(d: dict[str, Any]) -> None:
        d["pareto"][0]["objectives"]["completed_outcome_success"] = "minimize"

    def _mut_pareto_frontier(d: dict[str, Any]) -> None:
        d["pareto"][0]["nondominated_frontier"] = ["bogus-arm"]

    def _mut_lim_empty(d: dict[str, Any]) -> None:
        d["limitations"][0]["text"] = ""

    def _mut_dist_n(d: dict[str, Any]) -> None:
        d["contrasts"][0]["marginal_arm_a"]["n"] = 999

    for mutator in (
        _mut_nested_unknown,
        _mut_src_unknown,
        _mut_src_unexec_alias,
        _mut_negative_slots,
        _mut_status_sum,
        _mut_attrition_sum,
        _mut_bs_bounds,
        _mut_incompat_delta,
        _mut_warrant_claim,
        _mut_resampling_conf,
        _mut_methods_ver,
        _mut_family_planned,
        _mut_family_p,
        _mut_breakeven_status,
        _mut_pareto_dir,
        _mut_pareto_frontier,
        _mut_lim_empty,
        _mut_dist_n,
    ):
        forged: dict[str, Any] = json.loads(json.dumps(base_doc))
        mutator(forged)
        forged["content_sha256"] = fingerprint(
            {k: v for k, v in forged.items() if k != "content_sha256"}
        )
        out_p = tmp_path / "forged.json"
        out_p.write_text(canonical(forged), encoding="utf-8")
        with pytest.raises(StatisticsError):
            load_analysis(out_p)


def test_ir013_03_07_09_plan_structural_and_semantic_guards() -> None:
    # IR-013-03: declared arm source omitted from explicit blocks
    missing_blk = _base_plan()
    missing_blk["sources"].append(
        {
            "source_id": "src-extra",
            "unexecuted": True,
            "dataset": {"builtin": "reference-v1"},
            "evaluator": "eval-v1",
        }
    )
    missing_blk["arms"][0]["source_ids"].append("src-extra")
    missing_blk["blocks"] = [
        {
            "block_id": "b1",
            "workload_id": "reference-v1",
            "arm_sources": {"fc": "src-main", "lrag": "src-main"},
        }
    ]
    with pytest.raises(StatisticsError, match="missing from explicit block"):
        parse_analysis_plan(missing_blk)

    # IR-013-07: reversed Pareto objective direction rejected at plan parse
    rev_pareto = _base_plan()
    rev_pareto["pareto"] = [
        {
            "pareto_id": "p-bad",
            "arm_ids": ["fc", "lrag"],
            "objectives": [{"metric": "completed_outcome_success", "direction": "minimize"}],
        }
    ]
    with pytest.raises(StatisticsError, match="conflicts with metric"):
        parse_analysis_plan(rev_pareto)

    # IR-013-09: contradictory 'none_declared' + dependence code rejected
    bad_dep = _base_plan()
    bad_dep["design"]["known_dependence"] = ["none_declared", "shared_templates"]
    with pytest.raises(StatisticsError, match="none_declared"):
        parse_analysis_plan(bad_dep)

    # Inner missing field must raise StatisticsError cleanly (not ValueError)
    missing_policy = _base_plan()
    del missing_policy["design"]["missingness_policy"]
    with pytest.raises(StatisticsError, match="missing fields"):
        parse_analysis_plan(missing_policy)

    # IR-013-03: block omitting one contrasted arm without explicit None
    partial_blk = _base_plan()
    partial_blk["blocks"] = [
        {"block_id": "b1", "workload_id": "reference-v1", "arm_sources": {"fc": "src-main"}}
    ]
    with pytest.raises(StatisticsError, match="missing from explicit block"):
        parse_analysis_plan(partial_blk)


def test_ir013_01b_recursive_domain_alias_and_error_privacy(tmp_path: Path) -> None:
    from contextra import ExperimentConfig, run_experiment

    canary = "SYNTHETIC_PRIVATE_CANARY"
    res = run_experiment(
        ExperimentConfig.from_dict(
            {
                "dataset": {"builtin": "reference-v1"},
                "strategies": {"enabled": ["full_context", "lexical_rag"]},
            }
        )
    )
    r_path = tmp_path / "result.json"
    r_raw = canonical(res.to_dict()).encode("utf-8")
    r_path.write_bytes(r_raw)
    import hashlib

    r_sha = hashlib.sha256(r_raw).hexdigest()
    plan_dict = _base_plan()
    plan_dict["sources"][0]["result_sha256"] = r_sha
    plan_dict["contrasts"][0]["methods"] = [
        "descriptive",
        "mcnemar-exact-conditional-v1",
        "paired-unit-percentile-v1",
    ]
    plan_dict["families"] = [
        {
            "family_id": "f-v",
            "claim_mode": "exploratory",
            "hypotheses": [
                {
                    "hypothesis_id": "h-v1",
                    "contrast_id": "c-main",
                    "method_id": "mcnemar-exact-conditional-v1",
                }
            ],
        }
    ]
    plan_dict["pareto"] = [
        {
            "pareto_id": "p-v",
            "arm_ids": ["fc", "lrag"],
            "objectives": [{"metric": "completed_outcome_success", "direction": "maximize"}],
        }
    ]
    plan_dict["economics"] = {
        "break_even_pairs": [{"pair_id": "be-v", "arm_a": "fc", "arm_b": "lrag", "horizons": [10]}]
    }
    p_path = tmp_path / "plan.json"
    p_path.write_text(json.dumps(plan_dict), encoding="utf-8")
    plan = load_analysis_plan(p_path)
    base_doc = derive_analysis(plan, source_root=tmp_path).to_dict()

    def _m_cutoffs(d: dict[str, Any]) -> None:
        d["contrasts"][0]["comparability_manifest"]["ranking_cutoffs_a"] = {"raw_prompt": canary}

    def _m_cutoff_elem_type(d: dict[str, Any]) -> None:
        d["contrasts"][0]["comparability_manifest"]["ranking_cutoffs_a"] = [True]

    def _m_paired_mean(d: dict[str, Any]) -> None:
        d["contrasts"][0]["paired_effect"]["mean_a"] = {"raw_prompt": canary}

    def _m_paired_med(d: dict[str, Any]) -> None:
        d["contrasts"][0]["paired_effect"]["median_delta_b_minus_a"] = None

    def _m_design_ev(d: dict[str, Any]) -> None:
        d["design_assessment"]["design_evidence"] = {"raw_prompt": canary}

    def _m_warrant_reasons(d: dict[str, Any]) -> None:
        d["design_assessment"]["warrant_reasons"] = [canary]

    def _m_pair_cls(d: dict[str, Any]) -> None:
        d["contrasts"][0]["reconciliation"]["pair_classifications"]["a_only"] = 1_000_000

    def _m_pair_cls_exceeds_known(d: dict[str, Any]) -> None:
        rec = d["contrasts"][0]["reconciliation"]
        rec["pair_classifications"]["both_eligible"] = 1
        rec["pair_classifications"]["a_only"] = rec["arm_a"]["scheduled_slots"] - 1

    def _m_bin_risk(d: dict[str, Any]) -> None:
        d["contrasts"][0]["paired_effect"]["binary_table"]["risk_difference_b_minus_a"] = 42.0

    def _m_arm_alias(d: dict[str, Any]) -> None:
        d["contrasts"][0]["arm_a_alias"] = canary

    def _m_same_arm_aliases(d: dict[str, Any]) -> None:
        d["contrasts"][0]["arm_b_alias"] = d["contrasts"][0]["arm_a_alias"]

    def _m_src_alias(d: dict[str, Any]) -> None:
        d["source_binding"]["sources"][0]["source_alias"] = canary

    def _m_run_alias(d: dict[str, Any]) -> None:
        d["source_binding"]["sources"][0]["run_alias"] = canary

    def _m_ds_alias(d: dict[str, Any]) -> None:
        d["source_binding"]["sources"][0]["dataset_alias"] = canary

    def _m_family_alias(d: dict[str, Any]) -> None:
        d["families"][0]["family_alias"] = canary

    def _m_hyp_alias(d: dict[str, Any]) -> None:
        d["families"][0]["hypotheses"][0]["hypothesis_alias"] = canary

    def _m_be_alias(d: dict[str, Any]) -> None:
        d["break_even"][0]["pair_alias"] = canary

    def _m_pareto_alias(d: dict[str, Any]) -> None:
        d["pareto"][0]["pareto_alias"] = canary

    def _m_pareto_val_obj(d: dict[str, Any]) -> None:
        d["pareto"][0]["eligible_arms"][0]["values"]["completed_outcome_success"] = {
            "raw_prompt": canary
        }

    def _m_blockers_canary(d: dict[str, Any]) -> None:
        d["contrasts"][0]["comparability_manifest"]["blockers"] = [canary]

    def _m_dist_p95(d: dict[str, Any]) -> None:
        d["contrasts"][0]["marginal_arm_a"]["p95"] = {"raw_prompt": canary}

    for mutator in (
        _m_cutoffs,
        _m_cutoff_elem_type,
        _m_paired_mean,
        _m_paired_med,
        _m_design_ev,
        _m_warrant_reasons,
        _m_pair_cls,
        _m_pair_cls_exceeds_known,
        _m_bin_risk,
        _m_arm_alias,
        _m_same_arm_aliases,
        _m_src_alias,
        _m_run_alias,
        _m_ds_alias,
        _m_family_alias,
        _m_hyp_alias,
        _m_be_alias,
        _m_pareto_alias,
        _m_pareto_val_obj,
        _m_blockers_canary,
        _m_dist_p95,
    ):
        forged: dict[str, Any] = json.loads(json.dumps(base_doc))
        mutator(forged)
        forged["content_sha256"] = fingerprint(
            {k: v for k, v in forged.items() if k != "content_sha256"}
        )
        out_p = tmp_path / "forged_01b.json"
        out_p.write_text(canonical(forged), encoding="utf-8")
        with pytest.raises(StatisticsError) as exc_info:
            load_analysis(out_p)
        assert canary not in str(exc_info.value)

    # Standalone legitimate-shape edit passes load_analysis (unverified) but fails verify_analysis
    rehashed: dict[str, Any] = json.loads(json.dumps(base_doc))
    rehashed["resampling"]["seed"] = 999
    rehashed["content_sha256"] = fingerprint(
        {k: v for k, v in rehashed.items() if k != "content_sha256"}
    )
    reh_p = tmp_path / "rehashed_valid_shape.json"
    reh_p.write_text(canonical(rehashed), encoding="utf-8")
    loaded_unv = load_analysis(reh_p)
    assert loaded_unv.source_binding_tier == "schema_digest_only_unverified"
    with pytest.raises(StatisticsError):
        verify_analysis(reh_p, plan=plan, source_root=tmp_path)


def test_validate_payload_domain_invariants_and_sub_validators(tmp_path: Path) -> None:
    from contextra import (
        ExperimentConfig,
        derive_economics,
        load_dataset,
        load_pricing,
        run_experiment,
        write_economics,
    )
    from contextra.providers import (
        GenerationRequest,
        GenerationResponse,
        OfflineProvider,
    )

    # Build a 26-question controlled external dataset so MC permutation and bootstrap paths execute.
    ds_dir = tmp_path / "ext_ds"
    ds_dir.mkdir(parents=True, exist_ok=True)
    docs_lines: list[str] = []
    q_lines: list[str] = []
    ann_lines: list[str] = []
    for idx in range(26):
        doc_id = f"doc-{idx:03d}"
        pad = " pad" * (idx % 7)
        text = f"Archive record {idx}: key-val-{idx:03d} operational-ok.{pad}"
        docs_lines.append(json.dumps({"id": doc_id, "text": text}))
        qid = f"q-{idx:03d}"
        q_lines.append(json.dumps({"id": qid, "text": f"What is key in record {idx}?{pad}"}))
        ann_lines.append(
            json.dumps(
                {
                    "question_id": qid,
                    "answerable": True,
                    "category": "single_hop",
                    "expected_answers": [f"key-val-{idx:03d}"],
                    "evidence": [
                        {
                            "document_id": doc_id,
                            "passage_id": f"{doc_id}#1",
                            "quote": f"key-val-{idx:03d}",
                        }
                    ],
                }
            )
        )
    (ds_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "dataset_id": "external-val-fixture",
                "version": "1.0.0",
                "title": "External Fixture",
                "description": "Self-contained external dataset fixture.",
                "license": "Apache-2.0",
                "provenance": "Independent unit test fixture",
                "language": "en",
                "files": {
                    "documents": "documents.jsonl",
                    "questions": "questions.jsonl",
                    "annotations": "annotations.jsonl",
                },
            }
        ),
        encoding="utf-8",
    )
    (ds_dir / "documents.jsonl").write_text("\n".join(docs_lines) + "\n", encoding="utf-8")
    (ds_dir / "questions.jsonl").write_text("\n".join(q_lines) + "\n", encoding="utf-8")
    (ds_dir / "annotations.jsonl").write_text("\n".join(ann_lines) + "\n", encoding="utf-8")

    base_cfg = ExperimentConfig.from_dict({"dataset": {"path": str(ds_dir)}})
    prov_block: dict[str, Any] = {
        "authorize_injected_provider": True,
        "kind": "openai_compatible",
        "openai_compatible": {
            "base_url": "http://127.0.0.1:9999",
            "model": "gpt-test",
            "authorize_external_requests": True,
            "authorize_loopback_http": True,
        },
    }
    cfg_a = ExperimentConfig.from_dict(
        {
            "dataset": {"path": str(ds_dir)},
            "strategies": {"enabled": ["lexical_rag"]},
            "rag": {"top_k": 2},
            "provider": prov_block,
        }
    )
    cfg_b = ExperimentConfig.from_dict(
        {
            "dataset": {"path": str(ds_dir)},
            "strategies": {"enabled": ["lexical_rag"]},
            "rag": {"top_k": 4},
            "provider": prov_block,
        }
    )
    base_prov = OfflineProvider(base_cfg.provider_identity)
    calls_a = 0

    class _AltA:
        identity = cfg_a.provider_identity

        def generate(self, req: GenerationRequest) -> GenerationResponse:
            nonlocal calls_a
            calls_a += 1
            resp = base_prov.generate(req)
            if calls_a % 5 == 0:
                return GenerationResponse(
                    text="wrong-answer",
                    usage=resp.usage,
                    resolved_model=resp.resolved_model,
                )
            return resp

    class _AltB:
        identity = cfg_b.provider_identity

        def generate(self, req: GenerationRequest) -> GenerationResponse:
            return base_prov.generate(req)

    res_a = run_experiment(cfg_a, provider=_AltA())
    res_b = run_experiment(cfg_b, provider=_AltB())
    ra_path = tmp_path / "result_a.json"
    rb_path = tmp_path / "result_b.json"
    ra_raw = canonical(res_a.to_dict()).encode("utf-8")
    rb_raw = canonical(res_b.to_dict()).encode("utf-8")
    ra_path.write_bytes(ra_raw)
    rb_path.write_bytes(rb_raw)
    ra_sha = hashlib.sha256(ra_raw).hexdigest()
    rb_sha = hashlib.sha256(rb_raw).hexdigest()

    pricing_p = tmp_path / "pricing.json"
    pricing_p.write_text(
        json.dumps(
            {
                "schema": "contextra.pricing/1",
                "pricing_id": "unit-val-pricing",
                "version": "1.0.0",
                "currency": "USD",
                "basis_kind": "uniform_hypothetical",
                "basis_description": "Unit validation pricing",
                "excluded_categories": [
                    "corpus_embeddings",
                    "declared_infrastructure",
                    "fixed_preparation",
                    "query_embeddings",
                ],
                "excluded_triggers": [],
                "token_rates": {
                    "generation_input": {
                        "unit": "per_million_tokens",
                        "state": "known",
                        "rate": "2",
                    },
                    "generation_output": {
                        "unit": "per_million_tokens",
                        "state": "known",
                        "rate": "6",
                    },
                },
                "fixed_charges": [],
            }
        ),
        encoding="utf-8",
    )
    pricing_sha = hashlib.sha256(pricing_p.read_bytes()).hexdigest()
    ds_loaded = load_dataset(ds_dir)
    pr_loaded = load_pricing(pricing_p)
    ec_a = derive_economics(ra_path, dataset=ds_loaded, pricing=pr_loaded, evaluator="eval-v1")
    ec_b = derive_economics(rb_path, dataset=ds_loaded, pricing=pr_loaded, evaluator="eval-v1")
    write_economics(ec_a, tmp_path / "ec_a")
    write_economics(ec_b, tmp_path / "ec_b")
    eca_sha = hashlib.sha256((tmp_path / "ec_a/economics.json").read_bytes()).hexdigest()
    ecb_sha = hashlib.sha256((tmp_path / "ec_b/economics.json").read_bytes()).hexdigest()

    plan_mc: dict[str, Any] = {
        "schema": ANALYSIS_PLAN_SCHEMA,
        "sources": [
            {
                "source_id": "src-a",
                "result_path": "result_a.json",
                "result_sha256": ra_sha,
                "dataset": {"path": "ext_ds"},
                "evaluator": "eval-v1",
                "pricing_path": "pricing.json",
                "pricing_sha256": pricing_sha,
                "economics_path": "ec_a/economics.json",
                "economics_sha256": eca_sha,
            },
            {
                "source_id": "src-b",
                "result_path": "result_b.json",
                "result_sha256": rb_sha,
                "dataset": {"path": "ext_ds"},
                "evaluator": "eval-v1",
                "pricing_path": "pricing.json",
                "pricing_sha256": pricing_sha,
                "economics_path": "ec_b/economics.json",
                "economics_sha256": ecb_sha,
            },
        ],
        "arms": [
            {"arm_id": "fc", "strategy_id": "lexical_rag", "source_ids": ["src-a"]},
            {"arm_id": "lrag", "strategy_id": "lexical_rag", "source_ids": ["src-b"]},
        ],
        "blocks": [
            {
                "block_id": "b-main",
                "workload_id": "ext_ds",
                "arm_sources": {"fc": "src-a", "lrag": "src-b"},
            }
        ],
        "contrasts": [
            {
                "contrast_id": "c-bin",
                "arm_a": "fc",
                "arm_b": "lrag",
                "metric": "completed_outcome_success",
                "population": "applicable",
                "allowed_interventions": ["top_k"],
                "practical_threshold": 0.05,
                "methods": [
                    "descriptive",
                    "mcnemar-exact-conditional-v1",
                    "paired-sign-flip-mean-v1",
                    "paired-unit-percentile-v1",
                ],
            },
            {
                "contrast_id": "c-tok",
                "arm_a": "fc",
                "arm_b": "lrag",
                "metric": "tokens_prompt",
                "population": "applicable",
                "allowed_interventions": ["top_k"],
                "include_dz": True,
                "methods": [
                    "descriptive",
                    "paired-sign-flip-mean-v1",
                    "paired-unit-percentile-v1",
                ],
            },
            {
                "contrast_id": "c-cps",
                "arm_a": "fc",
                "arm_b": "lrag",
                "metric": "cost_per_success",
                "population": "scheduled",
                "allowed_interventions": ["top_k"],
                "methods": ["descriptive"],
            },
            {
                "contrast_id": "c-sched",
                "arm_a": "fc",
                "arm_b": "lrag",
                "metric": "scheduled_success",
                "population": "scheduled",
                "allowed_interventions": ["top_k"],
                "methods": ["descriptive"],
            },
        ],
        "families": [
            {
                "family_id": "f-pre",
                "claim_mode": "predeclared",
                "predeclaration_evidence": {
                    "protocol_digest": "a" * 64,
                    "declaration_note": "user_declared_pre_outcome",
                },
                "hypotheses": [
                    {
                        "hypothesis_id": "h-mc",
                        "contrast_id": "c-bin",
                        "method_id": "mcnemar-exact-conditional-v1",
                    },
                    {
                        "hypothesis_id": "h-tok",
                        "contrast_id": "c-tok",
                        "method_id": "paired-sign-flip-mean-v1",
                    },
                ],
            }
        ],
        "pareto": [
            {
                "pareto_id": "p-main",
                "arm_ids": ["fc", "lrag"],
                "objectives": [
                    {"metric": "completed_outcome_success", "direction": "maximize"},
                    {"metric": "observation_cost", "direction": "minimize"},
                ],
            }
        ],
        "economics": {
            "break_even_pairs": [
                {
                    "pair_id": "be-main",
                    "arm_a": "fc",
                    "arm_b": "lrag",
                    "horizons": [5, 50],
                    "stationary_marginal_assumed": True,
                    "quality_metric": "completed_outcome_success",
                    "quality_floor": 0.5,
                }
            ]
        },
        "design": {
            "target_scope": "conditional_inference",
            "sampling_declaration": "independent_unit_sampling",
            "missingness_policy": "strict_complete_pairs",
            "exchangeability_justified": True,
            "interference_absent": True,
            "design_evidence": ["declared_external_protocol"],
        },
    }
    plan_p = tmp_path / "plan_mc.json"
    plan_p.write_text(json.dumps(plan_mc), encoding="utf-8")
    base_doc = derive_analysis(load_analysis_plan(plan_p), source_root=tmp_path).to_dict()
    validate_statistical_analysis_payload(deepcopy(base_doc))

    def _rehash(d: dict[str, Any]) -> dict[str, Any]:
        d["content_sha256"] = fingerprint({k: v for k, v in d.items() if k != "content_sha256"})
        return d

    def _assert_bad(mutator: Any) -> None:
        forged: dict[str, Any] = deepcopy(base_doc)
        mutator(forged)
        with pytest.raises(StatisticsError):
            validate_statistical_analysis_payload(_rehash(forged))

    # Top-level schema, digest, methods, source_binding invariants
    with pytest.raises(StatisticsError):
        bad_dig = deepcopy(base_doc)
        bad_dig["content_sha256"] = "b" * 64
        validate_statistical_analysis_payload(bad_dig)

    _assert_bad(lambda d: d.__setitem__("schema", "contextra.statistical-analysis/99"))
    _assert_bad(lambda d: d["methods"].__setitem__("bootstrap", "bogus"))
    _assert_bad(lambda d: d["source_binding"].__setitem__("tier", "schema_digest_only_unverified"))
    _assert_bad(lambda d: d["source_binding"].__setitem__("source_count", 99))
    _assert_bad(lambda d: d["source_binding"]["sources"][0].__setitem__("question_count", 0))
    _assert_bad(lambda d: d["source_binding"]["sources"][0].__setitem__("dataset_kind", "bogus"))
    _assert_bad(lambda d: d["source_binding"]["sources"][0].__setitem__("review_status", "bogus"))
    _assert_bad(
        lambda d: d["source_binding"]["sources"][0].update(
            {"evaluator": "eval-v2", "profile_fingerprint": None}
        )
    )
    _assert_bad(
        lambda d: d["source_binding"]["sources"][0].__setitem__("profile_fingerprint", "bad")
    )
    _assert_bad(
        lambda d: d["source_binding"]["sources"][0].__setitem__("code_profile_fingerprint", "bad")
    )
    _assert_bad(lambda d: d["source_binding"]["sources"][0].__setitem__("result_schema", "bogus"))
    _assert_bad(
        lambda d: d["source_binding"]["sources"][0].__setitem__(
            "deterministic_content_sha256", "bad"
        )
    )
    _assert_bad(lambda d: d["source_binding"]["sources"][0].__setitem__("execution_mode", None))
    _assert_bad(
        lambda d: (
            d["source_binding"]["sources"].append(deepcopy(d["source_binding"]["sources"][0]))
            or d["source_binding"].__setitem__("source_count", len(d["source_binding"]["sources"]))
        )
    )
    _assert_bad(
        lambda d: d["source_binding"]["sources"][0].update(
            {"unexecuted": True, "run_alias": "run-001"}
        )
    )
    _assert_bad(lambda d: d["source_binding"]["sources"][0].__setitem__("strategies", []))
    _assert_bad(
        lambda d: d["source_binding"]["sources"][0].__setitem__(
            "scenario_provenance",
            {
                "scenario_id": "s1",
                "scenario_version": "1.0.0",
                "definition_fingerprint": "a" * 64,
                "instance_fingerprint": "a" * 64,
                "content_sha256": "a" * 64,
                "dataset_fingerprint": "f" * 64,
                "question_set_fingerprint": "a" * 64,
            },
        )
    )

    # Design assessment, resampling, limitations, duplicate contrasts
    _assert_bad(lambda d: d["design_assessment"].__setitem__("target_scope", "bogus"))
    _assert_bad(
        lambda d: d["design_assessment"].__setitem__(
            "known_dependence", ["none_declared", "crossed_corpus_run"]
        )
    )
    _assert_bad(
        lambda d: d["design_assessment"].update(
            {"unit_mapping_provenance": "declared_cluster_map", "cluster_map_sha256": None}
        )
    )
    _assert_bad(lambda d: d["design_assessment"].__setitem__("cluster_map_sha256", "nothex"))
    _assert_bad(lambda d: d["design_assessment"].__setitem__("scientific_warrant", "bogus"))
    _assert_bad(lambda d: d["design_assessment"].__setitem__("exchangeability_justified", False))
    _assert_bad(
        lambda d: d["design_assessment"].update(
            {"scientific_warrant": "descriptive_only", "warrant_reasons": []}
        )
    )
    _assert_bad(lambda d: d["resampling"].__setitem__("confidence", 0.01))
    _assert_bad(lambda d: d.__setitem__("contrasts", []))
    _assert_bad(lambda d: d["contrasts"].append(deepcopy(d["contrasts"][0])))
    _assert_bad(lambda d: d.__setitem__("limitations", []))
    _assert_bad(lambda d: d["limitations"][0].__setitem__("text", "Tampered limitation text"))

    # Dist block, cost_per_success, reconciliation, unit_summary, paired_effect, bounds, PT, elig
    _assert_bad(lambda d: d["contrasts"][0]["marginal_arm_a"].__setitem__("state", "partial"))
    _assert_bad(
        lambda d: d["contrasts"][0]["marginal_arm_a"].__setitem__("n", MAX_NORMALIZED_ROWS + 1)
    )
    _assert_bad(lambda d: d["contrasts"][0]["marginal_arm_a"].__setitem__("state", "unavailable"))
    _assert_bad(lambda d: d["contrasts"][0]["marginal_arm_a"].__setitem__("mean", None))
    _assert_bad(lambda d: d["contrasts"][1]["marginal_arm_a"].__setitem__("min", 1e12))
    _assert_bad(lambda d: d["contrasts"][1]["marginal_arm_a"].__setitem__("p05", 1e12))
    _assert_bad(lambda d: d["contrasts"][1]["marginal_arm_a"].__setitem__("sd", -1.0))
    _assert_bad(lambda d: d["contrasts"][2]["marginal_arm_a"].__setitem__("n", 1))
    _assert_bad(lambda d: d["contrasts"][2]["marginal_arm_a"].__setitem__("scope", "bad_scope"))
    _assert_bad(
        lambda d: d["contrasts"][2]["marginal_arm_a"].__setitem__("numerator_cost_decimal", "-1.0")
    )
    _assert_bad(lambda d: d["contrasts"][2]["marginal_arm_a"].__setitem__("aggregate_ratio", None))
    _assert_bad(
        lambda d: d["contrasts"][2]["marginal_arm_a"].update(
            {"available": False, "availability_reason": "zero_successes", "aggregate_ratio": 1.0}
        )
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["reconciliation"]["arm_a"].__setitem__(
            "scheduled_slots", MAX_NORMALIZED_ROWS + 1
        )
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["reconciliation"]["arm_a"].__setitem__("applicable_slots", 99)
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["reconciliation"]["arm_a"]["status_counts"].__setitem__(
            "completed", 999
        )
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["reconciliation"]["arm_b"].__setitem__(
            "attrition_reasons", {f"r_{i}": 1 for i in range(65)}
        )
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["reconciliation"]["arm_b"]["attrition_reasons"].__setitem__(
            "provider_error", 99
        )
    )
    _assert_bad(lambda d: d["contrasts"][0].__setitem__("unit", "bogus"))
    _assert_bad(lambda d: d["contrasts"][0].__setitem__("population", "bogus"))
    _assert_bad(lambda d: d["contrasts"][0].__setitem__("unit_policy", "bogus"))
    _assert_bad(lambda d: d["contrasts"][0].__setitem__("unit_weighting_method", "bogus"))
    _assert_bad(
        lambda d: d["contrasts"][0]["comparability_manifest"].__setitem__("blockers", ["b"] * 65)
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["comparability_manifest"].__setitem__(
            "blockers", ["strategy_not_found_for_arm", "strategy_not_found_for_arm"]
        )
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["comparability_manifest"].__setitem__(
            "ranking_cutoffs_a", list(range(1, 35))
        )
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["comparability_manifest"].__setitem__(
            "comparable_for_inference",
            not d["contrasts"][0]["comparability_manifest"]["comparable_for_inference"],
        )
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["reconciliation"]["arm_b"].__setitem__("scheduled_slots", 25)
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["reconciliation"]["pair_classifications"].update(
            {"both_eligible": 0, "a_only": 26, "b_only": 26, "neither": 0}
        )
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["reconciliation"]["pair_exclusion_reasons_b"].__setitem__(
            "k", 999
        )
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["reconciliation"].__setitem__(
            "scheduled_success_bounds_arm_b",
            {
                "known_successes": 1,
                "unknown_completed": 1,
                "scheduled": 26,
                "lower": 0.99,
                "upper": 0.5,
            },
        )
    )
    _assert_bad(lambda d: d["contrasts"][0]["unit_summary"].__setitem__("raw_pairs", 0))
    _assert_bad(lambda d: d["contrasts"][0]["unit_summary"].__setitem__("independent_units_n", 99))
    _assert_bad(
        lambda d: d["contrasts"][0]["unit_summary"]["raw_pair_distribution"].__setitem__("n", 99)
    )
    _assert_bad(lambda d: d["contrasts"][0]["marginal_arm_a"].__setitem__("n", 1))
    _assert_bad(lambda d: d["contrasts"][0]["matched_arm_a"].__setitem__("n", 1))
    _assert_bad(lambda d: d["contrasts"][0]["paired_effect"].__setitem__("n_pairs", 0))
    _assert_bad(lambda d: d["contrasts"][0]["paired_effect"].__setitem__("favoring", "bogus"))
    _assert_bad(lambda d: d["contrasts"][0]["paired_effect"].__setitem__("reason", "bad"))
    _assert_bad(
        lambda d: d["contrasts"][0]["paired_effect"].__setitem__(
            "percentage_points_b_minus_a", None
        )
    )
    _assert_bad(
        lambda d: d["contrasts"][1]["paired_effect"].__setitem__("percentage_points_b_minus_a", 1.0)
    )
    _assert_bad(lambda d: d["contrasts"][0]["paired_effect"].__setitem__("paired_dz", 0.1))
    _assert_bad(lambda d: d["contrasts"][0]["paired_effect"].__setitem__("binary_table", None))
    _assert_bad(
        lambda d: d["contrasts"][1]["paired_effect"].__setitem__(
            "binary_table", deepcopy(d["contrasts"][0]["paired_effect"]["binary_table"])
        )
    )
    _assert_bad(lambda d: d["contrasts"][0]["binary_sensitivity_bounds"].__setitem__("kind", "x"))
    _assert_bad(
        lambda d: d["contrasts"][0]["binary_sensitivity_bounds"].__setitem__("unknown_a_count", 999)
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["binary_sensitivity_bounds"].__setitem__("arm_a_lower", None)
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["binary_sensitivity_bounds"].__setitem__("arm_a_lower", 2.0)
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["practical_threshold_evaluation"].__setitem__(
            "direction", "lower_better"
        )
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["practical_threshold_evaluation"].__setitem__(
            "observed_unit_mean_delta", 99.0
        )
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["eligibility"].__setitem__("scientific_warrant", "bogus")
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["eligibility"].__setitem__("overall_inference_eligible", False)
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["eligibility"].__setitem__(
            "reasons", ["empty_eligible_unit_set"]
        )
    )
    _assert_bad(lambda d: d["contrasts"][0].__setitem__("methods", {}))

    # Method entry invariants (descriptive, mcnemar, permutation MC, bootstrap)
    _assert_bad(
        lambda d: d["contrasts"][0]["methods"]["descriptive"].__setitem__("status", "bogus")
    )
    _assert_bad(lambda d: d["contrasts"][0]["methods"]["descriptive"].__setitem__("reason", "bad"))
    _assert_bad(
        lambda d: d["contrasts"][0]["methods"]["mcnemar-exact-conditional-v1"].__setitem__(
            "odds_ratio_state", "bogus"
        )
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["methods"]["mcnemar-exact-conditional-v1"].__setitem__(
            "p_value", 1.5
        )
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["methods"]["mcnemar-exact-conditional-v1"][
            "p_value_rational"
        ].__setitem__("numerator", "abc")
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["methods"]["mcnemar-exact-conditional-v1"][
            "p_value_rational"
        ].__setitem__("denominator", "0")
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["methods"]["mcnemar-exact-conditional-v1"][
            "p_value_rational"
        ].__setitem__("numerator", "999999999")
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["methods"]["mcnemar-exact-conditional-v1"][
            "p_value_rational"
        ].__setitem__("binomial_numerator", "abc")
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["methods"]["mcnemar-exact-conditional-v1"][
            "p_value_rational"
        ].__setitem__("binomial_denominator", "0")
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["methods"]["mcnemar-exact-conditional-v1"]["table"].__setitem__(
            "both_success", 99
        )
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["methods"]["paired-sign-flip-mean-v1"].__setitem__(
            "null_hypothesis", "bad"
        )
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["methods"]["paired-sign-flip-mean-v1"].__setitem__(
            "algorithm_version", "bad"
        )
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["methods"]["paired-sign-flip-mean-v1"].__setitem__(
            "exact_enumeration", True
        )
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["methods"]["paired-sign-flip-mean-v1"].__setitem__(
            "exceedance_count", 999_999_999
        )
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["methods"]["paired-sign-flip-mean-v1"].__setitem__(
            "p_value", 2.0
        )
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["methods"]["paired-sign-flip-mean-v1"].__setitem__(
            "attainable_min_p", 0.0
        )
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["methods"]["paired-sign-flip-mean-v1"].__setitem__(
            "mc_raw_exceedance", 2.0
        )
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["methods"]["paired-sign-flip-mean-v1"].__setitem__(
            "mc_exceedance_se", -0.1
        )
    )
    _assert_bad(
        lambda d: d["contrasts"][1]["methods"]["paired-unit-percentile-v1"].__setitem__(
            "reason", "unexpected"
        )
    )
    _assert_bad(
        lambda d: d["contrasts"][1]["methods"]["paired-unit-percentile-v1"].__setitem__(
            "confidence", 2.0
        )
    )
    _assert_bad(
        lambda d: d["contrasts"][1]["methods"]["paired-unit-percentile-v1"].__setitem__(
            "derived_seed_sha256_prefix", "bad"
        )
    )
    _assert_bad(
        lambda d: d["contrasts"][1]["methods"]["paired-unit-percentile-v1"].__setitem__(
            "ci_low", 1e12
        )
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["methods"]["paired-unit-percentile-v1"].__setitem__(
            "reason", "wrong_reason"
        )
    )

    # Families, break-even, pareto invariants
    _assert_bad(lambda d: d["families"][0].__setitem__("alpha", 0.0))
    _assert_bad(lambda d: d["families"][0].__setitem__("claim_mode", "bogus"))
    _assert_bad(lambda d: d["families"][0].__setitem__("planned_m", 99))
    _assert_bad(lambda d: d["families"][0].__setitem__("computed_m", 99))
    _assert_bad(
        lambda d: d["families"][0]["predeclaration_evidence"].__setitem__("declaration_note", "bad")
    )
    _assert_bad(lambda d: d["families"][0].__setitem__("predeclaration_evidence", None))
    _assert_bad(lambda d: d["families"].append(deepcopy(d["families"][0])))
    _assert_bad(lambda d: d["families"][0]["hypotheses"][0].__setitem__("contrast_id", "cnt-999"))
    _assert_bad(lambda d: d["families"][0]["hypotheses"][0].__setitem__("status", "not_eligible"))
    _assert_bad(lambda d: d["families"][0]["hypotheses"][0].__setitem__("reason", "unexpected"))
    _assert_bad(lambda d: d["families"][0]["hypotheses"][0].__setitem__("raw_p", 0.99))
    _assert_bad(
        lambda d: (
            d["contrasts"][0]["methods"]["mcnemar-exact-conditional-v1"].clear(),
            d["contrasts"][0]["methods"]["mcnemar-exact-conditional-v1"].update(
                {
                    "method_id": "mcnemar-exact-conditional-v1",
                    "status": "not_eligible",
                    "reason": "empty_eligible_unit_set",
                }
            ),
            d["families"][0]["hypotheses"][0].update(
                {
                    "status": "not_eligible",
                    "reason": "empty_eligible_unit_set",
                }
            ),
        )
    )

    _assert_bad(lambda d: d["break_even"].append(deepcopy(d["break_even"][0])))
    _assert_bad(
        lambda d: d["break_even"][0].__setitem__("arm_b_alias", d["break_even"][0]["arm_a_alias"])
    )
    _assert_bad(lambda d: d["break_even"][0].__setitem__("status", "bogus"))
    _assert_bad(lambda d: d["break_even"][0].__setitem__("reason", "unexpected"))
    _assert_bad(lambda d: d["break_even"][0].__setitem__("horizons", []))

    _assert_bad(lambda d: d["pareto"].append(deepcopy(d["pareto"][0])))
    _assert_bad(lambda d: d["pareto"][0].__setitem__("classification", "bogus"))
    _assert_bad(lambda d: d["pareto"][0].__setitem__("method_id", "bogus"))
    _assert_bad(lambda d: d["pareto"][0].__setitem__("status", "bogus"))
    _assert_bad(lambda d: d["pareto"][0].__setitem__("reason", "unexpected"))
    _assert_bad(lambda d: d["pareto"][0].__setitem__("common_support_n", MAX_NORMALIZED_ROWS + 1))
    _assert_bad(lambda d: d["pareto"][0].__setitem__("objectives", {}))
    _assert_bad(lambda d: d["pareto"][0].__setitem__("objectives", {"unknown_metric": "maximize"}))
    _assert_bad(
        lambda d: d["pareto"][0]["objectives"].__setitem__("completed_outcome_success", "minimize")
    )
    _assert_bad(
        lambda d: d["pareto"][0].__setitem__(
            "nondominated_frontier",
            d["pareto"][0]["nondominated_frontier"] * 2,
        )
    )
    _assert_bad(
        lambda d: d["pareto"][0]["eligible_arms"].append(
            deepcopy(d["pareto"][0]["eligible_arms"][0])
        )
    )
    _assert_bad(lambda d: d["pareto"][0]["eligible_arms"][0]["values"].pop("observation_cost"))
    _assert_bad(
        lambda d: d["pareto"][0].__setitem__(
            "excluded_arms",
            [{"arm_alias": d["pareto"][0]["eligible_arms"][0]["arm_id"], "reason": "x"}],
        )
    )
    _assert_bad(
        lambda d: d["pareto"][0].__setitem__(
            "dominance_edges",
            [
                {
                    "dominator": "arm-999",
                    "dominated": d["pareto"][0]["eligible_arms"][0]["arm_id"],
                    "strictly_better_objectives": ["completed_outcome_success"],
                }
            ],
        )
    )
    _assert_bad(
        lambda d: d["pareto"][0].__setitem__(
            "dominance_edges", [{} for _ in range(MAX_ARMS * MAX_ARMS + 1)]
        )
    )
    _assert_bad(lambda d: d["pareto"][0].__setitem__("common_support_n", 0))
    _assert_bad(
        lambda d: d["pareto"][0].update(
            {
                "status": "not_eligible",
                "reason": "fewer_than_two_comparable_eligible_arms",
                "eligible_arms": [],
            }
        )
    )
    _assert_bad(
        lambda d: d["pareto"][0].update(
            {
                "status": "not_eligible",
                "reason": "unpermitted_reason_code",
                "eligible_arms": [],
                "nondominated_frontier": [],
                "dominated_arms": [],
                "dominance_edges": [],
            }
        )
    )
    _assert_bad(lambda d: d.__setitem__("break_even", [{} for _ in range(MAX_CONTRASTS + 1)]))
    _assert_bad(lambda d: d.__setitem__("pareto", [{} for _ in range(MAX_CONTRASTS + 1)]))
    _assert_bad(lambda d: d.__setitem__("families", [{} for _ in range(MAX_HYPOTHESES + 1)]))

    # Valid + invalid degenerate/not_eligible bootstrap, exact permutation, empty bounds, pareto
    forged_valid: dict[str, Any] = deepcopy(base_doc)
    forged_valid["contrasts"][1]["methods"]["paired-unit-percentile-v1"].update(
        {
            "status": "unavailable",
            "reason": "degenerate_distribution",
            "ci_low": None,
            "ci_high": None,
        }
    )
    validate_statistical_analysis_payload(_rehash(forged_valid))

    small_ds = tmp_path / "small_ds"
    small_ds.mkdir()
    s_docs: list[str] = []
    s_qs: list[str] = []
    s_anns: list[str] = []
    for s_idx in range(5):
        s_docs.append(json.dumps({"id": f"sd-{s_idx}", "text": f"Record {s_idx}: tok-{s_idx}."}))
        s_qs.append(json.dumps({"id": f"sq-{s_idx}", "text": f"What is tok-{s_idx}?"}))
        s_anns.append(
            json.dumps(
                {
                    "question_id": f"sq-{s_idx}",
                    "answerable": True,
                    "category": "single_hop",
                    "expected_answers": [f"tok-{s_idx}"],
                    "evidence": [
                        {
                            "document_id": f"sd-{s_idx}",
                            "passage_id": f"sd-{s_idx}#1",
                            "quote": f"tok-{s_idx}",
                        }
                    ],
                }
            )
        )
    (small_ds / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "dataset_id": "small-bs-fixture",
                "version": "1.0.0",
                "title": "Small Bootstrap Fixture",
                "description": "5-unit fixture.",
                "license": "Apache-2.0",
                "provenance": "Unit test fixture",
                "language": "en",
                "files": {
                    "documents": "documents.jsonl",
                    "questions": "questions.jsonl",
                    "annotations": "annotations.jsonl",
                },
            }
        ),
        encoding="utf-8",
    )
    (small_ds / "documents.jsonl").write_text("\n".join(s_docs) + "\n", encoding="utf-8")
    (small_ds / "questions.jsonl").write_text("\n".join(s_qs) + "\n", encoding="utf-8")
    (small_ds / "annotations.jsonl").write_text("\n".join(s_anns) + "\n", encoding="utf-8")
    sm_cfg = ExperimentConfig.from_dict(
        {"dataset": {"path": str(small_ds)}, "strategies": {"enabled": ["lexical_rag"]}}
    )
    sm_res_a = run_experiment(sm_cfg, provider=OfflineProvider(sm_cfg.provider_identity))
    sm_res_b = run_experiment(sm_cfg, provider=OfflineProvider(sm_cfg.provider_identity))
    sm_ra = tmp_path / "sm_ra.json"
    sm_rb = tmp_path / "sm_rb.json"
    sm_ra.write_bytes(canonical(sm_res_a.to_dict()).encode("utf-8"))
    sm_rb.write_bytes(canonical(sm_res_b.to_dict()).encode("utf-8"))
    sm_plan = {
        "schema": ANALYSIS_PLAN_SCHEMA,
        "sources": [
            {
                "source_id": "sm-a",
                "result_path": "sm_ra.json",
                "result_sha256": hashlib.sha256(sm_ra.read_bytes()).hexdigest(),
                "dataset": {"path": "small_ds"},
                "evaluator": "eval-v1",
            },
            {
                "source_id": "sm-b",
                "result_path": "sm_rb.json",
                "result_sha256": hashlib.sha256(sm_rb.read_bytes()).hexdigest(),
                "dataset": {"path": "small_ds"},
                "evaluator": "eval-v1",
            },
        ],
        "arms": [
            {"arm_id": "a1", "strategy_id": "lexical_rag", "source_ids": ["sm-a"]},
            {"arm_id": "a2", "strategy_id": "lexical_rag", "source_ids": ["sm-b"]},
        ],
        "blocks": [
            {
                "block_id": "b-sm",
                "workload_id": "small_ds",
                "arm_sources": {"a1": "sm-a", "a2": "sm-b"},
            }
        ],
        "contrasts": [
            {
                "contrast_id": "c-sm",
                "arm_a": "a1",
                "arm_b": "a2",
                "metric": "tokens_prompt",
                "population": "applicable",
                "methods": ["descriptive", "paired-unit-percentile-v1"],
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
    sm_plan_p = tmp_path / "sm_plan.json"
    sm_plan_p.write_text(json.dumps(sm_plan), encoding="utf-8")
    forged_bs_ne: dict[str, Any] = derive_analysis(
        load_analysis_plan(sm_plan_p), source_root=tmp_path
    ).to_dict()
    validate_statistical_analysis_payload(_rehash(deepcopy(forged_bs_ne)))

    for bad_bs_ne in (
        {"algorithm_version": "bad"},
        {"n_units": 25},
        {"confidence": 0.1},
        {"reason": "insufficient_units"},
    ):
        forged_b: dict[str, Any] = deepcopy(forged_bs_ne)
        forged_b["contrasts"][0]["methods"]["paired-unit-percentile-v1"].update(bad_bs_ne)
        with pytest.raises(StatisticsError):
            validate_statistical_analysis_payload(_rehash(forged_b))

    _assert_bad(
        lambda d: d["contrasts"][1]["methods"]["paired-unit-percentile-v1"].update(
            {"status": "unavailable", "reason": "degenerate_distribution"}
        )
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["methods"]["paired-sign-flip-mean-v1"].update(
            {"exact_enumeration": True, "algorithm_version": None, "base_seed": None}
        )
    )
    _assert_bad(
        lambda d: d["contrasts"][0]["binary_sensitivity_bounds"].update(
            {"scheduled_applicable_pairs": 0, "unknown_a_count": 0, "unknown_b_count": 0}
        )
    )
    _assert_bad(
        lambda d: d["pareto"][0].__setitem__(
            "dominance_edges",
            [
                {
                    "dominator": d["pareto"][0]["eligible_arms"][0]["arm_id"],
                    "dominated": d["pareto"][0]["eligible_arms"][1]["arm_id"],
                    "strictly_better_objectives": [],
                }
            ],
        )
    )
    forged_p_ne: dict[str, Any] = deepcopy(base_doc)
    forged_p_ne["pareto"][0].update(
        {
            "status": "not_eligible",
            "reason": "mixed_evaluators_across_arms",
            "eligible_arms": [],
            "nondominated_frontier": [],
            "dominated_arms": [],
            "dominance_edges": [],
        }
    )
    validate_statistical_analysis_payload(_rehash(forged_p_ne))


def test_ir013_01c_validation_invariants_and_error_privacy(tmp_path: Path) -> None:
    """Verify mathematical invariants, reconciliation, closed vocabularies, and privacy."""
    from contextra import (
        ExperimentConfig,
        derive_economics,
        load_dataset,
        load_pricing,
        run_experiment,
        write_economics,
    )
    from contextra.providers import GenerationRequest, GenerationResponse, OfflineProvider
    from contextra.statistical_methods import conditional_point_pareto
    from contextra.statistics import render_analysis_markdown

    ds_dir = tmp_path / "ir01c_ds"
    ds_dir.mkdir()
    docs_lines: list[str] = []
    q_lines: list[str] = []
    ann_lines: list[str] = []
    cluster_map_data: dict[str, dict[str, str]] = {"ir01c_ds": {}}
    for idx in range(24):
        did = f"d-{idx:03d}"
        qid = f"q-{idx:03d}"
        pad = " pad" * (idx % 5)
        docs_lines.append(json.dumps({"id": did, "text": f"Entry {idx}: ans-{idx:03d}.{pad}"}))
        q_lines.append(json.dumps({"id": qid, "text": f"What is entry {idx}?{pad}"}))
        ann_lines.append(
            json.dumps(
                {
                    "question_id": qid,
                    "answerable": True,
                    "category": "single_hop",
                    "expected_answers": [f"ans-{idx:03d}"],
                    "evidence": [
                        {"document_id": did, "passage_id": f"{did}#1", "quote": f"ans-{idx:03d}"}
                    ],
                }
            )
        )
        cluster_map_data["ir01c_ds"][qid] = f"cl-{idx // 2}"
    (ds_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "dataset_id": "ir01c-fixture",
                "version": "1.0.0",
                "title": "IR-013-01C Fixture",
                "description": "Clustered multi-unit fixture.",
                "license": "Apache-2.0",
                "provenance": "Unit regression fixture",
                "language": "en",
                "files": {
                    "documents": "documents.jsonl",
                    "questions": "questions.jsonl",
                    "annotations": "annotations.jsonl",
                },
            }
        ),
        encoding="utf-8",
    )
    (ds_dir / "documents.jsonl").write_text("\n".join(docs_lines) + "\n", encoding="utf-8")
    (ds_dir / "questions.jsonl").write_text("\n".join(q_lines) + "\n", encoding="utf-8")
    (ds_dir / "annotations.jsonl").write_text("\n".join(ann_lines) + "\n", encoding="utf-8")
    cluster_p = tmp_path / "clusters.json"
    cluster_p.write_text(json.dumps(cluster_map_data), encoding="utf-8")
    cluster_sha = hashlib.sha256(cluster_p.read_bytes()).hexdigest()

    prov_cfg: dict[str, Any] = {
        "authorize_injected_provider": True,
        "kind": "openai_compatible",
        "openai_compatible": {
            "base_url": "http://127.0.0.1:9999",
            "model": "gpt-test",
            "authorize_external_requests": True,
            "authorize_loopback_http": True,
        },
    }
    cfg_a = ExperimentConfig.from_dict(
        {
            "dataset": {"path": str(ds_dir)},
            "strategies": {"enabled": ["lexical_rag"]},
            "rag": {"top_k": 2},
            "provider": prov_cfg,
        }
    )
    cfg_b = ExperimentConfig.from_dict(
        {
            "dataset": {"path": str(ds_dir)},
            "strategies": {"enabled": ["lexical_rag"]},
            "rag": {"top_k": 4},
            "provider": prov_cfg,
        }
    )
    base_prov = OfflineProvider(
        ExperimentConfig.from_dict({"dataset": {"path": str(ds_dir)}}).provider_identity
    )
    idx_a = 0

    class _VarA:
        identity = cfg_a.provider_identity

        def generate(self, req: GenerationRequest) -> GenerationResponse:
            nonlocal idx_a
            idx_a += 1
            resp = base_prov.generate(req)
            if idx_a % 3 == 0:
                return GenerationResponse(
                    text="mismatch", usage=resp.usage, resolved_model=resp.resolved_model
                )
            return resp

    class _VarB:
        identity = cfg_b.provider_identity

        def generate(self, req: GenerationRequest) -> GenerationResponse:
            return base_prov.generate(req)

    ra = tmp_path / "ra.json"
    rb = tmp_path / "rb.json"
    ra.write_bytes(canonical(run_experiment(cfg_a, provider=_VarA()).to_dict()).encode("utf-8"))
    rb.write_bytes(canonical(run_experiment(cfg_b, provider=_VarB()).to_dict()).encode("utf-8"))

    pricing_p = tmp_path / "pricing.json"
    pricing_p.write_text(
        json.dumps(
            {
                "schema": "contextra.pricing/1",
                "pricing_id": "p-ir01c",
                "version": "1.0.0",
                "currency": "USD",
                "basis_kind": "uniform_hypothetical",
                "basis_description": "IR-013-01C fixture pricing",
                "excluded_categories": [
                    "corpus_embeddings",
                    "declared_infrastructure",
                    "fixed_preparation",
                    "query_embeddings",
                ],
                "excluded_triggers": [],
                "token_rates": {
                    "generation_input": {
                        "unit": "per_million_tokens",
                        "state": "known",
                        "rate": "1",
                    },
                    "generation_output": {
                        "unit": "per_million_tokens",
                        "state": "known",
                        "rate": "3",
                    },
                },
                "fixed_charges": [],
            }
        ),
        encoding="utf-8",
    )
    ds_loaded = load_dataset(ds_dir)
    pr_loaded = load_pricing(pricing_p)
    write_economics(
        derive_economics(ra, dataset=ds_loaded, pricing=pr_loaded, evaluator="eval-v1"),
        tmp_path / "ec_a",
    )
    write_economics(
        derive_economics(rb, dataset=ds_loaded, pricing=pr_loaded, evaluator="eval-v1"),
        tmp_path / "ec_b",
    )

    plan_doc: dict[str, Any] = {
        "schema": ANALYSIS_PLAN_SCHEMA,
        "sources": [
            {
                "source_id": "sa",
                "result_path": "ra.json",
                "result_sha256": hashlib.sha256(ra.read_bytes()).hexdigest(),
                "dataset": {"path": "ir01c_ds"},
                "evaluator": "eval-v1",
                "pricing_path": "pricing.json",
                "pricing_sha256": hashlib.sha256(pricing_p.read_bytes()).hexdigest(),
                "economics_path": "ec_a/economics.json",
                "economics_sha256": hashlib.sha256(
                    (tmp_path / "ec_a/economics.json").read_bytes()
                ).hexdigest(),
            },
            {
                "source_id": "sb",
                "result_path": "rb.json",
                "result_sha256": hashlib.sha256(rb.read_bytes()).hexdigest(),
                "dataset": {"path": "ir01c_ds"},
                "evaluator": "eval-v1",
                "pricing_path": "pricing.json",
                "pricing_sha256": hashlib.sha256(pricing_p.read_bytes()).hexdigest(),
                "economics_path": "ec_b/economics.json",
                "economics_sha256": hashlib.sha256(
                    (tmp_path / "ec_b/economics.json").read_bytes()
                ).hexdigest(),
            },
        ],
        "arms": [
            {"arm_id": "arm-a", "strategy_id": "lexical_rag", "source_ids": ["sa"]},
            {"arm_id": "arm-b", "strategy_id": "lexical_rag", "source_ids": ["sb"]},
        ],
        "blocks": [
            {
                "block_id": "b-main",
                "workload_id": "ir01c_ds",
                "arm_sources": {"arm-a": "sa", "arm-b": "sb"},
            }
        ],
        "contrasts": [
            {
                "contrast_id": "c-bin-q",
                "arm_a": "arm-a",
                "arm_b": "arm-b",
                "metric": "completed_outcome_success",
                "population": "applicable",
                "unit_policy": "question",
                "methods": [
                    "descriptive",
                    "mcnemar-exact-conditional-v1",
                    "paired-sign-flip-mean-v1",
                    "paired-unit-percentile-v1",
                ],
            },
            {
                "contrast_id": "c-tok-cl",
                "arm_a": "arm-a",
                "arm_b": "arm-b",
                "metric": "tokens_prompt",
                "population": "applicable",
                "unit_policy": "cluster",
                "methods": ["descriptive", "paired-sign-flip-mean-v1"],
            },
            {
                "contrast_id": "c-sched",
                "arm_a": "arm-a",
                "arm_b": "arm-b",
                "metric": "scheduled_success",
                "population": "scheduled",
                "unit_policy": "question",
                "methods": ["descriptive"],
            },
        ],
        "families": [
            {
                "family_id": "f-ir01c",
                "claim_mode": "exploratory",
                "hypotheses": [
                    {
                        "hypothesis_id": "h-bin",
                        "contrast_id": "c-bin-q",
                        "method_id": "mcnemar-exact-conditional-v1",
                    },
                    {
                        "hypothesis_id": "h-tok",
                        "contrast_id": "c-tok-cl",
                        "method_id": "paired-sign-flip-mean-v1",
                    },
                ],
            }
        ],
        "pareto": [
            {
                "pareto_id": "p-ir01c",
                "arm_ids": ["arm-a", "arm-b"],
                "objectives": [
                    {"metric": "completed_outcome_success", "direction": "maximize"},
                    {"metric": "observation_cost", "direction": "minimize"},
                ],
            }
        ],
        "economics": {
            "break_even_pairs": [
                {
                    "pair_id": "be-ir01c",
                    "arm_a": "arm-a",
                    "arm_b": "arm-b",
                    "horizons": [5, 50],
                    "stationary_marginal_assumed": True,
                }
            ]
        },
        "design": {
            "target_scope": "conditional_inference",
            "sampling_declaration": "independent_unit_sampling",
            "missingness_policy": "strict_complete_pairs",
            "unit_mapping_provenance": "declared_cluster_map",
            "cluster_map_path": "clusters.json",
            "cluster_map_sha256": cluster_sha,
            "exchangeability_justified": True,
            "interference_absent": True,
            "design_evidence": ["declared_external_protocol"],
        },
    }
    plan_path = tmp_path / "plan_ir01c.json"
    plan_path.write_text(json.dumps(plan_doc), encoding="utf-8")
    artifact = derive_analysis(load_analysis_plan(plan_path), source_root=tmp_path)
    doc: dict[str, Any] = artifact.to_dict()
    validate_statistical_analysis_payload(deepcopy(doc))

    # Multi-observation clusters (24 raw pairs -> 12 clusters) must remain distinct from raw pairs
    cl_us = doc["contrasts"][1]["unit_summary"]
    assert cl_us["raw_pairs"] == 24
    assert cl_us["independent_units_n"] == 12

    def _rehash_doc(d: dict[str, Any]) -> dict[str, Any]:
        d["content_sha256"] = fingerprint({k: v for k, v in d.items() if k != "content_sha256"})
        return d

    def _expect_reject(mutator: Any) -> str:
        forged: dict[str, Any] = deepcopy(doc)
        mutator(forged)
        with pytest.raises(StatisticsError) as exc_info:
            validate_statistical_analysis_payload(_rehash_doc(forged))
        return str(exc_info.value)

    # Confusion between raw-pair mean and unit-weighted mean / unit distribution must be rejected
    _expect_reject(
        lambda d: d["contrasts"][1]["unit_summary"].__setitem__(
            "unit_weighted_mean_delta",
            float(d["contrasts"][1]["unit_summary"]["unit_weighted_mean_delta"]) + 1.0,
        )
    )
    _expect_reject(
        lambda d: d["contrasts"][1]["unit_summary"]["unit_delta_distribution"].__setitem__(
            "min", float(d["contrasts"][1]["unit_summary"]["raw_pair_distribution"]["min"]) - 10.0
        )
    )

    # 1. Distribution mathematical & domain invariants
    _expect_reject(
        lambda d: d["contrasts"][1]["marginal_arm_a"].__setitem__(
            "mean", d["contrasts"][1]["marginal_arm_a"]["max"] + 1.0
        )
    )
    _expect_reject(
        lambda d: d["contrasts"][1]["marginal_arm_a"].__setitem__(
            "q1", d["contrasts"][1]["marginal_arm_a"]["median"] + 1.0
        )
    )
    _expect_reject(lambda d: d["contrasts"][1]["marginal_arm_a"].__setitem__("iqr", 999.0))
    _expect_reject(lambda d: d["contrasts"][1]["marginal_arm_a"].__setitem__("sd", None))
    _expect_reject(lambda d: d["contrasts"][1]["marginal_arm_a"].__setitem__("sd", 1e9))
    _expect_reject(lambda d: d["contrasts"][0]["matched_arm_a"].__setitem__("mean", 0.9999))
    _expect_reject(lambda d: d["contrasts"][0]["matched_arm_a"].__setitem__("min", 0.5))
    _expect_reject(lambda d: d["contrasts"][1]["matched_arm_a"].__setitem__("min", -1.0))

    # 2. Statistical cross-field reconciliation
    _expect_reject(lambda d: d["contrasts"][0]["paired_effect"].__setitem__("mean_a", 0.01))
    _expect_reject(
        lambda d: d["contrasts"][0]["paired_effect"].__setitem__("mean_delta_b_minus_a", 0.01)
    )
    _expect_reject(lambda d: d["contrasts"][0]["paired_effect"].__setitem__("favoring", "arm_a"))
    _expect_reject(
        lambda d: d["contrasts"][0]["paired_effect"].__setitem__(
            "percentage_points_b_minus_a", 99.0
        )
    )
    _expect_reject(
        lambda d: d["contrasts"][1]["paired_effect"].__setitem__("relative_difference", 9.0)
    )
    _expect_reject(
        lambda d: d["contrasts"][0]["binary_sensitivity_bounds"].__setitem__(
            "delta_b_minus_a_lower", 0.0
        )
    )
    _expect_reject(
        lambda d: d["contrasts"][2]["reconciliation"]["scheduled_success_bounds_arm_a"].__setitem__(
            "lower", 0.0
        )
    )
    _expect_reject(
        lambda d: d["contrasts"][0]["methods"]["mcnemar-exact-conditional-v1"].__setitem__(
            "p_value", 0.9999
        )
    )
    _expect_reject(
        lambda d: d["contrasts"][1]["methods"]["paired-sign-flip-mean-v1"].__setitem__(
            "p_value", 0.9999
        )
    )
    _expect_reject(
        lambda d: d["families"][0]["hypotheses"][0].__setitem__(
            "adjusted_p_rational", {"numerator": "1", "denominator": "1"}
        )
    )
    _expect_reject(
        lambda d: d["break_even"][0].__setitem__("relation", "parallel_a_always_cheaper")
    )
    _expect_reject(
        lambda d: d["pareto"][0].__setitem__(
            "dominance_edges",
            [
                {
                    "dominator": d["pareto"][0]["eligible_arms"][0]["arm_id"],
                    "dominated": d["pareto"][0]["eligible_arms"][1]["arm_id"],
                    "strictly_better_objectives": ["observation_cost"],
                }
            ],
        )
    )

    # 3. Closed measurement origins & reason vocabularies
    _expect_reject(
        lambda d: d["contrasts"][0]["comparability_manifest"].__setitem__(
            "origins_arm_a", ["synthetic_probe"]
        )
    )
    _expect_reject(
        lambda d: d["contrasts"][0]["reconciliation"].__setitem__(
            "pair_exclusion_reasons_a", {"synthetic_reason": 1}
        )
    )

    # 4. Error privacy: unknown keys and private identifiers never leak
    secret_key = "SECRET_UNTRUSTED_KEY_CANARY"
    secret_id = "SECRET_ARM_IDENTIFIER_CANARY"
    for mutator in (
        lambda d: d.__setitem__(secret_key, 1),
        lambda d: d["design_assessment"].__setitem__(secret_key, 1),
        lambda d: d["contrasts"][0].__setitem__(secret_key, 1),
        lambda d: d["contrasts"][0]["paired_effect"].__setitem__(secret_key, 1),
        lambda d: d["contrasts"][0]["methods"]["mcnemar-exact-conditional-v1"].__setitem__(
            secret_key, 1
        ),
        lambda d: d["families"][0]["hypotheses"][0].__setitem__(secret_key, 1),
        lambda d: d["break_even"][0].__setitem__(secret_key, 1),
        lambda d: d["pareto"][0].__setitem__(secret_key, 1),
    ):
        msg = _expect_reject(mutator)
        assert secret_key not in msg

    bad_plan = deepcopy(plan_doc)
    bad_plan[secret_key] = "bad"
    with pytest.raises(StatisticsError) as plan_exc:
        parse_analysis_plan(bad_plan)
    assert secret_key not in str(plan_exc.value)

    bad_plan_id = deepcopy(plan_doc)
    bad_plan_id["contrasts"][0]["arm_a"] = secret_id
    with pytest.raises(StatisticsError) as id_exc:
        parse_analysis_plan(bad_plan_id)
    assert secret_id not in str(id_exc.value)

    with pytest.raises(StatisticsError) as pareto_exc:
        conditional_point_pareto([], directions={secret_id: "bogus"}, common_support_n=0)
    assert secret_id not in str(pareto_exc.value)

    bad_plan_file = tmp_path / "bad_plan_privacy.json"
    bad_plan_file.write_text(json.dumps(bad_plan), encoding="utf-8")
    with pytest.raises(StatisticsError) as load_plan_exc:
        load_analysis_plan(bad_plan_file)
    assert secret_key not in str(load_plan_exc.value)

    tampered_analysis = tmp_path / "tampered_analysis_privacy.json"
    bad_analysis_doc: dict[str, Any] = deepcopy(doc)
    bad_analysis_doc["contrasts"][0][secret_key] = "bad"
    tampered_analysis.write_text(json.dumps(_rehash_doc(bad_analysis_doc)), encoding="utf-8")
    with pytest.raises(StatisticsError) as load_an_exc:
        load_analysis(tampered_analysis)
    assert secret_key not in str(load_an_exc.value)
    with pytest.raises(StatisticsError) as verify_an_exc:
        verify_analysis(tampered_analysis, plan=load_analysis_plan(plan_path), source_root=tmp_path)
    assert secret_key not in str(verify_an_exc.value)

    md_out = render_analysis_markdown(artifact)
    assert "SECRET_" not in md_out


def test_cost_per_success_scope_closed_vocabulary_and_reconciliation(tmp_path: Path) -> None:
    """Reject unknown or mismatched cost_per_success scopes on standalone load and validation."""
    from contextra import (
        ExperimentConfig,
        derive_economics,
        load_dataset,
        load_pricing,
        run_experiment,
        write_analysis,
        write_economics,
    )

    ds_dir = tmp_path / "cps_ds"
    ds_dir.mkdir()
    docs_lines: list[str] = []
    q_lines: list[str] = []
    ann_lines: list[str] = []
    for idx in range(4):
        did = f"d-{idx}"
        qid = f"q-{idx}"
        docs_lines.append(json.dumps({"id": did, "text": f"Record {idx}: token-{idx}."}))
        q_lines.append(json.dumps({"id": qid, "text": f"What is token-{idx}?"}))
        ann_lines.append(
            json.dumps(
                {
                    "question_id": qid,
                    "answerable": idx < 3,
                    "category": "single_hop",
                    "expected_answers": [f"token-{idx}"] if idx < 3 else [],
                    "evidence": (
                        [
                            {
                                "document_id": did,
                                "passage_id": f"{did}#1",
                                "quote": f"token-{idx}",
                            }
                        ]
                        if idx < 3
                        else []
                    ),
                }
            )
        )
    (ds_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "dataset_id": "cps-scope-fixture",
                "version": "1.0.0",
                "title": "CPS Scope Fixture",
                "description": "Cost-per-success scope test fixture.",
                "license": "Apache-2.0",
                "provenance": "Unit test fixture",
                "language": "en",
                "files": {
                    "documents": "documents.jsonl",
                    "questions": "questions.jsonl",
                    "annotations": "annotations.jsonl",
                },
            }
        ),
        encoding="utf-8",
    )
    (ds_dir / "documents.jsonl").write_text("\n".join(docs_lines) + "\n", encoding="utf-8")
    (ds_dir / "questions.jsonl").write_text("\n".join(q_lines) + "\n", encoding="utf-8")
    (ds_dir / "annotations.jsonl").write_text("\n".join(ann_lines) + "\n", encoding="utf-8")

    res_p = tmp_path / "res.json"
    cfg = ExperimentConfig.from_dict(
        {
            "dataset": {"path": str(ds_dir)},
            "strategies": {"enabled": ["full_context", "lexical_rag", "hybrid"]},
        }
    )
    res_p.write_bytes(canonical(run_experiment(cfg).to_dict()).encode("utf-8"))

    pricing_p = tmp_path / "pricing.json"
    pricing_p.write_text(
        json.dumps(
            {
                "schema": "contextra.pricing/1",
                "pricing_id": "cps-pricing",
                "version": "1.0.0",
                "currency": "USD",
                "basis_kind": "uniform_hypothetical",
                "basis_description": "CPS scope test pricing",
                "excluded_categories": [
                    "corpus_embeddings",
                    "declared_infrastructure",
                    "fixed_preparation",
                    "query_embeddings",
                ],
                "excluded_triggers": [],
                "token_rates": {
                    "generation_input": {
                        "unit": "per_million_tokens",
                        "state": "known",
                        "rate": "2",
                    },
                    "generation_output": {
                        "unit": "per_million_tokens",
                        "state": "known",
                        "rate": "6",
                    },
                },
                "fixed_charges": [],
            }
        ),
        encoding="utf-8",
    )
    ds_loaded = load_dataset(ds_dir)
    pr_loaded = load_pricing(pricing_p)
    write_economics(
        derive_economics(res_p, dataset=ds_loaded, pricing=pr_loaded, evaluator="eval-v1"),
        tmp_path / "econ",
    )

    plan_doc: dict[str, Any] = {
        "schema": ANALYSIS_PLAN_SCHEMA,
        "sources": [
            {
                "source_id": "src-cps",
                "result_path": "res.json",
                "result_sha256": hashlib.sha256(res_p.read_bytes()).hexdigest(),
                "dataset": {"path": "cps_ds"},
                "evaluator": "eval-v1",
                "pricing_path": "pricing.json",
                "pricing_sha256": hashlib.sha256(pricing_p.read_bytes()).hexdigest(),
                "economics_path": "econ/economics.json",
                "economics_sha256": hashlib.sha256(
                    (tmp_path / "econ/economics.json").read_bytes()
                ).hexdigest(),
            }
        ],
        "arms": [
            {"arm_id": "fc", "strategy_id": "full_context", "source_ids": ["src-cps"]},
            {"arm_id": "lr", "strategy_id": "lexical_rag", "source_ids": ["src-cps"]},
            {
                "arm_id": "hyb-routed",
                "strategy_id": "hybrid",
                "effective_route": "lexical_rag",
                "source_ids": ["src-cps"],
            },
        ],
        "contrasts": [
            {
                "contrast_id": "cps-sched-unscoped",
                "arm_a": "fc",
                "arm_b": "lr",
                "metric": "cost_per_success",
                "population": "scheduled",
                "methods": ["descriptive"],
            },
            {
                "contrast_id": "cps-sched-routed",
                "arm_a": "fc",
                "arm_b": "hyb-routed",
                "metric": "cost_per_success",
                "population": "scheduled",
                "methods": ["descriptive"],
            },
            {
                "contrast_id": "cps-applicable-scoped",
                "arm_a": "fc",
                "arm_b": "lr",
                "metric": "cost_per_success",
                "population": "applicable",
                "methods": ["descriptive"],
            },
        ],
        "design": {
            "target_scope": "finite_workload",
            "sampling_declaration": "fixed_benchmark",
            "missingness_policy": "strict_complete_pairs",
        },
    }
    plan_p = tmp_path / "plan.json"
    plan_p.write_text(json.dumps(plan_doc), encoding="utf-8")
    plan = load_analysis_plan(plan_p)
    analysis = derive_analysis(plan, source_root=tmp_path)
    out_json = write_analysis(analysis, tmp_path / "out")

    loaded = load_analysis(out_json)
    verified = verify_analysis(out_json, plan=plan, source_root=tmp_path)
    assert verified.source_binding_tier == "verified_original_sources"
    assert loaded.source_binding_tier == "schema_digest_only_unverified"

    doc: dict[str, Any] = analysis.to_dict()
    c0, c1, c2 = doc["contrasts"][0], doc["contrasts"][1], doc["contrasts"][2]
    assert c0["marginal_arm_a"]["scope"] == "scheduled_strategy_cost_per_successful_answer"
    assert (
        c1["marginal_arm_b"]["scope"]
        == "observation_scoped_cost_per_successful_answer(population=scheduled)"
    )
    assert (
        c2["marginal_arm_a"]["scope"]
        == "observation_scoped_cost_per_successful_answer(population=applicable)"
    )

    def _write_rehashed(tampered: dict[str, Any], name: str) -> Path:
        tampered["content_sha256"] = fingerprint(
            {k: v for k, v in tampered.items() if k != "content_sha256"}
        )
        path = tmp_path / f"{name}.json"
        path.write_text(canonical(tampered), encoding="utf-8")
        return path

    # 1. Unknown population identifier must be rejected on standalone load without leaking canary
    canary = "synthetic_private_canary"
    bad_canary: dict[str, Any] = deepcopy(doc)
    bad_canary["contrasts"][2]["marginal_arm_a"]["scope"] = (
        f"observation_scoped_cost_per_successful_answer(population={canary})"
    )
    canary_path = _write_rehashed(bad_canary, "bad_canary")
    with pytest.raises(StatisticsError) as canary_exc:
        load_analysis(canary_path)
    assert canary not in str(canary_exc.value)

    # 2. Scheduled strategy scope requires scheduled population
    bad_sched_on_app: dict[str, Any] = deepcopy(doc)
    bad_sched_on_app["contrasts"][2]["marginal_arm_a"]["scope"] = (
        "scheduled_strategy_cost_per_successful_answer"
    )
    with pytest.raises(StatisticsError):
        load_analysis(_write_rehashed(bad_sched_on_app, "bad_sched_on_app"))

    # 3. Observation-scoped population must match contrast declared population
    bad_mismatch_a: dict[str, Any] = deepcopy(doc)
    bad_mismatch_a["contrasts"][2]["marginal_arm_a"]["scope"] = (
        "observation_scoped_cost_per_successful_answer(population=completed)"
    )
    with pytest.raises(StatisticsError):
        load_analysis(_write_rehashed(bad_mismatch_a, "bad_mismatch_a"))

    bad_mismatch_b: dict[str, Any] = deepcopy(doc)
    bad_mismatch_b["contrasts"][0]["marginal_arm_b"]["scope"] = (
        "observation_scoped_cost_per_successful_answer(population=applicable)"
    )
    with pytest.raises(StatisticsError):
        load_analysis(_write_rehashed(bad_mismatch_b, "bad_mismatch_b"))
