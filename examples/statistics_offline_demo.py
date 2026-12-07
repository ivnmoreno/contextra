"""Offline Feature 013 (M10) statistical analysis demonstration.

Runs purely offline with zero network calls:
1. Executes paired Full Context and Lexical RAG offline runs (`result/3`).
2. Evaluates `eval-v2` + derives `contextra.economics/1` using `pricing.json`.
3. Builds a declarative `contextra.analysis-plan/1` comparing quality, latency, and break-even.
4. Derives, publishes (`analysis.json` + `analysis.md`), loads, and source-verifies the analysis.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

from contextra import (
    derive_analysis,
    derive_economics,
    evaluate_result,
    load_analysis,
    load_analysis_plan,
    load_config,
    load_dataset,
    load_pricing,
    load_reference_profile,
    run_experiment,
    verify_analysis,
    write_analysis,
    write_economics,
    write_evaluation,
)
from contextra.jsonio import as_object, canonical


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    examples_dir = Path(__file__).resolve().parent
    eval_demo = examples_dir / "evaluation-demo"
    pricing_src = examples_dir / "economics-demo" / "pricing.json"

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        dataset = load_dataset(eval_demo / "dataset")
        profile = load_reference_profile(eval_demo / "profile.json", dataset=dataset)
        pricing = load_pricing(pricing_src)

        ds_dest = root / "dataset"
        for src_item in (eval_demo / "dataset").iterdir():
            if src_item.is_file():
                ds_dest.mkdir(parents=True, exist_ok=True)
                (ds_dest / src_item.name).write_bytes(src_item.read_bytes())
        prof_local = root / "profile.json"
        prof_local.write_bytes((eval_demo / "profile.json").read_bytes())

        result = run_experiment(load_config(eval_demo / "config.toml"))
        res_path = root / "run.json"
        res_path.write_text(canonical(result.to_dict()), encoding="utf-8")

        eval_art = evaluate_result(res_path, dataset=dataset, profile=profile, evaluator="eval-v2")
        eval_dir = root / "eval_out"
        eval_path = write_evaluation(eval_art, eval_dir)

        econ_art = derive_economics(
            res_path,
            dataset=dataset,
            pricing=pricing,
            evaluator="eval-v2",
            profile=profile,
            evaluation=eval_art,
        )
        econ_dir = root / "econ_out"
        write_economics(econ_art, econ_dir)
        econ_path = econ_dir / "economics.json"

        pricing_local = root / "pricing.json"
        pricing_local.write_text(pricing_src.read_text(encoding="utf-8"), encoding="utf-8")

        plan_dict = {
            "schema": "contextra.analysis-plan/1",
            "sources": [
                {
                    "source_id": "offline-eval-demo",
                    "result_path": "run.json",
                    "result_sha256": _sha256_file(res_path),
                    "dataset": {"path": "dataset"},
                    "evaluator": "eval-v2",
                    "reference_profile": {"path": "profile.json"},
                    "evaluation_path": str(eval_path.relative_to(root)),
                    "evaluation_sha256": _sha256_file(eval_path),
                    "pricing_path": "pricing.json",
                    "pricing_sha256": _sha256_file(pricing_local),
                    "economics_path": str(econ_path.relative_to(root)),
                    "economics_sha256": _sha256_file(econ_path),
                }
            ],
            "arms": [
                {
                    "arm_id": "fc",
                    "strategy_id": "full_context",
                    "source_ids": ["offline-eval-demo"],
                },
                {"arm_id": "lr", "strategy_id": "lexical_rag", "source_ids": ["offline-eval-demo"]},
            ],
            "contrasts": [
                {
                    "contrast_id": "quality-cov",
                    "arm_a": "fc",
                    "arm_b": "lr",
                    "metric": "component_coverage",
                    "population": "applicable",
                    "methods": ["descriptive", "paired-sign-flip-mean-v1"],
                },
                {
                    "contrast_id": "latency-e2e",
                    "arm_a": "fc",
                    "arm_b": "lr",
                    "metric": "latency_end_to_end_ms",
                    "population": "scheduled",
                    "methods": ["descriptive", "paired-unit-percentile-v1"],
                },
            ],
            "design": {
                "target_scope": "finite_workload",
                "sampling_declaration": "fixed_benchmark",
                "missingness_policy": "strict_complete_pairs",
            },
            "economics": {
                "break_even_pairs": [
                    {
                        "pair_id": "be-fc-lr",
                        "arm_a": "fc",
                        "arm_b": "lr",
                        "horizons": [10, 100, 1000],
                        "stationary_marginal_assumed": True,
                    }
                ]
            },
            "pareto": [
                {
                    "pareto_id": "pareto-offline",
                    "arm_ids": ["fc", "lr"],
                    "objectives": [
                        {"metric": "completed_outcome_success", "direction": "maximize"},
                        {"metric": "latency_end_to_end_ms", "direction": "minimize"},
                    ],
                }
            ],
        }
        plan_path = root / "plan.json"
        plan_path.write_text(json.dumps(plan_dict, indent=2), encoding="utf-8")

        plan = load_analysis_plan(plan_path)
        analysis = derive_analysis(plan, source_root=root)
        published_json = write_analysis(analysis, root / "published")

        unverified = load_analysis(published_json)
        verified = verify_analysis(published_json, plan=plan, source_root=root)

        doc = verified.to_dict()
        da = as_object(doc["design_assessment"])
        print(
            f"Derived {verified.schema}: warrant={da['scientific_warrant']} "
            f"unverified_tier={unverified.source_binding_tier} "
            f"verified_tier={verified.source_binding_tier} "
            f"sha256={verified.content_sha256[:16]}"
        )


if __name__ == "__main__":
    main()
