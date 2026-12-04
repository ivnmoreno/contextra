"""Offline M5 demonstration: project, compare, export 5-file bundles, and verify."""

from __future__ import annotations

import tempfile
from pathlib import Path

import contextra


def main() -> None:
    here = Path(__file__).resolve().parent
    eval_demo = here / "evaluation-demo"
    if not eval_demo.exists():
        eval_demo = here.parent / "examples" / "evaluation-demo"
    pricing_path = here / "economics-demo" / "pricing.json"
    if not pricing_path.exists():
        pricing_path = here.parent / "examples" / "economics-demo" / "pricing.json"

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        config = contextra.load_config(eval_demo / "config.toml")
        contextra.run_experiment(config, output_dir=work / "runs")
        result_path = next((work / "runs").glob("*/result.json"))

        dataset = contextra.load_dataset(eval_demo / "dataset")
        profile = contextra.load_reference_profile(eval_demo / "profile.json", dataset=dataset)
        pricing = contextra.load_pricing(pricing_path)
        evaluation = contextra.evaluate_result(
            result_path, dataset=dataset, profile=profile, evaluator="eval-v2"
        )

        proj_v1 = contextra.project_run(
            result_path, dataset=dataset, evaluator="eval-v1", pricing=pricing
        )
        proj_v2 = contextra.project_run(
            result_path,
            dataset=dataset,
            evaluator="eval-v2",
            profile=profile,
            evaluation=evaluation,
            pricing=pricing,
        )

        eval_sensitivity = contextra.compare_runs([proj_v1, proj_v2])
        strategy_controlled = contextra.compare_runs(
            [proj_v2, proj_v2], strategy_pairs=[("full_context", "lexical_rag")]
        )

        proj_bundle = work / "projection-bundle"
        cmp_bundle = work / "comparison-bundle"
        contextra.write_export_bundle(proj_v2, proj_bundle)
        contextra.write_export_bundle(strategy_controlled, cmp_bundle)

        v_proj = contextra.verify_bundle(proj_bundle)
        v_cmp = contextra.verify_bundle(cmp_bundle)

        print(f"Projection schema: {proj_v2.schema} tier={proj_v2.evidence_tier}")
        print(f"Projection SHA-256: {v_proj.artifact_content_sha256}")
        print(
            f"Evaluator sensitivity comparison: {eval_sensitivity.classification} "
            f"sha256={eval_sensitivity.content_sha256}"
        )
        print(
            f"Controlled strategy comparison: {strategy_controlled.classification} "
            f"sha256={v_cmp.artifact_content_sha256}"
        )
        print(f"Bundle integrity scope: {v_proj.integrity_scope}")


if __name__ == "__main__":
    main()
