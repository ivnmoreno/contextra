"""Run a static REF-014 benchmark from an installed package."""

import argparse
from pathlib import Path

import contextra


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("cag-demo-run"))
    root: Path = parser.parse_args().output_dir
    root.mkdir()

    workload = contextra.generate_scenario_dataset(
        "ref-014-repeated-query-caching", seed=140, split="evaluation"
    )
    contextra.write_generated_dataset(workload, root / "workload")
    config = contextra.load_config(root / "workload" / "config.toml")
    result = contextra.run_experiment(config, output_dir=root / "runs")
    result_path = root / "runs" / str(result.run["run_id"]) / "result.json"

    evaluation = contextra.evaluate_result(
        result_path,
        dataset=workload.dataset,
        profile=workload.reference_profile,
        evaluator="eval-v2",
    )
    contextra.write_evaluation(evaluation, root / "evaluation")
    pricing = contextra.load_pricing(Path(__file__).with_name("cag") / "pricing.json")
    economics = contextra.derive_economics(
        result_path,
        dataset=workload.dataset,
        pricing=pricing,
        evaluator="eval-v2",
        profile=workload.reference_profile,
        evaluation=evaluation,
    )
    contextra.write_economics(economics, root / "economics")
    projection = contextra.project_run(
        result_path,
        dataset=workload.dataset,
        evaluator="eval-v2",
        profile=workload.reference_profile,
        evaluation=evaluation,
        pricing=pricing,
    )
    comparison = contextra.compare_runs(
        [projection, projection], strategy_pairs=[("full_context", "cag")]
    )
    for name, artifact in (("projection", projection), ("comparison", comparison)):
        bundle = contextra.write_export_bundle(artifact, root / name)
        verified = contextra.verify_bundle(bundle)
        print(f"{name}: {verified.artifact_schema} at {bundle}")
    print(f"Result: {result_path}")


if __name__ == "__main__":
    main()
