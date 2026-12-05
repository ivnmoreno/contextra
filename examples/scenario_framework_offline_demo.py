"""Offline M6 demonstration: scenario discovery, generation, sufficiency eval-v2, and smoke."""

from __future__ import annotations

import tempfile
from pathlib import Path

import contextra


def main() -> None:
    scenarios = contextra.list_scenarios()
    by_status: dict[str, int] = {}
    for sc in scenarios:
        by_status[sc.support_status] = by_status.get(sc.support_status, 0) + 1
    print(f"Registered scenarios: total={len(scenarios)} statuses={by_status}")

    curated = contextra.load_builtin_dataset("semantic-v1")
    curated_inst = contextra.instantiate_scenario("ref-005-multi-doc-evidence", curated)
    print(
        f"Curated REF-005 instance: {curated_inst.instance_id} "
        f"docs={curated_inst.measured_workload.document_count} "
        f"max_gold_docs={curated_inst.measured_workload.max_gold_docs_per_question}"
    )

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        workload = contextra.generate_scenario_dataset(
            "ref-005-multi-doc-evidence",
            seed=7,
            split="validation",
            dimensions={
                "document_count": 6,
                "question_count": 2,
                "evidence_docs_per_question": 2,
                "include_alternative_route": True,
            },
        )
        ds_dir = contextra.write_generated_dataset(workload, work / "ref005-val")
        cfg = contextra.load_config(ds_dir / "config.toml")
        contextra.run_experiment(cfg, output_dir=work / "runs")
        result_path = next((work / "runs").glob("*/result.json"))

        evaluation = contextra.evaluate_result(
            result_path,
            dataset=workload.dataset,
            profile=workload.reference_profile,
            evaluator="eval-v2",
        )
        eval_data = evaluation.to_dict()
        print(
            f"Evaluation schema: {eval_data['schema']} "
            f"digest={str(eval_data['content_sha256'])[:16]}"
        )

        suite_res = contextra.run_suite("smoke", work / "smoke-suite", evaluate=True)
        print(
            f"Smoke suite: schema={suite_res.schema} entries={len(suite_res.entries)} "
            f"summary={suite_res.summary_path.name}"
        )


if __name__ == "__main__":
    main()
