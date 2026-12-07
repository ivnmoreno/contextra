"""Demonstrate offline schema-2 retrieval experiments and M9 study verification."""

from __future__ import annotations

import argparse
from pathlib import Path

import contextra


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("retrieval-demo-run"))
    parser.add_argument("--full-suite", action="store_true")
    args = parser.parse_args()
    root: Path = args.output_dir
    root.mkdir()

    # 1. Inspect the frozen 58-run M9 retrieval suite metadata without execution.
    suite_def = contextra.get_suite("retrieval")
    scheduled_obs = sum(entry.expected_observations() for entry in suite_def.entries)
    if len(suite_def.entries) != 58 or scheduled_obs != 774:
        raise RuntimeError("Unexpected retrieval suite schedule")

    # 2. Run a schema-2 fusion + window + identifier + rerank configuration on REF-007.
    cfg = contextra.load_config("retrieval/fusion_window_code.toml")
    res = contextra.run_experiment(cfg, output_dir=root / "runs")
    run_id = str(res.run["run_id"])
    result_path = root / "runs" / run_id / "result.json"

    dataset = contextra.load_builtin_dataset("ref007-python-r1-v1")
    ref_profile = contextra.load_builtin_reference_profile("ref007-python-r1-v1", dataset=dataset)
    code_profile = contextra.load_builtin_code_profile(
        "ref007-python-r1-v1", dataset=dataset, reference_profile=ref_profile
    )

    # 3. Evaluate with eval-v2 (marks window passage ranking noncanonical_segmentation)
    # and derive code-report.
    ev = contextra.evaluate_result(
        result_path, dataset=dataset, profile=ref_profile, evaluator="eval-v2"
    )
    contextra.write_evaluation(ev, root / "eval")
    code_rep = contextra.derive_code_report(
        result_path, dataset=dataset, reference_profile=ref_profile, code_profile=code_profile
    )
    code_path = contextra.write_code_report(code_rep, root / "code")
    contextra.verify_code_report(
        code_path,
        result_path,
        dataset=dataset,
        reference_profile=ref_profile,
        code_profile=code_profile,
    )

    # 4. Confirm generic projection/economics fail closed on contextra.result/5.
    try:
        contextra.project_run(result_path)
    except contextra.ReportingError:
        pass
    else:
        raise RuntimeError("Expected ReportingError for contextra.result/5 projection")

    print(
        f"M9 schema-2 smoke verified ({len(suite_def.entries)} runs / {scheduled_obs} obs "
        f"registered in 'retrieval' suite); code companion at {code_path}"
    )

    if args.full_suite:
        suite_res = contextra.run_suite("retrieval", root / "suite", evaluate=True)
        study = contextra.verify_retrieval_study(
            root / "suite" / "retrieval_study.json", root / "suite"
        )
        print(
            f"Full M9 retrieval suite verified: {len(suite_res.entries)} runs, "
            f"content_sha256={study.content_sha256}"
        )


if __name__ == "__main__":
    main()
