"""Run and verify the installed REF-004 offline workload."""

import argparse
from importlib.resources import files
from pathlib import Path

import contextra


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("multilingual-demo-run"))
    root: Path = parser.parse_args().output_dir
    root.mkdir()

    suite = contextra.run_suite("multilingual", root / "suite", evaluate=True)
    total = sum(entry.configured_observations for entry in suite.entries)
    if total != 168 or len(suite.entries) != 7:
        raise RuntimeError("Unexpected REF-004 population")
    entry = suite.entries[-1]
    dataset = contextra.load_builtin_dataset(entry.entry_id)
    profile = contextra.load_builtin_reference_profile(entry.entry_id, dataset=dataset)
    # Copy the installed profile for the equivalent CLI export and replay commands.
    packaged = files("contextra").joinpath("data", entry.entry_id, "profile.json")
    with (root / "reference_profile.json").open("xb") as stream:
        stream.write(packaged.read_bytes())

    evaluation = contextra.evaluate_result(
        entry.result_path, dataset=dataset, profile=profile, evaluator="eval-v2"
    )
    projection = contextra.project_run(
        entry.result_path,
        dataset=dataset,
        profile=profile,
        evaluator="eval-v2",
        evaluation=evaluation,
    )
    bundle = contextra.write_export_bundle(projection, root / "projection")
    contextra.verify_bundle(bundle)
    companion = contextra.derive_language_report(
        entry.result_path, dataset=dataset, profile=profile, projection=bundle / "report.json"
    )
    path = contextra.write_language_report(companion, root / "language")
    contextra.verify_language_report(
        path, entry.result_path, dataset=dataset, profile=profile, projection=bundle / "report.json"
    )
    print(f"REF-004 scheduled {total} observations across {len(suite.entries)} conditions.")
    print("Offline extractive and hash fixtures. Linguistic review pending.")
    print(f"Source-verified companion at {path}")


if __name__ == "__main__":
    main()
