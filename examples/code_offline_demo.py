"""Run and verify the installed REF-007 offline code-workload suite."""

import argparse
from importlib.resources import files
from pathlib import Path

import contextra


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("code-demo-run"))
    root: Path = parser.parse_args().output_dir
    root.mkdir()

    suite = contextra.run_suite("code", root / "suite", evaluate=True)
    total = sum(entry.configured_observations for entry in suite.entries)
    if total != 192 or len(suite.entries) != 3:
        raise RuntimeError("Unexpected REF-007 population")

    entry = suite.entries[0]
    dataset = contextra.load_builtin_dataset(entry.entry_id)
    ref_profile = contextra.load_builtin_reference_profile(entry.entry_id, dataset=dataset)
    code_profile = contextra.load_builtin_code_profile(
        entry.entry_id, dataset=dataset, reference_profile=ref_profile
    )

    # Read-only numbered line inspection of a logical source document without execution.
    preview = contextra.view_code_lines(dataset, "src/harbor/quotas.py", start_line=11, end_line=23)
    if "compute_pilot_fee" not in preview:
        raise RuntimeError("Expected compute_pilot_fee in source line preview")

    for filename in ("profile.json", "code-profile.json"):
        packaged = files("contextra").joinpath("data", entry.entry_id, filename)
        with (root / filename).open("xb") as stream:
            stream.write(packaged.read_bytes())

    companion = contextra.derive_code_report(
        entry.result_path,
        dataset=dataset,
        reference_profile=ref_profile,
        code_profile=code_profile,
    )
    report_path = contextra.write_code_report(companion, root / "code")
    contextra.verify_code_report(
        report_path,
        entry.result_path,
        dataset=dataset,
        reference_profile=ref_profile,
        code_profile=code_profile,
    )
    print(f"REF-007 scheduled {total} observations across {len(suite.entries)} snapshots.")
    print("Offline extractive/hash-bow smoke only (zero code execution). Review pending.")
    print(f"Source-verified companion at {report_path}")


if __name__ == "__main__":
    main()
