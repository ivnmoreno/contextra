"""Run and verify the installed M13 expanded catalogue suite (120 slots offline)."""

import argparse
from pathlib import Path

import contextra
from contextra.catalogue_report import catalogue_report_serialized_bytes
from contextra.catalogue_workload import (
    MAX_CATALOGUE_TOTAL_OUTPUT_BYTES,
    CatalogueBoundTracker,
)


def run_catalogue_demo(
    root: Path,
    *,
    max_output_bytes: int = MAX_CATALOGUE_TOTAL_OUTPUT_BYTES,
    tracker: CatalogueBoundTracker | None = None,
) -> CatalogueBoundTracker:
    """Execute the offline M13 catalogue suite and verify companion artifacts under bounds."""
    active_tracker = (
        tracker if tracker is not None else CatalogueBoundTracker(max_output_bytes=max_output_bytes)
    )
    suite = contextra.run_suite(
        "catalogue",
        root / "suite",
        evaluate=True,
        _catalogue_tracker=active_tracker,
    )
    scheduled = sum(entry.configured_observations for entry in suite.entries)
    completed = sum(entry.completed_observations for entry in suite.entries)
    incompatible = sum(entry.incompatible_observations for entry in suite.entries)
    if scheduled != 120 or completed != 112 or incompatible != 8 or len(suite.entries) != 4:
        raise RuntimeError(
            f"Unexpected catalogue suite counts: scheduled={scheduled}, "
            f"completed={completed}, incompatible={incompatible}"
        )

    suite_def = contextra.get_suite("catalogue")
    for spec_entry, entry in zip(suite_def.entries, suite.entries, strict=True):
        dataset = contextra.load_builtin_dataset(spec_entry.source_spec)
        ref_profile = contextra.load_builtin_reference_profile(
            spec_entry.source_spec, dataset=dataset
        )
        cat_profile = contextra.load_builtin_catalogue_profile(
            spec_entry.source_spec, dataset=dataset, reference_profile=ref_profile
        )
        companion = contextra.derive_catalogue_report(
            entry.result_path,
            dataset=dataset,
            reference_profile=ref_profile,
            catalogue_profile=cat_profile,
        )
        active_tracker.check_and_add_output(catalogue_report_serialized_bytes(companion))
        out_path = contextra.write_catalogue_report(companion, root / f"verify-{entry.entry_id}")
        inspected = contextra.load_catalogue_report(out_path)
        if inspected.verification_tier != "schema_digest_only":
            raise RuntimeError("Expected schema_digest_only tier on standalone inspection")
        verified = contextra.verify_catalogue_report(
            out_path,
            entry.result_path,
            dataset=dataset,
            reference_profile=ref_profile,
            catalogue_profile=cat_profile,
        )
        if verified.verification_tier != "verified_original_source_join":
            raise RuntimeError("Expected verified_original_source_join tier on verification")

    print(
        f"M13 catalogue suite executed {scheduled} slots across {len(suite.entries)} entries "
        f"({completed} completed, {incompatible} incompatible)."
    )
    print(
        "Offline extractive-v1 / hash-bow-v1 verification only; provisional human reviews pending."
    )
    return active_tracker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("catalogue-demo-run"))
    parser.add_argument(
        "--max-output-bytes",
        type=int,
        default=MAX_CATALOGUE_TOTAL_OUTPUT_BYTES,
    )
    args = parser.parse_args()
    root: Path = args.output_dir
    root.mkdir()
    run_catalogue_demo(root, max_output_bytes=args.max_output_bytes)


if __name__ == "__main__":
    main()
