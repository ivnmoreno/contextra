"""Offline operational benchmarking demonstration for REF-013, REF-014, and REF-015."""

from __future__ import annotations

import tempfile
from pathlib import Path

from contextra import (
    load_operational_plan,
    load_operational_study,
    render_operational_study_markdown,
    run_operational_study,
    verify_operational_study,
)
from contextra.jsonio import as_array, as_object


def main() -> None:
    source_root = Path(__file__).resolve().parent / "operations"
    plan_path = source_root / "sample_plan.json"
    plan = load_operational_plan(plan_path)

    with tempfile.TemporaryDirectory() as tmp_dir:
        out_dir = Path(tmp_dir) / "study-bundle"
        study = run_operational_study(plan, source_root=source_root, output_dir=out_dir)
        standalone = load_operational_study(out_dir / "study.json")
        verified = verify_operational_study(
            out_dir / "study.json", plan=plan, source_root=source_root
        )
        assert standalone.source_binding_tier == "schema_digest_only_unverified"
        assert verified.source_binding_tier == "verified_original_sources"
        assert study.content_sha256 == verified.content_sha256

        doc = verified.to_dict()
        totals = as_object(doc["study_totals"])
        print(
            f"study_id={verified.study_id} state={verified.publication_state} "
            f"tier={verified.source_binding_tier} scheduled={totals['scheduled_slots']} "
            f"completed={totals['completed_slots']} attempts={totals['total_physical_attempts']}"
        )
        for cond_raw in as_array(doc["conditions"]):
            cond = as_object(cond_raw)
            cnt = as_object(cond["counts"])
            conc = as_object(cond["concurrency"])
            econ = as_object(cond["economics"])
            print(
                f"  {cond['condition_alias']} phase={cond['phase']} strategy={cond['strategy']} "
                f"completed={cnt['completed_slots']}/{cnt['scheduled_slots']} "
                f"peak_lanes={conc['peak_active_lanes']} total={econ['complete_total']}"
            )
        md_preview = render_operational_study_markdown(verified)
        assert "Snapshot Epoch Diffs" in md_preview


if __name__ == "__main__":
    main()
