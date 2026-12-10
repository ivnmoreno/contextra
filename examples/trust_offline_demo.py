"""Run and verify the installed 53-slot M12 offline trust reference workload."""

from __future__ import annotations

import argparse
import shutil
from importlib.resources import as_file, files
from pathlib import Path

import contextra

TRUST_FILES = (
    "sample_plan.json",
    "clean_documents.jsonl",
    "injected_documents.jsonl",
    "poisoned_documents.jsonl",
    "questions.jsonl",
    "evaluator_truth.json",
)


def _materialize_packaged_inputs(dest: Path) -> Path:
    dest.mkdir()
    pkg_dir = files("contextra").joinpath("data", "trust-ref-v1")
    with as_file(pkg_dir) as src_root:
        for name in TRUST_FILES:
            shutil.copyfile(src_root / name, dest / name)
    return dest / "sample_plan.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("trust-demo-run"))
    root: Path = parser.parse_args().output_dir
    root.mkdir()

    inputs_dir = root / "inputs"
    bundle_dir = root / "bundle"
    plan_path = _materialize_packaged_inputs(inputs_dir)

    plan = contextra.load_trust_plan(plan_path)
    study = contextra.run_trust_study(plan, source_root=inputs_dir, output_dir=bundle_dir)

    inspected = contextra.load_trust_study(bundle_dir / "study.json")
    verified = contextra.verify_trust_study(
        bundle_dir / "study.json",
        plan=plan,
        source_root=inputs_dir,
    )

    payload = verified.to_dict()
    metrics = payload["metrics"]
    assert isinstance(metrics, dict)
    qr = metrics["quality_resources"]
    auth = metrics["authorization"]
    assert isinstance(qr, dict) and isinstance(auth, dict)
    sc = qr["status_counts"]
    hr = qr["hybrid_routes"]
    assert isinstance(sc, dict) and isinstance(hr, dict)

    if (
        qr["scheduled_slots"] != 53
        or sc["completed"] != 49
        or sc["denied_empty_view"] != 4
        or sc["blocked_policy"] != 0
        or auth["total_violations"] != 0
        or hr.get("full_context") != 12
        or hr.get("lexical_rag") != 1
    ):
        raise RuntimeError("Unexpected 53-slot M12 trust reference outcome")

    if inspected.source_binding_tier != "schema_digest_only_unverified":
        raise RuntimeError("Unexpected inspect binding tier")
    if verified.source_binding_tier != "verified_sources_recorded_response_evidence":
        raise RuntimeError("Unexpected verify binding tier")
    if study.content_sha256 != verified.content_sha256:
        raise RuntimeError("Study content SHA-256 mismatch across verification")

    print(
        "M12 trust reference scheduled "
        f"{qr['scheduled_slots']} slots "
        f"(completed={sc['completed']}, denied_empty={sc['denied_empty_view']}, "
        f"violations={auth['total_violations']}, "
        f"hybrid_routes=full:{hr['full_context']}/lexical:{hr['lexical_rag']})."
    )
    print(
        f"Inspect tier: {inspected.source_binding_tier}; "
        f"Verify tier: {verified.source_binding_tier}"
    )
    print(f"Verified 3-file bundle at {bundle_dir}")


if __name__ == "__main__":
    main()
