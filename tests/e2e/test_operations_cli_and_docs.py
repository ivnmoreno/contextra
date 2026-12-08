from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from contextra import (
    OPERATIONAL_PLAN_SCHEMA,
    OPERATIONAL_STUDY_SCHEMA,
    load_operational_plan,
    load_operational_study,
    verify_operational_study,
)
from contextra.cli import main
from contextra.jsonio import as_array, as_object, loads

ROOT = Path(__file__).parents[2]


def test_cli_operate_run_inspect_verify_and_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    sample_plan = ROOT / "examples" / "operations" / "sample_plan.json"
    source_root = ROOT / "examples" / "operations"
    out_dir = tmp_path / "op-bundle"

    rc = main(
        [
            "operate",
            str(sample_plan),
            "--source-root",
            str(source_root),
            "--output-dir",
            str(out_dir),
            "--format",
            "summary",
        ]
    )
    assert rc == 0
    out_txt = capsys.readouterr().out
    assert "status=complete" in out_txt
    assert "tier=verified_original_sources" in out_txt
    assert (out_dir / "study.json").is_file()
    assert (out_dir / "study.md").is_file()
    assert (out_dir / "publication_marker.json").is_file()

    # Standalone --inspect matches API load_operational_study tier.
    rc_ins = main(["operate", "--inspect", str(out_dir / "study.json"), "--format", "json"])
    assert rc_ins == 0
    inspected_json = as_object(loads(capsys.readouterr().out))
    assert inspected_json["schema"] == OPERATIONAL_STUDY_SCHEMA
    assert inspected_json["source_binding_tier"] == "schema_digest_only_unverified"
    api_ins = load_operational_study(out_dir / "study.json")
    assert api_ins.content_sha256 == inspected_json["content_sha256"]

    # Source-bound --verify matches API verify_operational_study.
    rc_ver = main(
        [
            "operate",
            str(sample_plan),
            "--source-root",
            str(source_root),
            "--verify",
            str(out_dir / "study.json"),
            "--format",
            "summary",
        ]
    )
    assert rc_ver == 0
    ver_out = capsys.readouterr().out
    assert "status=verified" in ver_out
    assert "tier=verified_original_sources" in ver_out

    api_ver = verify_operational_study(
        out_dir / "study.json",
        plan=load_operational_plan(sample_plan),
        source_root=source_root,
    )
    assert api_ver.source_binding_tier == "verified_original_sources"
    assert len(as_array(inspected_json["conditions"])) == 11

    # Invalid flag combinations and tampered verification -> exit code 2.
    assert (
        main(
            [
                "operate",
                "--inspect",
                str(out_dir / "study.json"),
                "--verify",
                str(out_dir / "study.json"),
            ]
        )
        == 2
    )
    assert (
        main(
            [
                "operate",
                "--inspect",
                str(out_dir / "study.json"),
                "--authorize-external",
            ]
        )
        == 2
    )
    assert (
        main(
            [
                "operate",
                str(sample_plan),
                "--source-root",
                str(source_root),
                "--verify",
                str(out_dir / "study.json"),
                "--authorize-external",
            ]
        )
        == 2
    )
    assert main(["operate", str(sample_plan), "--source-root", str(source_root)]) == 2
    # Already existing output_dir -> exit code 2.
    assert (
        main(
            [
                "operate",
                str(sample_plan),
                "--source-root",
                str(source_root),
                "--output-dir",
                str(out_dir),
            ]
        )
        == 2
    )

    # Missing invocation-time authorization -> exit code 3.
    ext_plan = tmp_path / "ext_plan.json"
    ext_plan.write_text(
        json.dumps(
            {
                "schema": OPERATIONAL_PLAN_SCHEMA,
                "workload_id": "cli-ext",
                "profile_refs": [
                    {
                        "scenario_id": "ref-015-high-volume-concurrency",
                        "catalogue_ref": "REF-015",
                    }
                ],
                "snapshots": [
                    {
                        "snapshot_id": "s1",
                        "lineage_id": "base",
                        "epoch": 1,
                        "source_kind": "builtin",
                        "builtin": "reference-v1",
                    }
                ],
                "budgets": {
                    "max_logical_slots": 10,
                    "max_generation_attempts": 10,
                    "max_study_deadline_seconds": 30.0,
                    "max_admitted_source_bytes": 1_000_000,
                },
                "conditions": [
                    {
                        "condition_id": "ext",
                        "phase": "reliability_recovery",
                        "strategy": "full_context",
                        "config": {
                            "provider": {
                                "kind": "openai_compatible",
                                "openai_compatible": {
                                    "base_url": "http://127.0.0.1:9/v1/chat/completions",
                                    "model": "m",
                                    "authorize_external_requests": True,
                                    "authorize_loopback_http": True,
                                },
                            }
                        },
                        "epochs": [{"epoch_id": "e1", "snapshot_id": "s1"}],
                        "lanes": 1,
                        "max_active_lanes": 1,
                        "repetitions": 1,
                        "query_schedule": "dataset_order",
                        "evaluator": "eval-v1",
                        "rate_limit": {"policy": "min-inter-start-ns-v1", "min_inter_start_ns": 0},
                        "retry": {
                            "policy": "none",
                            "max_attempts_per_slot": 1,
                            "base_delay_ms": 0,
                            "max_delay_ms": 0,
                        },
                        "external_disclosure": {
                            "authorize_external_requests": True,
                            "authorize_corpus_transmission": True,
                            "authorize_repeated_sends": False,
                            "authorize_loopback_http": True,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert (
        main(
            [
                "operate",
                str(ext_plan),
                "--source-root",
                str(source_root),
                "--output-dir",
                str(tmp_path / "ext-out"),
            ]
        )
        == 3
    )

    # Pre-commit KeyboardInterrupt -> exit code 130.
    import contextra.operations as ops_mod

    def _interrupt(*_a: object, **_k: object) -> object:
        raise KeyboardInterrupt

    monkeypatch.setattr(ops_mod, "run_operational_study", _interrupt)
    assert (
        main(
            [
                "operate",
                str(sample_plan),
                "--source-root",
                str(source_root),
                "--output-dir",
                str(tmp_path / "int-out"),
            ]
        )
        == 130
    )


def test_cli_operate_inspect_verify_json_and_arg_error_branches(tmp_path: Path) -> None:
    sample_plan = ROOT / "examples" / "operations" / "sample_plan.json"
    source_root = ROOT / "examples" / "operations"
    out_dir = tmp_path / "cli-json-out"

    # Run with --format json.
    rc = main(
        [
            "operate",
            str(sample_plan),
            "--source-root",
            str(source_root),
            "--output-dir",
            str(out_dir),
            "--format",
            "json",
        ]
    )
    assert rc == 0

    # Verify with --format json.
    assert (
        main(
            [
                "operate",
                str(sample_plan),
                "--source-root",
                str(source_root),
                "--verify",
                str(out_dir / "study.json"),
                "--format",
                "json",
            ]
        )
        == 0
    )

    # Inspect with --format json.
    assert main(["operate", "--inspect", str(out_dir / "study.json"), "--format", "json"]) == 0

    # Invalid flag combinations -> exit code 2.
    assert main(["operate", "--inspect", str(out_dir / "study.json"), str(sample_plan)]) == 2
    assert main(["operate", str(sample_plan)]) == 2
    assert main(["operate", str(sample_plan), "--source-root", str(source_root)]) == 2
    assert (
        main(
            [
                "operate",
                str(sample_plan),
                "--source-root",
                str(source_root),
                "--verify",
                str(out_dir / "study.json"),
                "--authorize-external",
            ]
        )
        == 2
    )


def test_offline_demo_and_docs_tutorial_ci_integrity() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "operations_offline_demo.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "tier=verified_original_sources" in proc.stdout

    # Docs and CI coverage checks.
    for doc_rel in (
        "README.md",
        "CHANGELOG.md",
        "roadmap.md",
        "docs/cli-reference.md",
        "docs/python-api.md",
        "docs/schemas-and-metrics.md",
        "docs/security-privacy-and-exports.md",
        "docs/getting-started.md",
        "docs/troubleshooting.md",
    ):
        txt = (ROOT / doc_rel).read_text(encoding="utf-8")
        assert ("operate" in txt) or ("operations" in txt) or ("operational-study/1" in txt), (
            f"{doc_rel} missing M11 docs"
        )

    ci_txt = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "workflow_dispatch" in ci_txt
    assert "operations_offline_demo.py" in ci_txt
    assert "contextra operate" in ci_txt
    assert "ref013-epoch1-v1" in ci_txt

    # Canonical single tutorial CSP and M11 chapter integrity check.
    tut = (ROOT / "assets" / "tutorials" / "tutorial.html").read_text(encoding="utf-8")
    assert "default-src 'none'" in tut
    assert 'id="operations"' in tut
    assert "Operational benchmarks (M11)" in tut
    assert "m11-output" in tut
    # Ensure zero external scripts or network resource tags inside tutorial HTML.
    assert not re.search(r"<script[^>]+src\s*=", tut, re.IGNORECASE)
    assert not re.search(r'<img[^>]+src\s*=\s*["\']https?://', tut, re.IGNORECASE)
    assert not re.search(r'<link[^>]+href\s*=\s*["\']https?://', tut, re.IGNORECASE)
    # Every internal nav href target exists.
    nav_targets = re.findall(r"<nav[^>]*>.*?</nav>", tut, re.DOTALL)
    assert nav_targets
    for href in re.findall(r'href="#([^"]+)"', nav_targets[0]):
        assert f'id="{href}"' in tut
