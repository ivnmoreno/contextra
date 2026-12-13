"""End-to-end tests for `contextra catalogue` CLI, demo, and docs (AC-016-01, 15, 17, 18)."""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from contextra.cli import main
from contextra.jsonio import as_object, loads
from tests.helpers_reporting import block_network_sockets


def test_ac016_15_cli_catalogue_and_suite_omission_vs_evaluation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Suite without --evaluate explicitly omits companion/evaluation
    suite_no_eval = tmp_path / "suite_no_eval"
    with block_network_sockets(monkeypatch):
        assert (
            main(
                [
                    "suite",
                    "run",
                    "catalogue",
                    "--output-dir",
                    str(suite_no_eval),
                    "--format",
                    "json",
                ]
            )
            == 0
        )
    no_eval_out = as_object(loads(capsys.readouterr().out))
    assert no_eval_out["evaluated"] is False
    assert not (suite_no_eval / "ref010-temporal-8192" / "catalogue").exists()

    # Suite with --evaluate generates eval-v2 and catalogue companions
    suite_eval = tmp_path / "suite_eval"
    with block_network_sockets(monkeypatch):
        assert (
            main(
                [
                    "suite",
                    "run",
                    "catalogue",
                    "--output-dir",
                    str(suite_eval),
                    "--evaluate",
                    "--format",
                    "json",
                ]
            )
            == 0
        )
    capsys.readouterr()

    res_path = next((suite_eval / "ref012-long-table-8192" / "runs").glob("*/result.json"))
    cli_out = tmp_path / "cli_cat_out"
    assert (
        main(
            [
                "catalogue",
                str(res_path),
                "--builtin",
                "ref012-long-table-v1",
                "--output-dir",
                str(cli_out),
                "--format",
                "json",
            ]
        )
        == 0
    )
    derived_json = as_object(loads(capsys.readouterr().out))
    assert derived_json["schema"] == "contextra.catalogue-report/1"
    assert derived_json["source_verification"] == "verified_original_source_join"

    # --inspect is standalone schema/digest-only
    assert (
        main(
            [
                "catalogue",
                "--inspect",
                str(cli_out / "catalogue-report.json"),
                "--format",
                "json",
            ]
        )
        == 0
    )
    insp_json = as_object(loads(capsys.readouterr().out))
    assert insp_json["source_verification"] == "schema_digest_only"

    # --verify succeeds against original sources
    assert (
        main(
            [
                "catalogue",
                str(res_path),
                "--builtin",
                "ref012-long-table-v1",
                "--verify",
                str(cli_out / "catalogue-report.json"),
                "--format",
                "summary",
            ]
        )
        == 0
    )
    assert "verified against original sources" in capsys.readouterr().out

    # Invalid flag combinations exit 2 cleanly
    assert (
        main(["catalogue", str(res_path), "--inspect", str(cli_out / "catalogue-report.json")]) == 2
    )
    capsys.readouterr()
    assert (
        main(
            [
                "catalogue",
                str(res_path),
                "--builtin",
                "unknown-ds",
                "--output-dir",
                str(tmp_path / "x"),
            ]
        )
        == 2
    )
    capsys.readouterr()


def test_ac016_01_15_18_demo_packaging_boundaries_and_docs(tmp_path: Path) -> None:
    root = Path(__file__).parents[2]
    demo_out = tmp_path / "demo_run"
    proc = subprocess.run(
        [
            sys.executable,
            str(root / "examples" / "catalogue_offline_demo.py"),
            "--output-dir",
            str(demo_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (
        "M13 catalogue suite executed 120 slots across 4 entries (112 completed, 8 incompatible)."
        in proc.stdout
    )

    # Preserve version 0.2.0, zero mandatory dependencies, and Alpha classifier
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == "0.2.0"
    assert pyproject["project"]["dependencies"] == []
    assert "Development Status :: 3 - Alpha" in pyproject["project"]["classifiers"]

    # Exactly one canonical cumulative tutorial
    tutorials = list((root / "assets" / "tutorials").glob("*.html"))
    assert [p.name for p in tutorials] == ["tutorial.html"]

    # Reconciled docs & §19 readiness matrix
    assert (root / "docs" / "release-readiness.md").is_file()
    readiness = (root / "docs" / "release-readiness.md").read_text(encoding="utf-8")
    assert "REF-004" in readiness and "REF-007" in readiness and "19" in readiness
    cli_doc = (root / "docs" / "cli-reference.md").read_text(encoding="utf-8")
    assert "contextra catalogue" in cli_doc
    api_doc = (root / "docs" / "python-api.md").read_text(encoding="utf-8")
    assert "derive_catalogue_report" in api_doc and "verify_catalogue_report" in api_doc
    schema_doc = (root / "docs" / "schemas-and-metrics.md").read_text(encoding="utf-8")
    assert (
        "contextra.catalogue-profile/1" in schema_doc
        and "contextra.catalogue-report/1" in schema_doc
    )
    readme = (root / "README.md").read_text(encoding="utf-8")
    assert "catalogue_offline_demo.py" in readme
    changelog = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "Feature 016" in changelog

    # IR-016-10: release-readiness accurately states sdist contents and wheel payload parity
    assert "PKG-INFO" in readiness and "setup.cfg" in readiness
    assert "164" in readiness and "196" in readiness
    assert "identical decompressed member payloads" in readiness
    assert "`docs/`, `examples/`, `assets/`, `NOTICE`" in readiness


def test_ir016_09_catalogue_demo_exact_bound_and_bound_minus_one(tmp_path: Path) -> None:
    root = Path(__file__).parents[2]
    demo_script = root / "examples" / "catalogue_offline_demo.py"

    full_dir = tmp_path / "demo_full"
    ok_proc = subprocess.run(
        [sys.executable, str(demo_script), "--output-dir", str(full_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_proc.returncode == 0, ok_proc.stderr
    actual_bytes = sum(f.stat().st_size for f in full_dir.rglob("*") if f.is_file())

    exact_dir = tmp_path / "demo_exact"
    exact_limit = actual_bytes + 8192
    exact_proc = subprocess.run(
        [
            sys.executable,
            str(demo_script),
            "--output-dir",
            str(exact_dir),
            "--max-output-bytes",
            str(exact_limit),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert exact_proc.returncode == 0, exact_proc.stderr
    assert sum(f.stat().st_size for f in exact_dir.rglob("*") if f.is_file()) <= exact_limit

    over_dir = tmp_path / "demo_over"
    over_limit = actual_bytes - 5000
    over_proc = subprocess.run(
        [
            sys.executable,
            str(demo_script),
            "--output-dir",
            str(over_dir),
            "--max-output-bytes",
            str(over_limit),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert over_proc.returncode != 0
    assert (over_dir / "suite" / "suite_summary.json").is_file()
    assert not (over_dir / "verify-ref006-two-hop-8192").exists()
    assert sum(f.stat().st_size for f in over_dir.rglob("*") if f.is_file()) <= over_limit
