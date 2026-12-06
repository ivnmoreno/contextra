"""E2E tests for REF-007 scenarios, suite `code`, and `contextra code-report` CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from contextra import __version__
from contextra.cli import main
from contextra.jsonio import as_array, as_object, loads
from tests.helpers_reporting import block_network_sockets


def test_cli_scenarios_and_code_suite_and_report_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["scenarios", "inspect", "ref-007-code-understanding", "--format", "json"]) == 0
    scn = as_object(as_object(loads(capsys.readouterr().out))["definition"])
    assert scn["support_status"] == "supported"
    assert scn["primary_family"] == "C"

    assert main(["suite", "list", "--format", "json"]) == 0
    suites = as_object(loads(capsys.readouterr().out))
    code_meta = next(
        as_object(s) for s in as_array(suites["suites"]) if as_object(s)["suite_id"] == "code"
    )
    assert code_meta["tier"] == "core"
    assert len(as_array(code_meta["entries"])) == 3

    suite_out = tmp_path / "code_suite"
    with block_network_sockets(monkeypatch):
        assert (
            main(
                [
                    "suite",
                    "run",
                    "code",
                    "--output-dir",
                    str(suite_out),
                    "--evaluate",
                    "--format",
                    "json",
                ]
            )
            == 0
        )
    suite_payload = as_object(loads(capsys.readouterr().out))
    assert suite_payload["suite_id"] == "code"
    r1_entry = next(
        as_object(e)
        for e in as_array(suite_payload["entries"])
        if as_object(e)["entry_id"] == "ref007-python-r1-v1"
    )
    r1_result = suite_out / str(r1_entry["result_path"])

    # CLI derive and verify against builtin snapshot
    cli_report_dir = tmp_path / "cli_report"
    assert (
        main(
            [
                "code-report",
                str(r1_result),
                "--builtin",
                "ref007-python-r1-v1",
                "--output-dir",
                str(cli_report_dir),
            ]
        )
        == 0
    )
    assert "Code report written." in capsys.readouterr().out

    assert (
        main(
            [
                "code-report",
                str(r1_result),
                "--builtin",
                "ref007-python-r1-v1",
                "--verify",
                str(cli_report_dir / "code-report.json"),
            ]
        )
        == 0
    )
    assert "verified" in capsys.readouterr().out

    # CLI derive/verify against custom dataset/profile/code-profile directory
    data_dir = (
        Path(__file__).resolve().parents[2] / "src" / "contextra" / "data" / "ref007-python-r1-v1"
    )
    custom_dir = tmp_path / "cli_custom_report"
    assert (
        main(
            [
                "code-report",
                str(r1_result),
                "--dataset",
                str(data_dir),
                "--reference-profile",
                str(data_dir / "profile.json"),
                "--code-profile",
                str(data_dir / "code-profile.json"),
                "--output-dir",
                str(custom_dir),
            ]
        )
        == 0
    )
    capsys.readouterr()

    # Negative CLI exit code checks (exit 2)
    assert (
        main(
            [
                "code-report",
                str(r1_result),
                "--builtin",
                "ref007-python-r1-v1",
                "--reference-profile",
                str(data_dir / "profile.json"),
                "--output-dir",
                str(tmp_path / "bad_combo"),
            ]
        )
        == 2
    )
    assert (
        main(
            [
                "code-report",
                str(r1_result),
                "--dataset",
                str(data_dir),
                "--output-dir",
                str(tmp_path / "missing_profiles"),
            ]
        )
        == 2
    )
    assert (
        main(
            [
                "code-report",
                str(r1_result),
                "--builtin",
                "reference-v1",
                "--output-dir",
                str(tmp_path / "non_code_builtin"),
            ]
        )
        == 2
    )
    # Wrong revision verification exits 2
    assert (
        main(
            [
                "code-report",
                str(r1_result),
                "--builtin",
                "ref007-python-r2-v1",
                "--verify",
                str(cli_report_dir / "code-report.json"),
            ]
        )
        == 2
    )
    # Existing directory cannot be overwritten (exits 2)
    assert (
        main(
            [
                "code-report",
                str(r1_result),
                "--builtin",
                "ref007-python-r1-v1",
                "--output-dir",
                str(cli_report_dir),
            ]
        )
        == 2
    )
    capsys.readouterr()

    # Tampered JSON exits 2
    tampered = tmp_path / "tampered.json"
    raw = json.loads((cli_report_dir / "code-report.json").read_text(encoding="utf-8"))
    raw["population"]["scheduled"] = 999
    tampered.write_text(json.dumps(raw), encoding="utf-8")
    assert (
        main(
            [
                "code-report",
                str(r1_result),
                "--builtin",
                "ref007-python-r1-v1",
                "--verify",
                str(tampered),
            ]
        )
        == 2
    )
    capsys.readouterr()

    # --version prints cleanly
    with pytest.raises(SystemExit) as exc:
        main(["code-report", "--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out

    # KeyboardInterrupt exits 130
    def _interrupt(*args: object, **kwargs: object) -> object:
        raise KeyboardInterrupt

    monkeypatch.setattr("contextra.cli.verify_code_report", _interrupt)
    assert (
        main(
            [
                "code-report",
                str(r1_result),
                "--builtin",
                "ref007-python-r1-v1",
                "--verify",
                str(cli_report_dir / "code-report.json"),
            ]
        )
        == 130
    )


def test_code_offline_demo_and_docs(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    demo_out = tmp_path / "code_demo_run"
    proc = subprocess.run(
        [
            sys.executable,
            str(root / "examples" / "code_offline_demo.py"),
            "--output-dir",
            str(demo_out),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert "REF-007 scheduled 192 observations across 3 snapshots." in proc.stdout
    assert (demo_out / "code" / "code-report.json").is_file()
    assert (demo_out / "code" / "code-report.md").is_file()

    for rel in (
        "README.md",
        "CHANGELOG.md",
        "roadmap.md",
        "docs/getting-started.md",
        "docs/cli-reference.md",
        "docs/python-api.md",
        "docs/schemas-and-metrics.md",
        "docs/security-privacy-and-exports.md",
        "docs/troubleshooting.md",
    ):
        text = (root / rel).read_text(encoding="utf-8")
        assert "code-report" in text or "REF-007" in text
