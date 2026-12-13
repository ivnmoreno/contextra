"""End-to-end tests for scenario/suite CLI workflows."""

import subprocess
import sys
from pathlib import Path

import pytest

from contextra.cli import main
from contextra.jsonio import as_array, as_number, as_object, loads
from tests.helpers_reporting import block_network_sockets


def test_cli_scenarios_list_inspect_and_rejections(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["scenarios", "list", "--status", "partial", "--format", "json"]) == 0
    partial_data = as_object(loads(capsys.readouterr().out))
    partial_ids = {as_object(s)["scenario_id"] for s in as_array(partial_data["scenarios"])}
    assert partial_ids == {
        "ref-002-semantic-search",
        "ref-006-multi-hop-reasoning",
        "ref-008-needle-in-haystack",
        "ref-010-temporal-conflict",
        "ref-012-long-doc-table",
        "ref-013-frequent-updates",
        "ref-014-repeated-query-caching",
        "ref-015-high-volume-concurrency",
    }

    assert main(["scenarios", "list", "--family", "E", "--format", "summary"]) == 0
    out_summary = capsys.readouterr().out
    assert "ref-009-distractor-heavy" in out_summary

    # Inspect built-in semantic-v1 against REF-005 (multi-doc)
    assert (
        main(
            [
                "scenarios",
                "inspect",
                "ref-005-multi-doc-evidence",
                "--builtin",
                "semantic-v1",
                "--format",
                "json",
            ]
        )
        == 0
    )
    insp = as_object(loads(capsys.readouterr().out))
    assert "instance" in insp
    assert (
        as_number(
            as_object(as_object(insp["instance"])["measured_workload"])[
                "max_gold_docs_per_question"
            ]
        )
        >= 2
    )

    # Incompatible dataset (reference-v1 schema-1 single-doc vs ref-005) exits cleanly with 2
    assert (
        main(["scenarios", "inspect", "ref-005-multi-doc-evidence", "--builtin", "reference-v1"])
        == 2
    )
    capsys.readouterr()

    # Reject treatment parameter inside scenario dimensions
    assert (
        main(["scenarios", "inspect", "ref-001-small-monolingual", "--dimension", "top_k=4"]) == 2
    )
    assert "treatment" in capsys.readouterr().err

    # Non-finite float & whitespace str dimensions fail cleanly with exit 2 (no traceback)
    for bad_dim in ("needle_depth=nan", "needle_depth=inf", "needle_depth=-inf"):
        assert (
            main(["scenarios", "inspect", "ref-008-needle-in-haystack", "--dimension", bad_dim])
            == 2
        )
        assert "finite" in capsys.readouterr().err


def test_cli_scenarios_generate_run_evaluate_and_suite_flow(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gen_dir = tmp_path / "gen_nih"
    assert (
        main(
            [
                "scenarios",
                "generate",
                "ref-008-needle-in-haystack",
                "--output-dir",
                str(gen_dir),
                "--seed",
                "7",
                "--split",
                "validation",
                "--dimension",
                "document_count=3",
                "--dimension",
                "target_doc_chars=800",
                "--dimension",
                "needle_depth=0.25",
                "--format",
                "json",
            ]
        )
        == 0
    )
    gen_out = as_object(loads(capsys.readouterr().out))
    assert gen_out["split"] == "validation"
    assert (gen_dir / "config.toml").is_file()

    # Re-generating into existing directory fails cleanly
    assert (
        main(
            [
                "scenarios",
                "generate",
                "ref-008-needle-in-haystack",
                "--output-dir",
                str(gen_dir),
            ]
        )
        == 2
    )
    capsys.readouterr()

    # Shared run + evaluate pipeline over generated directory
    runs_dir = tmp_path / "runs"
    with block_network_sockets(monkeypatch):
        assert main(["run", str(gen_dir / "config.toml"), "--output-dir", str(runs_dir)]) == 0
    capsys.readouterr()
    res_path = next(runs_dir.glob("*/result.json"))
    eval_dir = tmp_path / "eval_out"
    assert (
        main(
            [
                "evaluate",
                str(res_path),
                "--evaluator",
                "eval-v2",
                "--dataset",
                str(gen_dir),
                "--reference-profile",
                str(gen_dir / "reference_profile.json"),
                "--output-dir",
                str(eval_dir),
            ]
        )
        == 0
    )
    capsys.readouterr()
    eval_payload = as_object(loads((eval_dir / "evaluation.json").read_text()))
    assert eval_payload["schema"] == "contextra.evaluation/2"

    # Suite list and suite run
    assert main(["suite", "list", "--format", "json"]) == 0
    suites = as_object(loads(capsys.readouterr().out))
    assert [as_object(s)["suite_id"] for s in as_array(suites["suites"])] == [
        "smoke",
        "core",
        "cache",
        "multilingual",
        "code",
        "retrieval",
        "catalogue",
    ]

    suite_dir = tmp_path / "suite_smoke"
    with block_network_sockets(monkeypatch):
        assert (
            main(
                [
                    "suite",
                    "run",
                    "smoke",
                    "--output-dir",
                    str(suite_dir),
                    "--evaluate",
                    "--format",
                    "json",
                ]
            )
            == 0
        )
    suite_out = as_object(loads(capsys.readouterr().out))
    assert suite_out["schema"] == "contextra.suite-summary/1"
    assert (suite_dir / "suite_summary.json").is_file()
    assert (suite_dir / "suite_report.md").is_file()


def test_m6_docs_and_scenario_offline_demo() -> None:
    root = Path(__file__).parents[2]
    proc = subprocess.run(
        [sys.executable, str(root / "examples" / "scenario_framework_offline_demo.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Evaluation schema: contextra.evaluation/2" in proc.stdout
    assert "Smoke suite: schema=contextra.suite-summary/1" in proc.stdout

    cli_doc = (root / "docs" / "cli-reference.md").read_text(encoding="utf-8")
    for cmd in (
        "scenarios list",
        "scenarios inspect",
        "scenarios generate",
        "suite list",
        "suite run",
    ):
        assert cmd in cli_doc

    api_doc = (root / "docs" / "python-api.md").read_text(encoding="utf-8")
    for sym in (
        "ScenarioDefinition",
        "ScenarioInstance",
        "MeasuredWorkload",
        "ScenarioError",
        "generate_scenario_dataset",
        "write_generated_dataset",
        "run_suite",
    ):
        assert sym in api_doc

    schema_doc = (root / "docs" / "schemas-and-metrics.md").read_text(encoding="utf-8")
    for schema_id in (
        "contextra.reference-profile/2",
        "contextra.evaluation/2",
        "contextra.scenario-definition/1",
        "contextra.scenario-instance/1",
        "contextra.suite-summary/1",
    ):
        assert schema_id in schema_doc

    readme = (root / "README.md").read_text(encoding="utf-8")
    assert "scenario_framework_offline_demo.py" in readme
    assert "scenarios" in readme and "suite" in readme
    changelog = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "Feature 007" in changelog
    sec_doc = (root / "docs" / "security-privacy-and-exports.md").read_text(encoding="utf-8")
    assert "zero by construction" not in sec_doc.lower()
    assert "shared_prose_templates_across_splits" in sec_doc
