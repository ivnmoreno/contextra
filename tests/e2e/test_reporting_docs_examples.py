"""End-to-end checks for M5 user documentation, the canonical HTML tutorial, and demo script."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from contextra.cli import main

ROOT = Path(__file__).parents[2]


def test_docs_and_canonical_tutorial_present_and_accurate() -> None:
    expected_docs = (
        "getting-started.md",
        "cli-reference.md",
        "python-api.md",
        "schemas-and-metrics.md",
        "security-privacy-and-exports.md",
        "troubleshooting.md",
    )
    docs_dir = ROOT / "docs"
    for name in expected_docs:
        doc_path = docs_dir / name
        assert doc_path.is_file(), f"Missing doc file: {name}"
        assert doc_path.stat().st_size > 200

    cli_ref = (docs_dir / "cli-reference.md").read_text(encoding="utf-8")
    for cmd in (
        "validate-dataset",
        "run",
        "report",
        "evaluate",
        "economics",
        "inspect",
        "compare",
        "export",
        "verify",
    ):
        assert cmd in cli_ref

    api_ref = (docs_dir / "python-api.md").read_text(encoding="utf-8")
    for sym in (
        "ReportingProjection",
        "ComparisonArtifact",
        "BundleVerification",
        "ReportingError",
        "project_run",
        "load_projection",
        "compare_runs",
        "load_comparison",
        "render_projection_csv",
        "render_projection_markdown",
        "render_projection_html",
        "render_comparison_csv",
        "render_comparison_markdown",
        "render_comparison_html",
        "write_export_bundle",
        "verify_bundle",
    ):
        assert sym in api_ref

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "reporting_offline_demo.py" in readme
    assert "docs/getting-started.md" in readme
    assert (ROOT / "CHANGELOG.md").is_file()

    tutorial_dir = ROOT / "assets" / "tutorials"
    assert sorted(p.name for p in tutorial_dir.glob("*.html")) == ["tutorial.html"]
    tutorial_path = tutorial_dir / "tutorial.html"
    assert tutorial_path.is_file() and not tutorial_path.is_symlink()
    html_txt = tutorial_path.read_text(encoding="utf-8")
    assert "Complete hands-on tutorial" in html_txt
    assert "../../README.md" in html_txt
    assert "../../docs/getting-started.md" in html_txt
    assert "assets/tutorials/tutorial.html" in readme
    getting_started = (docs_dir / "getting-started.md").read_text(encoding="utf-8")
    assert "../assets/tutorials/tutorial.html" in getting_started
    assert "Content-Security-Policy" in html_txt
    assert "connect-src 'none'" in html_txt
    assert "<style>" in html_txt and "<script>" in html_txt
    assert "<svg" in html_txt


def test_reporting_offline_demo_and_documented_cli_workflow(tmp_path: Path, capsys: object) -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "reporting_offline_demo.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Projection schema: contextra.reporting_projection/1 tier=verified_join" in proc.stdout
    assert "Controlled strategy comparison: controlled" in proc.stdout
    assert "manifest_consistency_only_not_source_authenticity" in proc.stdout

    # Run the exact documented quickstart CLI flow end-to-end
    eval_demo = ROOT / "examples" / "evaluation-demo"
    pricing = ROOT / "examples" / "economics-demo" / "pricing.json"
    runs_dir = tmp_path / "runs"
    eval_dir = tmp_path / "eval-v2"
    proj_bundle = tmp_path / "proj-bundle"
    cmp_bundle = tmp_path / "cmp-bundle"

    assert main(["run", str(eval_demo / "config.toml"), "--output-dir", str(runs_dir)]) == 0
    capsys.readouterr()  # type: ignore[attr-defined]
    res_path = next(runs_dir.glob("*/result.json"))
    assert (
        main(
            [
                "evaluate",
                str(res_path),
                "--evaluator",
                "eval-v2",
                "--reference-profile",
                str(eval_demo / "profile.json"),
                "--dataset",
                str(eval_demo / "dataset"),
                "--output-dir",
                str(eval_dir),
            ]
        )
        == 0
    )
    capsys.readouterr()  # type: ignore[attr-defined]
    assert (
        main(
            [
                "export",
                str(res_path),
                "--dataset",
                str(eval_demo / "dataset"),
                "--evaluator",
                "eval-v2",
                "--reference-profile",
                str(eval_demo / "profile.json"),
                "--evaluation",
                str(eval_dir / "evaluation.json"),
                "--pricing",
                str(pricing),
                "--output-dir",
                str(proj_bundle),
            ]
        )
        == 0
    )
    capsys.readouterr()  # type: ignore[attr-defined]
    assert main(["verify", str(proj_bundle), "--format", "json"]) == 0
    verify_obj = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert verify_obj["evidence_tier"] == "verified_join"
    assert (
        main(
            [
                "compare",
                str(proj_bundle / "report.json"),
                str(proj_bundle / "report.json"),
                "--from-projections",
                "--strategy-pair",
                "full_context:lexical_rag",
                "--output-dir",
                str(cmp_bundle),
            ]
        )
        == 0
    )
    capsys.readouterr()  # type: ignore[attr-defined]
    assert main(["verify", str(cmp_bundle)]) == 0
    capsys.readouterr()  # type: ignore[attr-defined]
