"""End-to-end CLI tests for inspect, compare, export, verify and M1-M4 compatibility."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

from contextra import (
    evaluate_result,
    load_dataset,
    load_pricing,
    load_reference_profile,
    project_run,
    verify_bundle,
    write_export_bundle,
)
from contextra.cli import main
from contextra.jsonio import as_array, as_object, canonical, loads
from contextra.report_export import render_projection_csv_payload

ROOT = Path(__file__).parents[2]
EVAL_DEMO = ROOT / "examples/evaluation-demo"
PRICING_DEMO = ROOT / "examples/economics-demo/pricing.json"
M1_PIN = ROOT / "tests/fixtures/results/m1-offline-v1.json"
M2_PIN = ROOT / "tests/fixtures/results/m2-offline-v2.json"


def test_cli_help_preserves_legacy_and_lists_m5_commands(capsys: object) -> None:
    rc = None
    try:
        main(["--help"])
    except SystemExit as exc:
        rc = exc.code
    assert rc == 0
    out = capsys.readouterr().out  # type: ignore[attr-defined]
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
        assert cmd in out


def test_cli_inspect_export_compare_verify_parity_and_exit_codes(
    tmp_path: Path, capsys: object
) -> None:
    runs = tmp_path / "runs"
    assert main(["run", str(EVAL_DEMO / "config.toml"), "--output-dir", str(runs)]) == 0
    capsys.readouterr()  # type: ignore[attr-defined]
    res_path = next(runs.glob("*/result.json"))
    src_sha = hashlib.sha256(res_path.read_bytes()).hexdigest()

    eval_dir = tmp_path / "eval"
    assert (
        main(
            [
                "evaluate",
                str(res_path),
                "--evaluator",
                "eval-v2",
                "--reference-profile",
                str(EVAL_DEMO / "profile.json"),
                "--dataset",
                str(EVAL_DEMO / "dataset"),
                "--output-dir",
                str(eval_dir),
            ]
        )
        == 0
    )
    capsys.readouterr()  # type: ignore[attr-defined]

    # 1. inspect to stdout matches Python API projection JSON
    assert (
        main(
            [
                "inspect",
                str(res_path),
                "--dataset",
                str(EVAL_DEMO / "dataset"),
                "--evaluator",
                "eval-v2",
                "--reference-profile",
                str(EVAL_DEMO / "profile.json"),
                "--evaluation",
                str(eval_dir / "evaluation.json"),
                "--pricing",
                str(PRICING_DEMO),
                "--format",
                "json",
            ]
        )
        == 0
    )
    cli_proj = as_object(loads(capsys.readouterr().out))  # type: ignore[attr-defined]
    ds = load_dataset(EVAL_DEMO / "dataset")
    prof = load_reference_profile(EVAL_DEMO / "profile.json", dataset=ds)
    pricing = load_pricing(PRICING_DEMO)
    api_proj_path = project_run(
        res_path,
        dataset=ds,
        evaluator="eval-v2",
        profile=prof,
        evaluation=eval_dir / "evaluation.json",
        pricing=pricing,
    )
    assert cli_proj == api_proj_path.to_dict()
    ev = evaluate_result(res_path, dataset=ds, profile=prof, evaluator="eval-v2")
    api_proj_mem = project_run(
        res_path, dataset=ds, evaluator="eval-v2", profile=prof, evaluation=ev, pricing=pricing
    )
    assert (
        as_object(as_object(api_proj_mem.to_dict()["hashes"])["source_bytes"])["evaluation_sha256"]
        is None
    )
    assert (
        as_object(as_object(api_proj_mem.to_dict()["hashes"])["binding_digests"])[
            "evaluation_content_sha256"
        ]
        == as_object(as_object(cli_proj["hashes"])["binding_digests"])["evaluation_content_sha256"]
    )

    # 2. export creates exact 5-file bundle & verifies cleanly via CLI + API
    bundle_dir = tmp_path / "bundle"
    assert (
        main(
            [
                "export",
                str(res_path),
                "--dataset",
                str(EVAL_DEMO / "dataset"),
                "--evaluator",
                "eval-v2",
                "--reference-profile",
                str(EVAL_DEMO / "profile.json"),
                "--evaluation",
                str(eval_dir / "evaluation.json"),
                "--pricing",
                str(PRICING_DEMO),
                "--output-dir",
                str(bundle_dir),
            ]
        )
        == 0
    )
    capsys.readouterr()  # type: ignore[attr-defined]
    assert verify_bundle(bundle_dir).artifact_content_sha256 == api_proj_path.content_sha256
    assert (bundle_dir / "report.csv").read_text(encoding="utf-8") == render_projection_csv_payload(
        api_proj_path.to_dict()
    )

    assert main(["verify", str(bundle_dir), "--format", "json"]) == 0
    verify_json = as_object(loads(capsys.readouterr().out))  # type: ignore[attr-defined]
    assert verify_json["integrity_scope"] == "manifest_consistency_only_not_source_authenticity"

    # Existing destination rejects cleanly with exit 2 and no overwrite
    assert (
        main(
            [
                "export",
                "--from-projection",
                str(bundle_dir / "report.json"),
                "--output-dir",
                str(bundle_dir),
            ]
        )
        == 2
    )
    capsys.readouterr()  # type: ignore[attr-defined]

    # 3. compare two projections and export comparison bundle via CLI
    bundle_cmp = tmp_path / "cmp-bundle"
    assert (
        main(
            [
                "compare",
                str(bundle_dir / "report.json"),
                str(bundle_dir / "report.json"),
                "--strategy-pair",
                "full_context:lexical_rag",
                "--output-dir",
                str(bundle_cmp),
            ]
        )
        == 0
    )
    capsys.readouterr()  # type: ignore[attr-defined]
    assert main(["verify", str(bundle_cmp)]) == 0
    cmp_out = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "manifest_consistency_only_not_source_authenticity" in cmp_out

    # 4. M2 pinned historical inspect succeeds at recorded tier, rejects verified join
    assert main(["inspect", str(M2_PIN), "--format", "summary"]) == 0
    m2_sum = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "recorded_inspection" in m2_sum
    assert main(["inspect", str(M2_PIN), "--builtin", "semantic-v1"]) == 2

    # 5. Subprocess invalid CLI arguments exit 2 without traceback
    proc = subprocess.run(
        [sys.executable, "-m", "contextra", "inspect", "--bogus-flag"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "Traceback" not in proc.stderr
    assert "--bogus-flag" not in proc.stderr
    assert hashlib.sha256(res_path.read_bytes()).hexdigest() == src_sha

    # Ensure API write_export_bundle also verified against Python object
    api_cmp_bundle = tmp_path / "api-cmp-bundle"
    from contextra import compare_runs, load_projection

    p_loaded = load_projection(bundle_dir / "report.json")
    cmp_art = compare_runs([p_loaded, p_loaded], strategy_pairs=[("full_context", "lexical_rag")])
    write_export_bundle(cmp_art, api_cmp_bundle)
    assert len(as_array(verify_bundle(api_cmp_bundle).manifest_to_dict()["files"])) == 4
    assert canonical(loads((api_cmp_bundle / "report.json").read_text())) == canonical(
        loads((bundle_cmp / "report.json").read_text())
    )


def test_cli_formats_from_artifacts_errors_and_exit_codes(
    tmp_path: Path, capsys: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contextra.cli as cli_mod
    from contextra import AuthorizationError

    runs = tmp_path / "runs"
    assert main(["run", str(EVAL_DEMO / "config.toml"), "--output-dir", str(runs)]) == 0
    capsys.readouterr()  # type: ignore[attr-defined]
    res_path = next(runs.glob("*/result.json"))
    bundle = tmp_path / "b-proj"
    assert main(["export", str(res_path), "--output-dir", str(bundle)]) == 0
    capsys.readouterr()  # type: ignore[attr-defined]

    # All inspect formats + --from-projection + bad combination
    for fmt in ("summary", "json", "md", "csv", "html"):
        assert (
            main(["inspect", str(bundle / "report.json"), "--from-projection", "--format", fmt])
            == 0
        )
        out = capsys.readouterr().out  # type: ignore[attr-defined]
        assert len(out) > 0
    assert (
        main(
            [
                "inspect",
                str(bundle / "report.json"),
                "--from-projection",
                "--builtin",
                "reference-v1",
            ]
        )
        == 2
    )
    capsys.readouterr()  # type: ignore[attr-defined]

    # All compare formats + --from-projections + invalid strategy pairs
    for fmt in ("summary", "json", "md", "csv", "html"):
        assert (
            main(
                [
                    "compare",
                    str(bundle / "report.json"),
                    str(bundle / "report.json"),
                    "--from-projections",
                    "--format",
                    fmt,
                ]
            )
            == 0
        )
        assert len(capsys.readouterr().out) > 0  # type: ignore[attr-defined]

    for bad_pair in ("nocolon", ":right", "left:"):
        assert (
            main(
                [
                    "compare",
                    str(bundle / "report.json"),
                    str(bundle / "report.json"),
                    "--strategy-pair",
                    bad_pair,
                ]
            )
            == 2
        )
        capsys.readouterr()  # type: ignore[attr-defined]
    assert (
        main(
            [
                "compare",
                str(bundle / "report.json"),
                str(bundle / "report.json"),
                "--from-projections",
                "--builtin",
                "reference-v1",
            ]
        )
        == 2
    )
    capsys.readouterr()  # type: ignore[attr-defined]

    # export --from-comparison and error exits
    cmp_bundle = tmp_path / "b-cmp"
    assert (
        main(
            [
                "compare",
                str(res_path),
                str(res_path),
                "--output-dir",
                str(cmp_bundle),
            ]
        )
        == 0
    )
    capsys.readouterr()  # type: ignore[attr-defined]

    cmp_reexport = tmp_path / "b-cmp-2"
    assert (
        main(
            [
                "export",
                "--from-comparison",
                str(cmp_bundle / "report.json"),
                "--output-dir",
                str(cmp_reexport),
            ]
        )
        == 0
    )
    capsys.readouterr()  # type: ignore[attr-defined]

    assert main(["export", "--output-dir", str(tmp_path / "b-empty")]) == 2
    assert (
        main(
            [
                "export",
                "--from-comparison",
                str(cmp_bundle / "report.json"),
                "--builtin",
                "reference-v1",
                "--output-dir",
                str(tmp_path / "b-bad-join"),
            ]
        )
        == 2
    )
    assert main(["verify", str(tmp_path / "does-not-exist")]) == 2
    capsys.readouterr()  # type: ignore[attr-defined]

    # AuthorizationError -> exit 3, Cancellation / KeyboardInterrupt -> exit 130
    def _auth_err(*args: object, **kwargs: object) -> object:
        raise AuthorizationError("denied")

    def _cancel_err(*args: object, **kwargs: object) -> object:
        raise cli_mod._ReportPublicationCancelled()  # type: ignore[attr-defined]

    with monkeypatch.context() as mp:
        mp.setattr(cli_mod, "project_run", _auth_err)
        assert main(["inspect", str(res_path)]) == 3
        assert main(["export", str(res_path), "--output-dir", str(tmp_path / "a")]) == 3
        mp.setattr(cli_mod, "compare_runs", _auth_err)
        assert main(["compare", str(res_path), str(res_path)]) == 3
        mp.setattr(cli_mod, "verify_bundle", _auth_err)
        assert main(["verify", str(bundle)]) == 3

    with monkeypatch.context() as mp:
        mp.setattr(cli_mod, "write_export_bundle", _cancel_err)
        assert main(["export", str(res_path), "--output-dir", str(tmp_path / "c1")]) == 130
        assert (
            main(["compare", str(res_path), str(res_path), "--output-dir", str(tmp_path / "c2")])
            == 130
        )
    capsys.readouterr()  # type: ignore[attr-defined]
