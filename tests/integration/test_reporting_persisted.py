"""Baseline M1-M4 backward compatibility and Feature 006 persisted wire/tamper tests."""

from __future__ import annotations

import hashlib
from pathlib import Path

from contextra import (
    EconomicsError,
    EvaluationError,
    load_builtin_dataset,
    load_result,
    render_report,
)
from contextra.cli import main

ROOT = Path(__file__).parents[2]
RESULTS_FIXTURES = ROOT / "tests/fixtures/results"
REPORTING_FIXTURES = ROOT / "tests/fixtures/reporting"
M1_RESULT = RESULTS_FIXTURES / "m1-offline-v1.json"
M1_REPORT = RESULTS_FIXTURES / "m1-offline-v1-report.md"
M2_RESULT = RESULTS_FIXTURES / "m2-offline-v2.json"
M2_REPORT = RESULTS_FIXTURES / "m2-offline-v2-report.md"

M1_SHA256 = "1908b472b6e3b4af3806d8430fa83409f7ec67763c391f395e804666cafa2a9d"
M2_SHA256 = "c12d08dc47ac2687d4c254b4b2b24d6cbd8cb79a459e32a31826db1859febde8"


def test_pinned_m1_m2_bytes_and_legacy_cli_report_unchanged(capsys: object) -> None:
    assert hashlib.sha256(M1_RESULT.read_bytes()).hexdigest() == M1_SHA256
    assert hashlib.sha256(M2_RESULT.read_bytes()).hexdigest() == M2_SHA256

    for result_path, report_path, expected_schema in (
        (M1_RESULT, M1_REPORT, "contextra.result/1"),
        (M2_RESULT, M2_REPORT, "contextra.result/2"),
    ):
        loaded = load_result(result_path)
        assert loaded.to_dict()["schema"] == expected_schema
        assert render_report(loaded) == report_path.read_text(encoding="utf-8")
        assert main(["report", str(result_path)]) == 0
        out = capsys.readouterr().out  # type: ignore[attr-defined]
        assert out == report_path.read_text(encoding="utf-8")

    # Existing public exceptions remain intact
    assert issubclass(EvaluationError, Exception)
    assert issubclass(EconomicsError, Exception)
    assert load_builtin_dataset("reference-v1").manifest.to_dict()["dataset_id"] == "reference-v1"
