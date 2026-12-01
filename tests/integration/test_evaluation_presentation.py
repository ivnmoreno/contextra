import json
from pathlib import Path

from pytest import CaptureFixture

from contextra.cli import main

ROOT = Path(__file__).parents[2]
PROFILE = ROOT / "examples/evaluation-demo/reference-v1-profile.json"
SOURCE = ROOT / "tests/fixtures/results/m1-offline-v1.json"


def test_labels_are_exact_in_json_and_inert_in_report(tmp_path: Path) -> None:
    profile = json.loads(PROFILE.read_text())
    attack = "title\n\x1b[31m\u202e <script> ![x](url) |"
    profile["profile_id"] = attack
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile))
    out = tmp_path / "out"
    assert (
        main(
            [
                "evaluate",
                str(SOURCE),
                "--builtin",
                "reference-v1",
                "--evaluator",
                "eval-v2",
                "--reference-profile",
                str(path),
                "--output-dir",
                str(out),
            ]
        )
        == 0
    )
    artifact = json.loads((out / "evaluation.json").read_text())
    assert artifact["profile"]["profile_id"] == attack
    text = (out / "evaluation.md").read_text()
    assert "<script>" not in text and "![x](url)" not in text
    assert "\x1b" not in text and "\u202e" not in text


def test_cli_diagnostics_redact_untrusted_values(
    tmp_path: Path, capsys: CaptureFixture[str]
) -> None:
    secret = "private-path-\x1b[31m"
    assert main(["evaluate", secret, "--private-label=secret"]) == 2
    assert secret not in capsys.readouterr().err
    out = tmp_path / "out"
    assert (
        main(
            [
                "evaluate",
                str(SOURCE),
                "--builtin",
                "reference-v1",
                "--evaluator",
                "eval-v2",
                "--reference-profile",
                secret,
                "--output-dir",
                str(out),
            ]
        )
        == 2
    )
    err = capsys.readouterr().err
    assert "profile:" in err and secret not in err
