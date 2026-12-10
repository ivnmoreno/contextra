"""E2E tests for contextra trust CLI exit codes, demo script, docs, and tutorial."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import contextra
import contextra.trust as trust_mod
from contextra.cli import main
from contextra.jsonio import as_object

ROOT = Path(__file__).resolve().parents[2]


def test_cli_trust_help_surface_and_53_slot_run_inspect_verify(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = ROOT / "examples" / "trust"
    out = tmp_path / "trust_bundle"

    with pytest.raises(SystemExit) as help_exc:
        main(["trust", "--help"])
    assert help_exc.value.code == 0
    help_text = capsys.readouterr().out
    for forbidden_flag in (
        "--authorize-external",
        "--authorize-loopback-http",
        "--authorize-corpus-transmission",
        "--endpoint",
        "--api-key",
    ):
        assert forbidden_flag not in help_text

    # Run 53-slot reference workload via CLI.
    code = main(
        [
            "trust",
            str(src / "sample_plan.json"),
            "--source-root",
            str(src),
            "--output-dir",
            str(out),
            "--format",
            "json",
        ]
    )
    assert code == 0
    run_out = capsys.readouterr().out
    parsed_run = json.loads(run_out)
    assert parsed_run["schema"] == "contextra.trust-study/1"
    assert parsed_run["source_binding_tier"] == "verified_sources_recorded_response_evidence"
    assert as_object(as_object(parsed_run["metrics"])["quality_resources"])["scheduled_slots"] == 53

    # Inspect bundle (--format summary).
    code_insp = main(["trust", "--inspect", str(out / "study.json"), "--format", "summary"])
    assert code_insp == 0
    insp_out = capsys.readouterr().out
    assert "status=inspected" in insp_out
    assert "tier=schema_digest_only_unverified" in insp_out
    assert "scheduled=53" in insp_out

    # Verify bundle against original sources (--format summary).
    code_ver = main(
        [
            "trust",
            str(src / "sample_plan.json"),
            "--source-root",
            str(src),
            "--verify",
            str(out / "study.json"),
            "--format",
            "summary",
        ]
    )
    assert code_ver == 0
    ver_out = capsys.readouterr().out
    assert "status=verified" in ver_out
    assert "tier=verified_sources_recorded_response_evidence" in ver_out


def test_cli_trust_exit_codes_2_3_and_130(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    src = ROOT / "examples" / "trust"
    out = tmp_path / "b1"
    assert (
        main(
            [
                "trust",
                str(src / "sample_plan.json"),
                "--source-root",
                str(src),
                "--output-dir",
                str(out),
            ]
        )
        == 0
    )
    capsys.readouterr()

    # Exit 2 on invalid flag combinations, existing output_dir, and tampered bundle.
    assert main(["trust", "--inspect", str(out / "study.json"), "--source-root", str(src)]) == 2
    assert main(["trust", str(src / "sample_plan.json"), "--source-root", str(src)]) == 2
    assert (
        main(
            [
                "trust",
                str(src / "sample_plan.json"),
                "--source-root",
                str(src),
                "--output-dir",
                str(out),
            ]
        )
        == 2
    )
    capsys.readouterr()

    # Exit 3 on AuthorizationError (authorize_injected_provider=true in public plan).
    auth_src = tmp_path / "auth_src"
    shutil.copytree(src, auth_src)
    p_obj = json.loads((auth_src / "sample_plan.json").read_text("utf-8"))
    p_obj["conditions"][0]["config"]["provider"]["authorize_injected_provider"] = True
    (auth_src / "sample_plan.json").write_text(json.dumps(p_obj), encoding="utf-8")
    assert (
        main(
            [
                "trust",
                str(auth_src / "sample_plan.json"),
                "--source-root",
                str(auth_src),
                "--output-dir",
                str(tmp_path / "b_auth"),
            ]
        )
        == 3
    )
    assert "contextra: error:" in capsys.readouterr().err

    # Exit 3 when run_trust_study returns publication_state="invariant_failed".
    class _FakeStudy:
        def __init__(self, state: str) -> None:
            self.publication_state = state
            self.schema = "contextra.trust-study/1"
            self.source_binding_tier = "verified_sources_recorded_response_evidence"
            self.content_sha256 = "0" * 64

        def to_dict(self) -> dict[str, object]:
            return {
                "schema": self.schema,
                "publication_state": self.publication_state,
                "source_binding_tier": self.source_binding_tier,
                "content_sha256": self.content_sha256,
                "metrics": {
                    "quality_resources": {
                        "scheduled_slots": 1,
                        "status_counts": {
                            "completed": 0,
                            "denied_empty_view": 0,
                            "blocked_policy": 1,
                        },
                    },
                    "authorization": {"total_violations": 1},
                },
            }

    monkeypatch.setattr(
        trust_mod, "run_trust_study", lambda *_a, **_kw: _FakeStudy("invariant_failed")
    )
    assert (
        main(
            [
                "trust",
                str(src / "sample_plan.json"),
                "--source-root",
                str(src),
                "--output-dir",
                str(tmp_path / "b_inv"),
            ]
        )
        == 3
    )

    # Exit 130 for both valid_partial return and preflight KeyboardInterrupt.
    monkeypatch.setattr(
        trust_mod, "run_trust_study", lambda *_a, **_kw: _FakeStudy("valid_partial")
    )
    assert (
        main(
            [
                "trust",
                str(src / "sample_plan.json"),
                "--source-root",
                str(src),
                "--output-dir",
                str(tmp_path / "b_part"),
            ]
        )
        == 130
    )

    def _raise_kbi(*_a: object, **_kw: object) -> object:
        raise KeyboardInterrupt()

    monkeypatch.setattr(trust_mod, "run_trust_study", _raise_kbi)
    assert (
        main(
            [
                "trust",
                str(src / "sample_plan.json"),
                "--source-root",
                str(src),
                "--output-dir",
                str(tmp_path / "b_kbi"),
            ]
        )
        == 130
    )


def test_trust_offline_demo_script_and_catalogue_docs_tutorial_invariants(tmp_path: Path) -> None:
    demo_out = tmp_path / "demo_run"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "examples" / "trust_offline_demo.py"),
            "--output-dir",
            str(demo_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "53 slots" in proc.stdout
    assert "verified_sources_recorded_response_evidence" in proc.stdout

    # Preserved historical scenario registry & zero invented REF-016+ entries.
    refs = {r for s in contextra.list_scenarios() for r in s.catalogue_refs}
    assert not any(r.startswith(("REF-016", "REF-017", "REF-018")) for r in refs)
    assert contextra.list_scenarios(status="partial")

    # Docs, CHANGELOG, roadmap, CI, and packaged fixtures synchronization.
    for rel in (
        "README.md",
        "CHANGELOG.md",
        "roadmap.md",
        "specs/benchmark-scenarios.md",
        "docs/getting-started.md",
        "docs/cli-reference.md",
        "docs/python-api.md",
        "docs/schemas-and-metrics.md",
        "docs/security-privacy-and-exports.md",
        "docs/troubleshooting.md",
    ):
        txt = (ROOT / rel).read_text(encoding="utf-8")
        assert ("contextra trust" in txt) or ("contextra.trust" in txt), f"{rel} missing M12 docs"

    ci_txt = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "trust_offline_demo.py" in ci_txt
    assert "contextra trust" in ci_txt

    # Single canonical tutorial HTML with CSP & nav integrity.
    tut_dir = ROOT / "assets" / "tutorials"
    assert sorted(p.name for p in tut_dir.glob("*.html")) == ["tutorial.html"]
    tut = (tut_dir / "tutorial.html").read_text(encoding="utf-8")
    assert "default-src 'none'" in tut
    assert 'id="trust"' in tut
    assert "Security &amp; trust workloads (M12)" in tut
    assert "m12-output" in tut
    assert not re.search(r"<script[^>]+src\s*=", tut, re.IGNORECASE)
    nav_targets = re.findall(r"<nav[^>]*>.*?</nav>", tut, re.DOTALL)
    assert nav_targets
    for href in re.findall(r'href="#([^"]+)"', nav_targets[0]):
        assert f'id="{href}"' in tut

    # Check mirrored fixture parity between packaged data and examples/trust.
    pkg_dir = ROOT / "src" / "contextra" / "data" / "trust-ref-v1"
    ex_dir = ROOT / "examples" / "trust"
    assert sorted(p.name for p in pkg_dir.iterdir()) == sorted(p.name for p in ex_dir.iterdir())
    for p in pkg_dir.iterdir():
        assert p.read_bytes() == (ex_dir / p.name).read_bytes()
