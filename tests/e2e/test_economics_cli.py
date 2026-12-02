import hashlib
import json
import runpy
import socket
from pathlib import Path

import pytest

import contextra.economics as econ_mod
from contextra.cli import main
from contextra.config import load_config
from contextra.jsonio import (
    MAX_ECONOMIC_ID_CHARS,
    ContextraError,
    _read_bounded_bytes,
    as_array,
    as_object,
    canonical,
    loads,
)
from contextra.runner import run_experiment

ROOT = Path(__file__).parents[2]
DEMO = ROOT / "examples/evaluation-demo"
PRICING_DEMO = ROOT / "examples/economics-demo/pricing.json"
M1_PIN = ROOT / "tests/fixtures/results/m1-offline-v1.json"
M2_PIN = ROOT / "tests/fixtures/results/m2-offline-v2.json"
REF_PROFILE = DEMO / "reference-v1-profile.json"


def test_cli_quickstart_e2e_parity_m1_m2_and_arg_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. evaluation-demo eval-v1 & eval-v2 E2E (EV-018) with unchanged SHA-256 and offline checks
    src = tmp_path / "run.json"
    src.write_text(
        canonical(run_experiment(load_config(DEMO / "config.toml")).to_dict()), encoding="utf-8"
    )
    src_sha = hashlib.sha256(src.read_bytes()).hexdigest()
    pricing_sha = hashlib.sha256(PRICING_DEMO.read_bytes()).hexdigest()

    def forbid(*args: object, **kwargs: object) -> None:
        raise AssertionError("CLI economics must stay offline without model execution")

    with monkeypatch.context() as m:
        m.setattr(socket, "socket", forbid)
        m.setattr("contextra.runner.resolve_provider", forbid)
        m.setattr("contextra.runner.resolve_embedding", forbid)
        m.setattr("contextra.cli.run_experiment", forbid)

        out_v1 = tmp_path / "econ_v1"
        assert (
            main(
                [
                    "economics",
                    str(src),
                    "--pricing",
                    str(PRICING_DEMO),
                    "--dataset",
                    str(DEMO / "dataset"),
                    "--evaluator",
                    "eval-v1",
                    "--output-dir",
                    str(out_v1),
                ]
            )
            == 0
        )
        eval_v2_dir = tmp_path / "eval_v2_pre"
        assert (
            main(
                [
                    "evaluate",
                    str(src),
                    "--evaluator",
                    "eval-v2",
                    "--reference-profile",
                    str(DEMO / "profile.json"),
                    "--dataset",
                    str(DEMO / "dataset"),
                    "--output-dir",
                    str(eval_v2_dir),
                ]
            )
            == 0
        )
        out_v2 = tmp_path / "econ_v2"
        assert (
            main(
                [
                    "economics",
                    str(src),
                    "--pricing",
                    str(PRICING_DEMO),
                    "--dataset",
                    str(DEMO / "dataset"),
                    "--evaluator",
                    "eval-v2",
                    "--reference-profile",
                    str(DEMO / "profile.json"),
                    "--evaluation",
                    str(eval_v2_dir / "evaluation.json"),
                    "--output-dir",
                    str(out_v2),
                ]
            )
            == 0
        )

    assert hashlib.sha256(src.read_bytes()).hexdigest() == src_sha
    assert hashlib.sha256(PRICING_DEMO.read_bytes()).hexdigest() == pricing_sha
    d1 = as_object(loads((out_v1 / "economics.json").read_text(encoding="utf-8")))
    d2 = as_object(loads((out_v2 / "economics.json").read_text(encoding="utf-8")))
    assert d1["ledger"] == d2["ledger"]
    assert as_object(d1["methods"])["evaluation_source"] == "recomputed_original_eval_v1"
    assert as_object(d2["methods"])["evaluation_source"] == "validated_derived_eval_v2"

    # 2. Pinned M1 admission & Pinned M2 rejection (no output created)
    m1_eval_dir = tmp_path / "m1_eval"
    assert (
        main(
            [
                "evaluate",
                str(M1_PIN),
                "--evaluator",
                "eval-v2",
                "--reference-profile",
                str(REF_PROFILE),
                "--builtin",
                "reference-v1",
                "--output-dir",
                str(m1_eval_dir),
            ]
        )
        == 0
    )
    m1_out = tmp_path / "m1_econ"
    assert (
        main(
            [
                "economics",
                str(M1_PIN),
                "--pricing",
                str(PRICING_DEMO),
                "--builtin",
                "reference-v1",
                "--evaluator",
                "eval-v2",
                "--reference-profile",
                str(REF_PROFILE),
                "--evaluation",
                str(m1_eval_dir / "evaluation.json"),
                "--output-dir",
                str(m1_out),
            ]
        )
        == 0
    )
    assert len(as_array(as_object(loads((m1_out / "economics.json").read_text()))["rows"])) == 24

    m2_out = tmp_path / "m2_rejected"
    assert (
        main(
            [
                "economics",
                str(M2_PIN),
                "--pricing",
                str(PRICING_DEMO),
                "--builtin",
                "semantic-v1",
                "--evaluator",
                "eval-v1",
                "--output-dir",
                str(m2_out),
            ]
        )
        == 2
    )
    assert not m2_out.exists()

    # 3. EV-015 mixed currency pricing file -> exit 2, zero output
    mixed_p = tmp_path / "mixed_currency.json"
    raw_p = json.loads(PRICING_DEMO.read_text(encoding="utf-8"))
    raw_p["fixed_charges"] = [
        {
            "charge_id": "bad",
            "category": "fixed_preparation",
            "trigger": "preparation_started",
            "unit": "per_preparation",
            "state": "known",
            "amount": "0.10",
            "currency": "EUR",
        }
    ]
    mixed_p.write_text(json.dumps(raw_p), encoding="utf-8")
    mixed_out = tmp_path / "mixed_out"
    assert (
        main(
            [
                "economics",
                str(src),
                "--pricing",
                str(mixed_p),
                "--dataset",
                str(DEMO / "dataset"),
                "--evaluator",
                "eval-v1",
                "--output-dir",
                str(mixed_out),
            ]
        )
        == 2
    )
    assert not mixed_out.exists()

    # 4. Parser / validation / overlimit errors exit 2 without echoing untrusted values
    secret_val = "SECRET-ARG-\x1b[31m"
    assert main(["economics", secret_val, "--bogus-flag"]) == 2
    assert secret_val not in capsys.readouterr().err
    bad_arg_sets = [
        [
            "economics",
            str(src),
            "--dataset",
            str(DEMO / "dataset"),
            "--evaluator",
            "eval-v1",
            "--output-dir",
            str(tmp_path / "x1"),
        ],  # missing --pricing
        [
            "economics",
            str(src),
            "--pricing",
            str(PRICING_DEMO),
            "--evaluator",
            "eval-v1",
            "--output-dir",
            str(tmp_path / "x2"),
        ],  # missing dataset/builtin
        [
            "economics",
            str(src),
            "--pricing",
            str(PRICING_DEMO),
            "--dataset",
            str(DEMO / "dataset"),
            "--builtin",
            "reference-v1",
            "--evaluator",
            "eval-v1",
            "--output-dir",
            str(tmp_path / "x3"),
        ],  # mutually exclusive
        [
            "economics",
            str(src),
            "--pricing",
            str(PRICING_DEMO),
            "--dataset",
            str(DEMO / "dataset"),
            "--output-dir",
            str(tmp_path / "x4"),
        ],  # missing evaluator
        [
            "economics",
            str(src),
            "--pricing",
            str(PRICING_DEMO),
            "--dataset",
            str(DEMO / "dataset"),
            "--evaluator",
            "eval-v1",
            "--reference-profile",
            str(DEMO / "profile.json"),
            "--output-dir",
            str(tmp_path / "x5"),
        ],  # profile under eval-v1
        [
            "economics",
            str(src),
            "--pricing",
            str(PRICING_DEMO),
            "--dataset",
            str(DEMO / "dataset"),
            "--evaluator",
            "eval-v2",
            "--output-dir",
            str(tmp_path / "x6"),
        ],  # eval-v2 missing profile
    ]
    for argv in bad_arg_sets:
        assert main(argv) == 2

    # Escaped stdout when output-dir contains terminal escapes
    capsys.readouterr()
    evil_out = tmp_path / "out-\x1b[31m-evil"
    assert (
        main(
            [
                "economics",
                str(src),
                "--pricing",
                str(PRICING_DEMO),
                "--dataset",
                str(DEMO / "dataset"),
                "--evaluator",
                "eval-v1",
                "--output-dir",
                str(evil_out),
            ]
        )
        == 0
    )
    assert "\x1b" not in capsys.readouterr().out

    # Overlimit profile ID & overlimit local dataset ID via CLI fail cleanly exit 2
    long_id = "x" * (MAX_ECONOMIC_ID_CHARS + 5)
    over_prof = tmp_path / "over_prof.json"
    prof_raw = json.loads((DEMO / "profile.json").read_text(encoding="utf-8"))
    prof_raw["profile_id"] = long_id
    over_prof.write_text(json.dumps(prof_raw), encoding="utf-8")
    assert (
        main(
            [
                "economics",
                str(src),
                "--pricing",
                str(PRICING_DEMO),
                "--dataset",
                str(DEMO / "dataset"),
                "--evaluator",
                "eval-v2",
                "--reference-profile",
                str(over_prof),
                "--evaluation",
                str(eval_v2_dir / "evaluation.json"),
                "--output-dir",
                str(tmp_path / "over_prof_out"),
            ]
        )
        == 2
    )
    assert not (tmp_path / "over_prof_out").exists()

    # Overlimit local dataset manifest dataset_id via CLI -> exit 2 without output
    over_ds = tmp_path / "over_ds"
    over_ds.mkdir()
    for fname in ("documents.jsonl", "questions.jsonl", "annotations.jsonl"):
        (over_ds / fname).write_bytes((DEMO / "dataset" / fname).read_bytes())
    man = json.loads((DEMO / "dataset" / "manifest.json").read_text(encoding="utf-8"))
    man["dataset_id"] = long_id
    (over_ds / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    assert (
        main(
            [
                "economics",
                str(src),
                "--pricing",
                str(PRICING_DEMO),
                "--dataset",
                str(over_ds),
                "--evaluator",
                "eval-v1",
                "--output-dir",
                str(tmp_path / "over_ds_out"),
            ]
        )
        == 2
    )
    assert not (tmp_path / "over_ds_out").exists()

    # Explicit --evaluation <path> positive parity under eval-v2
    ev_dir = tmp_path / "ev_art_dir"
    assert (
        main(
            [
                "evaluate",
                str(src),
                "--evaluator",
                "eval-v2",
                "--reference-profile",
                str(DEMO / "profile.json"),
                "--dataset",
                str(DEMO / "dataset"),
                "--output-dir",
                str(ev_dir),
            ]
        )
        == 0
    )
    out_v2_path = tmp_path / "econ_v2_from_file"
    assert (
        main(
            [
                "economics",
                str(src),
                "--pricing",
                str(PRICING_DEMO),
                "--dataset",
                str(DEMO / "dataset"),
                "--evaluator",
                "eval-v2",
                "--reference-profile",
                str(DEMO / "profile.json"),
                "--evaluation",
                str(ev_dir / "evaluation.json"),
                "--output-dir",
                str(out_v2_path),
            ]
        )
        == 0
    )
    assert (out_v2_path / "economics.json").read_bytes() == (out_v2 / "economics.json").read_bytes()


def test_cli_fault_dispatch_matrix_i04(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    foreign = tmp_path / "foreign.txt"
    foreign.write_text("KEEP", encoding="utf-8")

    real_pub = econ_mod._publish_economics

    # Ordinary OSError/NotImplementedError precommit -> exit 2
    for stage in (
        "before-reservation",
        "after-reservation",
        "report-write",
        "json-write",
        "before-link",
        "link-write",
    ):
        for exc_cls in (OSError, NotImplementedError):
            dest = tmp_path / f"cli_fail_{stage}_{exc_cls.__name__}"

            def fail_pub(
                art: econ_mod.EconomicsArtifact,
                out_dir: str | Path,
                pub: econ_mod._Publication | None = None,
                *,
                _stage: str = stage,
                _cls: type[BaseException] = exc_cls,
            ) -> Path:
                return real_pub(
                    art,
                    out_dir,
                    pub,
                    _stage_hook=lambda s: (
                        (_ for _ in ()).throw(_cls("boom")) if s == _stage else None
                    ),
                )

            with monkeypatch.context() as m:
                m.setattr("contextra.cli._publish_economics", fail_pub)
                rc = main(
                    [
                        "economics",
                        str(M1_PIN),
                        "--pricing",
                        str(PRICING_DEMO),
                        "--builtin",
                        "reference-v1",
                        "--evaluator",
                        "eval-v1",
                        "--output-dir",
                        str(dest),
                    ]
                )
            assert rc == 2
            assert not (dest / "economics.json").exists()

    # Precommit KeyboardInterrupt -> exit 130
    for stage in ("before-reservation", "report-write", "before-link", "link-write"):
        dest_int = tmp_path / f"cli_int_{stage}"

        def int_pub(
            art: econ_mod.EconomicsArtifact,
            out_dir: str | Path,
            pub: econ_mod._Publication | None = None,
            *,
            _stage: str = stage,
        ) -> Path:
            return real_pub(
                art,
                out_dir,
                pub,
                _stage_hook=lambda s: (
                    (_ for _ in ()).throw(KeyboardInterrupt()) if s == _stage else None
                ),
            )

        with monkeypatch.context() as m:
            m.setattr("contextra.cli._publish_economics", int_pub)
            rc = main(
                [
                    "economics",
                    str(M1_PIN),
                    "--pricing",
                    str(PRICING_DEMO),
                    "--builtin",
                    "reference-v1",
                    "--evaluator",
                    "eval-v1",
                    "--output-dir",
                    str(dest_int),
                ]
            )
        assert rc == 130
        assert not (dest_int / "economics.json").exists()

    # Confirmed postcommit faults (after-link / cleanup / success-report) -> exit 0!
    for stage in ("after-link", "cleanup"):
        dest_post = tmp_path / f"cli_post_{stage}"

        def post_pub(
            art: econ_mod.EconomicsArtifact,
            out_dir: str | Path,
            pub: econ_mod._Publication | None = None,
            *,
            _stage: str = stage,
        ) -> Path:
            return real_pub(
                art,
                out_dir,
                pub,
                _stage_hook=lambda s: (
                    (_ for _ in ()).throw(KeyboardInterrupt()) if s == _stage else None
                ),
            )

        with monkeypatch.context() as m:
            m.setattr("contextra.cli._publish_economics", post_pub)
            rc = main(
                [
                    "economics",
                    str(M1_PIN),
                    "--pricing",
                    str(PRICING_DEMO),
                    "--builtin",
                    "reference-v1",
                    "--evaluator",
                    "eval-v1",
                    "--output-dir",
                    str(dest_post),
                ]
            )
        assert rc == 0
        assert (dest_post / "economics.json").is_file()

    # cancel-cleanup via CLI (_finish_publication KeyboardInterrupt postcommit) -> exit 0
    real_finish = econ_mod._finish_publication

    def cancel_finish(directory: int, staged: tuple[int, int] | None, committed: bool) -> None:
        real_finish(directory, staged, committed)
        raise KeyboardInterrupt

    dest_cc = tmp_path / "cli_cancel_cleanup"
    with monkeypatch.context() as m:
        m.setattr("contextra.economics._finish_publication", cancel_finish)
        assert (
            main(
                [
                    "economics",
                    str(M1_PIN),
                    "--pricing",
                    str(PRICING_DEMO),
                    "--builtin",
                    "reference-v1",
                    "--evaluator",
                    "eval-v1",
                    "--output-dir",
                    str(dest_cc),
                ]
            )
            == 0
        )
    assert (dest_cc / "economics.json").is_file()

    # success-report fault in CLI print loop after confirmed commit -> still exit 0
    dest_sr = tmp_path / "cli_post_report"
    with monkeypatch.context() as m:
        m.setattr(
            "contextra.cli.terminal_label",
            lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()),
        )
        assert (
            main(
                [
                    "economics",
                    str(M1_PIN),
                    "--pricing",
                    str(PRICING_DEMO),
                    "--builtin",
                    "reference-v1",
                    "--evaluator",
                    "eval-v1",
                    "--output-dir",
                    str(dest_sr),
                ]
            )
            == 0
        )
    assert foreign.read_text(encoding="utf-8") == "KEEP"


def test_offline_demo_script_runs_cleanly_in_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(ROOT / "examples/economics_offline_demo.py"), run_name="__main__")
    captured = capsys.readouterr()
    assert "uniform_hypothetical" in captured.out.lower() or "economics" in captured.out.lower()
    assert list(tmp_path.rglob("economics.json"))
    assert list(tmp_path.rglob("economics.md"))


def test_ir005_02_eval_v2_requires_both_profile_and_evaluation_and_stdout_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    src = tmp_path / "src.json"
    src.write_text(
        canonical(run_experiment(load_config(DEMO / "config.toml")).to_dict()), encoding="utf-8"
    )
    ev_dir = tmp_path / "eval_out"
    assert (
        main(
            [
                "evaluate",
                str(src),
                "--evaluator",
                "eval-v2",
                "--reference-profile",
                str(DEMO / "profile.json"),
                "--dataset",
                str(DEMO / "dataset"),
                "--output-dir",
                str(ev_dir),
            ]
        )
        == 0
    )
    eval_path = ev_dir / "evaluation.json"
    missing_src = tmp_path / "never_read_source.json"

    # eval-v2 without --evaluation fails exit 2 before reading source or creating output-dir
    no_eval_out = tmp_path / "no_eval_out"
    assert (
        main(
            [
                "economics",
                str(missing_src),
                "--pricing",
                str(PRICING_DEMO),
                "--dataset",
                str(DEMO / "dataset"),
                "--evaluator",
                "eval-v2",
                "--reference-profile",
                str(DEMO / "profile.json"),
                "--output-dir",
                str(no_eval_out),
            ]
        )
        == 2
    )
    assert not no_eval_out.exists()

    # Wait: even when src exists, eval-v2 without --evaluation MUST fail exit 2 without output
    no_eval_existing = tmp_path / "no_eval_existing"
    assert (
        main(
            [
                "economics",
                str(src),
                "--pricing",
                str(PRICING_DEMO),
                "--dataset",
                str(DEMO / "dataset"),
                "--evaluator",
                "eval-v2",
                "--reference-profile",
                str(DEMO / "profile.json"),
                "--output-dir",
                str(no_eval_existing),
            ]
        )
        == 2
    )
    assert not no_eval_existing.exists()

    # eval-v2 without --reference-profile fails exit 2 before creating output-dir
    no_prof_out = tmp_path / "no_prof_out"
    assert (
        main(
            [
                "economics",
                str(missing_src),
                "--pricing",
                str(PRICING_DEMO),
                "--dataset",
                str(DEMO / "dataset"),
                "--evaluator",
                "eval-v2",
                "--evaluation",
                str(eval_path),
                "--output-dir",
                str(no_prof_out),
            ]
        )
        == 2
    )
    assert not no_prof_out.exists()

    # eval-v1 rejects --evaluation
    v1_with_eval = tmp_path / "v1_with_eval"
    assert (
        main(
            [
                "economics",
                str(src),
                "--pricing",
                str(PRICING_DEMO),
                "--dataset",
                str(DEMO / "dataset"),
                "--evaluator",
                "eval-v1",
                "--evaluation",
                str(eval_path),
                "--output-dir",
                str(v1_with_eval),
            ]
        )
        == 2
    )
    assert not v1_with_eval.exists()

    # Exact stdout summary format:
    # <strategy>: <c>/<cfg> completed, <succ> successes, complete_total=<v> <cur>, cps=<cps>
    capsys.readouterr()
    ok_out = tmp_path / "ok_v2_out"
    seen_reads: list[tuple[str, Path]] = []
    real_rb = _read_bounded_bytes

    def spy_read(
        path: str | Path, stage: str, max_bytes: int, *, error_cls: type[ContextraError]
    ) -> bytes:
        seen_reads.append((stage, Path(path)))
        return real_rb(path, stage, max_bytes, error_cls=error_cls)

    with monkeypatch.context() as m:
        m.setattr("contextra.economics._read_bounded_bytes", spy_read)
        assert (
            main(
                [
                    "economics",
                    str(src),
                    "--pricing",
                    str(PRICING_DEMO),
                    "--dataset",
                    str(DEMO / "dataset"),
                    "--evaluator",
                    "eval-v2",
                    "--reference-profile",
                    str(DEMO / "profile.json"),
                    "--evaluation",
                    str(eval_path),
                    "--output-dir",
                    str(ok_out),
                ]
            )
            == 0
        )
    assert seen_reads == [("source", src), ("evaluation", eval_path)]
    out_lines = capsys.readouterr().out.strip().splitlines()
    assert str(ok_out) in out_lines[0]
    assert "full_context: 2/2 completed, 2 successes, complete_total=" in out_lines[1]
    assert " USD, cps=" in out_lines[1]
    assert "lexical_rag: 2/2 completed, 2 successes, complete_total=" in out_lines[2]
    assert " USD, cps=" in out_lines[2]
