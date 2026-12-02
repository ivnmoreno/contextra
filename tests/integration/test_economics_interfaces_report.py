import socket
from pathlib import Path

import pytest

import contextra
from contextra.cli import main
from contextra.config import load_config
from contextra.jsonio import as_array, as_object, canonical
from contextra.reference_profile import load_reference_profile
from contextra.replay import evaluate_result
from contextra.runner import run_experiment

ROOT = Path(__file__).parents[2]
DEMO = ROOT / "examples/evaluation-demo"
PRICING_DEMO = ROOT / "examples/economics-demo/pricing.json"


def test_root_exports_api_cli_parity_and_no_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for sym in (
        "EconomicsError",
        "PricingModel",
        "EconomicsArtifact",
        "load_pricing",
        "derive_economics",
        "load_economics",
        "write_economics",
        "render_economics_report",
    ):
        assert hasattr(contextra, sym)

    ds = contextra.load_dataset(DEMO / "dataset")
    prof = load_reference_profile(DEMO / "profile.json", dataset=ds)
    src = tmp_path / "src.json"
    src.write_text(
        canonical(run_experiment(load_config(DEMO / "config.toml")).to_dict()), encoding="utf-8"
    )
    eval_art = evaluate_result(src, dataset=ds, profile=prof, evaluator="eval-v2")

    def forbid(*args: object, **kwargs: object) -> None:
        raise AssertionError("economics attempted network or model execution")

    with monkeypatch.context() as m:
        m.setattr(socket, "socket", forbid)
        m.setattr("contextra.runner.resolve_provider", forbid)
        m.setattr("contextra.runner.resolve_embedding", forbid)
        m.setattr("contextra.cli.run_experiment", forbid)

        pricing = contextra.load_pricing(PRICING_DEMO)
        art = contextra.derive_economics(
            src,
            dataset=ds,
            pricing=pricing,
            evaluator="eval-v2",
            profile=prof,
            evaluation=eval_art,
        )
        api_dir = tmp_path / "api_out"
        api_json = contextra.write_economics(art, api_dir)
        reloaded = contextra.load_economics(
            api_json,
            source=src,
            dataset=ds,
            pricing=pricing,
            evaluator="eval-v2",
            profile=prof,
            evaluation=eval_art,
        )
        assert reloaded.to_dict() == art.to_dict()
        api_md = contextra.render_economics_report(art)

        eval_cli_dir = tmp_path / "cli_eval"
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
                    str(eval_cli_dir),
                ]
            )
            == 0
        )
        cli_dir = tmp_path / "cli_out"
        rc = main(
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
                str(eval_cli_dir / "evaluation.json"),
                "--output-dir",
                str(cli_dir),
            ]
        )
        assert rc == 0
        assert (cli_dir / "economics.json").read_bytes() == api_json.read_bytes()
        assert (cli_dir / "economics.md").read_bytes() == api_md.encode("utf-8")


def test_repricing_and_evaluator_independence_ev018_ev019(tmp_path: Path) -> None:
    import json

    ds = contextra.load_builtin_dataset("reference-v1")
    prof_raw = json.loads((DEMO / "reference-v1-profile.json").read_text(encoding="utf-8"))
    as_object(as_array(as_object(as_array(prof_raw["questions"])[0])["components"])[0])[
        "variants"
    ] = ["different-variant"]
    alt_prof_path = tmp_path / "alt_prof.json"
    alt_prof_path.write_text(json.dumps(prof_raw), encoding="utf-8")
    prof = load_reference_profile(alt_prof_path, dataset=ds)
    src = ROOT / "tests/fixtures/results/m1-offline-v1.json"
    eval_v2 = evaluate_result(src, dataset=ds, profile=prof, evaluator="eval-v2")
    p1 = contextra.load_pricing(PRICING_DEMO)
    raw_p2 = json.loads(PRICING_DEMO.read_text(encoding="utf-8"))
    raw_p2["token_rates"]["generation_input"]["rate"] = "4.00"
    raw_p2["token_rates"]["generation_output"]["rate"] = "12.00"
    p2_path = tmp_path / "p2.json"
    p2_path.write_text(json.dumps(raw_p2), encoding="utf-8")
    p2 = contextra.load_pricing(p2_path)

    a1 = contextra.derive_economics(src, dataset=ds, pricing=p1, evaluator="eval-v1")
    a2 = contextra.derive_economics(
        src, dataset=ds, pricing=p1, evaluator="eval-v2", profile=prof, evaluation=eval_v2
    )
    a2_doubled = contextra.derive_economics(
        src, dataset=ds, pricing=p2, evaluator="eval-v2", profile=prof, evaluation=eval_v2
    )
    assert a1.to_dict()["ledger"] == a2.to_dict()["ledger"]
    # full_context (summaries[0]) differs cleanly between eval-v1 (12) and alt eval-v2 (11)
    assert (
        as_object(as_array(a1.to_dict()["summaries"])[0])["cost"]
        == as_object(as_array(a2.to_dict()["summaries"])[0])["cost"]
    )
    assert (
        as_object(as_array(a1.to_dict()["summaries"])[0])["cps"]
        != as_object(as_array(a2.to_dict()["summaries"])[0])["cps"]
    )
    # EV-019: doubled pricing scales costs/CPS identically without changing evaluation_binding
    assert a2_doubled.to_dict()["evaluation_binding"] == a2.to_dict()["evaluation_binding"]
    assert (
        as_object(as_array(a2_doubled.to_dict()["summaries"])[0])["cps"]
        != as_object(as_array(a2.to_dict()["summaries"])[0])["cps"]
    )


def test_ir005_07_exact_public_api_signatures_and_required_evaluator(tmp_path: Path) -> None:
    import inspect
    from typing import Any, cast

    from contextra.economics import derive_economics, load_economics, write_economics
    from contextra.pricing import load_pricing
    from contextra.report import render_economics_report

    assert contextra.load_pricing is load_pricing
    assert contextra.derive_economics is derive_economics
    assert contextra.load_economics is load_economics
    assert contextra.write_economics is write_economics
    assert contextra.render_economics_report is render_economics_report

    sig_lp = inspect.signature(load_pricing)
    assert list(sig_lp.parameters) == ["path"]

    sig_de = inspect.signature(derive_economics)
    assert list(sig_de.parameters) == [
        "source",
        "dataset",
        "pricing",
        "evaluator",
        "profile",
        "evaluation",
    ]
    assert sig_de.parameters["evaluator"].kind is inspect.Parameter.KEYWORD_ONLY
    assert sig_de.parameters["evaluator"].default is inspect.Parameter.empty

    sig_le = inspect.signature(load_economics)
    assert list(sig_le.parameters) == [
        "path",
        "source",
        "dataset",
        "pricing",
        "evaluator",
        "profile",
        "evaluation",
    ]
    assert sig_le.parameters["evaluator"].kind is inspect.Parameter.KEYWORD_ONLY
    assert sig_le.parameters["evaluator"].default is inspect.Parameter.empty

    sig_we = inspect.signature(write_economics)
    assert list(sig_we.parameters) == ["artifact", "output_dir"]

    sig_rr = inspect.signature(render_economics_report)
    assert list(sig_rr.parameters) == ["artifact"]

    ds = contextra.load_builtin_dataset("reference-v1")
    pricing = load_pricing(PRICING_DEMO)
    src = ROOT / "tests/fixtures/results/m1-offline-v1.json"

    with pytest.raises(TypeError):
        cast(Any, derive_economics)(src, dataset=ds, pricing=pricing)

    art = derive_economics(src, dataset=ds, pricing=pricing, evaluator="eval-v1")
    out_p = write_economics(art, tmp_path / "sig_out")

    with pytest.raises(TypeError):
        cast(Any, load_economics)(out_p, source=src, dataset=ds, pricing=pricing)

    with pytest.raises(TypeError):
        cast(Any, load_economics)(
            out_p,
            source=src,
            dataset=ds,
            pricing=pricing,
            evaluator="eval-v1",
            max_economics_bytes=10_000,
        )
    with pytest.raises(TypeError):
        cast(Any, load_economics)(
            out_p, source=src, dataset=ds, pricing=pricing, evaluator="eval-v1", max_depth=8
        )
    with pytest.raises(TypeError):
        cast(Any, load_economics)(
            out_p, source=src, dataset=ds, pricing=pricing, evaluator="eval-v1", max_entries=100
        )
