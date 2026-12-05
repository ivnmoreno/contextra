"""End-to-end tests for Feature 008 CLI, examples, scenarios, and doc consistency."""

from __future__ import annotations

import os
import runpy
import socket
from pathlib import Path

import pytest

from contextra import get_scenario, load_config
from contextra.cli import main
from contextra.jsonio import as_array, as_object, loads

ROOT = Path(__file__).resolve().parents[2]


def test_remote_example_configs_fail_closed_and_make_no_network_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def forbid(*args: object, **kwargs: object) -> None:
        raise AssertionError("No socket call permitted for disabled remote templates")

    monkeypatch.setattr(socket, "socket", forbid)
    for folder in ("remote-perplexity-contextual", "remote-openrouter"):
        cfg_path = ROOT / "examples" / folder / "config.toml"
        cfg = load_config(cfg_path)
        assert (
            as_object(cfg.effective_config()["embedding"])["authorize_injected_provider"] is False
        )
        out_dir = tmp_path / folder
        code = main(["run", str(cfg_path), "--output-dir", str(out_dir)])
        assert code == 3
        assert not out_dir.exists()
        capsys.readouterr()

    # Also confirm remote-only opt-out fails with offline generation enabled.
    local_cfg = tmp_path / "offline_gen_remote_emb.toml"
    local_cfg.write_text(
        "\n".join(
            [
                "schema_version = 1",
                '[dataset]\nbuiltin = "semantic-v1"',
                '[strategies]\nenabled = ["dense_rag"]',
                '[provider]\nkind = "offline"',
                '[embedding]\nkind = "perplexity"\nmode = "contextual"\n'
                'document_prefix = ""\nquery_prefix = ""',
                '[embedding.perplexity]\nmodel = "pplx-embed-v2-context-0.6b"\n'
                "authorize_external_requests = false",
            ]
        ),
        encoding="utf-8",
    )
    out_only_emb = tmp_path / "only_emb"
    assert main(["run", str(local_cfg), "--output-dir", str(out_only_emb)]) == 3
    assert not out_only_emb.exists()


def test_contextual_offline_demo_runs_without_secrets(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def forbid(*args: object, **kwargs: object) -> None:
        raise AssertionError("No network calls allowed in offline contextual demo")

    monkeypatch.setattr(socket, "socket", forbid)
    before_env = dict(os.environ)
    runpy.run_path(str(ROOT / "examples" / "contextual_offline_demo.py"), run_name="__main__")
    captured = capsys.readouterr()
    assert "[SIMULATED] Offline contextual paired demo" in captured.out
    assert "independent=0.00 contextual=1.00" in captured.out
    assert "Comparison: controlled" in captured.out
    assert "runtime_config" in captured.out
    # Demo cleans up its temporary placeholder env key without disturbing caller env.
    assert os.environ == before_env


def test_cli_inspect_compare_export_verify_on_contextual_runs_stay_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import base64
    import json
    import urllib.request

    from contextra import generate_scenario_dataset, run_experiment, write_generated_dataset
    from contextra.remote_embeddings import PerplexityEmbeddingProvider

    monkeypatch.setenv("PPLX_SIMULATED_DEMO_KEY", "pplx-cli-offline-key")
    sites = (
        "Harbor Pier",
        "Estuary Quay",
        "Marina Dock",
        "Breakwater Berth",
        "Jetty Wharf",
        "Channel Lock",
        "Tidal Slip",
        "Seawall Hold",
    )

    def _b64(vals: list[int]) -> str:
        return base64.b64encode(bytes(v & 0xFF for v in vals)).decode("ascii")

    def _vec(text: str, *, ctx_sites: list[str]) -> list[int]:
        out = [0] * 1024
        if "safety lock" in text:
            out[0] = 50
        for idx, site in enumerate(sites):
            if site in text or site in ctx_sites:
                out[idx + 1] = 100
        if not any(out[:16]):
            out[15] = 40
        return out

    def transport(req: urllib.request.Request, _t: float) -> bytes:
        assert isinstance(req.data, bytes)
        body = json.loads(req.data.decode("utf-8"))
        if body["input_type"] == "query":
            qt = str(body["input"][0])
            items: list[object] = [
                {
                    "object": "embedding",
                    "index": 0,
                    "embedding": _b64(_vec(qt, ctx_sites=[s for s in sites if s in qt])),
                }
            ]
        elif isinstance(body["input"][0], list):
            items = [
                {
                    "object": "list",
                    "index": gi,
                    "data": [
                        {
                            "object": "embedding",
                            "index": ci,
                            "embedding": _b64(
                                _vec(
                                    t,
                                    ctx_sites=[s for s in sites if s in " ".join(grp)],
                                )
                            ),
                        }
                        for ci, t in enumerate(grp)
                    ],
                }
                for gi, grp in enumerate(body["input"])
            ]
        else:
            items = [
                {"object": "embedding", "index": i, "embedding": _b64(_vec(t, ctx_sites=[]))}
                for i, t in enumerate(body["input"])
            ]
        return json.dumps(
            {
                "object": "list",
                "model": body["model"],
                "data": items,
                "usage": {
                    "prompt_tokens": 40,
                    "total_tokens": 40,
                    "cost": {"total_cost": 0.0008, "currency": "USD"},
                },
            }
        ).encode("utf-8")

    workload = generate_scenario_dataset(
        "ref-009-distractor-heavy",
        seed=11,
        split="validation",
        dimensions={
            "document_count": 8,
            "distractor_per_question": 2,
            "context_dependent_variants": True,
        },
    )
    ds_dir = tmp_path / "ds"
    write_generated_dataset(workload, ds_dir)
    for arm in ("independent", "contextual"):
        cfg = load_config(ROOT / "examples" / "remote-perplexity-contextual" / "config.toml")
        eff = as_object(cfg.effective_config())
        emb = as_object(eff["embedding"])
        emb["mode"] = arm
        emb["authorize_injected_provider"] = True
        pplx = as_object(emb["perplexity"])
        pplx["api_key_env"] = "PPLX_SIMULATED_DEMO_KEY"
        pplx["authorize_external_requests"] = True
        eff["provider"] = {"authorize_injected_provider": True}
        from contextra.config import ExperimentConfig

        arm_cfg = ExperimentConfig.from_dict(eff)
        run_experiment(
            arm_cfg,
            dataset=workload.dataset,
            embedding_provider=PerplexityEmbeddingProvider(
                arm_cfg.embedding_identity, transport=transport
            ),
            output_dir=tmp_path / arm,
        )
    ind_res = next((tmp_path / "independent").glob("*/result.json"))
    ctx_res = next((tmp_path / "contextual").glob("*/result.json"))

    # CLI downstream commands work offline with no PERPLEXITY_API_KEY in env.
    monkeypatch.delenv("PPLX_SIMULATED_DEMO_KEY", raising=False)

    def forbid(*args: object, **kwargs: object) -> None:
        raise AssertionError("CLI inspect/compare/export/verify must stay offline")

    monkeypatch.setattr(socket, "socket", forbid)
    assert main(["report", str(ctx_res)]) == 0
    report_out = capsys.readouterr().out
    assert "Embedding mode: contextual." in report_out

    assert (
        main(
            [
                "evaluate",
                str(ind_res),
                "--evaluator",
                "eval-v2",
                "--reference-profile",
                str(ds_dir / "reference_profile.json"),
                "--dataset",
                str(ds_dir),
                "--output-dir",
                str(tmp_path / "eval-ind"),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "evaluate",
                str(ctx_res),
                "--evaluator",
                "eval-v2",
                "--reference-profile",
                str(ds_dir / "reference_profile.json"),
                "--dataset",
                str(ds_dir),
                "--output-dir",
                str(tmp_path / "eval-ctx"),
            ]
        )
        == 0
    )
    capsys.readouterr()

    assert (
        main(
            [
                "inspect",
                str(ctx_res),
                "--dataset",
                str(ds_dir),
                "--evaluator",
                "eval-v2",
                "--reference-profile",
                str(ds_dir / "reference_profile.json"),
                "--evaluation",
                str(tmp_path / "eval-ctx" / "evaluation.json"),
                "--format",
                "json",
            ]
        )
        == 0
    )
    proj_json = as_object(loads(capsys.readouterr().out))
    assert as_object(proj_json["provenance"])["embedding_mode"] == "contextual"
    assert as_object(proj_json["provenance"])["embedding_simulated"] is True

    ind_proj_dir = tmp_path / "proj-ind"
    ctx_proj_dir = tmp_path / "proj-ctx"
    for res_p, eval_p, out_p in (
        (ind_res, tmp_path / "eval-ind" / "evaluation.json", ind_proj_dir),
        (ctx_res, tmp_path / "eval-ctx" / "evaluation.json", ctx_proj_dir),
    ):
        assert (
            main(
                [
                    "export",
                    str(res_p),
                    "--dataset",
                    str(ds_dir),
                    "--evaluator",
                    "eval-v2",
                    "--reference-profile",
                    str(ds_dir / "reference_profile.json"),
                    "--evaluation",
                    str(eval_p),
                    "--output-dir",
                    str(out_p),
                ]
            )
            == 0
        )
    capsys.readouterr()

    cmp_bundle = tmp_path / "cli-cmp-bundle"
    assert (
        main(
            [
                "compare",
                str(ind_proj_dir / "report.json"),
                str(ctx_proj_dir / "report.json"),
                "--from-projections",
                "--output-dir",
                str(cmp_bundle),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert main(["verify", str(cmp_bundle), "--format", "json"]) == 0
    ver = as_object(loads(capsys.readouterr().out))
    assert ver["artifact_schema"] == "contextra.comparison/1"


def test_scenarios_and_documentation_reconciliation() -> None:
    for sid in ("ref-002-semantic-search", "ref-009-distractor-heavy"):
        text = get_scenario(sid).to_dict()
        joined = " ".join(str(x) for x in as_array(text["limitations"]))
        assert "remote contextual embeddings are deferred" not in joined
        assert "remain unimplemented" not in joined

    docs_blob = "\n".join(
        path.read_text(encoding="utf-8")
        for path in [
            ROOT / "README.md",
            ROOT / "CHANGELOG.md",
            *(ROOT / "docs").glob("*.md"),
        ]
    )
    for token in (
        "perplexity",
        "openrouter",
        "contextual",
        "document_index",
        "simulated_transport",
        "PERPLEXITY_API_KEY",
        "OPENROUTER_API_KEY",
        "contextual_offline_demo.py",
    ):
        assert token in docs_blob

    # Ensure CI workflow mentions contextual_offline_demo.py cleanly.
    ci_text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "examples/contextual_offline_demo.py" in ci_text
