"""Downstream persistence, economics, reporting, export, and tamper-rejection tests."""

from __future__ import annotations

import base64
import json
import urllib.request
from pathlib import Path

import pytest

from contextra import (
    EconomicsError,
    ReportingError,
    ResultError,
    compare_runs,
    derive_economics,
    evaluate_result,
    generate_scenario_dataset,
    load_builtin_dataset,
    load_comparison,
    load_economics,
    load_pricing,
    load_projection,
    load_result,
    project_run,
    render_economics_report,
    render_report,
    run_experiment,
    verify_bundle,
    write_economics,
    write_export_bundle,
)
from contextra.config import ExperimentConfig
from contextra.jsonio import Json, as_array, as_object, canonical, fingerprint, loads
from contextra.pricing import PricingModel
from contextra.remote_embeddings import OpenRouterEmbeddingProvider, PerplexityEmbeddingProvider
from contextra.reporting_model import compute_content_sha256
from contextra.results import deterministic_fingerprint

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _b64(values: list[int]) -> str:
    return base64.b64encode(bytes(v & 0xFF for v in values)).decode("ascii")


def _rehash_result(data: dict[str, Json]) -> str:
    exp = as_object(data["experiment"])
    cfg = as_object(exp["effective_config"])
    exp["config_fingerprint"] = fingerprint(cfg)
    run = as_object(data["run"])
    dataset = as_object(data["dataset"])
    id_payload: dict[str, Json] = {
        "dataset_fingerprint": dataset["fingerprint"],
        "config_fingerprint": exp["config_fingerprint"],
        "contextra_version": run["contextra_version"],
        "methods": exp["methods"],
        "provider": data["provider"],
    }
    if as_object(data["embedding"]).get("kind") is not None:
        id_payload["embedding"] = data["embedding"]
    exp["experiment_fingerprint"] = fingerprint(id_payload)
    data["deterministic_content_sha256"] = deterministic_fingerprint(data)
    return canonical(data)


def test_full_downstream_pipeline_and_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PPLX_KEY", "pplx-downstream-secret")
    monkeypatch.setenv("OR_KEY", "or-downstream-secret")
    workload = generate_scenario_dataset(
        "ref-009-distractor-heavy",
        seed=5,
        split="validation",
        dimensions={
            "document_count": 6,
            "distractor_per_question": 1,
            "context_dependent_variants": True,
        },
    )

    def pplx_transport(req: urllib.request.Request, _t: float) -> bytes:
        assert isinstance(req.data, bytes)
        body = json.loads(req.data.decode("utf-8"))
        if body["input_type"] == "query":
            items = [{"object": "embedding", "index": 0, "embedding": _b64([40] + [0] * 1023)}]
        elif isinstance(body["input"][0], list):
            items = [
                {
                    "object": "list",
                    "index": gi,
                    "data": [
                        {
                            "object": "embedding",
                            "index": ci,
                            "embedding": _b64([40 - ci] + [0] * 1023),
                        }
                        for ci, _ in enumerate(grp)
                    ],
                }
                for gi, grp in enumerate(body["input"])
            ]
        else:
            items = [
                {"object": "embedding", "index": i, "embedding": _b64([35] + [0] * 1023)}
                for i, _ in enumerate(body["input"])
            ]
        return json.dumps(
            {
                "object": "list",
                "model": body["model"],
                "data": items,
                "usage": {
                    "prompt_tokens": 50,
                    "total_tokens": 50,
                    "cost": {"total_cost": 0.001, "currency": "USD"},
                },
            }
        ).encode("utf-8")

    def or_transport(req: urllib.request.Request, _t: float) -> bytes:
        assert isinstance(req.data, bytes)
        body = json.loads(req.data.decode("utf-8"))
        if isinstance(body["input"][0], list):
            items: list[dict[str, object]] = []
            g_idx = 0
            for gi, grp in enumerate(body["input"]):
                for _text in grp:
                    items.append(
                        {
                            "object": "embedding",
                            "document_index": gi,
                            "index": g_idx,
                            "embedding": [1.0] + [0.0] * 1023,
                        }
                    )
                    g_idx += 1
        else:
            items = [
                {"object": "embedding", "index": i, "embedding": [1.0] + [0.0] * 1023}
                for i, _ in enumerate(body["input"])
            ]
        return json.dumps(
            {
                "object": "list",
                "model": body["model"],
                "provider": "Perplexity",
                "data": items,
                "usage": {"prompt_tokens": 45, "total_tokens": 45},
            }
        ).encode("utf-8")

    pricing_path = tmp_path / "pricing.json"
    pricing_path.write_text(
        canonical(
            {
                "schema": "contextra.pricing/1",
                "pricing_id": "remote-ctx-test",
                "version": "1.0.0",
                "currency": "USD",
                "basis_kind": "uniform_hypothetical",
                "basis_description": "Test pricing with corpus and query embedding token rates.",
                "excluded_categories": ["declared_infrastructure", "fixed_preparation"],
                "excluded_triggers": [],
                "token_rates": {
                    "generation_input": {
                        "unit": "per_million_tokens",
                        "state": "known",
                        "rate": "2",
                    },
                    "generation_output": {
                        "unit": "per_million_tokens",
                        "state": "known",
                        "rate": "6",
                    },
                    "corpus_embeddings": {
                        "unit": "per_million_tokens",
                        "state": "known",
                        "rate": "0.02",
                    },
                    "query_embeddings": {
                        "unit": "per_million_tokens",
                        "state": "known",
                        "rate": "0.02",
                    },
                },
                "fixed_charges": [],
            }
        ),
        encoding="utf-8",
    )
    pricing: PricingModel = load_pricing(pricing_path)

    cfg_pplx_ctx = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "semantic-v1"},
            "strategies": {"enabled": ["full_context", "dense_rag"]},
            "provider": {"authorize_injected_provider": True},
            "embedding": {
                "kind": "perplexity",
                "mode": "contextual",
                "authorize_injected_provider": True,
                "perplexity": {
                    "model": "pplx-embed-v2-context-0.6b",
                    "api_key_env": "PPLX_KEY",
                    "authorize_external_requests": True,
                },
            },
        }
    )
    cfg_or_ctx = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "semantic-v1"},
            "strategies": {"enabled": ["full_context", "dense_rag"]},
            "provider": {"authorize_injected_provider": True},
            "embedding": {
                "kind": "openrouter",
                "mode": "contextual",
                "authorize_injected_provider": True,
                "openrouter": {
                    "model": "perplexity/pplx-embed-v2-context-0.6b",
                    "api_key_env": "OR_KEY",
                    "authorize_external_requests": True,
                    "provider": {"only": ["perplexity"], "allow_fallbacks": False},
                },
            },
        }
    )

    res_pplx = run_experiment(
        cfg_pplx_ctx,
        dataset=workload.dataset,
        embedding_provider=PerplexityEmbeddingProvider(
            cfg_pplx_ctx.embedding_identity, transport=pplx_transport
        ),
        output_dir=tmp_path / "pplx",
    )
    res_or = run_experiment(
        cfg_or_ctx,
        dataset=workload.dataset,
        embedding_provider=OpenRouterEmbeddingProvider(
            cfg_or_ctx.embedding_identity, transport=or_transport
        ),
        output_dir=tmp_path / "or",
    )
    assert res_pplx.run["status"] == "complete" and res_or.run["status"] == "complete"

    pplx_path = next((tmp_path / "pplx").glob("*/result.json"))
    or_path = next((tmp_path / "or").glob("*/result.json"))
    reloaded_pplx = load_result(pplx_path)
    reloaded_or = load_result(or_path)
    assert as_object(reloaded_or.to_dict()["embedding"])["upstream_provider"] == "Perplexity"

    eval_pplx = evaluate_result(
        pplx_path, dataset=workload.dataset, profile=workload.reference_profile, evaluator="eval-v2"
    )
    econ_pplx = derive_economics(
        pplx_path,
        dataset=workload.dataset,
        pricing=pricing,
        evaluator="eval-v2",
        profile=workload.reference_profile,
        evaluation=eval_pplx,
    )
    econ_path = write_economics(econ_pplx, tmp_path / "econ-pplx")
    loaded_econ = load_economics(
        econ_path,
        source=pplx_path,
        dataset=workload.dataset,
        pricing=pricing,
        evaluator="eval-v2",
        profile=workload.reference_profile,
        evaluation=eval_pplx,
    )
    assert loaded_econ.to_dict() == econ_pplx.to_dict()
    econ_emb = as_object(as_object(econ_pplx.to_dict()["execution_provenance"])["embedding"])
    assert econ_emb["mode"] == "contextual"
    assert econ_emb["execution_source"] == "simulated_transport"

    proj_pplx = project_run(
        pplx_path,
        dataset=workload.dataset,
        evaluator="eval-v2",
        profile=workload.reference_profile,
        evaluation=eval_pplx,
        pricing=pricing,
        economics=econ_pplx,
    )
    eval_or = evaluate_result(
        or_path, dataset=workload.dataset, profile=workload.reference_profile, evaluator="eval-v2"
    )
    proj_or = project_run(
        or_path,
        dataset=workload.dataset,
        evaluator="eval-v2",
        profile=workload.reference_profile,
        evaluation=eval_or,
        pricing=pricing,
    )
    proj_prov = as_object(proj_pplx.to_dict()["provenance"])
    assert proj_prov["embedding_mode"] == "contextual"
    assert proj_prov["embedding_simulated"] is True
    assert proj_prov["execution_mode"] != "live_endpoint"

    cmp_out = compare_runs([proj_pplx, proj_or])
    assert cmp_out.classification == "exploratory"  # perplexity vs openrouter model alias differs

    proj_bundle = write_export_bundle(proj_pplx, tmp_path / "proj-bundle")
    cmp_bundle = write_export_bundle(cmp_out, tmp_path / "cmp-bundle")
    assert (
        verify_bundle(tmp_path / "proj-bundle").artifact_content_sha256 == proj_pplx.content_sha256
    )
    assert verify_bundle(tmp_path / "cmp-bundle").artifact_content_sha256 == cmp_out.content_sha256
    assert (proj_bundle / "report.md").read_text(encoding="utf-8")
    assert "Embedding Mode" in (proj_bundle / "report.html").read_text(encoding="utf-8")
    assert load_projection(proj_bundle / "report.json").content_sha256 == proj_pplx.content_sha256
    assert load_comparison(cmp_bundle / "report.json").content_sha256 == cmp_out.content_sha256

    md_res = render_report(reloaded_pplx)
    assert "Embedding mode: contextual." in md_res
    assert "Simulated remote embedding transport." in md_res
    assert "Provider-reported corpus cost (non-invoice):" in md_res
    md_or = render_report(reloaded_or)
    assert "OpenRouter routing (requested):" in md_or
    assert "Perplexity" in md_or
    md_econ = render_economics_report(econ_pplx)
    emb_line = next(line for line in md_econ.splitlines() if line.startswith("- Embedding: "))
    assert "mode=contextual" in emb_line
    assert "embedding_execution_source=simulated&#95;transport." in emb_line
    assert "offline&#95;fixture" not in emb_line


def test_tamper_rejections_even_after_rehash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PPLX_KEY", "pplx-tamper-key")
    dataset = load_builtin_dataset("semantic-v1")
    cfg = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "semantic-v1"},
            "strategies": {"enabled": ["dense_rag"]},
            "provider": {"authorize_injected_provider": True},
            "embedding": {
                "kind": "perplexity",
                "mode": "contextual",
                "authorize_injected_provider": True,
                "perplexity": {
                    "model": "pplx-embed-v2-context-0.6b",
                    "api_key_env": "PPLX_KEY",
                    "authorize_external_requests": True,
                },
            },
        }
    )

    def transport(req: urllib.request.Request, _t: float) -> bytes:
        assert isinstance(req.data, bytes)
        body = json.loads(req.data.decode("utf-8"))
        if body["input_type"] == "query":
            items = [{"object": "embedding", "index": 0, "embedding": _b64([10] + [0] * 1023)}]
        else:
            items = [
                {
                    "object": "list",
                    "index": gi,
                    "data": [
                        {"object": "embedding", "index": ci, "embedding": _b64([10] + [0] * 1023)}
                        for ci, _ in enumerate(grp)
                    ],
                }
                for gi, grp in enumerate(body["input"])
            ]
        return json.dumps(
            {
                "object": "list",
                "model": body["model"],
                "data": items,
                "usage": {
                    "prompt_tokens": 25,
                    "total_tokens": 25,
                    "cost": {"total_cost": 0.0005, "currency": "USD"},
                },
            }
        ).encode("utf-8")

    raw_data = run_experiment(
        cfg,
        dataset=dataset,
        embedding_provider=PerplexityEmbeddingProvider(cfg.embedding_identity, transport=transport),
    ).to_dict()

    # 1. Spoofing simulated=False -> endpoint breaks cost/token source consistency.
    bad_sim = as_object(loads(canonical(raw_data)))
    as_object(bad_sim["embedding"])["simulated"] = False
    as_object(bad_sim["embedding"])["execution_source"] = "endpoint"
    bad_path = tmp_path / "bad_sim.json"
    bad_path.write_text(_rehash_result(bad_sim), encoding="utf-8")
    with pytest.raises(ResultError):
        load_result(bad_path)

    # 2. Tampering groups_completed > groups_attempted.
    bad_grp = as_object(loads(canonical(raw_data)))
    as_object(bad_grp["embedding_preparation"])["groups_completed"] = 999
    bad_grp_path = tmp_path / "bad_grp.json"
    bad_grp_path.write_text(_rehash_result(bad_grp), encoding="utf-8")
    with pytest.raises(ResultError):
        load_result(bad_grp_path)
    with pytest.raises(EconomicsError):
        derive_economics(
            bad_grp_path,
            dataset=dataset,
            pricing=load_pricing(
                Path(__file__).resolve().parents[2] / "examples" / "economics-demo" / "pricing.json"
            ),
            evaluator="eval-v1",
        )

    # 3. Spoofing trace embedding_mode breaks replay and result validation.
    bad_mode = as_object(loads(canonical(raw_data)))
    as_object(as_object(as_array(bad_mode["observations"])[0])["trace"])["embedding_mode"] = (
        "independent"
    )
    bad_mode_path = tmp_path / "bad_mode.json"
    bad_mode_path.write_text(_rehash_result(bad_mode), encoding="utf-8")
    with pytest.raises(ResultError):
        load_result(bad_mode_path)

    # 4. Spoofing projection execution_mode="live_endpoint" (alone or paired with
    # embedding_simulated=False) even AFTER recomputing content_sha256 fails closed.
    good_path = tmp_path / "good.json"
    good_path.write_text(canonical(raw_data), encoding="utf-8")
    good_proj = project_run(good_path, dataset=dataset, evaluator="eval-v1")
    proj_dict = as_object(loads(canonical(good_proj.to_dict())))
    as_object(proj_dict["provenance"])["execution_mode"] = "live_endpoint"
    proj_dict["content_sha256"] = compute_content_sha256(proj_dict)
    bad_proj_path = tmp_path / "bad_proj.json"
    bad_proj_path.write_text(canonical(proj_dict), encoding="utf-8")
    with pytest.raises(ReportingError):
        load_projection(bad_proj_path)
    with pytest.raises(ReportingError):
        compare_runs([good_proj, bad_proj_path])

    joint_spoof = as_object(loads(canonical(good_proj.to_dict())))
    as_object(joint_spoof["provenance"])["execution_mode"] = "live_endpoint"
    as_object(joint_spoof["provenance"])["embedding_simulated"] = False
    joint_spoof["content_sha256"] = compute_content_sha256(joint_spoof)
    joint_spoof_path = tmp_path / "joint_spoof.json"
    joint_spoof_path.write_text(canonical(joint_spoof), encoding="utf-8")
    with pytest.raises(ReportingError):
        load_projection(joint_spoof_path)

    # 5. Re-hashed persisted remote provenance tamper cases fail closed.
    bad_resolved = as_object(loads(canonical(raw_data)))
    as_object(bad_resolved["embedding"])["resolved_model"] = "unrequested-model"
    bad_resolved_path = tmp_path / "bad_resolved_model.json"
    bad_resolved_path.write_text(_rehash_result(bad_resolved), encoding="utf-8")
    with pytest.raises(ResultError):
        load_result(bad_resolved_path)

    bad_dim = as_object(loads(canonical(raw_data)))
    as_object(bad_dim["embedding"])["dimension"] = 7
    bad_dim_path = tmp_path / "bad_dim.json"
    bad_dim_path.write_text(_rehash_result(bad_dim), encoding="utf-8")
    with pytest.raises(ResultError):
        load_result(bad_dim_path)

    bad_curr = as_object(loads(canonical(raw_data)))
    as_object(as_object(bad_curr["embedding_preparation"])["provider_reported_cost"])[
        "currency"
    ] = "EUR"
    bad_curr_path = tmp_path / "bad_currency.json"
    bad_curr_path.write_text(_rehash_result(bad_curr), encoding="utf-8")
    with pytest.raises(ResultError):
        load_result(bad_curr_path)

    bad_upstream = as_object(loads(canonical(raw_data)))
    as_object(bad_upstream["embedding"])["upstream_provider"] = "invalid\nmetadata"
    bad_upstream_path = tmp_path / "bad_upstream.json"
    bad_upstream_path.write_text(_rehash_result(bad_upstream), encoding="utf-8")
    with pytest.raises(ResultError):
        load_result(bad_upstream_path)


def test_historical_fixtures_remain_valid_unchanged() -> None:
    m1 = load_result(FIXTURES / "results" / "m1-offline-v1.json")
    m2 = load_result(FIXTURES / "results" / "m2-offline-v2.json")
    assert m1.to_dict()["schema"] == "contextra.result/1"
    assert m2.to_dict()["schema"] == "contextra.result/2"

    wire_proj = load_projection(FIXTURES / "reporting" / "wire-example-projection.json")
    assert "embedding_mode" not in as_object(wire_proj.to_dict()["provenance"])
    wire_cmp = load_comparison(FIXTURES / "reporting" / "wire-example-comparison.json")
    assert wire_cmp.classification == "controlled"
