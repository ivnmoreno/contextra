"""Matched REF-009 paired independent vs. contextual experiment tests (offline simulated)."""

from __future__ import annotations

import base64
import json
import urllib.request
from pathlib import Path

import pytest

from contextra import (
    compare_runs,
    evaluate_result,
    generate_scenario_dataset,
    project_run,
    run_experiment,
)
from contextra.config import ExperimentConfig
from contextra.jsonio import as_array, as_number, as_object
from contextra.remote_embeddings import PerplexityEmbeddingProvider


def _b64(values: list[int]) -> str:
    return base64.b64encode(bytes(v & 0xFF for v in values)).decode("ascii")


def _encode_site_and_fact(sites: list[str], text: str, *, ctx_sites: list[str]) -> list[int]:
    """Deterministic orthogonal encoding: each REF-009 site owns a dedicated axis."""
    vec = [0] * 1024
    # Generic "safety lock" signal at axis 0; site-specific signal at axis 1 + site_index.
    if "safety lock" in text:
        vec[0] = 50
    for idx, site in enumerate(sites):
        if site in text or site in ctx_sites:
            vec[idx + 1] = 100
    if not any(vec[:16]):
        vec[15] = 40
    return vec


def test_ref009_fact_only_gets_zero_sufficiency_without_antecedent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PPLX_KEY", "pplx-ref009-secret")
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
    sites = ["Harbor Pier", "Estuary Quay", "Marina Dock", "Breakwater Berth"]

    def fact_only_transport(req: urllib.request.Request, _t: float) -> bytes:
        assert isinstance(req.data, bytes)
        body = json.loads(req.data.decode("utf-8"))
        if body["input_type"] == "query":
            items = [{"object": "embedding", "index": 0, "embedding": _b64([120] + [0] * 1023)}]
        else:
            items = []
            for idx, text in enumerate(body["input"]):
                vec = (
                    [120, 0] + [0] * 1022
                    if "That supervisor registered" in text
                    else [0, 10] + [0] * 1022
                )
                items.append({"object": "embedding", "index": idx, "embedding": _b64(vec)})
        return json.dumps(
            {
                "object": "list",
                "model": body["model"],
                "data": items,
                "usage": {"prompt_tokens": 20, "total_tokens": 20},
            }
        ).encode("utf-8")

    cfg = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "semantic-v1"},
            "strategies": {"enabled": ["dense_rag"]},
            "rag": {"top_k": 1},
            "generation": {"temperature": 0.0, "max_output_tokens": 256, "seed": 7},
            "budget": {"context_window_tokens": 8192},
            "provider": {"authorize_injected_provider": True},
            "output": {"retain_delivered_context": True},
            "embedding": {
                "kind": "perplexity",
                "mode": "independent",
                "authorize_injected_provider": True,
                "perplexity": {
                    "model": "pplx-embed-v2-context-0.6b",
                    "api_key_env": "PPLX_KEY",
                    "authorize_external_requests": True,
                },
            },
        }
    )
    provider = PerplexityEmbeddingProvider(cfg.embedding_identity, transport=fact_only_transport)
    run_experiment(
        cfg,
        dataset=workload.dataset,
        embedding_provider=provider,
        output_dir=tmp_path / "fact_only",
    )
    fact_path = next((tmp_path / "fact_only").glob("*/result.json"))
    eval_art = evaluate_result(
        fact_path, dataset=workload.dataset, profile=workload.reference_profile, evaluator="eval-v2"
    )
    eval_dict = eval_art.to_dict()
    dense_summary = as_object(as_array(eval_dict["summaries"])[0])
    # Fact-only retrieval (top_k=1 delivering only p2 without antecedent p1)
    # earns zero sufficiency credit under eval-v2.
    suff = as_object(dense_summary["sufficiency"])
    assert as_object(suff["sufficiency_rate"])["value"] == 0.0
    assert as_object(as_object(suff["joint_outcomes"])["counts"])["correct_sufficient"] == 0
    assert sites  # anchor sites tuple reference used below


def test_ref009_matched_paired_independent_vs_contextual(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PPLX_KEY", "pplx-ref009-paired")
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
    known_sites = [
        "Harbor Pier",
        "Estuary Quay",
        "Marina Dock",
        "Breakwater Berth",
        "Jetty Wharf",
        "Channel Lock",
        "Tidal Slip",
        "Seawall Hold",
    ]

    def paired_transport(req: urllib.request.Request, _t: float) -> bytes:
        assert isinstance(req.data, bytes)
        body = json.loads(req.data.decode("utf-8"))
        if body["input_type"] == "query":
            q = body["input"][0]
            q_sites = [s for s in known_sites if s in q]
            items: list[object] = [
                {
                    "object": "embedding",
                    "index": 0,
                    "embedding": _b64(_encode_site_and_fact(known_sites, q, ctx_sites=q_sites)),
                }
            ]
        elif isinstance(body["input"][0], list):
            # Contextual mode: each passage gets its own surface + document antecedent context.
            items = []
            for gi, grp in enumerate(body["input"]):
                grp_joined = " ".join(grp)
                grp_sites = [s for s in known_sites if s in grp_joined]
                grp_has_lock = "safety lock" in grp_joined
                gdata = []
                for ci, text in enumerate(grp):
                    effective_text = f"{text} safety lock" if grp_has_lock else text
                    vec = _encode_site_and_fact(known_sites, effective_text, ctx_sites=grp_sites)
                    gdata.append({"object": "embedding", "index": ci, "embedding": _b64(vec)})
                items.append({"object": "list", "index": gi, "data": gdata})
        else:
            # Independent mode: no cross-passage doc context; distractor wins site slot.
            items = [
                {
                    "object": "embedding",
                    "index": i,
                    "embedding": _b64(_encode_site_and_fact(known_sites, text, ctx_sites=[])),
                }
                for i, text in enumerate(body["input"])
            ]
        return json.dumps(
            {
                "object": "list",
                "model": body["model"],
                "data": items,
                "usage": {
                    "prompt_tokens": 60,
                    "total_tokens": 60,
                    "cost": {"total_cost": 0.0012, "currency": "USD"},
                },
            }
        ).encode("utf-8")

    def _make_cfg(mode: str) -> ExperimentConfig:
        return ExperimentConfig.from_dict(
            {
                "dataset": {"builtin": "semantic-v1"},
                "strategies": {"enabled": ["dense_rag"]},
                "rag": {"top_k": 2},
                "generation": {"temperature": 0.0, "max_output_tokens": 256, "seed": 7},
                "budget": {"context_window_tokens": 8192},
                "provider": {"authorize_injected_provider": True},
                "output": {"retain_delivered_context": True},
                "embedding": {
                    "kind": "perplexity",
                    "mode": mode,
                    "batch_size": 8,
                    "authorize_injected_provider": True,
                    "perplexity": {
                        "model": "pplx-embed-v2-context-0.6b",
                        "api_key_env": "PPLX_KEY",
                        "authorize_external_requests": True,
                    },
                },
            }
        )

    cfg_ind = _make_cfg("independent")
    cfg_ctx = _make_cfg("contextual")
    res_ind = run_experiment(
        cfg_ind,
        dataset=workload.dataset,
        embedding_provider=PerplexityEmbeddingProvider(
            cfg_ind.embedding_identity, transport=paired_transport
        ),
        output_dir=tmp_path / "ind",
    )
    res_ctx = run_experiment(
        cfg_ctx,
        dataset=workload.dataset,
        embedding_provider=PerplexityEmbeddingProvider(
            cfg_ctx.embedding_identity, transport=paired_transport
        ),
        output_dir=tmp_path / "ctx",
    )

    ind_dict = res_ind.to_dict()
    ctx_dict = res_ctx.to_dict()
    # Shared generation/prompt/budget settings are identical across both arms.
    ind_eff = as_object(as_object(ind_dict["experiment"])["effective_config"])
    ctx_eff = as_object(as_object(ctx_dict["experiment"])["effective_config"])
    for section in ("budget", "generation", "prompt", "rag", "provider"):
        assert ind_eff[section] == ctx_eff[section]

    # Contextual delivery preserves exact unmodified passage text from original corpus.
    doc_texts = {doc.id: doc.text for doc in workload.dataset.corpus}
    for row in as_array(ctx_dict["observations"]):
        ro = as_object(row)
        deliv = as_object(ro["delivered_context"])
        for seg in as_array(deliv["segments"]):
            so = as_object(seg)
            doc_id = str(so["document_id"])
            cs = int(as_number(so["char_start"]))
            ce = int(as_number(so["char_end"]))
            assert doc_texts[doc_id][cs:ce] in str(deliv["text"])

    ind_path = next((tmp_path / "ind").glob("*/result.json"))
    ctx_path = next((tmp_path / "ctx").glob("*/result.json"))
    eval_ind = evaluate_result(
        ind_path,
        dataset=workload.dataset,
        profile=workload.reference_profile,
        evaluator="eval-v2",
    )
    eval_ctx = evaluate_result(
        ctx_path,
        dataset=workload.dataset,
        profile=workload.reference_profile,
        evaluator="eval-v2",
    )
    sum_ind = as_object(as_array(eval_ind.to_dict()["summaries"])[0])
    sum_ctx = as_object(as_array(eval_ctx.to_dict()["summaries"])[0])
    ctx_match = as_number(as_object(as_object(sum_ctx["sufficiency"])["sufficiency_rate"])["value"])
    ind_match = as_number(as_object(as_object(sum_ind["sufficiency"])["sufficiency_rate"])["value"])
    assert ctx_match == 1.0
    assert ctx_match > ind_match

    # Reporting comparison classifies the matched pair cleanly as single-factor runtime_config.
    proj_ind = project_run(
        ind_path,
        dataset=workload.dataset,
        profile=workload.reference_profile,
        evaluator="eval-v2",
        evaluation=eval_ind,
    )
    proj_ctx = project_run(
        ctx_path,
        dataset=workload.dataset,
        profile=workload.reference_profile,
        evaluator="eval-v2",
        evaluation=eval_ctx,
    )
    cmp_art = compare_runs([proj_ind, proj_ctx])
    assert cmp_art.classification == "controlled"
    assert cmp_art.to_dict()["declared_treatment_differences"] == ["runtime_config"]
