"""Offline synthetic paired demo: independent vs. contextual Dense RAG on REF-009.

Exercises whole-document contextual grouping, matched paired eval-v2 sufficiency
evaluation, reporting comparison, and portable bundle verification strictly offline
over an in-process synthetic Perplexity v2 transport double (no live requests).
"""

from __future__ import annotations

import base64
import json
import os
import tempfile
import urllib.request
from pathlib import Path

import contextra
from contextra.config import ExperimentConfig
from contextra.jsonio import as_array, as_number, as_object
from contextra.remote_embeddings import PerplexityEmbeddingProvider

_VALIDATION_SITES = (
    "Harbor Pier",
    "Estuary Quay",
    "Marina Dock",
    "Breakwater Berth",
    "Jetty Wharf",
    "Channel Lock",
    "Tidal Slip",
    "Seawall Hold",
)


def _b64_int8(values: list[int]) -> str:
    return base64.b64encode(bytes(v & 0xFF for v in values)).decode("ascii")


def _encode_axis(text: str, *, ctx_sites: list[str]) -> list[int]:
    vec = [0] * 1024
    if "safety lock" in text:
        vec[0] = 50
    for idx, site in enumerate(_VALIDATION_SITES):
        if site in text or site in ctx_sites:
            vec[idx + 1] = 100
    if not any(vec[:16]):
        vec[15] = 40
    return vec


def _synthetic_perplexity_transport(req: urllib.request.Request, _timeout: float) -> bytes:
    """In-memory deterministic transport simulating Perplexity v2 JSON + base64_int8 payloads."""
    assert isinstance(req.data, bytes)
    body = json.loads(req.data.decode("utf-8"))
    if body["input_type"] == "query":
        q_text = str(body["input"][0])
        q_sites = [s for s in _VALIDATION_SITES if s in q_text]
        items: list[object] = [
            {
                "object": "embedding",
                "index": 0,
                "embedding": _b64_int8(_encode_axis(q_text, ctx_sites=q_sites)),
            }
        ]
    elif isinstance(body["input"][0], list):
        items = []
        for gi, grp in enumerate(body["input"]):
            joined = " ".join(grp)
            grp_sites = [s for s in _VALIDATION_SITES if s in joined]
            has_lock = "safety lock" in joined
            group_data = []
            for ci, chunk_text in enumerate(grp):
                eff = f"{chunk_text} safety lock" if has_lock else chunk_text
                group_data.append(
                    {
                        "object": "embedding",
                        "index": ci,
                        "embedding": _b64_int8(_encode_axis(eff, ctx_sites=grp_sites)),
                    }
                )
            items.append({"object": "list", "index": gi, "data": group_data})
    else:
        items = [
            {
                "object": "embedding",
                "index": idx,
                "embedding": _b64_int8(_encode_axis(text, ctx_sites=[])),
            }
            for idx, text in enumerate(body["input"])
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


def _paired_config(mode: str) -> ExperimentConfig:
    return ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "semantic-v1"},
            "strategies": {"enabled": ["dense_rag"]},
            "rag": {"top_k": 2},
            "generation": {"temperature": 0.0, "max_output_tokens": 256, "seed": 7},
            "budget": {"context_window_tokens": 8192},
            "provider": {"authorize_injected_provider": True},
            "embedding": {
                "kind": "perplexity",
                "mode": mode,
                "batch_size": 8,
                "authorize_injected_provider": True,
                "perplexity": {
                    "model": "pplx-embed-v2-context-0.6b",
                    "api_key_env": "PPLX_SIMULATED_DEMO_KEY",
                    "authorize_external_requests": True,
                },
            },
        }
    )


def main() -> None:
    prev_key = os.environ.get("PPLX_SIMULATED_DEMO_KEY")
    os.environ["PPLX_SIMULATED_DEMO_KEY"] = "pplx-offline-simulated-demo-placeholder"
    try:
        workload = contextra.generate_scenario_dataset(
            "ref-009-distractor-heavy",
            seed=11,
            split="validation",
            dimensions={
                "document_count": 8,
                "distractor_per_question": 2,
                "context_dependent_variants": True,
            },
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_ind = _paired_config("independent")
            cfg_ctx = _paired_config("contextual")
            contextra.run_experiment(
                cfg_ind,
                dataset=workload.dataset,
                embedding_provider=PerplexityEmbeddingProvider(
                    cfg_ind.embedding_identity, transport=_synthetic_perplexity_transport
                ),
                output_dir=root / "ind",
            )
            contextra.run_experiment(
                cfg_ctx,
                dataset=workload.dataset,
                embedding_provider=PerplexityEmbeddingProvider(
                    cfg_ctx.embedding_identity, transport=_synthetic_perplexity_transport
                ),
                output_dir=root / "ctx",
            )

            ind_path = next((root / "ind").glob("*/result.json"))
            ctx_path = next((root / "ctx").glob("*/result.json"))
            eval_ind = contextra.evaluate_result(
                ind_path,
                dataset=workload.dataset,
                profile=workload.reference_profile,
                evaluator="eval-v2",
            )
            eval_ctx = contextra.evaluate_result(
                ctx_path,
                dataset=workload.dataset,
                profile=workload.reference_profile,
                evaluator="eval-v2",
            )
            suff_ind = as_number(
                as_object(
                    as_object(
                        as_object(as_array(eval_ind.to_dict()["summaries"])[0])["sufficiency"]
                    )["sufficiency_rate"]
                )["value"]
            )
            suff_ctx = as_number(
                as_object(
                    as_object(
                        as_object(as_array(eval_ctx.to_dict()["summaries"])[0])["sufficiency"]
                    )["sufficiency_rate"]
                )["value"]
            )

            proj_ind = contextra.project_run(
                ind_path,
                dataset=workload.dataset,
                profile=workload.reference_profile,
                evaluator="eval-v2",
                evaluation=eval_ind,
            )
            proj_ctx = contextra.project_run(
                ctx_path,
                dataset=workload.dataset,
                profile=workload.reference_profile,
                evaluator="eval-v2",
                evaluation=eval_ctx,
            )
            cmp_art = contextra.compare_runs([proj_ind, proj_ctx])
            bundle_dir = contextra.write_export_bundle(cmp_art, root / "cmp-bundle")
            verified = contextra.verify_bundle(bundle_dir)

            print(
                "[SIMULATED] Offline contextual paired demo "
                f"(embedding_simulated={as_object(proj_ctx.to_dict()['provenance'])['embedding_simulated']}):"
            )
            print(
                f"  REF-009 sufficiency_rate: independent={suff_ind:.2f} contextual={suff_ctx:.2f}"
            )
            print(
                f"  Comparison: {cmp_art.classification} "
                f"factors={cmp_art.to_dict()['declared_treatment_differences']} "
                f"sha256={verified.artifact_content_sha256[:16]}"
            )
    finally:
        if prev_key is None:
            os.environ.pop("PPLX_SIMULATED_DEMO_KEY", None)
        else:
            os.environ["PPLX_SIMULATED_DEMO_KEY"] = prev_key


if __name__ == "__main__":
    main()
