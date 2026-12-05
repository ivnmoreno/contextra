import base64
import json
import urllib.request

import pytest

from contextra.config import ExperimentConfig
from contextra.embeddings import EmbeddingError, EmbeddingRequest, GroupedEmbeddingRequest
from contextra.remote_embeddings import PERPLEXITY_EMBEDDINGS_URL, PerplexityEmbeddingProvider


def _b64(values: list[int]) -> str:
    return base64.b64encode(bytes(v & 0xFF for v in values)).decode("ascii")


def test_perplexity_wire_requests_independent_contextual_and_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PPLX_KEY", "pplx-secret-value")
    captured: list[tuple[str, str, dict[str, str], dict[str, object]]] = []

    def transport(req: urllib.request.Request, _timeout: float) -> bytes:
        assert isinstance(req.data, bytes)
        body = json.loads(req.data.decode("utf-8"))
        captured.append((req.get_method(), req.full_url, dict(req.header_items()), body))
        if body["input_type"] == "query":
            items = [{"object": "embedding", "index": 0, "embedding": _b64([7] + [0] * 1023)}]
        elif isinstance(body["input"][0], list):
            items = [
                {
                    "object": "list",
                    "index": gi,
                    "data": [
                        {
                            "object": "embedding",
                            "index": ci,
                            "embedding": _b64([gi + ci + 1] + [0] * 1023),
                        }
                        for ci, _ in enumerate(grp)
                    ],
                }
                for gi, grp in enumerate(body["input"])
            ]
        else:
            items = [
                {"object": "embedding", "index": i, "embedding": _b64([i + 1] + [0] * 1023)}
                for i, _ in enumerate(body["input"])
            ]
        return json.dumps(
            {
                "object": "list",
                "model": body["model"],
                "data": items,
                "usage": {"prompt_tokens": 50, "total_tokens": 50},
            }
        ).encode("utf-8")

    for mode in ("independent", "contextual"):
        cfg = ExperimentConfig.from_dict(
            {
                "dataset": {"builtin": "semantic-v1"},
                "strategies": {"enabled": ["dense_rag"]},
                "embedding": {
                    "kind": "perplexity",
                    "mode": mode,
                    "authorize_injected_provider": True,
                    "perplexity": {
                        "model": "pplx-embed-v2-context-0.6b",
                        "api_key_env": "PPLX_KEY",
                        "authorize_external_requests": True,
                    },
                },
            }
        )
        provider = PerplexityEmbeddingProvider(cfg.embedding_identity, transport=transport)
        if mode == "independent":
            provider.embed(EmbeddingRequest("pplx-embed-v2-context-0.6b", ("p1", "p2"), 3.0))
        else:
            provider.embed_grouped(
                GroupedEmbeddingRequest(
                    "pplx-embed-v2-context-0.6b",
                    "document",
                    (("d1p1", "d1p2"), ("d2p1",)),
                    True,
                    3.0,
                    1024,
                    "base64_int8",
                )
            )
        provider.embed_grouped(
            GroupedEmbeddingRequest(
                "pplx-embed-v2-context-0.6b",
                "query",
                (("question?",),),
                False,
                3.0,
                1024,
                "base64_int8",
            )
        )

    assert len(captured) == 4
    for method, url, headers, _ in captured:
        assert method == "POST"
        assert url == PERPLEXITY_EMBEDDINGS_URL
        assert headers["Authorization"] == "Bearer pplx-secret-value"
    ind_doc, ind_q, ctx_doc, ctx_q = (item[3] for item in captured)
    assert ind_doc == {
        "model": "pplx-embed-v2-context-0.6b",
        "input_type": "document",
        "input": ["p1", "p2"],
        "dimensions": 1024,
        "encoding_format": "base64_int8",
    }
    assert ind_q["input_type"] == "query" and ind_q["input"] == ["question?"]
    assert ctx_doc == {
        "model": "pplx-embed-v2-context-0.6b",
        "input_type": "document",
        "input": [["d1p1", "d1p2"], ["d2p1"]],
        "dimensions": 1024,
        "encoding_format": "base64_int8",
    }
    assert ctx_q["input_type"] == "query" and ctx_q["input"] == ["question?"]


def test_perplexity_error_mapping_and_no_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PPLX_KEY", "pplx-secret-value")
    cfg = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "semantic-v1"},
            "strategies": {"enabled": ["dense_rag"]},
            "embedding": {
                "kind": "perplexity",
                "authorize_injected_provider": True,
                "perplexity": {
                    "model": "pplx-embed-v2-context-9b",
                    "dimensions": 2048,
                    "api_key_env": "PPLX_KEY",
                    "authorize_external_requests": True,
                },
            },
        }
    )
    req = GroupedEmbeddingRequest("pplx-embed-v2-context-9b", "query", (("q",),), False, 2.0, 2048)
    for status, body, expected_cat in [
        (401, b"{}", "authentication"),
        (402, b"{}", "access_denied"),
        (403, b"{}", "access_denied"),
        (429, b"{}", "rate_limit"),
        (413, b"{}", "input_too_long"),
        (400, b'{"error":{"message":"maximum tokens exceeded"}}', "input_too_long"),
        (404, b'{"error":"model does not exist"}', "model_unavailable"),
        (500, b"{}", "provider_error"),
    ]:
        calls = 0

        def fail_transport(
            _r: urllib.request.Request, _t: float, st: int = status, bd: bytes = body
        ) -> tuple[int, bytes]:
            nonlocal calls
            calls += 1
            return st, bd

        provider = PerplexityEmbeddingProvider(cfg.embedding_identity, transport=fail_transport)
        with pytest.raises(EmbeddingError) as exc:
            provider.embed_grouped(req)
        assert exc.value.category == expected_cat
        assert exc.value.attempted is True
        assert calls == 1


def test_perplexity_contextual_unequal_duplicate_and_pre_io_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextra import load_result, run_experiment
    from contextra.dataset import (
        Dataset,
        DatasetManifest,
        Document,
        Evidence,
        ExecutionQuestion,
        QuestionAnnotation,
    )
    from contextra.jsonio import as_array, as_object, canonical

    monkeypatch.setenv("PPLX_KEY", "pplx-secret-value")
    doc_requests: list[list[list[str]]] = []

    def transport(req: urllib.request.Request, _timeout: float) -> bytes:
        assert isinstance(req.data, bytes)
        body = json.loads(req.data.decode("utf-8"))
        if body["input_type"] == "query":
            # Signal strongly aligned with doc_b's contextualized duplicate passage (axis 2).
            items = [
                {"object": "embedding", "index": 0, "embedding": _b64([0, 0, 120] + [0] * 1021)}
            ]
        else:
            groups = body["input"]
            doc_requests.append(groups)
            items = []
            for gi, grp in enumerate(groups):
                group_data = []
                group_text = " ".join(grp)
                for ci, _text in enumerate(grp):
                    if "Beacon Beta" in group_text:
                        vec = [0, 0, 120] + [0] * 1021
                    else:
                        vec = [120, 0, 0] + [0] * 1021
                    group_data.append({"object": "embedding", "index": ci, "embedding": _b64(vec)})
                items.append({"object": "list", "index": gi, "data": group_data})
        return json.dumps(
            {
                "object": "list",
                "model": body["model"],
                "data": items,
                "usage": {
                    "prompt_tokens": 42,
                    "total_tokens": 42,
                    "cost": {"total_cost": 0.00084, "currency": "USD"},
                },
            }
        ).encode("utf-8")

    duplicate_text = "Shared cabinet status recorded at shift end."
    manifest = DatasetManifest(
        canonical(
            {
                "schema_version": 2,
                "dataset_id": "ctx-unequal-dup",
                "version": "1.0.0",
                "title": "Unequal contextual groups",
                "description": "Synthetic unequal contextual groups test dataset.",
                "license": "Apache-2.0",
                "provenance": "Synthetic unit test dataset.",
                "language": "en",
                "files": {
                    "documents": "documents.jsonl",
                    "questions": "questions.jsonl",
                    "annotations": "annotations.jsonl",
                },
            }
        )
    )
    dataset = Dataset(
        manifest,
        (
            Document("doc_a", f"Antecedent Alpha notes locker seven.\n\n{duplicate_text}"),
            Document("doc_s", "Singleton maintenance memo for east pier."),
            Document(
                "doc_b",
                f"Antecedent Beacon Beta owns vault nine.\n\n{duplicate_text}\n\nThird note.",
            ),
        ),
        (ExecutionQuestion("q1", "Where is vault nine owned by Beacon Beta?"),),
        (
            QuestionAnnotation(
                "q1",
                True,
                ("Beacon Beta",),
                (
                    Evidence(
                        "doc_b",
                        "Antecedent Beacon Beta owns vault nine.",
                        "doc_b#1",
                    ),
                ),
                "context_dependent",
            ),
        ),
    )
    cfg = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "semantic-v1"},
            "strategies": {"enabled": ["dense_rag"]},
            "rag": {"top_k": 2},
            "provider": {"authorize_injected_provider": True},
            "embedding": {
                "kind": "perplexity",
                "mode": "contextual",
                "batch_size": 2,
                "authorize_injected_provider": True,
                "perplexity": {
                    "model": "pplx-embed-v2-context-0.6b",
                    "api_key_env": "PPLX_KEY",
                    "authorize_external_requests": True,
                },
            },
        }
    )
    provider = PerplexityEmbeddingProvider(cfg.embedding_identity, transport=transport)
    res = run_experiment(cfg, dataset=dataset, embedding_provider=provider)
    data = res.to_dict()
    assert load_result.__module__ == "contextra.results"
    assert res.run["status"] == "complete"
    # Whole-document groups (2 docs in batch 1, 1 doc in batch 2) are never split.
    assert len(doc_requests) == 2
    assert [[len(g) for g in req] for req in doc_requests] == [[2, 1], [3]]
    prep = as_object(data["embedding_preparation"])
    assert prep["groups_attempted"] == 3 and prep["groups_completed"] == 3
    assert prep["items_attempted"] == 6 and prep["items_completed"] == 6
    trace = as_object(as_object(as_array(data["observations"])[0])["trace"])
    assert trace["embedding_mode"] == "contextual"
    ranked = [as_object(r) for r in as_array(trace["ranked"])]
    top_ids = {r["passage_id"] for r in ranked[:3]}
    assert "doc_b#2" in top_ids
    # Identical surface text in doc_a#2 gets lower similarity than contextualized doc_b#2.
    scores = {str(r["passage_id"]): float(r["score"]) for r in ranked}  # type: ignore[arg-type]
    assert scores["doc_b#2"] > scores["doc_a#2"]

    # Pre-I/O overflow must fail before any transport call without splitting a single document.
    overflow_calls = 0

    def fail_if_called(req: urllib.request.Request, _t: float) -> bytes:
        nonlocal overflow_calls
        overflow_calls += 1
        return transport(req, _t)

    oversized_cfg = ExperimentConfig.from_dict(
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
                    "max_group_bytes": 40,
                },
            },
        }
    )
    overflow_res = run_experiment(
        oversized_cfg,
        dataset=dataset,
        embedding_provider=PerplexityEmbeddingProvider(
            oversized_cfg.embedding_identity, transport=fail_if_called
        ),
    )
    assert overflow_calls == 0
    obs = as_object(as_array(overflow_res.to_dict()["observations"])[0])
    assert obs["status"] == "failed" and obs["failure_category"] == "input_too_long"
    assert obs["failure_stage"] == "corpus_embedding"
    overflow_prep = as_object(overflow_res.to_dict()["embedding_preparation"])
    assert overflow_prep["attempted"] is False and overflow_prep["groups_attempted"] == 0
