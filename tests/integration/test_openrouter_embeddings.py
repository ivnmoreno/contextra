import json
import urllib.request

import pytest

from contextra.config import ExperimentConfig
from contextra.embeddings import EmbeddingError, EmbeddingRequest, GroupedEmbeddingRequest
from contextra.remote_embeddings import OPENROUTER_EMBEDDINGS_URL, OpenRouterEmbeddingProvider


def test_openrouter_independent_standard_and_contextual_wire_contracts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OR_KEY", "or-secret-value")
    captured: list[tuple[str, str, dict[str, str], dict[str, object]]] = []

    def transport(req: urllib.request.Request, _timeout: float) -> bytes:
        assert isinstance(req.data, bytes)
        body = json.loads(req.data.decode("utf-8"))
        captured.append((req.get_method(), req.full_url, dict(req.header_items()), body))
        if isinstance(body["input"][0], list):
            items = []
            idx = 0
            for doc_idx, grp in enumerate(body["input"]):
                for _ in grp:
                    items.append(
                        {
                            "object": "embedding",
                            "document_index": doc_idx,
                            "index": idx,
                            "embedding": [float(idx + 1)] + [0.0] * 1023,
                        }
                    )
                    idx += 1
        else:
            dim = body.get("dimensions", 3)
            items = [
                {
                    "object": "embedding",
                    "index": i,
                    "embedding": [float(i + 1)] + [0.0] * (int(dim) - 1),
                }
                for i, _ in enumerate(body["input"])
            ]
        return json.dumps(
            {
                "object": "list",
                "id": "embd-test-1",
                "model": body["model"],
                "data": items,
                "usage": {"prompt_tokens": 25, "total_tokens": 25},
            }
        ).encode("utf-8")

    # 1. Generic OpenAI model on OpenRouter (no input_type)
    cfg_std = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "semantic-v1"},
            "strategies": {"enabled": ["dense_rag"]},
            "embedding": {
                "kind": "openrouter",
                "authorize_injected_provider": True,
                "openrouter": {
                    "model": "openai/text-embedding-3-small",
                    "api_key_env": "OR_KEY",
                    "authorize_external_requests": True,
                },
            },
        }
    )
    p_std = OpenRouterEmbeddingProvider(cfg_std.embedding_identity, transport=transport)
    resp_std = p_std.embed(
        EmbeddingRequest("openai/text-embedding-3-small", ("alpha", "beta"), 4.0)
    )
    assert resp_std.vectors == ((1.0, 0.0, 0.0), (2.0, 0.0, 0.0))

    # 2. Contextual Perplexity v2 via OpenRouter with provider routing controls
    cfg_ctx = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "semantic-v1"},
            "strategies": {"enabled": ["dense_rag"]},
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
    p_ctx = OpenRouterEmbeddingProvider(cfg_ctx.embedding_identity, transport=transport)
    resp_ctx = p_ctx.embed_grouped(
        GroupedEmbeddingRequest(
            "perplexity/pplx-embed-v2-context-0.6b",
            "document",
            (("a", "b"), ("c",)),
            True,
            4.0,
            1024,
            "float",
        )
    )
    assert len(resp_ctx.group_vectors) == 2
    assert resp_ctx.resolved_identity.upstream_provider is None

    assert len(captured) == 2
    for method, url, headers, _ in captured:
        assert method == "POST"
        assert url == OPENROUTER_EMBEDDINGS_URL
        assert headers["Authorization"] == "Bearer or-secret-value"
        assert "Http-referer" not in headers and "X-title" not in headers
    assert "input_type" not in captured[0][3]
    assert captured[0][3]["encoding_format"] == "float"
    assert captured[1][3] == {
        "model": "perplexity/pplx-embed-v2-context-0.6b",
        "input_type": "document",
        "input": [["a", "b"], ["c"]],
        "dimensions": 1024,
        "encoding_format": "float",
        "provider": {"only": ["perplexity"], "allow_fallbacks": False},
    }


def test_openrouter_rejects_model_substitution_and_preserves_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OR_KEY", "or-secret-value")
    cfg = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "semantic-v1"},
            "strategies": {"enabled": ["dense_rag"]},
            "embedding": {
                "kind": "openrouter",
                "authorize_injected_provider": True,
                "openrouter": {
                    "model": "openai/text-embedding-3-small",
                    "api_key_env": "OR_KEY",
                    "authorize_external_requests": True,
                },
            },
        }
    )
    bad = {
        "object": "list",
        "model": "openai/text-embedding-3-large",
        "data": [{"object": "embedding", "index": 0, "embedding": [1.0, 2.0]}],
        "usage": {"prompt_tokens": 9, "total_tokens": 9},
    }
    provider = OpenRouterEmbeddingProvider(
        cfg.embedding_identity, transport=lambda _r, _t: json.dumps(bad).encode()
    )
    with pytest.raises(EmbeddingError) as exc:
        provider.embed(EmbeddingRequest("openai/text-embedding-3-small", ("hi",), 2.0))
    assert exc.value.category == "malformed_response"
    assert exc.value.usage == 9
    assert exc.value.attempted is True
