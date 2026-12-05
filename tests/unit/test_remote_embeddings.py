import base64
import json
from typing import Any

import pytest

from contextra.config import ExperimentConfig
from contextra.embeddings import EmbeddingError, GroupedEmbeddingRequest
from contextra.jsonio import Json
from contextra.remote_embeddings import (
    OpenRouterEmbeddingProvider,
    PerplexityEmbeddingProvider,
    decode_base64_int8,
    validate_openrouter_routing,
)


def _b64_int8(values: list[int]) -> str:
    return base64.b64encode(bytes(v & 0xFF for v in values)).decode("ascii")


def test_decode_base64_int8_boundaries() -> None:
    encoded = _b64_int8([0, 127, -128, -1])
    assert decode_base64_int8(encoded, 4) == (0.0, 127.0, -128.0, -1.0)


@pytest.mark.parametrize(
    ("raw", "dim"),
    [
        ("", 4),
        ("not_base64!", 4),
        (_b64_int8([1, 2]) + "\n", 2),
        (_b64_int8([1, 2]), 4),
        (_b64_int8([0, 0, 0, 0]), 4),
        (123, 4),
    ],
)
def test_decode_base64_int8_rejects_malformed(raw: Any, dim: int) -> None:
    with pytest.raises(ValueError):
        decode_base64_int8(raw, dim)


def test_openrouter_routing_allowlist() -> None:
    cleaned = validate_openrouter_routing(
        {
            "only": ["perplexity"],
            "order": ["perplexity", "deepinfra/fp8"],
            "allow_fallbacks": False,
            "require_parameters": True,
            "data_collection": "deny",
            "zdr": True,
        }
    )
    assert cleaned["allow_fallbacks"] is False
    bad_routes: list[dict[str, Json]] = [
        {"extra": 1},
        {"only": []},
        {"only": ["a", "a"]},
        {"only": ["bad..slug"]},
        {"allow_fallbacks": "false"},
        {"data_collection": "yes"},
    ]
    for bad in bad_routes:
        with pytest.raises(ValueError):
            validate_openrouter_routing(bad)


def test_perplexity_shuffled_indices_and_malformed_shapes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PPLX_TEST_KEY", "test-secret-pplx")
    cfg = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "semantic-v1"},
            "strategies": {"enabled": ["dense_rag"]},
            "embedding": {
                "kind": "perplexity",
                "mode": "contextual",
                "authorize_injected_provider": True,
                "perplexity": {
                    "model": "pplx-embed-v2-context-0.6b",
                    "api_key_env": "PPLX_TEST_KEY",
                    "authorize_external_requests": True,
                },
            },
        }
    )
    v0 = [1] + [0] * 1023
    v1 = [2] + [0] * 1023
    v2 = [-128] + [0] * 1023
    # Shuffled outer and inner indices
    payload = {
        "object": "list",
        "model": "pplx-embed-v2-context-0.6b",
        "data": [
            {
                "object": "list",
                "index": 1,
                "data": [{"object": "embedding", "index": 0, "embedding": _b64_int8(v2)}],
            },
            {
                "object": "list",
                "index": 0,
                "data": [
                    {"object": "embedding", "index": 1, "embedding": _b64_int8(v1)},
                    {"object": "embedding", "index": 0, "embedding": _b64_int8(v0)},
                ],
            },
        ],
        "usage": {
            "prompt_tokens": 120,
            "total_tokens": 120,
            "cost": {"input_cost": 0.0000024, "total_cost": 0.0000024, "currency": "USD"},
        },
    }
    provider = PerplexityEmbeddingProvider(
        cfg.embedding_identity, transport=lambda _req, _t: json.dumps(payload).encode()
    )
    req = GroupedEmbeddingRequest(
        model="pplx-embed-v2-context-0.6b",
        role="document",
        groups=(("g0 c0", "g0 c1"), ("g1 c0",)),
        grouped=True,
        timeout=5.0,
        dimensions=1024,
        encoding_format="base64_int8",
    )
    resp = provider.embed_grouped(req)
    assert resp.group_vectors[0][0][0] == 1.0
    assert resp.group_vectors[0][1][0] == 2.0
    assert resp.group_vectors[1][0][0] == -128.0
    assert resp.tokens == 120
    assert resp.provider_cost is not None and resp.provider_cost.total_cost == 0.0000024


def test_perplexity_rejects_float_or_bad_index_and_preserves_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PPLX_TEST_KEY", "test-secret-pplx")
    cfg = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "semantic-v1"},
            "strategies": {"enabled": ["dense_rag"]},
            "embedding": {
                "kind": "perplexity",
                "mode": "independent",
                "authorize_injected_provider": True,
                "perplexity": {
                    "model": "pplx-embed-v2-context-0.6b",
                    "api_key_env": "PPLX_TEST_KEY",
                    "authorize_external_requests": True,
                },
            },
        }
    )
    bad_bodies = [
        # Float array instead of base64_int8 string
        {
            "object": "list",
            "model": "pplx-embed-v2-context-0.6b",
            "data": [{"object": "embedding", "index": 0, "embedding": [1.0] * 1024}],
            "usage": {"prompt_tokens": 11, "total_tokens": 11},
        },
        # Boolean index instead of int
        {
            "object": "list",
            "model": "pplx-embed-v2-context-0.6b",
            "data": [{"object": "embedding", "index": False, "embedding": _b64_int8([1] * 1024)}],
            "usage": {"prompt_tokens": 11, "total_tokens": 11},
        },
        # Duplicate JSON keys
    ]
    req = GroupedEmbeddingRequest(
        model="pplx-embed-v2-context-0.6b",
        role="query",
        groups=(("hello",),),
        grouped=False,
        timeout=5.0,
        dimensions=1024,
        encoding_format="base64_int8",
    )
    for body in bad_bodies:
        encoded_body = json.dumps(body).encode()

        def _tx(_r: object, _t: float, data: bytes = encoded_body) -> bytes:
            return data

        provider = PerplexityEmbeddingProvider(cfg.embedding_identity, transport=_tx)
        with pytest.raises(EmbeddingError) as exc:
            provider.embed_grouped(req)
        assert exc.value.category == "malformed_response"
        assert exc.value.usage == 11
        assert exc.value.attempted is True


def test_openrouter_contextual_mapping_and_negative_shapes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OR_TEST_KEY", "test-secret-or")
    cfg = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "semantic-v1"},
            "strategies": {"enabled": ["dense_rag"]},
            "embedding": {
                "kind": "openrouter",
                "mode": "contextual",
                "authorize_injected_provider": True,
                "openrouter": {
                    "model": "perplexity/pplx-embed-v2-context-0.6b",
                    "api_key_env": "OR_TEST_KEY",
                    "authorize_external_requests": True,
                },
            },
        }
    )
    req = GroupedEmbeddingRequest(
        model="perplexity/pplx-embed-v2-context-0.6b",
        role="document",
        groups=(("d0 p0", "d0 p1"), ("d1 p0",)),
        grouped=True,
        timeout=5.0,
        dimensions=1024,
        encoding_format="float",
    )
    # Shuffled global index arrival order, valid document_index
    good = {
        "object": "list",
        "model": "perplexity/pplx-embed-v2-context-0.6b",
        "data": [
            {
                "object": "embedding",
                "document_index": 1,
                "index": 2,
                "embedding": [3.0] + [0.0] * 1023,
            },
            {
                "object": "embedding",
                "document_index": 0,
                "index": 0,
                "embedding": [1.0] + [0.0] * 1023,
            },
            {
                "object": "embedding",
                "document_index": 0,
                "index": 1,
                "embedding": [2.0] + [0.0] * 1023,
            },
        ],
        "usage": {"prompt_tokens": 45, "total_tokens": 45},
    }
    provider = OpenRouterEmbeddingProvider(
        cfg.embedding_identity, transport=lambda _r, _t: json.dumps(good).encode()
    )
    resp = provider.embed_grouped(req)
    assert resp.group_vectors[0][0][0] == 1.0
    assert resp.group_vectors[0][1][0] == 2.0
    assert resp.group_vectors[1][0][0] == 3.0

    # Negative shapes: missing document_index, nested Perplexity, per-doc index, wrong doc_index
    bad_shapes: list[dict[str, Any]] = [
        {
            "object": "list",
            "model": "perplexity/pplx-embed-v2-context-0.6b",
            "data": [
                {"object": "embedding", "index": 0, "embedding": [1.0] + [0.0] * 1023},
                {"object": "embedding", "index": 1, "embedding": [2.0] + [0.0] * 1023},
                {"object": "embedding", "index": 2, "embedding": [3.0] + [0.0] * 1023},
            ],
        },
        {
            "object": "list",
            "model": "perplexity/pplx-embed-v2-context-0.6b",
            "data": [
                {
                    "object": "list",
                    "index": 0,
                    "data": [{"object": "embedding", "index": 0, "embedding": [1.0] * 1024}],
                },
                {
                    "object": "list",
                    "index": 1,
                    "data": [{"object": "embedding", "index": 0, "embedding": [2.0] * 1024}],
                },
            ],
        },
        {
            "object": "list",
            "model": "perplexity/pplx-embed-v2-context-0.6b",
            "data": [
                {"object": "embedding", "document_index": 0, "index": 0, "embedding": [1.0] * 1024},
                {"object": "embedding", "document_index": 0, "index": 1, "embedding": [2.0] * 1024},
                {"object": "embedding", "document_index": 0, "index": 0, "embedding": [3.0] * 1024},
            ],
        },
        {
            "object": "list",
            "model": "perplexity/pplx-embed-v2-context-0.6b",
            "data": [
                {"object": "embedding", "document_index": 0, "index": 0, "embedding": [1.0] * 1024},
                {"object": "embedding", "document_index": 1, "index": 1, "embedding": [2.0] * 1024},
                {"object": "embedding", "document_index": 1, "index": 2, "embedding": [3.0] * 1024},
            ],
        },
    ]
    for bad in bad_shapes:
        encoded_bad = json.dumps(bad).encode()

        def _tx_bad(_r: object, _t: float, data: bytes = encoded_bad) -> bytes:
            return data

        bad_provider = OpenRouterEmbeddingProvider(cfg.embedding_identity, transport=_tx_bad)
        with pytest.raises(EmbeddingError, match="malformed_response"):
            bad_provider.embed_grouped(req)


def test_perplexity_non_usd_cost_rejected_as_malformed_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PPLX_CURR_KEY", "pplx-currency-secret")
    cfg = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "semantic-v1"},
            "strategies": {"enabled": ["dense_rag"]},
            "embedding": {
                "kind": "perplexity",
                "mode": "independent",
                "authorize_injected_provider": True,
                "perplexity": {
                    "model": "pplx-embed-v2-context-0.6b",
                    "api_key_env": "PPLX_CURR_KEY",
                    "authorize_external_requests": True,
                },
            },
        }
    )
    bad_payload = json.dumps(
        {
            "object": "list",
            "model": "pplx-embed-v2-context-0.6b",
            "data": [{"object": "embedding", "index": 0, "embedding": _b64_int8([1] + [0] * 1023)}],
            "usage": {
                "prompt_tokens": 5,
                "total_tokens": 5,
                "cost": {"total_cost": 0.0001, "currency": "EUR"},
            },
        }
    ).encode("utf-8")
    provider = PerplexityEmbeddingProvider(
        cfg.embedding_identity, transport=lambda _r, _t: bad_payload
    )
    req = GroupedEmbeddingRequest(
        "pplx-embed-v2-context-0.6b",
        "query",
        (("hello",),),
        False,
        2.0,
        1024,
        "base64_int8",
    )
    with pytest.raises(EmbeddingError, match="malformed_response"):
        provider.embed_grouped(req)


def test_perplexity_http_and_ok_cost_overflow_preserves_usage_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PPLX_OVERFLOW_KEY", "pplx-overflow-secret")
    cfg = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "semantic-v1"},
            "strategies": {"enabled": ["dense_rag"]},
            "embedding": {
                "kind": "perplexity",
                "mode": "independent",
                "authorize_injected_provider": True,
                "perplexity": {
                    "model": "pplx-embed-v2-context-0.6b",
                    "api_key_env": "PPLX_OVERFLOW_KEY",
                    "authorize_external_requests": True,
                },
            },
        }
    )
    req = GroupedEmbeddingRequest(
        "pplx-embed-v2-context-0.6b",
        "query",
        (("hello",),),
        False,
        2.0,
        1024,
        "base64_int8",
    )
    huge_int = "9" * 400
    err_body = (
        f'{{"error":"rate limit","usage":{{"prompt_tokens":17,'
        f'"cost":{{"currency":"USD","total_cost":{huge_int}}}}}}}'
    ).encode()
    p_http = PerplexityEmbeddingProvider(
        cfg.embedding_identity, transport=lambda _r, _t: (429, err_body)
    )
    with pytest.raises(EmbeddingError) as exc_http:
        p_http.embed_grouped(req)
    assert exc_http.value.category == "rate_limit"
    assert exc_http.value.attempted is True
    assert exc_http.value.usage == 17
    assert exc_http.value.provider_cost is None

    ok_body = (
        f'{{"object":"list","model":"pplx-embed-v2-context-0.6b",'
        f'"data":[{{"object":"embedding","index":0,"embedding":"{_b64_int8([1] + [0] * 1023)}"}}],'
        f'"usage":{{"prompt_tokens":19,"total_tokens":19,'
        f'"cost":{{"currency":"USD","total_cost":1.0,"input_cost":{huge_int}}}}}}}'
    ).encode()
    p_ok = PerplexityEmbeddingProvider(cfg.embedding_identity, transport=lambda _r, _t: ok_body)
    with pytest.raises(EmbeddingError) as exc_ok:
        p_ok.embed_grouped(req)
    assert exc_ok.value.category == "malformed_response"
    assert exc_ok.value.attempted is True
    assert exc_ok.value.usage == 19
    assert exc_ok.value.provider_cost is None
