import base64
import json
import ssl
import urllib.request
from io import BytesIO
from pathlib import Path

import pytest

from contextra import load_config, run_experiment
from contextra.config import ExperimentConfig
from contextra.dataset import (
    Dataset,
    DatasetManifest,
    Document,
    Evidence,
    ExecutionQuestion,
    QuestionAnnotation,
)
from contextra.embeddings import EmbeddingError, EmbeddingRequest
from contextra.jsonio import as_array, as_object, canonical
from contextra.providers import AuthorizationError
from contextra.remote_embeddings import (
    OPENROUTER_EMBEDDINGS_URL,
    PERPLEXITY_EMBEDDINGS_URL,
    OpenRouterEmbeddingProvider,
    PerplexityEmbeddingProvider,
    _NoRedirect,
)
from contextra.results import load_result


def test_denied_opt_in_and_missing_key_never_invoke_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PPLX_MISSING_KEY", raising=False)
    called = 0

    def spy_transport(_req: urllib.request.Request, _t: float) -> bytes:
        nonlocal called
        called += 1
        return b"{}"

    cfg_denied = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "semantic-v1"},
            "strategies": {"enabled": ["dense_rag"]},
            "embedding": {
                "kind": "perplexity",
                "authorize_injected_provider": True,
                "perplexity": {
                    "model": "pplx-embed-v2-context-0.6b",
                    "api_key_env": "PPLX_MISSING_KEY",
                    "authorize_external_requests": False,
                },
            },
        }
    )
    out = tmp_path / "never-reserved"
    with pytest.raises(AuthorizationError):
        run_experiment(
            cfg_denied,
            embedding_provider=PerplexityEmbeddingProvider(
                cfg_denied.embedding_identity, transport=spy_transport
            ),
            output_dir=out,
        )
    assert called == 0
    assert not out.exists()

    # Allowed opt-in, missing or whitespace/control key
    for bad_key in (None, "", "   ", "bad key", "bad\nkey"):
        if bad_key is None:
            monkeypatch.delenv("PPLX_MISSING_KEY", raising=False)
        else:
            monkeypatch.setenv("PPLX_MISSING_KEY", bad_key)
        cfg_ok = ExperimentConfig.from_dict(
            {
                "dataset": {"builtin": "semantic-v1"},
                "strategies": {"enabled": ["dense_rag"]},
                "embedding": {
                    "kind": "perplexity",
                    "authorize_injected_provider": True,
                    "perplexity": {
                        "model": "pplx-embed-v2-context-0.6b",
                        "api_key_env": "PPLX_MISSING_KEY",
                        "authorize_external_requests": True,
                    },
                },
            }
        )
        p = PerplexityEmbeddingProvider(cfg_ok.embedding_identity, transport=spy_transport)
        with pytest.raises(AuthorizationError):
            p.embed(EmbeddingRequest("pplx-embed-v2-context-0.6b", ("hello",), 1.0))
        assert called == 0


def test_real_opener_disables_proxies_redirects_and_verifies_tls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_handler = urllib.request.HTTPSHandler
    contexts: list[ssl.SSLContext] = []

    def https(context: ssl.SSLContext) -> urllib.request.HTTPSHandler:
        contexts.append(context)
        return original_handler(context=context)

    class SpyOpener:
        def open(self, req: urllib.request.Request, timeout: float) -> BytesIO:
            assert req.full_url == OPENROUTER_EMBEDDINGS_URL
            assert req.get_header("Authorization") == "Bearer or-live-style-key"
            assert timeout == 2.5
            return BytesIO(
                json.dumps(
                    {
                        "object": "list",
                        "model": "openai/text-embedding-3-small",
                        "data": [{"object": "embedding", "index": 0, "embedding": [1.0, 2.0]}],
                        "usage": {"prompt_tokens": 2, "total_tokens": 2},
                    }
                ).encode("utf-8")
            )

    def build(*handlers: urllib.request.BaseHandler) -> SpyOpener:
        assert any(
            isinstance(h, urllib.request.ProxyHandler) and vars(h).get("proxies") == {}
            for h in handlers
        )
        assert any(isinstance(h, _NoRedirect) for h in handlers)
        return SpyOpener()

    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9999")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9999")
    monkeypatch.setenv("OR_TLS_KEY", "or-live-style-key")
    monkeypatch.setattr(urllib.request, "HTTPSHandler", https)
    monkeypatch.setattr(urllib.request, "build_opener", build)

    cfg = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "semantic-v1"},
            "strategies": {"enabled": ["dense_rag"]},
            "embedding": {
                "kind": "openrouter",
                "openrouter": {
                    "model": "openai/text-embedding-3-small",
                    "api_key_env": "OR_TLS_KEY",
                    "authorize_external_requests": True,
                },
            },
        }
    )
    provider = OpenRouterEmbeddingProvider(cfg.embedding_identity)
    resp = provider.embed(EmbeddingRequest("openai/text-embedding-3-small", ("text",), 2.5))
    assert resp.vectors == ((1.0, 2.0),)
    assert contexts[0].verify_mode == ssl.CERT_REQUIRED and contexts[0].check_hostname


def test_canary_secret_and_corpus_echo_rejection_and_import_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OR_SEC_KEY", "emb-secret-canary")
    monkeypatch.setenv("GEN_SEC_KEY", "gen-secret-canary")

    def blocked_socket(*_a: object, **_kw: object) -> object:
        raise AssertionError("network blocked during config/validate/inspect")

    monkeypatch.setattr("socket.socket", blocked_socket)
    cfg_file = tmp_path / "cfg.toml"
    cfg_file.write_text(
        '[dataset]\nbuiltin = "semantic-v1"\n'
        '[strategies]\nenabled = ["dense_rag"]\n'
        '[embedding]\nkind = "perplexity"\n'
        '[embedding.perplexity]\nmodel = "pplx-embed-v2-context-0.6b"\n'
        'api_key_env = "OR_SEC_KEY"\nauthorize_external_requests = false\n',
        encoding="utf-8",
    )
    loaded = load_config(cfg_file)
    assert "emb-secret-canary" not in canonical(loaded.effective_config())
    assert loaded.embedding_identity.endpoint == PERPLEXITY_EMBEDDINGS_URL

    # Canary echoed into OpenRouter provider or id field (including generation secret)
    cfg_or = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "semantic-v1"},
            "strategies": {"enabled": ["dense_rag"]},
            "embedding": {
                "kind": "openrouter",
                "authorize_injected_provider": True,
                "openrouter": {
                    "model": "openai/text-embedding-3-small",
                    "api_key_env": "OR_SEC_KEY",
                    "authorize_external_requests": True,
                },
            },
        }
    )
    for bad_meta in [
        {"id": "embd-gen-secret-canary"},
        {"provider": "emb-secret-canary"},
        {"id": "CORPUS_CANARY_TOKEN"},
        {"provider": "CORPUS_CANARY_TOKEN"},
    ]:
        payload = {
            "object": "list",
            "model": "openai/text-embedding-3-small",
            "data": [{"object": "embedding", "index": 0, "embedding": [1.0, 2.0]}],
            **bad_meta,
        }
        encoded_payload = json.dumps(payload).encode()

        def _tx(_r: object, _t: float, data: bytes = encoded_payload) -> bytes:
            return data

        p = OpenRouterEmbeddingProvider(
            cfg_or.embedding_identity,
            _generation_credential="gen-secret-canary",
            transport=_tx,
        )
        with pytest.raises(EmbeddingError) as exc:
            p.embed(
                EmbeddingRequest("openai/text-embedding-3-small", ("CORPUS_CANARY_TOKEN",), 2.0)
            )
        assert exc.value.category == "malformed_response"
        assert "emb-secret-canary" not in str(exc.value)
        assert "gen-secret-canary" not in str(exc.value)
        assert "CORPUS_CANARY_TOKEN" not in str(exc.value)


def _mini_privacy_dataset() -> Dataset:
    manifest = DatasetManifest(
        canonical(
            {
                "schema_version": 2,
                "dataset_id": "cross-batch-privacy",
                "version": "1.0.0",
                "title": "Cross-batch privacy canary test",
                "description": "Tests run-scoped canary scanning across batches and stages.",
                "license": "Apache-2.0",
                "provenance": "Synthetic test dataset.",
                "language": "en",
                "files": {
                    "documents": "documents.jsonl",
                    "questions": "questions.jsonl",
                    "annotations": "annotations.jsonl",
                },
            }
        )
    )
    return Dataset(
        manifest,
        (
            Document(
                "doc_a",
                "Prior doc note PRIVATE_BATCH_CANARY_01 and OpenAI Together context.",
            ),
            Document("doc_b", "Unrelated follow-up passage for second batch."),
        ),
        (ExecutionQuestion("q1", "What is the QUERY_STAGE_CANARY_99 value?"),),
        (
            QuestionAnnotation(
                "q1",
                True,
                ("PRIVATE_BATCH_CANARY_01",),
                (Evidence("doc_a", "PRIVATE_BATCH_CANARY_01", "doc_a#1"),),
                "context_dependent",
            ),
        ),
    )


def test_cross_batch_and_cross_stage_canary_isolation_and_cost_overflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OR_SEC_KEY", "or-cross-batch-secret")
    monkeypatch.setenv("PPLX_SEC_KEY", "pplx-overflow-secret")
    ds = _mini_privacy_dataset()

    # 1. Cross-batch echo on batch 2 + legitimate prose word "Together" on batch 1.
    or_cfg = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "semantic-v1"},
            "strategies": {"enabled": ["full_context", "dense_rag"]},
            "provider": {"authorize_injected_provider": True},
            "embedding": {
                "kind": "openrouter",
                "mode": "independent",
                "batch_size": 1,
                "authorize_injected_provider": True,
                "openrouter": {
                    "model": "openai/text-embedding-3-small",
                    "api_key_env": "OR_SEC_KEY",
                    "authorize_external_requests": True,
                },
            },
        }
    )
    batch_call = 0

    def or_cross_batch_tx(req: urllib.request.Request, _t: float) -> bytes:
        nonlocal batch_call
        batch_call += 1
        assert isinstance(req.data, bytes)
        body = json.loads(req.data.decode("utf-8"))
        upstream = "Together" if batch_call == 1 else "PRIVATE_BATCH_CANARY_01"
        return json.dumps(
            {
                "object": "list",
                "model": body["model"],
                "provider": upstream,
                "data": [{"object": "embedding", "index": 0, "embedding": [1.0, 0.0, 0.0]}],
                "usage": {"prompt_tokens": 5, "total_tokens": 5},
            }
        ).encode("utf-8")

    res = run_experiment(
        or_cfg,
        dataset=ds,
        embedding_provider=OpenRouterEmbeddingProvider(
            or_cfg.embedding_identity, transport=or_cross_batch_tx
        ),
    ).to_dict()
    assert "PRIVATE_BATCH_CANARY_01" not in canonical(res["embedding"])
    assert as_object(res["embedding"])["upstream_provider"] == "Together"
    prep = as_object(res["embedding_preparation"])
    assert prep["status"] == "failed" and prep["failure_category"] == "malformed_response"
    assert as_object(prep["tokens"])["value"] == 10
    obs = [as_object(o) for o in as_array(res["observations"])]
    assert next(o for o in obs if o["strategy_id"] == "full_context")["status"] == "completed"

    # 2. Cross-stage echo during query stage (echoing corpus canary from preparation).
    q_call = 0

    def or_query_echo_tx(req: urllib.request.Request, _t: float) -> bytes:
        nonlocal q_call
        q_call += 1
        assert isinstance(req.data, bytes)
        body = json.loads(req.data.decode("utf-8"))
        items = [
            {"object": "embedding", "index": idx, "embedding": [1.0, 0.0, 0.0]}
            for idx, _ in enumerate(body["input"])
        ]
        meta = {"provider": "OpenAI"} if q_call == 1 else {"id": "emb-PRIVATE_BATCH_CANARY_01"}
        return json.dumps(
            {
                "object": "list",
                "model": body["model"],
                "data": items,
                "usage": {"prompt_tokens": 6, "total_tokens": 6},
                **meta,
            }
        ).encode("utf-8")

    or_batch_cfg = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "semantic-v1"},
            "strategies": {"enabled": ["dense_rag"]},
            "provider": {"authorize_injected_provider": True},
            "embedding": {
                "kind": "openrouter",
                "mode": "independent",
                "batch_size": 8,
                "authorize_injected_provider": True,
                "openrouter": {
                    "model": "openai/text-embedding-3-small",
                    "api_key_env": "OR_SEC_KEY",
                    "authorize_external_requests": True,
                },
            },
        }
    )
    q_res = run_experiment(
        or_batch_cfg,
        dataset=ds,
        embedding_provider=OpenRouterEmbeddingProvider(
            or_batch_cfg.embedding_identity, transport=or_query_echo_tx
        ),
    ).to_dict()
    assert "PRIVATE_BATCH_CANARY_01" not in canonical(q_res["embedding"])
    q_obs = as_object(as_array(q_res["observations"])[0])
    assert q_obs["failure_stage"] == "query_embedding"
    assert q_obs["failure_category"] == "malformed_response"

    # 3. Cost aggregate overflow across Perplexity batches isolates safely without aborting run.
    pplx_cfg = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "semantic-v1"},
            "strategies": {"enabled": ["full_context", "dense_rag"]},
            "provider": {"authorize_injected_provider": True},
            "embedding": {
                "kind": "perplexity",
                "mode": "independent",
                "batch_size": 1,
                "authorize_injected_provider": True,
                "perplexity": {
                    "model": "pplx-embed-v2-context-0.6b",
                    "api_key_env": "PPLX_SEC_KEY",
                    "authorize_external_requests": True,
                },
            },
        }
    )
    b64_vec = base64.b64encode(bytes([10] + [0] * 1023)).decode("ascii")

    def pplx_huge_cost_tx(req: urllib.request.Request, _t: float) -> bytes:
        assert isinstance(req.data, bytes)
        body = json.loads(req.data.decode("utf-8"))
        raw_input = body["input"]
        count = 1 if isinstance(raw_input, str) else len(raw_input)
        return json.dumps(
            {
                "object": "list",
                "model": body["model"],
                "data": [
                    {"object": "embedding", "index": i, "embedding": b64_vec} for i in range(count)
                ],
                "usage": {
                    "prompt_tokens": 3,
                    "total_tokens": 3,
                    "cost": {"currency": "USD", "total_cost": 1e308},
                },
            }
        ).encode("utf-8")

    ov_res = run_experiment(
        pplx_cfg,
        dataset=ds,
        embedding_provider=PerplexityEmbeddingProvider(
            pplx_cfg.embedding_identity, transport=pplx_huge_cost_tx
        ),
        output_dir=tmp_path / "ov",
    )
    ov_dict = ov_res.to_dict()
    assert ov_res.run["status"] == "complete"
    assert (
        as_object(as_object(ov_dict["embedding_preparation"])["provider_reported_cost"])["origin"]
        == "unavailable"
    )
    assert load_result(next((tmp_path / "ov").glob("*/result.json"))).run["status"] == "complete"
