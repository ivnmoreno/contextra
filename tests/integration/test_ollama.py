import json
from pathlib import Path

import pytest

from contextra import render_report, run_experiment
from contextra.config import ExperimentConfig
from contextra.embeddings import EmbeddingError, EmbeddingRequest
from contextra.jsonio import Json, as_object
from contextra.ollama import OllamaEmbeddingProvider
from tests.helpers import dense_config
from tests.integration.test_openai_compat import endpoint


def ollama_config(url: str, extra: dict[str, Json] | None = None) -> ExperimentConfig:
    engine: dict[str, Json] = {
        "base_url": url.removesuffix("/v1"),
        "model": "nomic-embed-text:latest",
        "authorize_external_requests": True,
        "authorize_loopback_http": True,
    }
    return dense_config(
        {
            "embedding": {
                "kind": "ollama",
                "batch_size": 1,
                "ollama": engine | (extra or {}),
            }
        }
    )


def test_native_payload_and_resolved_identity() -> None:
    data = {
        "model": "nomic-embed-text:actual",
        "digest": "sha256:example",
        "tokenizer": "example-tokenizer",
        "embeddings": [[0, 1], [1, 0]],
        "prompt_eval_count": 11,
    }
    with endpoint(json.dumps(data).encode()) as (url, calls):
        provider = OllamaEmbeddingProvider(ollama_config(url).embedding_identity)
        answer = provider.embed(EmbeddingRequest("nomic-embed-text:latest", ("a", "b"), 2))
    assert answer.tokens == 11 and answer.vectors == ((0.0, 1.0), (1.0, 0.0))
    assert answer.resolved_identity.model == "nomic-embed-text:actual"
    assert answer.resolved_identity.digest == "sha256:example"
    assert answer.resolved_identity.tokenizer == "example-tokenizer"
    assert calls == [{"model": "nomic-embed-text:latest", "input": ["a", "b"], "truncate": False}]


@pytest.mark.parametrize(
    ("status", "body", "category"),
    [
        (401, b"{}", "authentication"),
        (403, b"{}", "access_denied"),
        (429, b"{}", "rate_limit"),
        (302, b"{}", "provider_error"),
        (500, b"{}", "provider_error"),
        (400, b'{"error":"input length exceeds maximum context length"}', "input_too_long"),
        (404, b'{"error":"model was not found"}', "model_unavailable"),
        (200, b'{"model":"m","embeddings":[[true]]}', "malformed_response"),
        (200, b'{"model":"m","embeddings":[[1]],"embeddings":[[2]]}', "malformed_response"),
        (200, b'{"model":"m","embeddings":[[1e999]]}', "malformed_response"),
    ],
)
def test_native_errors_are_classified_without_retry(
    status: int, body: bytes, category: str
) -> None:
    with endpoint(body, status) as (url, calls):
        provider = OllamaEmbeddingProvider(ollama_config(url).embedding_identity)
        with pytest.raises(EmbeddingError) as exc:
            provider.embed(EmbeddingRequest("nomic-embed-text:latest", ("a",), 2))
        assert exc.value.category == category
        assert len(calls) == 1


def test_ollama_and_existing_generation_run_together(tmp_path: Path) -> None:
    body = b'{"model":"nomic-resolved","embeddings":[[1.0,0.0]],"prompt_eval_count":3}'
    with endpoint(body) as (url, calls):
        result = run_experiment(ollama_config(url), output_dir=tmp_path)
    assert result.run["status"] == "complete"
    identity = as_object(result.to_dict()["embedding"])
    assert identity["resolved_model"] == "nomic-resolved"
    assert as_object(identity["tokenizer"]) == {
        "origin": "unavailable",
        "reason": "not reported by embedding provider",
    }
    assert "Embedding tokenizer: unavailable (not reported by embedding provider)." in (
        render_report(result)
    )
    assert len(calls) > 12


@pytest.mark.parametrize(
    ("body", "delay", "category"),
    [
        (b"x" * 1048577, 0.0, "malformed_response"),
        (b"{}", 0.2, "timeout"),
        (
            b'{"model":"m","digest":"' + b"a" * 257 + b'","embeddings":[[1]]}',
            0.0,
            "malformed_response",
        ),
        (b'{"model":"m","version":null,"embeddings":[[1]]}', 0.0, "malformed_response"),
    ],
)
def test_response_limits(body: bytes, delay: float, category: str) -> None:
    with endpoint(body, delay=delay) as (url, calls):
        settings = ollama_config(url, {"max_response_bytes": 1048576})
        provider = OllamaEmbeddingProvider(settings.embedding_identity)
        with pytest.raises(EmbeddingError) as exc:
            provider.embed(
                EmbeddingRequest("nomic-embed-text:latest", ("a",), 0.05 if delay else 2)
            )
        assert exc.value.category == category
        assert len(calls) == 1


def test_loopback_wire_path_proxy_and_tls_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    import ssl
    import urllib.request
    from io import BytesIO

    original_handler = urllib.request.HTTPSHandler
    contexts: list[ssl.SSLContext] = []

    def https(context: ssl.SSLContext) -> urllib.request.HTTPSHandler:
        contexts.append(context)
        return original_handler(context=context)

    class Transport:
        def open(self, message: urllib.request.Request, timeout: float) -> BytesIO:
            assert message.full_url == "https://127.0.0.1:11434/api/embed"
            assert message.get_header("Authorization") == "Bearer key-for-test"
            assert timeout == 1
            return BytesIO(b'{"model":"resolved","embeddings":[[1]]}')

    def build(*handlers: urllib.request.BaseHandler) -> Transport:
        assert any(
            isinstance(h, urllib.request.ProxyHandler) and vars(h).get("proxies") == {}
            for h in handlers
        )
        return Transport()

    monkeypatch.setenv("OLLAMA_TEST_KEY", "key-for-test")
    monkeypatch.setattr(urllib.request, "HTTPSHandler", https)
    monkeypatch.setattr(urllib.request, "build_opener", build)
    settings = ollama_config("https://127.0.0.1:11434", {"api_key_env": "OLLAMA_TEST_KEY"})
    provider = OllamaEmbeddingProvider(settings.embedding_identity)
    provider.embed(EmbeddingRequest("nomic-embed-text:latest", ("a",), 1))
    assert contexts[0].verify_mode == ssl.CERT_REQUIRED and contexts[0].check_hostname
