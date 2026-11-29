import json
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from contextra.config import ExperimentConfig
from contextra.jsonio import Json, as_array, as_object, loads
from contextra.providers import GenerationRequest, ProviderError


@contextmanager
def endpoint(
    body: bytes, status: int = 200, delay: float = 0
) -> Iterator[tuple[str, list[dict[str, Json]]]]:
    calls: list[dict[str, Json]] = []

    class Handler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            super().setup()
            self.connection.settimeout(2)

        def do_POST(self) -> None:
            calls.append(
                as_object(loads(self.rfile.read(int(self.headers["Content-Length"])).decode()))
            )
            if delay:
                time.sleep(delay)
            self.send_response(status)
            if 300 <= status < 400:
                self.send_header("Location", redirect_target)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except OSError:
                pass

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    redirect_target = f"http://127.0.0.1:{server.server_port}/redirect"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", calls
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def real_config(url: str, extra: dict[str, Json] | None = None) -> ExperimentConfig:
    settings: dict[str, Json] = {
        "base_url": url,
        "model": "test-model",
        "authorize_external_requests": True,
        "authorize_loopback_http": True,
        "timeout_seconds": 1,
    }
    if extra:
        settings.update(extra)
    return ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "reference-v1"},
            "provider": {"kind": "openai_compatible", "openai_compatible": settings},
        }
    )


def request() -> GenerationRequest:
    return GenerationRequest("test-model", "system", "user", "question", 0, 10, 7, 1)


def test_protocol_request_and_usage() -> None:
    from contextra.openai_compat import OpenAICompatibleProvider

    body = json.dumps(
        {
            "choices": [{"message": {"content": "answer"}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3},
        }
    ).encode()
    with endpoint(body) as (url, calls):
        provider = OpenAICompatibleProvider(real_config(url).provider_identity)
        response = provider.generate(request())
        assert response.text == "answer" and response.usage is not None
        assert response.usage.input_tokens == 12 and response.usage.output_tokens == 3
        assert calls[0]["model"] == "test-model"
        assert calls[0]["max_tokens"] == 10 and calls[0]["seed"] == 7
        messages = [as_object(v) for v in as_array(calls[0]["messages"])]
        assert [m["content"] for m in messages] == ["system", "user"]
        assert "question_text" not in calls[0]


@pytest.mark.parametrize(
    "status,body,category",
    [
        (401, b"{}", "authentication"),
        (403, b"{}", "access_denied"),
        (429, b"{}", "rate_limit"),
        (500, b"{}", "provider_error"),
        (400, b'{"error":{"code":"context_length_exceeded"}}', "context_limit"),
        (413, b'{"error":{"message":"context window exceeded"}}', "context_limit"),
        (302, b"{}", "provider_error"),
        (200, b"not JSON", "malformed_response"),
        (200, b'{"a":1,"a":2}', "malformed_response"),
        (200, b'{"a":NaN}', "malformed_response"),
        (200, b'{"a":1e999}', "malformed_response"),
        (200, b"{}", "malformed_response"),
        (200, b"x" * (1_048_576 + 1), "malformed_response"),
    ],
)
def test_error_mapping(status: int, body: bytes, category: str) -> None:
    from contextra.openai_compat import OpenAICompatibleProvider

    with endpoint(body, status) as (url, calls):
        provider = OpenAICompatibleProvider(real_config(url).provider_identity)
        with pytest.raises(ProviderError) as caught:
            provider.generate(request())
        assert caught.value.category == category
        assert len(calls) == 1


def test_socket_timeout() -> None:
    from dataclasses import replace

    from contextra.openai_compat import OpenAICompatibleProvider

    with endpoint(b"{}", delay=0.15) as (url, calls):
        provider = OpenAICompatibleProvider(real_config(url).provider_identity)
        with pytest.raises(ProviderError) as caught:
            provider.generate(replace(request(), timeout_seconds=0.02))
        assert caught.value.category == "timeout"
        assert len(calls) <= 1


def test_headers_are_explicit_and_versioned(monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.request
    from importlib.metadata import version

    from contextra.openai_compat import OpenAICompatibleProvider

    seen: dict[str, str] = {}
    original = urllib.request.OpenerDirector.open

    def spy(
        self: urllib.request.OpenerDirector, fullurl: object, *args: object, **kwargs: object
    ) -> object:
        assert isinstance(fullurl, urllib.request.Request)
        seen.update({key.lower(): value for key, value in fullurl.header_items()})
        return original(self, fullurl, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", spy)
    body = b'{"choices":[{"message":{"content":"x"}}]}'
    with endpoint(body) as (url, _):
        provider = OpenAICompatibleProvider(real_config(url).provider_identity)
        provider.generate(request())
    assert seen["user-agent"] == f"Contextra/{version('contextra')}"
    assert seen["accept"] == "application/json"


@pytest.mark.parametrize(
    "status,body,expected",
    [
        (
            401,
            b'{"error":{"code":"invalid_api_key","message":"secret-sk-123"}}',
            "HTTP 401, code invalid_api_key",
        ),
        (403, b"error code: 1010", "HTTP 403, code 1010"),
        (403, b"<html>blocked</html>", "HTTP 403"),
        (500, b'{"error":{"code":"bad code with spaces and \\n"}}', "HTTP 500"),
    ],
)
def test_bounded_safe_diagnostics(status: int, body: bytes, expected: str) -> None:
    from contextra.openai_compat import OpenAICompatibleProvider

    with endpoint(body, status) as (url, _):
        provider = OpenAICompatibleProvider(real_config(url).provider_identity)
        with pytest.raises(ProviderError) as caught:
            provider.generate(request())
    assert caught.value.diagnostic == expected
    assert "secret" not in str(caught.value.diagnostic) and "user" not in expected


def test_diagnostic_never_persists_credential(monkeypatch: pytest.MonkeyPatch) -> None:
    from contextra.openai_compat import OpenAICompatibleProvider

    secret = "gsk_live-secret.123"
    monkeypatch.setenv("CONTEXTRA_TEST_KEY", secret)
    body = json.dumps({"error": {"code": secret}}).encode()
    with endpoint(body, 401) as (url, _):
        identity = real_config(url, {"api_key_env": "CONTEXTRA_TEST_KEY"}).provider_identity
        with pytest.raises(ProviderError) as caught:
            OpenAICompatibleProvider(identity).generate(request())
    assert caught.value.diagnostic == "HTTP 401"
    assert secret not in repr(caught.value.diagnostic) + str(caught.value)
