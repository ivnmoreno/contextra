import ssl
import urllib.request
from pathlib import Path

import pytest

from contextra.config import ConfigError, ExperimentConfig
from contextra.jsonio import Json
from contextra.providers import AuthorizationError, validate_endpoint
from contextra.runner import run_experiment
from tests.helpers import RecordingProvider, config


@pytest.mark.parametrize(
    "url",
    [
        "http://remote.invalid/v1",
        "https://user:pass@model.invalid/v1",
        "ftp://model.invalid",
        "https://",
        "https://host:99999",
        "https://host:bad",
        "https://host/v1?key=value",
        "https://host/v1#fragment",
        "http://127.0.0.1.evil.invalid/",
    ],
)
def test_invalid_transport_urls(url: str) -> None:
    with pytest.raises(ValueError):
        validate_endpoint(url)


def test_loopback_http_requires_explicit_authorization() -> None:
    for url in ("http://127.0.0.2:80/v1", "http://localhost:8000/v1", "http://[::1]/v1"):
        validate_endpoint(url, True)
        with pytest.raises(AuthorizationError):
            validate_endpoint(url, False)


def test_injected_provider_trust_and_identity(tmp_path: Path) -> None:
    ordinary = ExperimentConfig.from_dict({"dataset": {"builtin": "reference-v1"}})
    with pytest.raises(AuthorizationError):
        run_experiment(ordinary, provider=RecordingProvider(ordinary), output_dir=tmp_path)
    assert not list(tmp_path.iterdir())
    trusted = config()
    spy = RecordingProvider(trusted)
    spy.identity = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "reference-v1"},
            "provider": {"offline": {"simulate_missing_usage": True}},
        }
    ).provider_identity
    with pytest.raises(ConfigError):
        run_experiment(trusted, provider=spy)
    assert not spy.calls


def test_https_verification_is_preserved(monkeypatch: pytest.MonkeyPatch) -> None:
    from contextra.openai_compat import OpenAICompatibleProvider
    from tests.integration.test_openai_compat import real_config, request

    contexts: list[ssl.SSLContext] = []

    class CaptureHTTPSHandler(urllib.request.HTTPSHandler):
        def __init__(self, *, context: ssl.SSLContext) -> None:
            contexts.append(context)
            super().__init__(context=context)

    monkeypatch.setattr(urllib.request, "HTTPSHandler", CaptureHTTPSHandler)

    def refuse(self: urllib.request.OpenerDirector, *args: object, **kwargs: object) -> None:
        raise OSError("offline network refusal")

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", refuse)
    provider = OpenAICompatibleProvider(real_config("https://model.invalid/v1").provider_identity)
    from contextra.providers import ProviderError

    with pytest.raises(ProviderError):
        provider.generate(request())
    assert contexts and contexts[0].check_hostname
    assert contexts[0].verify_mode == ssl.CERT_REQUIRED


@pytest.mark.parametrize("case", ["external_flag", "loopback_flag", "credential"])
def test_authorization_refuses_before_io(
    case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.integration.test_openai_compat import real_config

    monkeypatch.delenv("CONTEXTRA_MISSING_TEST_KEY", raising=False)
    extra: dict[str, Json] = (
        {"authorize_external_requests": False}
        if case == "external_flag"
        else {"authorize_loopback_http": False}
        if case == "loopback_flag"
        else {"api_key_env": "CONTEXTRA_MISSING_TEST_KEY"}
    )

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("preflight attempted transport")

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", refuse)
    with pytest.raises(AuthorizationError):
        run_experiment(real_config("http://127.0.0.1:8000/v1", extra), output_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_unknown_identity_property_not_read_without_authorization() -> None:
    from contextra.providers import GenerationRequest, GenerationResponse, ProviderIdentity

    class Unknown:
        @property
        def identity(self) -> ProviderIdentity:
            raise AssertionError("identity property executed without authorization")

        def generate(self, request: GenerationRequest) -> GenerationResponse:
            raise AssertionError("provider executed without authorization")

    with pytest.raises(AuthorizationError):
        run_experiment(
            ExperimentConfig.from_dict({"dataset": {"builtin": "reference-v1"}}), provider=Unknown()
        )


def test_tls_setup_failure_is_categorized(monkeypatch: pytest.MonkeyPatch) -> None:
    from contextra.openai_compat import OpenAICompatibleProvider
    from contextra.providers import ProviderError
    from tests.integration.test_openai_compat import real_config, request

    def refuse() -> ssl.SSLContext:
        raise OSError("TLS setup unavailable")

    monkeypatch.setattr(ssl, "create_default_context", refuse)
    provider = OpenAICompatibleProvider(real_config("https://model.invalid/v1").provider_identity)
    with pytest.raises(ProviderError) as error:
        provider.generate(request())
    assert error.value.category == "provider_error"
