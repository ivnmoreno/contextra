import json
from pathlib import Path

import pytest

from contextra import render_report, run_experiment
from contextra.config import ConfigError
from contextra.jsonio import Json, canonical
from contextra.providers import AuthorizationError
from tests.integration.test_ollama import ollama_config
from tests.integration.test_openai_compat import endpoint


@pytest.mark.parametrize(
    "url", ["http://localhost", "https://localhost", "https://192.0.2.1", "http://192.0.2.1"]
)
def test_only_loopback_ip_literals_are_allowed(url: str) -> None:
    with pytest.raises(ConfigError):
        ollama_config(url)


def test_missing_credential_stops_before_artifact_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = "CONTEXTRA_TEST_OLLAMA_KEY"
    monkeypatch.delenv(name, raising=False)
    output = tmp_path / "not-created"
    with endpoint(b"{}") as (url, calls):
        settings = ollama_config(url, {"api_key_env": name})
        with pytest.raises(AuthorizationError):
            run_experiment(settings, output_dir=output)
        assert not calls
    assert not output.exists()


@pytest.mark.parametrize("field", ["model", "digest", "version", "tokenizer"])
@pytest.mark.parametrize("retain", [False, True])
def test_credential_echoes_never_reach_provenance(
    field: str, retain: bool, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    name, secret = "CONTEXTRA_TEST_OLLAMA_KEY", "credential-unique-for-test"
    monkeypatch.setenv(name, secret)
    data: dict[str, Json] = {"model": "valid", "embeddings": [[1.0, 0.0]]}
    data[field] = "prefix-" + secret
    with endpoint(json.dumps(data).encode()) as (url, calls):
        raw = ollama_config(url, {"api_key_env": name}).effective_config()
        raw["output"] = {"retain_delivered_context": retain}
        from contextra.config import ExperimentConfig

        result = run_experiment(ExperimentConfig.from_dict(raw))
    out = canonical(result.to_dict())
    assert result.run["status"] == "partial"
    assert "malformed_response" in out and len(calls) == 1
    assert secret not in out + render_report(result) + caplog.text
