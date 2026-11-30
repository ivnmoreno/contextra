from pathlib import Path

import pytest

from contextra import run_experiment
from contextra.config import ConfigError
from contextra.jsonio import as_object
from contextra.providers import AuthorizationError
from contextra.strategies import HybridRAG
from tests.helpers import RecordingEmbedding, RecordingProvider, config, rows


def test_hybrid_matches_actual_delegate_requests_and_order() -> None:
    settings = config(
        {
            "strategies": {"enabled": ["full_context", "lexical_rag", "hybrid", "dense_rag"]},
            "embedding": {"kind": "offline", "authorize_injected_provider": True},
            "hybrid": {"full_context_max_tokens": 1630},
            "budget": {"context_window_tokens": 2048},
        }
    )
    provider, embedding = RecordingProvider(settings), RecordingEmbedding(settings)
    observations = rows(run_experiment(settings, provider=provider, embedding_provider=embedding))
    assert len(observations) == len(provider.calls) == 48
    for i in range(0, 48, 4):
        full, lexical, hybrid, dense = observations[i : i + 4]
        assert [x["strategy_id"] for x in (full, lexical, hybrid, dense)] == list(
            settings.strategies
        )
        assert len({str(x["question_id"]) for x in (full, lexical, hybrid, dense)}) == 1
        route = as_object(hybrid["routing"])["route"]
        offset = 0 if route == "full_context" else 1
        assert provider.calls[i + 2] == provider.calls[i + offset]
        assert hybrid["delivered_context"] == (full, lexical)[offset]["delivered_context"]
        assert hybrid["trace"] == (full, lexical)[offset]["trace"]
    assert sum(len(call.inputs) for call in embedding.calls) == 36


@pytest.mark.parametrize("denied", ["generation", "embedding"])
def test_mixed_authorization_is_independent(
    denied: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = config(
        {
            "strategies": {"enabled": ["hybrid", "dense_rag"]},
            "provider": {
                "kind": "openai_compatible",
                "openai_compatible": {
                    "base_url": "https://example.invalid/v1",
                    "model": "example",
                    "authorize_external_requests": denied != "generation",
                },
            },
            "embedding": {
                "kind": "ollama",
                "ollama": {
                    "base_url": "http://127.0.0.1:11434",
                    "model": "example",
                    "authorize_external_requests": denied != "embedding",
                    "authorize_loopback_http": True,
                },
            },
        }
    )

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("executed a stage before authorization")

    for path in (
        "contextra.openai_compat.OpenAICompatibleProvider.generate",
        "contextra.ollama.OllamaEmbeddingProvider.embed",
        "contextra.runner.reserve_output",
        "contextra.runner._execute",
    ):
        monkeypatch.setattr(path, forbidden)
    with pytest.raises(AuthorizationError):
        run_experiment(settings, output_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_supplied_hybrid_must_match_configuration() -> None:
    settings = config({"strategies": {"enabled": ["hybrid"]}})
    with pytest.raises(ConfigError):
        run_experiment(settings, strategies=[HybridRAG(1, "other", 2, 20, 24)])
