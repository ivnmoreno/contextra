from pathlib import Path

import pytest

from contextra.config import ConfigError, ExperimentConfig, load_config
from contextra.jsonio import Json, as_object


def test_defaults_and_snapshot() -> None:
    raw: dict[str, Json] = {"dataset": {"builtin": "reference-v1"}}
    config = ExperimentConfig.from_dict(raw)
    raw["generation"] = {"max_output_tokens": 1}
    assert config.max_output_tokens == 256
    copy = config.effective_config()
    copy["provider"] = "changed"
    assert config.effective_config()["provider"] != "changed"
    assert (
        config.fingerprint()
        == ExperimentConfig.from_dict({"dataset": {"builtin": "reference-v1"}}).fingerprint()
    )


@pytest.mark.parametrize(
    "fragment",
    [
        {"extra": True},
        {"rag": {"top_k": 0}},
        {"rag": {"top_k": True}},
        {"generation": {"temperature": float("nan")}},
        {"generation": {"max_output_tokens": 8192}},
        {"strategies": {"enabled": []}},
        {"strategies": {"enabled": ["full_context", "full_context"]}},
        {"dataset": {"builtin": "reference-v1", "path": "."}},
    ],
)
def test_bad_config(fragment: dict[str, Json]) -> None:
    raw: dict[str, Json] = {"dataset": {"builtin": "reference-v1"}}
    raw.update(fragment)
    with pytest.raises(ConfigError):
        ExperimentConfig.from_dict(raw)


def test_load_relative_path_and_errors(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text('[dataset]\npath="data"\n', encoding="utf-8")
    assert load_config(path).dataset_path == tmp_path / "data"
    path.write_text("broken = [", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)


def test_remote_embedding_configs_defaults_and_legacy_invariance() -> None:
    legacy_offline = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "reference-v1"},
            "strategies": {"enabled": ["dense_rag"]},
            "embedding": {"kind": "offline"},
        }
    )
    legacy_with_mode = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "reference-v1"},
            "strategies": {"enabled": ["dense_rag"]},
            "embedding": {"kind": "offline", "mode": "independent"},
        }
    )
    assert legacy_offline.effective_config() == legacy_with_mode.effective_config()
    assert legacy_offline.fingerprint() == legacy_with_mode.fingerprint()
    assert legacy_offline.table("embedding")["document_prefix"] == "search_document: "

    pplx_ind = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "semantic-v1"},
            "strategies": {"enabled": ["dense_rag"]},
            "embedding": {
                "kind": "perplexity",
                "mode": "independent",
                "perplexity": {"model": "pplx-embed-v2-context-0.6b"},
            },
        }
    )
    pplx_ctx = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "semantic-v1"},
            "strategies": {"enabled": ["dense_rag"]},
            "embedding": {
                "kind": "perplexity",
                "mode": "contextual",
                "perplexity": {"model": "pplx-embed-v2-context-0.6b"},
            },
        }
    )
    assert pplx_ind.table("embedding")["document_prefix"] == ""
    assert pplx_ind.table("embedding")["query_prefix"] == ""
    assert pplx_ind.embedding_identity.endpoint == "https://api.perplexity.ai/v1/embeddings"
    assert pplx_ind.fingerprint() != pplx_ctx.fingerprint()

    or_cfg = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "semantic-v1"},
            "strategies": {"enabled": ["dense_rag"]},
            "embedding": {
                "kind": "openrouter",
                "mode": "contextual",
                "openrouter": {
                    "model": "perplexity/pplx-embed-v2-context-9b",
                    "dimensions": 1024,
                    "provider": {"only": ["perplexity"], "allow_fallbacks": False},
                },
            },
        }
    )
    assert or_cfg.embedding_identity.endpoint == "https://openrouter.ai/api/v1/embeddings"
    assert as_object(or_cfg.table("embedding")["openrouter"])["dimensions"] == 1024


@pytest.mark.parametrize(
    "emb",
    [
        {"kind": "offline", "mode": "contextual"},
        {
            "kind": "ollama",
            "mode": "contextual",
            "ollama": {"model": "m", "base_url": "http://127.0.0.1:11434"},
        },
        {"kind": "perplexity", "perplexity": {"model": "pplx-embed-v1"}},
        {"kind": "perplexity", "perplexity": {"model": "perplexity/pplx-embed-v2-context-0.6b"}},
        {
            "kind": "perplexity",
            "document_prefix": "search_document: ",
            "perplexity": {"model": "pplx-embed-v2-context-0.6b"},
        },
        {
            "kind": "perplexity",
            "query_prefix": "search_query: ",
            "perplexity": {"model": "pplx-embed-v2-context-0.6b"},
        },
        {
            "kind": "perplexity",
            "perplexity": {"model": "pplx-embed-v2-context-0.6b", "dimensions": 2048},
        },
        {
            "kind": "perplexity",
            "perplexity": {"model": "pplx-embed-v2-context-9b", "dimensions": 512},
        },
        {
            "kind": "perplexity",
            "perplexity": {"model": "pplx-embed-v2-context-0.6b", "encoding_format": "float"},
        },
        {
            "kind": "perplexity",
            "perplexity": {
                "model": "pplx-embed-v2-context-0.6b",
                "base_url": "https://example.com",
            },
        },
        {
            "kind": "openrouter",
            "mode": "contextual",
            "openrouter": {"model": "openai/text-embedding-3-small"},
        },
        {
            "kind": "openrouter",
            "openrouter": {"model": "pplx-embed-v2-context-0.6b"},
        },
        {
            "kind": "openrouter",
            "document_prefix": "search_document: ",
            "openrouter": {"model": "perplexity/pplx-embed-v2-context-0.6b"},
        },
        {
            "kind": "openrouter",
            "openrouter": {
                "model": "openai/text-embedding-3-small",
                "provider": {"unknown_key": True},
            },
        },
        {
            "kind": "openrouter",
            "openrouter": {
                "model": "openai/text-embedding-3-small",
                "provider": {"only": ["../evil"]},
            },
        },
        {
            "kind": "openrouter",
            "openrouter": {"model": "openai/text-embedding-3-small", "api_key_env": "BAD ENV"},
        },
    ],
)
def test_invalid_remote_embedding_configs_rejected(emb: dict[str, Json]) -> None:
    with pytest.raises(ConfigError):
        ExperimentConfig.from_dict(
            {
                "dataset": {"builtin": "semantic-v1"},
                "strategies": {"enabled": ["dense_rag"]},
                "embedding": emb,
            }
        )
