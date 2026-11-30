import pytest

from contextra.config import ConfigError, ExperimentConfig
from contextra.jsonio import Json
from tests.helpers import config


def test_hybrid_defaults_and_identity() -> None:
    base: dict[str, Json] = {"strategies": {"enabled": ["hybrid"]}, "rag": {"top_k": 5}}
    implicit = config(base)
    explicit = config(
        base
        | {
            "hybrid": {
                "policy": "context_capacity_router_v1",
                "fallback": "lexical_rag",
                "full_context_max_tokens": 8192,
            }
        }
    )
    assert implicit.effective_config() == explicit.effective_config()
    assert implicit.fingerprint() == explicit.fingerprint()
    assert implicit.with_builtin("semantic-v1").table("hybrid") == explicit.table("hybrid")
    assert implicit.table("rag")["top_k"] == 5
    assert "hybrid" not in config().effective_config()
    assert config().strategies == ("full_context", "lexical_rag")


@pytest.mark.parametrize("bad", [False, 0, -1, 1.5, None, 8193])
def test_invalid_hybrid_cap(bad: Json) -> None:
    with pytest.raises(ConfigError):
        config({"strategies": {"enabled": ["hybrid"]}, "hybrid": {"full_context_max_tokens": bad}})


@pytest.mark.parametrize(
    "change", [{"fallback": "dense_rag"}, {"policy": "random"}, {"unknown": 1}]
)
def test_invalid_hybrid_settings(change: dict[str, Json]) -> None:
    with pytest.raises(ConfigError):
        config({"strategies": {"enabled": ["hybrid"]}, "hybrid": change})


def test_inactive_hybrid_and_embedding_settings() -> None:
    with pytest.raises(ConfigError):
        config({"hybrid": {}})
    with pytest.raises(ConfigError):
        config({"strategies": {"enabled": ["hybrid"]}, "embedding": {"kind": "offline"}})
    raw: dict[str, Json] = {
        "dataset": {"builtin": "reference-v1"},
        "strategies": {"enabled": ["dense_rag", "hybrid"]},
        "embedding": {"kind": "offline"},
        "hybrid": {"full_context_max_tokens": 1},
    }
    assert ExperimentConfig.from_dict(raw).strategies == ("dense_rag", "hybrid")
