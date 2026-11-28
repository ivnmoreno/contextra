from pathlib import Path

import pytest

from contextra.config import ConfigError, ExperimentConfig, load_config
from contextra.jsonio import Json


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
