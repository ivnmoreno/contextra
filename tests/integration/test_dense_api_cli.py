from pathlib import Path

import pytest

from contextra import load_config, run_experiment
from contextra.cli import main
from contextra.config import ConfigError, ExperimentConfig
from contextra.jsonio import Json
from contextra.providers import AuthorizationError


@pytest.mark.parametrize("enabled", [[], ["dense_rag", "dense_rag"], ["unknown"]])
def test_invalid_strategy_sets(enabled: list[str]) -> None:
    with pytest.raises(ConfigError):
        ExperimentConfig.from_dict(
            {
                "dataset": {"builtin": "reference-v1"},
                "strategies": {"enabled": list[Json](enabled)},
            }
        )


def test_embedding_configuration_is_explicit() -> None:
    dataset: dict[str, Json] = {"builtin": "reference-v1"}
    with pytest.raises(ConfigError):
        ExperimentConfig.from_dict({"dataset": dataset, "strategies": {"enabled": ["dense_rag"]}})
    with pytest.raises(ConfigError):
        ExperimentConfig.from_dict({"dataset": dataset, "embedding": {"kind": "offline"}})
    assert ExperimentConfig.from_dict({"dataset": dataset}).strategies == (
        "full_context",
        "lexical_rag",
    )


@pytest.mark.parametrize(
    ("settings", "error", "exit_code"),
    [
        ("", ConfigError, 2),
        (
            'base_url = "http://127.0.0.1:11434"\nmodel = "nomic-embed-text:latest"\n',
            AuthorizationError,
            3,
        ),
    ],
)
def test_preflight_does_not_reserve_output(
    tmp_path: Path, settings: str, error: type[Exception], exit_code: int
) -> None:
    config = tmp_path / "config.toml"
    config.write_text(
        '[dataset]\nbuiltin = "reference-v1"\n[strategies]\nenabled = ["dense_rag"]\n'
        '[embedding]\nkind = "ollama"\n[embedding.ollama]\n' + settings
    )
    output = tmp_path / "output"
    with pytest.raises(error):
        run_experiment(load_config(config), output_dir=output)
    assert main(["run", str(config), "--output-dir", str(output)]) == exit_code
    assert not output.exists()
