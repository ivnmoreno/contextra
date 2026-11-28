from itertools import count
from pathlib import Path

from contextra.cli import main
from contextra.jsonio import as_object
from contextra.providers import GenerationResponse, Usage
from contextra.runner import run_experiment
from tests.helpers import RecordingProvider, config, rows


def test_known_public_measurements_and_inspection(tmp_path: Path) -> None:
    settings = config(
        {
            "strategies": {"enabled": ["full_context"]},
            "pricing": {
                "pricing_id": "independent",
                "currency": "USD",
                "input_per_million_tokens": 2,
                "output_per_million_tokens": 4,
            },
        }
    )
    provider = RecordingProvider(
        settings, lambda request: GenerationResponse("48 volts", Usage(100, 5))
    )
    ticks = count(step=1_000_000)
    result = run_experiment(
        settings, provider=provider, output_dir=tmp_path, clock=lambda: next(ticks)
    )
    for row in rows(result):
        assert as_object(as_object(row["cost"])["total"])["value"] == 0.00022
        assert as_object(as_object(row["tokens"])["prompt"])["origin"] == "provider_reported"
        assert as_object(as_object(row["timings"])["generation_ms"])["value"] == 1
    calls = len(provider.calls)
    assert main(["report", str(tmp_path / str(result.run["run_id"]) / "result.json")]) == 0
    assert len(provider.calls) == calls
