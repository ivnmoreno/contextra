import hashlib
import json
from importlib.metadata import version
from pathlib import Path

from contextra import load_builtin_dataset, load_config, load_result, render_report, run_experiment
from contextra.jsonio import as_array, as_object
from contextra.results import deterministic_fingerprint

FIXTURES = Path(__file__).parents[1] / "fixtures" / "results"
M1 = FIXTURES / "m1-offline-v1.json"


def test_m1_baseline_reproducible_and_readable() -> None:
    old = load_result(M1)
    before = M1.read_bytes()
    expected = old.to_dict()
    assert expected["schema"] == "contextra.result/1"
    assert deterministic_fingerprint(expected) == expected["deterministic_content_sha256"]
    assert render_report(old) == (FIXTURES / "m1-offline-v1-report.md").read_text()
    assert M1.read_bytes() == before

    data = run_experiment(load_config("examples/offline-demo/config.toml")).to_dict()
    assert load_builtin_dataset().fingerprint == (
        "590ffadd13ebfeb41d2c45af0b26b7b7f2c6689903b8a2e06a430f24db2d281b"
    )
    # Experiment identity deliberately binds the software release. Verify both
    # identities independently, while preserving every other historical field.
    historical_experiment = as_object(expected["experiment"])
    historical_version = as_object(expected["run"])["contextra_version"]
    assert historical_version == "0.1.0"
    current_version = version("contextra")
    assert as_object(data["run"])["contextra_version"] == current_version
    identity = {
        "dataset_fingerprint": as_object(expected["dataset"])["fingerprint"],
        "config_fingerprint": historical_experiment["config_fingerprint"],
        "contextra_version": historical_version,
        "methods": historical_experiment["methods"],
        "provider": expected["provider"],
    }

    def identity_digest() -> str:
        return hashlib.sha256(
            json.dumps(
                identity, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
            ).encode("utf-8")
        ).hexdigest()

    assert historical_experiment["experiment_fingerprint"] == identity_digest()
    identity["contextra_version"] = current_version
    assert data["experiment"] == historical_experiment | {
        "experiment_fingerprint": identity_digest()
    }
    assert data["evaluation"] == expected["evaluation"]
    old_rows = [as_object(row) for row in as_array(expected["observations"])]
    rows = [as_object(row) for row in as_array(data["observations"])]
    assert len(rows) == len(old_rows) == 24
    for prior, actual in zip(old_rows, rows, strict=True):
        assert {key: actual[key] for key in prior if key != "timings"} == {
            key: value for key, value in prior.items() if key != "timings"
        }
