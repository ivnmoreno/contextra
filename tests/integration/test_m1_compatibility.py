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
    assert data["experiment"] == expected["experiment"]
    assert data["evaluation"] == expected["evaluation"]
    old_rows = [as_object(row) for row in as_array(expected["observations"])]
    rows = [as_object(row) for row in as_array(data["observations"])]
    assert len(rows) == len(old_rows) == 24
    for prior, actual in zip(old_rows, rows, strict=True):
        assert {key: actual[key] for key in prior if key != "timings"} == {
            key: value for key, value in prior.items() if key != "timings"
        }
