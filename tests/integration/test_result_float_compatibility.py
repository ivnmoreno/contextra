import math
from pathlib import Path

import pytest

from contextra import ResultError, load_result, run_experiment
from contextra.jsonio import Json, as_array, as_object, canonical, loads
from contextra.results import aggregate, aggregate_v2, deterministic_fingerprint
from tests.helpers import dense_config

M1 = Path(__file__).parents[1] / "fixtures" / "results" / "m1-offline-v1.json"
# The tiny last addend puts the exact sum just above a rounding midpoint.
# CPython 3.11 drops each half-ULP and 3.12 drops the tiny addend in its correction.
ADDENDS = [1.0, *([2.0**-53] * 5), 2.0**-105, *([0.0] * 5)]
SEQUENTIAL = 1.0
COMPENSATED = 1.0000000000000004
STABLE = 1.0000000000000007


def _v2_result() -> dict[str, Json]:
    return run_experiment(dense_config()).to_dict()


def _fix_durations(rows: list[dict[str, Json]]) -> None:
    for row in rows:
        for measurement in as_object(row["timings"]).values():
            timing = as_object(measurement)
            if "value" in timing:
                timing["value"] = 0.125


def _reaggregate(data: dict[str, Json]) -> None:
    observations = [as_object(row) for row in as_array(data["observations"])]
    evaluations = [as_object(row) for row in as_array(data["evaluation"])]
    data["aggregates"] = (
        aggregate(observations, evaluations)
        if data["schema"] == "contextra.result/1"
        else aggregate_v2(
            observations, evaluations, as_object(data["embedding_preparation"]), None, True
        )
    )


def _group(data: dict[str, Json]) -> dict[str, Json]:
    return as_object(as_object(data["aggregates"])["full_context"])


def _duration(group: dict[str, Json]) -> dict[str, Json]:
    return as_object(as_object(group["attempted_execution_ms"])["generation_ms"])


def _with_known_totals(schema: int) -> dict[str, Json]:
    data = as_object(loads(M1.read_text())) if schema == 1 else _v2_result()
    rows = [as_object(row) for row in as_array(data["observations"])]
    _fix_durations(rows)
    full_context = [row for row in rows if row["strategy_id"] == "full_context"]
    for row, value in zip(full_context, ADDENDS, strict=True):
        as_object(as_object(row["timings"])["generation_ms"])["value"] = value
        # Set retained costs directly to exercise recomputation of the run-level sum.
        as_object(row["cost"])["total"] = {"value": value, "currency": "USD"}
    _reaggregate(data)
    group = _group(data)
    assert _duration(group)["value"] == as_object(group["cost"])["value"] == STABLE
    return data


def _write(path: Path, data: dict[str, Json]) -> None:
    data["deterministic_content_sha256"] = deterministic_fingerprint(data)
    path.write_text(canonical(data) + "\n", encoding="utf-8")


@pytest.mark.parametrize("schema", [1, 2])
@pytest.mark.parametrize("total", [SEQUENTIAL, COMPENSATED, STABLE])
def test_result_accepts_current_and_historical_totals(
    tmp_path: Path, schema: int, total: float
) -> None:
    data = _with_known_totals(schema)
    group = _group(data)
    _duration(group)["value"] = as_object(group["cost"])["value"] = total
    path = tmp_path / "result.json"
    _write(path, data)
    before = path.read_bytes()
    loaded = load_result(path)
    assert canonical(loaded.to_dict()) + "\n" == before.decode()
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("duration", "value", 1.01),
        ("duration", "value", math.nextafter(SEQUENTIAL, math.inf)),
        ("cost", "value", 1.01),
        ("cost", "value", math.nextafter(SEQUENTIAL, math.inf)),
        ("cost", "n", 11),
        ("cost", "formula", "different"),
        ("evidence_coverage_mean", "value", math.nextafter(1.0, 0.0)),
    ],
)
def test_rehashed_aggregate_must_match_a_supported_reduction(
    tmp_path: Path, section: str, key: str, value: Json
) -> None:
    data = _with_known_totals(2)
    group = _group(data)
    _duration(group)["value"] = as_object(group["cost"])["value"] = SEQUENTIAL
    target = _duration(group) if section == "duration" else as_object(group[section])
    target[key] = value
    path = tmp_path / "result.json"
    _write(path, data)
    with pytest.raises(ResultError):
        load_result(path)


def test_token_totals_keep_integer_precision_and_read_legacy_float_totals(tmp_path: Path) -> None:
    data = _v2_result()
    rows = [as_object(row) for row in as_array(data["observations"])]
    _fix_durations(rows)
    counts = [2**53, 1, 1, *([0] * 9)]
    for row, count in zip(
        (row for row in rows if row["strategy_id"] == "full_context"), counts, strict=True
    ):
        as_object(as_object(row["tokens"])["prompt"])["value"] = count
    _reaggregate(data)
    prompt = as_object(as_object(_group(data)["tokens"])["prompt"])
    exact = prompt["provider_reported"]
    assert type(exact) is int and exact == 2**53 + 2
    path = tmp_path / "result.json"
    for value in (exact, float(2**53), float(2**53 + 2)):
        prompt["provider_reported"] = value
        _write(path, data)
        assert canonical(load_result(path).to_dict()) == canonical(data)
    prompt["provider_reported"] = 2**53
    _write(path, data)
    with pytest.raises(ResultError):
        load_result(path)
