from pathlib import Path

import pytest

from contextra.config import ExperimentConfig
from contextra.jsonio import as_array, as_object, canonical
from contextra.results import ResultError, deterministic_fingerprint, load_result, write_result
from contextra.runner import run_experiment


def test_projection_excludes_all_execution_timing_and_self(tmp_path: Path) -> None:
    original = run_experiment(ExperimentConfig.from_dict({"dataset": {"builtin": "reference-v1"}}))
    data = original.to_dict()
    expected = deterministic_fingerprint(data)
    as_object(data["run"]).update(
        {
            "run_id": "different",
            "started_at": "later",
            "python_version": "other",
            "platform": "other",
        }
    )
    data["strategy_preparation_ms"] = {"changed": 100}
    data["deterministic_content_sha256"] = "ignored self"
    data["artifacts"] = {"result": "/different/output"}
    for o in as_array(data["observations"]):
        as_object(o)["timings"] = {"changed": 1000}
    for group in as_object(data["aggregates"]).values():
        as_object(group)["latency_ms"] = {"changed": 2000}
        as_object(group)["attempted_execution_ms"] = {"changed": 3000}
    assert deterministic_fingerprint(data) == expected
    path = write_result(original, tmp_path).with_name("result.json")
    assert deterministic_fingerprint(load_result(path).to_dict()) == expected


@pytest.mark.parametrize(
    "section",
    ["dataset", "configuration", "ranking", "context", "answer", "evaluation", "tokens", "cost"],
)
def test_projection_sensitive_to_deterministic_content(section: str) -> None:
    result = run_experiment(ExperimentConfig.from_dict({"dataset": {"builtin": "reference-v1"}}))
    data = result.to_dict()
    before = deterministic_fingerprint(data)
    observation = as_object(as_array(data["observations"])[1])
    if section == "dataset":
        as_object(data["dataset"])["fingerprint"] = "changed"
    elif section == "configuration":
        as_object(data["experiment"])["effective_config"] = {"changed": True}
    elif section == "ranking":
        as_object(observation["trace"])["ranked"] = []
    elif section == "context":
        as_object(observation["delivered_context"])["segments"] = []
    elif section == "answer":
        observation["answer"] = "changed"
    elif section == "evaluation":
        as_object(as_array(data["evaluation"])[1])["outcome"] = "changed"
    else:
        observation[section] = {"changed": 1}
    assert deterministic_fingerprint(data) != before


@pytest.mark.parametrize(
    "change", ["schema", "missing", "count", "hash", "duplicate", "nonfinite", "overflow"]
)
def test_bad_result_rejected(tmp_path: Path, change: str) -> None:
    data = run_experiment(
        ExperimentConfig.from_dict({"dataset": {"builtin": "reference-v1"}})
    ).to_dict()
    if change == "schema":
        data["schema"] = "contextra.result/99"
    elif change == "missing":
        data.pop("provider")
    elif change == "count":
        as_object(as_object(as_object(data["aggregates"])["full_context"])["status_counts"])[
            "value"
        ] = {"total": 999}
    elif change == "hash":
        data["deterministic_content_sha256"] = "wrong"
    text = canonical(data)
    raw: dict[str, str] = {
        "duplicate": '{"schema":1,"schema":2}',
        "nonfinite": '{"n":NaN}',
        "overflow": '{"n":1e999}',
    }
    text = raw.get(change, text)
    path = tmp_path / "bad.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ResultError):
        load_result(path)


@pytest.mark.parametrize(
    "section", ["provider", "dataset", "retention", "experiment", "strategy_preparation_ms"]
)
def test_wrong_section_type_rejected_even_with_recalculated_hash(
    tmp_path: Path, section: str
) -> None:
    data = run_experiment(
        ExperimentConfig.from_dict({"dataset": {"builtin": "reference-v1"}})
    ).to_dict()
    data[section] = "not an object"
    data["deterministic_content_sha256"] = deterministic_fingerprint(data)
    path = tmp_path / "bad.json"
    path.write_text(canonical(data), encoding="utf-8")
    with pytest.raises(ResultError):
        load_result(path)
