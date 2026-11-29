import re
from collections import Counter
from pathlib import Path

import pytest

from contextra import load_builtin_dataset, load_result, render_report, run_experiment
from contextra.cli import main
from contextra.jsonio import Json, as_object
from tests.helpers import config, dense_config, rows


def test_semantic_workload_balance_coverage_and_retrieval_difference() -> None:
    dataset = load_builtin_dataset("semantic-v1")
    assert Counter(a.category for a in dataset.annotations) == {
        "paraphrase": 4,
        "exact_identifier": 4,
        "hard_distractor": 4,
        "multi_passage": 4,
        "unanswerable": 4,
    }
    settings = dense_config({"dataset": {"builtin": "semantic-v1"}})
    result = run_experiment(settings)
    observations = rows(result)
    assert len(observations) == 60 and result.run["status"] == "complete"
    selections = {
        (o["question_id"], o["strategy_id"]): as_object(o["trace"]).get("selected")
        for o in observations
    }
    assert any(
        selections[(q.id, "dense_rag")] != selections[(q.id, "lexical_rag")]
        for q in dataset.questions
    )


def test_cli_dataset_override_and_unknown_name(tmp_path: Path) -> None:
    args = ["run", "examples/dense-offline/config.toml", "--output-dir", str(tmp_path)]
    assert main([*args, "--builtin", "reference-v1"]) == 0
    saved = load_result(next(tmp_path.glob("*/result.json"))).to_dict()
    assert as_object(saved["dataset"])["dataset_id"] == "reference-v1"
    assert main(["validate-dataset", "--builtin", "unknown"]) == 2


@pytest.mark.parametrize("dataset", ["reference-v1", "semantic-v1"])
@pytest.mark.parametrize("dense", [False, True])
def test_report_observation_columns_match_workload_and_strategies(
    dataset: str, dense: bool
) -> None:
    raw: dict[str, Json] = {"dataset": {"builtin": dataset}}
    settings = dense_config(raw) if dense else config(raw)
    result = run_experiment(settings)
    report = render_report(result)
    block = report.split("## Per-question observations\n\n")[1].split("\n\n", 1)[0]
    header, separator, *body = [
        [cell.strip() for cell in re.split(r"(?<!\\)\|", line)[1:-1]] for line in block.splitlines()
    ]
    expected = [
        "Question",
        "Strategy",
        "Status",
        "Outcome",
        "Answer",
        "Span coverage",
        "End-to-end ms",
        "Prompt tokens",
        "Completion tokens",
        "Generation cost",
    ]
    if dataset == "semantic-v1":
        expected += ["Document coverage", "Passage coverage", "Category"]
    if dense:
        expected += ["Query embed ms", "Search ms", "Generation ms", "Embed tokens", "Embed cost"]
    assert header == expected
    assert separator == ["---"] * len(expected)
    assert len(body) == len(rows(result))
    assert all(len(row) == len(expected) for row in body)
    if dataset == "semantic-v1":
        q01_full = next(row for row in body if row[:2] == ["q01", "full_context"])
        assert q01_full[10:13] == ["1/1", "1/1", "paraphrase"]
