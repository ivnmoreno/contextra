from pathlib import Path

import pytest

from contextra import load_dataset, run_experiment
from contextra.jsonio import EvaluationError, as_array, as_object, canonical, loads
from contextra.replay_source import read_replay_source
from contextra.results import deterministic_fingerprint
from tests.helpers import config, dense_config

BASE = Path(__file__).parents[2] / "examples/evaluation-demo"


@pytest.mark.parametrize(
    "case",
    [
        "supported",
        "custom",
        "conflict",
        "malformed",
        "rank",
        "duplicate",
        "cutoff",
        "prefix",
        "offset",
        "hash",
        "missing",
        "full",
        "dense",
    ],
)
def test_saved_contracts(tmp_path: Path, case: str) -> None:
    dataset = load_dataset(BASE / "dataset")
    source = tmp_path / "source.json"
    result = run_experiment(dense_config() if case == "dense" else config(), dataset=dataset)
    data = result.to_dict()
    strategy = {"full": "full_context", "dense": "dense_rag"}.get(case, "lexical_rag")
    descriptions = as_array(as_object(data["experiment"])["strategy_descriptions"])
    desc = next(as_object(d) for d in descriptions if as_object(d)["strategy"] == strategy)
    row = next(
        as_object(r)
        for r in as_array(data["observations"])
        if as_object(r)["strategy_id"] == strategy and as_object(r)["question_id"] == "q01"
    )
    trace = as_object(row["trace"])
    delivery = as_object(row["delivered_context"])
    segments = as_array(delivery["segments"])
    if case in {"custom", "conflict"}:
        desc["scoring"] = "custom-v1"
        if case == "custom":
            for raw in as_array(data["observations"]):
                custom_row = as_object(raw)
                if custom_row["strategy_id"] == strategy:
                    custom_row["trace"] = {"strategy": "lexical_rag", "scoring": "custom-v1"}
    elif case == "malformed":
        del trace["ranked"]
    elif case == "rank":
        as_object(as_array(trace["ranked"])[0])["rank"] = 2
    elif case == "duplicate":
        ranks = as_array(trace["ranked"])
        ranks.append(ranks[0])
        trace["qualifying_count"] = 2
    elif case == "cutoff":
        trace["top_k"] = 8
    elif case == "prefix":
        trace["selected"] = []
    elif case == "offset":
        as_object(segments[0])["char_end"] = 100000
    elif case == "hash":
        as_object(segments[0])["sha256"] = "b" * 64
    elif case == "missing":
        row["trace"] = {"origin": "unavailable", "reason": "not retained"}
    data["deterministic_content_sha256"] = deterministic_fingerprint(data)
    source.write_text(canonical(data))
    if case in {"conflict", "malformed", "rank", "duplicate", "cutoff", "prefix", "offset", "hash"}:
        with pytest.raises(EvaluationError):
            read_replay_source(source, dataset)
        return
    parsed = read_replay_source(source, dataset)
    observed = next(o for o in parsed.observations if o.key == ("q01", strategy))
    if case in {"supported", "dense"}:
        assert observed.ranking is not None
        assert observed.ranking.cutoff == 3 and observed.ranking.selected == ("pier#1",)
    elif case == "custom":
        assert observed.ranking is None and observed.ranking_reason == "unsupported_trace"
        assert observed.delivered_segments is not None
    elif case == "missing":
        assert observed.ranking is None and observed.ranking_reason == "missing_ranking"
    else:
        assert observed.ranking is None and observed.delivered_segments is not None
    if case == "supported":
        empty = next(o for o in parsed.observations if o.key == ("q02", "lexical_rag"))
        assert empty.ranking is not None and empty.ranking.selected == ()


def test_rank_zero_with_original_gold_and_a_completed_empty_trace(tmp_path: Path) -> None:
    from dataclasses import replace

    from contextra import evaluate_result, load_reference_profile
    from contextra.dataset import ExecutionQuestion
    from contextra.reference_profile import DatasetIdentity

    template = load_dataset(BASE / "dataset")
    dataset = replace(template, questions=(ExecutionQuestion("q01", "ZZZ?"), template.questions[1]))
    data = as_object(loads((BASE / "profile.json").read_text()))
    data["dataset"] = DatasetIdentity.from_dataset(dataset).to_dict()
    path = tmp_path / "profile.json"
    path.write_text(canonical(data))
    profile = load_reference_profile(path, dataset=dataset)
    run_experiment(config(), dataset=dataset, output_dir=tmp_path)
    artifact = evaluate_result(
        next(tmp_path.glob("*/result.json")), dataset=dataset, profile=profile, evaluator="eval-v2"
    ).to_dict()
    rows = list(map(as_object, as_array(artifact["rows"])))
    row = next(r for r in rows if (r["question_id"], r["strategy_id"]) == ("q01", "lexical_rag"))
    assert row["ranking"] == {
        "state": "measured",
        "k": 3,
        "returned_count": 0,
        "gold_count": 1,
        "hit_count": 0,
        "first_hit_rank": None,
        "recall": 0,
        "precision_fixed_k": 0,
        "reciprocal_rank": 0,
    }


@pytest.mark.parametrize(("dense", "score"), [(False, 0), (True, 0), (True, -0.5)])
def test_saved_signed_scores_and_rounded_lexical_zero(
    tmp_path: Path,
    dense: bool,
    score: float,
) -> None:
    dataset = load_dataset(BASE / "dataset")
    result = run_experiment(dense_config() if dense else config(), dataset=dataset)
    data = result.to_dict()
    strategy = "dense_rag" if dense else "lexical_rag"
    row = next(
        as_object(r)
        for r in as_array(data["observations"])
        if as_object(r)["strategy_id"] == strategy
    )
    trace = as_object(row["trace"])
    as_object(as_array(trace["ranked"])[0])["score"] = score
    data["deterministic_content_sha256"] = deterministic_fingerprint(data)
    source = tmp_path / "source.json"
    source.write_text(canonical(data))
    observed = read_replay_source(source, dataset).observations
    target = next(o for o in observed if o.key == ("q01", strategy))
    assert target.ranking is not None and target.ranking.selected == ("pier#1",)
