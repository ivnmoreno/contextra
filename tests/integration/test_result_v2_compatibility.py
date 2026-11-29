from dataclasses import replace
from pathlib import Path

import pytest

from contextra import ResultError, load_builtin_dataset, load_result, run_experiment
from contextra.dataset import ExecutionQuestion
from contextra.jsonio import as_array, as_number, as_object, canonical
from contextra.passages import segment
from contextra.results import aggregate_v2, deterministic_fingerprint
from contextra.strategies import ContextResult, LexicalRAG, Segment
from tests.helpers import config, dense_config


@pytest.mark.parametrize("change", ["omit_question", "bad_id", "bad_score", "vectors", "bad_usage"])
def test_bad_v2_result_is_rejected_even_after_rehashing(tmp_path: Path, change: str) -> None:
    data = run_experiment(dense_config()).to_dict()
    observations = [as_object(v) for v in as_array(data["observations"])]
    evaluations = [as_object(v) for v in as_array(data["evaluation"])]
    dense = next(row for row in observations if row["strategy_id"] == "dense_rag")
    if change == "omit_question":
        removed = observations[0]["question_id"]
        observations = [row for row in observations if row["question_id"] != removed]
        evaluations = [row for row in evaluations if row["question_id"] != removed]
    elif change == "bad_id":
        ids = as_array(as_object(data["dataset"])["question_ids"])
        ids.append(ids[0])
    elif change == "bad_score":
        as_object(as_array(as_object(dense["trace"])["ranked"])[0])["score"] = 2
    elif change == "vectors":
        as_object(dense["embedding"])["vectors"] = [[1.0, 0.0]]
    elif change == "bad_usage":
        as_object(as_object(dense["embedding"])["tokens"])["origin"] = "bogus"
    data["observations"] = list(observations)
    data["evaluation"] = list(evaluations)
    data["aggregates"] = aggregate_v2(
        observations, evaluations, as_object(data["embedding_preparation"]), None, True
    )
    data["deterministic_content_sha256"] = deterministic_fingerprint(data)
    target = tmp_path / "bad.json"
    target.write_text(canonical(data))
    with pytest.raises(ResultError):
        load_result(target)


@pytest.mark.parametrize("strategy", ["full_context", "lexical_rag", "dense_rag"])
@pytest.mark.parametrize("metric", ["document_coverage", "passage_coverage"])
def test_rehashed_coverage_cannot_contradict_retained_references(
    tmp_path: Path, strategy: str, metric: str
) -> None:
    data = run_experiment(dense_config({"dataset": {"builtin": "semantic-v1"}})).to_dict()
    observations = [as_object(v) for v in as_array(data["observations"])]
    evaluations = [as_object(v) for v in as_array(data["evaluation"])]
    retained = tmp_path / "original.json"
    retained.write_text(canonical(data))
    load_result(retained)

    evaluation = next(
        row
        for row in evaluations
        if row["strategy_id"] == strategy and "value" in as_object(row[metric])
    )
    coverage = as_object(evaluation[metric])
    count = as_number(coverage["gold_count"])
    delivered = 0 if coverage["delivered_count"] else int(count)
    coverage.update({"delivered_count": delivered, "value": delivered / count})
    data["aggregates"] = aggregate_v2(
        observations, evaluations, as_object(data["embedding_preparation"]), None, True
    )
    data["deterministic_content_sha256"] = deterministic_fingerprint(data)
    target = tmp_path / "altered.json"
    target.write_text(canonical(data))
    with pytest.raises(ResultError):
        load_result(target)


@pytest.mark.parametrize("offsets_retained", [False, True])
def test_interval_only_slice_needs_matching_passage_offsets(
    tmp_path: Path, offsets_retained: bool
) -> None:
    dataset = load_builtin_dataset("semantic-v1")
    passage = segment(dataset.corpus)[0]
    assert dataset.annotations[0].evidence[0].passage_id == passage.passage_id

    class SliceRAG(LexicalRAG):
        def build_context(self, question: ExecutionQuestion) -> ContextResult:
            context = super().build_context(question)
            if offsets_retained and question.id == "q05":
                ref = Segment(
                    passage.document_id,
                    passage.char_start,
                    passage.char_end,
                    passage.sha256,
                    passage.passage_id,
                )
                return replace(context, segments=(ref,))
            # A shifted slice is long enough, but does not cover the actual passage.
            return replace(
                context,
                segments=(
                    Segment(
                        passage.document_id, passage.char_start + 1, passage.char_end + 1, "slice"
                    ),
                ),
            )

    settings = config(
        {
            "dataset": {"builtin": "semantic-v1"},
            "strategies": {"enabled": ["lexical_rag"]},
        }
    )
    data = run_experiment(settings, strategies=[SliceRAG()]).to_dict()
    target = tmp_path / "slice.json"
    target.write_text(canonical(data))
    load_result(target)
    observations = [as_object(v) for v in as_array(data["observations"])]
    evaluations = [as_object(v) for v in as_array(data["evaluation"])]
    assert evaluations[0]["question_id"] == "q01"
    for key in ("passage_coverage", "document_coverage"):
        metric = as_object(evaluations[0][key])
        assert metric["value"] == 0.0
        metric.update({"delivered_count": 1, "value": 1.0})
    data["aggregates"] = aggregate_v2(
        observations, evaluations, as_object(data["embedding_preparation"]), None, False
    )
    data["deterministic_content_sha256"] = deterministic_fingerprint(data)
    target.write_text(canonical(data))
    if offsets_retained:
        with pytest.raises(ResultError):
            load_result(target)
    else:
        # The evidence and slice refer to the same document. The file alone
        # cannot establish whether the unnamed slice contains its gold passage.
        load_result(target)
