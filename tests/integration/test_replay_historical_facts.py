from pathlib import Path

import pytest

from contextra import (
    evaluate_result,
    load_builtin_dataset,
    load_dataset,
    load_result,
    run_experiment,
)
from contextra.jsonio import EvaluationError, Json, as_array, as_object, canonical
from contextra.providers import GenerationRequest, GenerationResponse, ProviderError
from contextra.reference_profile import load_reference_profile
from contextra.replay_source import read_replay_source
from contextra.results import aggregate, aggregate_v2, deterministic_fingerprint
from tests.helpers import RecordingProvider, config

ROOT = Path(__file__).parents[2]
PIN = ROOT / "tests/fixtures/results/m1-offline-v1.json"
DEMO = ROOT / "examples/evaluation-demo"


def save_legacy(data: dict[str, Json], path: Path) -> None:
    observations = list(map(as_object, as_array(data["observations"])))
    evaluations = list(map(as_object, as_array(data["evaluation"])))
    if data["schema"] == "contextra.result/1":
        data["aggregates"] = aggregate(observations, evaluations)
    else:
        data["aggregates"] = aggregate_v2(
            observations, evaluations, as_object(data["embedding_preparation"]), None, False
        )
    data["deterministic_content_sha256"] = deterministic_fingerprint(data)
    path.write_text(canonical(data))
    # A fixture rejected by the ordinary reader would fail to exercise replay admission.
    assert load_result(path).to_dict() == data


@pytest.mark.parametrize(
    ("case", "accept"),
    [
        ("original", True),
        ("wrong-calculated", False),
        ("wrong-unavailable", False),
        ("numeric-not-applicable", False),
        ("hidden-unavailable", False),
        ("hidden-not-applicable", False),
        ("bad-counts", False),
        ("bool-count", False),
        ("missing-delivery-unavailable", True),
        ("missing-delivery-original", True),
        ("original-inapplicable", True),
        ("inapplicable-masked", False),
    ],
)
def test_admission_checks_saved_evidence(tmp_path: Path, case: str, accept: bool) -> None:
    data = load_result(PIN).to_dict()
    evaluations = list(map(as_object, as_array(data["evaluation"])))
    observations = list(map(as_object, as_array(data["observations"])))
    i = (
        next(i for i, e in enumerate(evaluations) if e["question_id"] == "q-011")
        if (case in {"original-inapplicable", "inapplicable-masked"})
        else 0
    )
    evaluation = evaluations[i]
    evidence = as_object(evaluation["evidence"])
    assert evidence["origin"] == ("not_applicable" if i else "calculated")
    if case in {"wrong-calculated", "wrong-unavailable", "numeric-not-applicable"}:
        evidence.update(coverage=0.0, delivered_count=0)
        if case != "wrong-calculated":
            evidence["origin"] = "unavailable" if case == "wrong-unavailable" else "not_applicable"
    if case in {
        "hidden-unavailable",
        "hidden-not-applicable",
        "missing-delivery-unavailable",
        "inapplicable-masked",
    }:
        origin = "not_applicable" if case == "hidden-not-applicable" else "unavailable"
        evaluation["evidence"] = {"origin": origin, "reason": "coverage was not retained"}
    if case == "bad-counts":
        evidence.update(gold_count=2, delivered_count=2)
    if case == "bool-count":
        evidence["delivered_count"] = True
    if case.startswith("missing-delivery"):
        observations[0]["delivered_context"] = {}
    local = tmp_path / "source.json"
    save_legacy(data, local)
    dataset = load_builtin_dataset()
    if not accept:
        with pytest.raises(EvaluationError):
            read_replay_source(local, dataset)
        return
    profile = load_reference_profile(DEMO / "reference-v1-profile.json", dataset=dataset)
    artifact = evaluate_result(local, dataset=dataset, profile=profile, evaluator="eval-v2")
    row = as_object(as_array(artifact.to_dict()["rows"])[i])
    span = as_object(as_object(row["evidence"])["span"])
    if case.startswith("missing-delivery"):
        assert span["state"] == "unavailable"
    elif case == "original":
        assert span["state"] == "measured" and span["value"] == 1
    else:
        assert span["state"] == "not_applicable"


@pytest.mark.parametrize(
    ("status", "claim"),
    [
        ("failed", "score"),
        ("failed", "flag"),
        ("failed", "original"),
        ("interrupted", "score"),
        ("interrupted", "flag"),
        ("interrupted", "original"),
        ("skipped", "score"),
        ("skipped", "flag"),
        ("skipped", "original"),
    ],
)
def test_legacy_noncompleted_answer_evaluation(tmp_path: Path, status: str, claim: str) -> None:
    dataset = load_dataset(DEMO / "dataset")
    settings = config()

    def generate(_request: GenerationRequest) -> GenerationResponse:
        if status == "interrupted":
            raise KeyboardInterrupt
        raise ProviderError(
            "authentication" if status == "skipped" else "timeout", response_text="retained text"
        )

    data = run_experiment(
        settings, dataset=dataset, provider=RecordingProvider(settings, generate)
    ).to_dict()
    observations = list(map(as_object, as_array(data["observations"])))
    target = next(o for o in observations if o["status"] == status)
    if status == "interrupted":
        assert target["request_attempted"] is True
        target["answer"] = "retained interrupted response"
    pair = target["question_id"], target["strategy_id"]
    evaluation = next(
        e
        for e in map(as_object, as_array(data["evaluation"]))
        if (e["question_id"], e["strategy_id"]) == pair
    )
    assert evaluation["outcome"] == "not_evaluated"
    if claim == "score":
        evaluation["answer_score"] = {
            "origin": "calculated",
            "rule": "variant-containment",
            "value": 1,
        }
    elif claim == "flag":
        evaluation["abstained"] = True
    local = tmp_path / "source.json"
    save_legacy(data, local)
    if claim != "original":
        with pytest.raises(EvaluationError):
            read_replay_source(local, dataset)
    else:
        seen = next(o for o in read_replay_source(local, dataset).observations if o.key == pair)
        assert seen.status == status and seen.legacy_outcome == "not_evaluated"
        assert (seen.answer is not None) == (status != "skipped")


@pytest.mark.parametrize(
    ("change", "accept"),
    [
        ({"estimated_prompt_tokens": 7935}, True),
        ({"estimated_prompt_tokens": 7936}, True),
        ({"estimated_prompt_tokens": 7937}, False),
        ({"estimated_prompt_tokens": 10_000_000}, False),
        ({"compatible": False}, False),
        ({"context_window_tokens": 8193}, False),
        ({"max_output_tokens": 255}, False),
        ({"estimated_prompt_tokens": -1}, False),
        ({"estimated_prompt_tokens": True}, False),
        ({"estimated_prompt_tokens": 1375.0}, False),
        ({"estimated_prompt_tokens": "1375"}, False),
        ({"estimated_prompt_tokens": 7937, "compatible": False}, False),
        ({"origin": "not_applicable"}, False),
    ],
)
def test_legacy_context_budget_admission(
    tmp_path: Path, change: dict[str, Json], accept: bool
) -> None:
    data = load_result(PIN).to_dict()
    observation = as_object(as_array(data["observations"])[0])
    budget = as_object(observation["budget_check"])
    assert budget["context_window_tokens"] == 8192 and budget["max_output_tokens"] == 256
    assert observation["request_attempted"] is True
    budget.update(change)
    local = tmp_path / "source.json"
    save_legacy(data, local)
    if accept:
        assert read_replay_source(local, load_builtin_dataset()).observations[0].request_attempted
    else:
        with pytest.raises(EvaluationError):
            read_replay_source(local, load_builtin_dataset())


def test_v2_budget_incompatibility_keeps_verified_retrieval(tmp_path: Path) -> None:
    dataset = load_dataset(DEMO / "dataset")
    settings = config({"budget": {"context_window_tokens": 257}})
    local = tmp_path / "source.json"
    data = run_experiment(settings, dataset=dataset).to_dict()
    save_legacy(data, local)
    profile = load_reference_profile(DEMO / "profile.json", dataset=dataset)
    artifact = evaluate_result(local, dataset=dataset, profile=profile, evaluator="eval-v2")
    ranked = next(
        row
        for row in map(as_object, as_array(artifact.to_dict()["rows"]))
        if row["strategy_id"] == "lexical_rag" and row["question_id"] == "q01"
    )
    assert ranked["status"] == "incompatible" and ranked["request_attempted"] is False
    assert as_object(ranked["ranking"])["precision_fixed_k"] == 1 / 3
    assert as_object(as_object(ranked["evidence"])["passage"])["state"] == "not_applicable"

    row = next(
        o
        for o in map(as_object, as_array(data["observations"]))
        if o["strategy_id"] == "lexical_rag" and o["question_id"] == "q01"
    )
    as_object(row["budget_check"]).update(estimated_prompt_tokens=1)
    save_legacy(data, local)
    with pytest.raises(EvaluationError):
        read_replay_source(local, dataset)


@pytest.mark.parametrize("record", ["absent", "unavailable", "contradictory"])
def test_interrupted_before_budget_preserves_unavailable_facts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record: str
) -> None:
    def interrupt(*_args: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr("contextra.strategies.LexicalRAG.build_context", interrupt)
    dataset = load_dataset(DEMO / "dataset")
    settings = config({"strategies": {"enabled": ["lexical_rag"]}})
    data = run_experiment(settings, dataset=dataset).to_dict()
    row = as_object(as_array(data["observations"])[0])
    assert row["status"] == "interrupted" and row["request_attempted"] is False
    if record == "absent":
        del row["budget_check"]
    elif record == "unavailable":
        row["budget_check"] = {"origin": "unavailable", "reason": "interrupted before estimation"}
    else:
        row["budget_check"] = {
            "origin": "estimated",
            "method": "utf8-bytes-div4-v1",
            "estimated_prompt_tokens": 1,
            "context_window_tokens": 8192,
            "max_output_tokens": 256,
            "compatible": True,
        }
    local = tmp_path / "source.json"
    save_legacy(data, local)
    if record == "contradictory":
        with pytest.raises(EvaluationError):
            read_replay_source(local, dataset)
    else:
        observed = read_replay_source(local, dataset).observations[0]
        assert observed.ranking is None and observed.ranking_reason == "ranking_not_completed"
