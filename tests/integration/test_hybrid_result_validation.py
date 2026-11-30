from dataclasses import replace
from itertools import count
from pathlib import Path

import pytest

from contextra import ResultError, load_builtin_dataset, load_result, render_report, run_experiment
from contextra.accounting import ESTIMATOR, cost, estimate, missing
from contextra.evaluation import answer_evaluation
from contextra.jsonio import Json, as_array, as_object, as_string, canonical
from contextra.providers import GenerationRequest, GenerationResponse, ProviderError
from contextra.results import aggregate_v3, deterministic_fingerprint
from tests.helpers import RecordingProvider, hybrid_config


def write_reaggregated(data: dict[str, Json], path: Path) -> None:
    config = as_object(as_object(data["experiment"])["effective_config"])
    prices = config.get("embedding_pricing")
    data["aggregates"] = aggregate_v3(
        [as_object(o) for o in as_array(data["observations"])],
        [as_object(e) for e in as_array(data["evaluation"])],
        as_object(data["embedding_preparation"]),
        as_object(prices) if prices is not None else None,
        as_object(data["embedding"]).get("fixture") is True,
    )
    data["deterministic_content_sha256"] = deterministic_fingerprint(data)
    path.write_text(canonical(data), encoding="utf-8")


@pytest.mark.parametrize("strategy", ["hybrid", "full_context", "lexical_rag", "dense_rag"])
@pytest.mark.parametrize("answer", ["fabricated response", ""])
def test_v3_rejects_response_without_generation_attempt(
    strategy: str, answer: str, tmp_path: Path
) -> None:
    settings = hybrid_config(
        {
            "strategies": {"enabled": ["full_context", "lexical_rag", "dense_rag", "hybrid"]},
            "embedding": {"kind": "offline"},
            "budget": {"context_window_tokens": 300},
            "hybrid": {"full_context_max_tokens": 300},
        }
    )
    result = run_experiment(settings, output_dir=tmp_path)
    data = load_result(next(tmp_path.glob("*/result.json"))).to_dict()
    assert data == result.to_dict() and data["schema"] == "contextra.result/3"
    row = next(
        as_object(raw)
        for raw in as_array(data["observations"])
        if as_object(raw)["strategy_id"] == strategy and as_object(raw)["status"] == "incompatible"
    )
    tokens = as_object(row["tokens"])
    assert row["request_attempted"] is False and "answer" not in row
    assert as_object(tokens["prompt"])["scope"] == "not_submitted"
    assert as_object(tokens["completion"])["origin"] == "not_applicable"

    row["answer"] = answer
    tokens["completion"] = {
        "value": estimate(answer),
        "origin": "estimated",
        "method": ESTIMATOR,
        "scope": "not_submitted",
    }
    row["cost"] = generation_cost = cost(tokens, None, attempted=False, offline=True)
    if strategy == "dense_rag":
        as_object(generation_cost["excluded"])["embeddings"] = "reported separately from generation"
    path = tmp_path / "forged.json"
    write_reaggregated(data, path)
    with pytest.raises(ResultError):
        load_result(path)


@pytest.mark.parametrize("first_strategy", ["hybrid", "full_context"])
@pytest.mark.parametrize("status", ["failed", "interrupted"])
def test_v3_loads_partial_observation_after_generation_attempt(
    first_strategy: str, status: str, tmp_path: Path
) -> None:
    enabled: list[Json] = (
        ["hybrid", "full_context"] if first_strategy == "hybrid" else ["full_context", "hybrid"]
    )
    settings = hybrid_config({"strategies": {"enabled": enabled}})
    partial_answer = "Partial response"

    def generate(request: GenerationRequest) -> GenerationResponse:
        if status == "interrupted":
            raise KeyboardInterrupt
        raise ProviderError("malformed_response", response_text=partial_answer)

    result = run_experiment(
        settings, provider=RecordingProvider(settings, generate), output_dir=tmp_path
    )
    loaded = load_result(next(tmp_path.glob("*/result.json")))
    assert loaded.to_dict() == result.to_dict()
    row = loaded.observations[0].to_dict()
    assert row["strategy_id"] == first_strategy and row["status"] == status
    assert row["request_attempted"] is True
    completion = as_object(as_object(row["tokens"])["completion"])
    if status == "failed":
        assert row["answer"] == partial_answer
        assert completion["value"] == estimate(partial_answer)
        assert completion["origin"] == "estimated" and completion["scope"] == "attempted_request"
    else:
        assert "answer" not in row
        assert completion["origin"] == "unavailable" and "value" not in completion


@pytest.mark.parametrize(
    "field,value",
    [
        ("outcome", "unjustified_abstention"),
        ("abstained", True),
        ("answer_score", {"value": 2, "origin": "calculated", "rule": "variant-containment"}),
    ],
)
@pytest.mark.parametrize("strategy", ["hybrid", "full_context"])
def test_v3_rejects_forged_evaluation(
    field: str, value: Json, strategy: str, tmp_path: Path
) -> None:
    result = run_experiment(hybrid_config({"strategies": {"enabled": ["full_context", "hybrid"]}}))
    data = result.to_dict()
    evaluation = next(
        as_object(e)
        for e in as_array(data["evaluation"])
        if as_object(e)["strategy_id"] == strategy and as_object(e)["abstained"] is False
    )
    evaluation[field] = value
    path = tmp_path / "forged.json"
    write_reaggregated(data, path)
    with pytest.raises(ResultError):
        load_result(path)


def test_v3_rejects_score_on_an_unevaluated_observation(tmp_path: Path) -> None:
    settings = hybrid_config(
        {"budget": {"context_window_tokens": 300}, "hybrid": {"full_context_max_tokens": 300}}
    )
    data = run_experiment(settings).to_dict()
    evaluation = as_object(as_array(data["evaluation"])[0])
    assert evaluation["outcome"] == "not_evaluated"
    evaluation["answer_score"] = {"value": 1, "origin": "calculated", "rule": "variant-containment"}
    path = tmp_path / "forged.json"
    write_reaggregated(data, path)
    with pytest.raises(ResultError):
        load_result(path)


@pytest.mark.parametrize("retain_text", [False, True])
def test_v3_loads_semantic_hybrid_and_dense_without_source(
    retain_text: bool, tmp_path: Path
) -> None:
    source = tmp_path / "dataset"
    settings = hybrid_config(
        {
            "dataset": {"path": str(source)},
            "strategies": {"enabled": ["full_context", "hybrid", "dense_rag"]},
            "embedding": {"kind": "offline"},
            "output": {"retain_delivered_context": retain_text},
        }
    )
    dataset = load_builtin_dataset("semantic-v1")
    result = run_experiment(settings, dataset=dataset, output_dir=tmp_path)
    assert not source.exists()
    directory = next(tmp_path.glob("*/result.json")).parent
    loaded = load_result(directory / "result.json")
    assert loaded.to_dict() == result.to_dict()
    assert render_report(loaded).encode("utf-8") == (directory / "report.md").read_bytes()
    hybrid = loaded.observations[1].to_dict()
    assert hybrid["strategy_id"] == "hybrid"
    assert ("text" in as_object(hybrid["delivered_context"])) is retain_text


@pytest.mark.parametrize("empty", [False, True])
def test_v3_rejects_a_lexical_trace_without_start(empty: bool, tmp_path: Path) -> None:
    ds = load_builtin_dataset()
    if empty:
        question = replace(ds.questions[0], text="zzzzzzzz")
        ds = replace(ds, questions=(question,), annotations=ds.annotations[:1])
    result = run_experiment(hybrid_config({"hybrid": {"full_context_max_tokens": 1}}), dataset=ds)
    data = result.to_dict()
    observation = as_object(as_array(data["observations"])[0])
    assert bool(as_object(observation["trace"])["ranked"]) is not empty
    as_object(observation["routing"])["lexical_retrieval_started"] = False
    path = tmp_path / "forged.json"
    write_reaggregated(data, path)
    with pytest.raises(ResultError):
        load_result(path)


def test_v3_allows_interruption_after_decision_before_lexical(tmp_path: Path) -> None:
    ticks = count(1)

    def clock() -> int:
        tick = next(ticks)
        if tick == 5:
            raise KeyboardInterrupt
        return tick

    result = run_experiment(
        hybrid_config({"hybrid": {"full_context_max_tokens": 1}}), output_dir=tmp_path, clock=clock
    )
    first = result.observations[0].to_dict()
    routing = as_object(first["routing"])
    assert first["status"] == "interrupted"
    assert routing["route"] == "lexical_rag" and routing["lexical_retrieval_started"] is False
    assert load_result(next(tmp_path.glob("*/result.json"))).to_dict() == result.to_dict()


def test_v3_allows_interruption_before_generation_invocation(tmp_path: Path) -> None:
    ticks = count(1)

    def clock() -> int:
        tick = next(ticks)
        if tick == 6:
            raise KeyboardInterrupt
        return tick

    result = run_experiment(
        hybrid_config({"hybrid": {"full_context_max_tokens": 2048}}),
        output_dir=tmp_path,
        clock=clock,
    )
    first = result.observations[0].to_dict()
    assert first["status"] == "interrupted"
    assert first["request_attempted"] is False
    assert as_object(first["budget_check"])["compatible"] is True
    assert load_result(next(tmp_path.glob("*/result.json"))).to_dict() == result.to_dict()


def test_v3_rejects_nonfinite_routing_duration(tmp_path: Path) -> None:
    data = run_experiment(hybrid_config()).to_dict()
    row = as_object(as_array(data["observations"])[0])
    as_object(as_object(row["timings"])["routing_ms"])["value"] = 1.2345
    path = tmp_path / "forged.json"
    write_reaggregated(data, path)
    valid = path.read_text(encoding="utf-8")
    needle = '"routing_ms":{"origin":"measured","value":1.2345}'
    assert needle in valid
    path.write_text(valid.replace(needle, needle.replace("1.2345", "1e309"), 1), encoding="utf-8")
    with pytest.raises(ResultError):
        load_result(path)


@pytest.mark.parametrize(
    "field",
    [
        "schema",
        "threshold",
        "row_count",
        "order",
        "rank",
        "references",
        "coverage",
        "usage",
        "cost",
        "negative_time",
        "commitment",
        "retention",
        "aggregate",
    ],
)
def test_v3_rejects_rehashed_contradictions(field: str, tmp_path: Path) -> None:
    result = run_experiment(hybrid_config())
    data = result.to_dict()
    observations = as_array(data["observations"])
    lexical = next(
        as_object(o)
        for o in observations
        if as_object(as_object(o)["routing"])["route"] == "lexical_rag"
    )
    if field == "schema":
        data["schema"] = "contextra.result/2"
    elif field == "threshold":
        as_object(lexical["routing"])["full_context_max_tokens"] = 1
    elif field == "row_count":
        observations.pop()
        as_array(data["evaluation"]).pop()
    elif field == "order":
        observations[0], observations[1] = observations[1], observations[0]
    elif field == "rank":
        as_object(as_array(as_object(lexical["trace"])["ranked"])[0])["rank"] = 2
    elif field == "references":
        as_array(as_object(lexical["delivered_context"])["segments"]).clear()
    elif field == "coverage":
        evidence = next(
            as_object(as_object(e)["evidence"])
            for e in as_array(data["evaluation"])
            if as_object(as_object(e)["evidence"]).get("delivered_count") == 1
        )
        evidence.update({"coverage": 2.0, "delivered_count": 2})
    elif field == "usage":
        as_object(as_object(lexical["tokens"])["prompt"])["scope"] = "not_submitted"
    elif field == "cost":
        as_object(as_object(lexical["cost"])["total"]).update({"value": 1, "currency": "USD"})
    elif field == "negative_time":
        as_object(as_object(lexical["timings"])["routing_ms"])["value"] = -1
    elif field == "commitment":
        as_object(data["dataset"])["document_order_sha256"] = "0" * 64
    elif field == "retention":
        as_object(lexical["delivered_context"])["text"] = "unexpected retained text"
    path = tmp_path / "forged.json"
    write_reaggregated(data, path)
    if field == "aggregate":
        group = as_object(as_object(data["aggregates"])["hybrid"])
        routing = as_object(group["routing"])
        as_object(routing["route_counts"])["lexical_rag"] = 999
        data["deterministic_content_sha256"] = deterministic_fingerprint(data)
        path.write_text(canonical(data), encoding="utf-8")
    with pytest.raises(ResultError):
        load_result(path)


@pytest.mark.parametrize(
    "field",
    [
        "reference",
        "skipped_attempt",
        "interrupt_order",
        "negative_prep",
        "missing_elapsed",
        "unbuilt_prompt",
        "full_trace",
        "fatal_order",
    ],
)
def test_v3_rejects_cross_stage_contradictions(field: str, tmp_path: Path) -> None:
    settings = hybrid_config({"strategies": {"enabled": ["full_context", "lexical_rag", "hybrid"]}})

    def fatal(request: GenerationRequest) -> GenerationResponse:
        raise ProviderError("authentication")

    provider = RecordingProvider(settings, fatal if field == "unbuilt_prompt" else None)
    data = run_experiment(settings, provider=provider).to_dict()
    observations = [as_object(o) for o in as_array(data["observations"])]
    evaluations = [as_object(e) for e in as_array(data["evaluation"])]
    full, hybrid = observations[0], observations[2]

    def unevaluate(index: int, status: str) -> None:
        evaluation = evaluations[index]
        evaluation.pop("abstained", None)
        evaluation.pop("answer_score", None)
        evaluation.update(outcome="not_evaluated", reason=f"execution {status}")
        if status in ("skipped", "interrupted"):
            evaluation["evidence"] = missing(
                "not_applicable", "no applicable request with gold evidence"
            )

    if field == "reference":
        evaluation = evaluations[2]
        reference = as_object(evaluation["reference"])
        reference["expected_answers"] = ["a wholly unrelated variant"]
        evaluation.update(
            answer_evaluation(as_string(hybrid["answer"]), True, ("a wholly unrelated variant",))
        )
    elif field == "skipped_attempt":
        full.update(status="skipped", reason="aborted after authentication failure")
        unevaluate(0, "skipped")
        as_object(data["run"])["status"] = "partial"
    elif field == "interrupt_order":
        hybrid.update(status="interrupted", reason="execution interrupted")
        unevaluate(2, "interrupted")
        as_object(data["run"])["status"] = "interrupted"
    elif field == "negative_prep":
        as_object(as_object(data["strategy_preparation_ms"])["lexical_rag"])["value"] = -1
    elif field == "missing_elapsed":
        as_object(hybrid["timings"])["end_to_end_ms"] = missing(
            "unavailable", "fabricated missingness"
        )
    elif field == "unbuilt_prompt":
        assert hybrid["status"] == "skipped"
        tokens = as_object(hybrid["tokens"])
        tokens["prompt"] = {
            "origin": "estimated",
            "value": 123,
            "method": ESTIMATOR,
            "scope": "not_submitted",
        }
        hybrid["cost"] = cost(tokens, None, attempted=False, offline=True)
    elif field == "full_trace":
        as_object(full["trace"]).update(documents_delivered=0, document_order=[])
    else:
        full.update(
            status="failed",
            reason="provider authentication",
            failure_category="authentication",
            failure_stage="generation",
        )
        unevaluate(0, "failed")
        as_object(data["run"])["status"] = "partial"
    path = tmp_path / "forged.json"
    write_reaggregated(data, path)
    with pytest.raises(ResultError):
        load_result(path)


@pytest.mark.parametrize("stop", ["skipped", "interrupted"])
def test_v3_rejects_work_on_pending_pair(stop: str, tmp_path: Path) -> None:
    settings = hybrid_config({"strategies": {"enabled": ["hybrid", "full_context"]}})

    def abort(request: GenerationRequest) -> GenerationResponse:
        if stop == "interrupted":
            raise KeyboardInterrupt
        raise ProviderError("authentication")

    data = run_experiment(settings, provider=RecordingProvider(settings, abort)).to_dict()
    pending = as_object(as_array(data["observations"])[1])
    assert pending["status"] == stop and pending["request_attempted"] is False
    control = run_experiment(settings).observations[1].to_dict()
    control.update(status=stop, reason=pending["reason"])
    as_array(data["observations"])[1] = control
    path = tmp_path / "forged.json"
    write_reaggregated(data, path)
    with pytest.raises(ResultError):
        load_result(path)
