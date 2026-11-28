from contextra.accounting import cost, measured, missing
from contextra.jsonio import Json, as_array, as_object
from contextra.results import aggregate


def test_mixed_resource_populations_and_evidence_mean() -> None:
    observations: list[dict[str, Json]] = []
    evaluations: list[dict[str, Json]] = []
    prices: dict[str, Json] = {
        "pricing_id": "known",
        "currency": "USD",
        "input_per_million_tokens": 2,
        "output_per_million_tokens": 3,
    }
    for i, status in enumerate(("completed", "failed", "interrupted")):
        tokens: dict[str, Json] = {
            "context": {"value": 4, "origin": "estimated", "scope": "context_size"},
            "prompt": {
                "value": 1_000_000,
                "origin": "provider_reported",
                "scope": "attempted_request",
            },
            "completion": {
                "value": 2_000_000,
                "origin": "provider_reported",
                "scope": "attempted_request",
            }
            if i == 0
            else missing("unavailable", "unknown completion"),
        }
        observations.append(
            {
                "question_id": str(i),
                "strategy_id": "full_context",
                "status": status,
                "request_attempted": True,
                "timings": {
                    "end_to_end_ms": measured(i + 1),
                    "generation_ms": measured(1),
                    "retrieval_ms": missing("not_applicable", "no retrieval"),
                },
                "tokens": tokens,
                "cost": cost(tokens, prices, True, False),
            }
        )
        evaluations.append(
            {
                "question_id": str(i),
                "strategy_id": "full_context",
                "outcome": "correct" if i == 0 else "not_evaluated",
                "reference": {"answerable": True},
                "evidence": {"origin": "calculated", "coverage": float(i)}
                if i < 2
                else missing("not_applicable", "interrupted"),
            }
        )
    group = as_object(aggregate(observations, evaluations)["full_context"])
    evidence = as_object(group["evidence_coverage_mean"])
    assert evidence["value"] == 0.5
    assert evidence["n"] == evidence["denominator"] == 2
    assert evidence["included_observations"] == [["0", "full_context"], ["1", "full_context"]]
    assert evidence["excluded"] == {"interrupted": 1}
    assert as_object(group["latency_ms"])["mean"] == 1
    assert as_object(as_object(group["attempted_execution_ms"])["end_to_end_ms"])["value"] == 6
    money = as_object(group["cost"])
    assert money["value"] == 12
    assert money["completeness"] == "partial"
    assert len(as_array(money["missing_components"])) == 2
    assert as_object(as_object(group["tokens"])["completion"])["unavailable_count"] == 2
    for value in group.values():
        if isinstance(value, dict) and "formula" in value:
            assert {"n", "unit", "included_observations", "excluded", "origin"} <= value.keys()
    for e in evaluations:
        e["evidence"] = missing("not_applicable", "no applicable evidence")
    empty = as_object(
        as_object(aggregate(observations, evaluations)["full_context"])["evidence_coverage_mean"]
    )
    assert empty["n"] == 0 and empty["origin"] == "unavailable"
    assert "value" not in empty
