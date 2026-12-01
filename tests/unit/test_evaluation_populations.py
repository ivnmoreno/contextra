from importlib import import_module

from contextra.jsonio import Json


def test_reducer_distinguishes_states_and_exclusions() -> None:
    reduce = import_module("contextra.expanded_metrics").metric_summary
    full: dict[str, Json] = {"state": "not_applicable", "reason": "full_context"}
    unavailable: dict[str, Json] = {"state": "unavailable", "reason": "missing_ranking"}
    unfinished: dict[str, Json] = {"state": "not_evaluated", "reason": "ranking_not_completed"}
    assert reduce([], "value") == {
        "state": "unavailable",
        "population": 0,
        "denominator": 0,
        "exclusions": [],
        "reason": "empty_population",
    }
    assert reduce([full], "value") == {
        "state": "not_applicable",
        "population": 1,
        "denominator": 0,
        "exclusions": [full | {"count": 1}],
        "reason": "population_not_applicable",
    }
    assert reduce([full, unavailable, unfinished], "value")["state"] == "unavailable"
    assert reduce([full, unfinished], "value")["state"] == "not_evaluated"
    assert reduce([full, {"state": "measured", "value": 0}], "value") == {
        "state": "measured",
        "population": 2,
        "denominator": 1,
        "exclusions": [full | {"count": 1}],
        "value": 0,
    }


def test_known_rates_and_cutoff_specific_exclusions() -> None:
    from contextra.expanded_metrics import summarize
    from contextra.jsonio import as_array, as_object

    rows: list[dict[str, Json]] = []
    statuses = ("completed", "completed", "completed", "failed", "incompatible")
    outcomes = (
        "strict_component_match",
        "strict_component_match",
        "no_component_match",
        "not_evaluated",
        "not_evaluated",
    )
    unavailable: dict[str, Json] = {"state": "unavailable", "reason": "missing_ranking"}
    for i, (status, outcome) in enumerate(zip(statuses, outcomes, strict=True)):
        k, recall, precision, reciprocal = (
            (3, 1, 2 / 3, 0.5),
            (3, 0.5, 1 / 3, 1),
            (3, 0, 0, 0),
            (1, 0, 0, 0),
            (1, 0, 0, 0),
        )[i]
        ranking: dict[str, Json] = (
            {
                "state": "measured",
                "k": k,
                "recall": recall,
                "precision_fixed_k": precision,
                "reciprocal_rank": reciprocal,
            }
            if i < 4
            else dict(unavailable)
        )
        rows.append(
            {
                "question_id": f"q{i}",
                "strategy_id": "lexical_rag",
                "status": status,
                "outcome": outcome,
                "component": (
                    {"state": "measured", "coverage": (1, 1, 0)[i]}
                    if i < 3
                    else {"state": "not_evaluated", "reason": "execution_not_completed"}
                ),
                "ranking": ranking,
                "evidence": {k: unavailable for k in ("span", "document", "passage")},
                "delivery_comparison": unavailable,
            }
        )
    view = as_object(summarize(rows, ("lexical_rag",), {f"q{i}" for i in range(5)})[0])
    rates = as_object(view["rates"])
    expectations = {
        "completion_rate": (3 / 5, 5),
        "completed_outcome_rate": (2 / 3, 3),
        "configured_outcome_success": (2 / 5, 5),
        "completed_answerable_success": (2 / 3, 3),
        "mean_component_coverage": (2 / 3, 3),
    }
    for key, (value, n) in expectations.items():
        metric = as_object(rates[key])
        assert (metric["value"], metric["denominator"], metric["population"]) == (value, n, 5)
    k3 = as_object(as_array(as_object(view["ranking"])["by_cutoff"])[1])
    for key, result in {"mean_recall": 0.5, "mean_precision_fixed_k": 1 / 3, "mrr": 0.5}.items():
        metric = as_object(k3[key])
        assert (metric["value"], metric["denominator"]) == (result, 3)
        assert metric["exclusions"] == [
            {"state": "not_applicable", "reason": "other_cutoff", "count": 1},
            {"state": "unavailable", "reason": "missing_ranking", "count": 1},
        ]
