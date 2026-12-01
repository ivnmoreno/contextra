"""Deterministic component, retrieval and evidence measures."""

from collections import Counter
from statistics import mean

from .dataset import normalize
from .evaluation import is_abstention
from .jsonio import Json, as_number, as_object, as_string
from .passages import Passage
from .reference_profile import RequiredComponent
from .replay_source import ReplayObservation, SavedRanking, replay_evidence


def nonnumeric(state: str, reason: str) -> dict[str, Json]:
    return {"state": state, "reason": reason}


def component_measure(
    status: str, answer: str | None, answerable: bool, components: tuple[RequiredComponent, ...]
) -> tuple[dict[str, Json], str]:
    if status != "completed":
        return nonnumeric("not_evaluated", "execution_not_completed"), "not_evaluated"
    assert answer is not None
    if is_abstention(answer):
        outcome = "unjustified_abstention" if answerable else "justified_abstention"
        return nonnumeric("not_applicable", "abstention"), outcome
    if not answerable:
        return nonnumeric("not_applicable", "unanswerable"), "non_abstention_on_unanswerable"
    normalized = f" {normalize(answer)} "
    matches: list[Json] = []
    count = 0
    for component in components:
        matched = any(f" {normalize(variant)} " in normalized for variant in component.variants)
        matches.append({"component_id": component.component_id, "matched": matched})
        count += matched
    strict = count == len(components)
    outcome = (
        "strict_component_match"
        if strict
        else "incomplete_component_match"
        if count
        else "no_component_match"
    )
    return {
        "state": "measured",
        "matches": matches,
        "matched_count": count,
        "required_count": len(components),
        "coverage": count / len(components),
        "strict_match": strict,
    }, outcome


def rank_values(ranking: SavedRanking, gold: set[str]) -> dict[str, Json]:
    selected = ranking.selected
    hits = gold.intersection(selected)
    first = next((i for i, p in enumerate(selected, 1) if p in gold), None)
    return {
        "state": "measured",
        "k": ranking.cutoff,
        "returned_count": len(selected),
        "gold_count": len(gold),
        "hit_count": len(hits),
        "first_hit_rank": first,
        "recall": len(hits) / len(gold),
        "precision_fixed_k": len(hits) / ranking.cutoff,
        "reciprocal_rank": 1 / first if first is not None else 0.0,
    }


def _ranking_measure(obs: ReplayObservation, gold: set[str]) -> dict[str, Json]:
    reason = obs.ranking_reason
    if reason == "full_context":
        return nonnumeric("not_applicable", reason)
    if not obs.annotation.answerable and not gold:
        return nonnumeric("not_applicable", "unanswerable")
    if reason == "no_reached_route":
        return nonnumeric("not_evaluated", reason)
    if not gold:
        return nonnumeric("unavailable", "no_passage_gold")
    if obs.ranking is None:
        return nonnumeric(
            "not_evaluated" if reason == "ranking_not_completed" else "unavailable", reason
        )
    return rank_values(obs.ranking, gold)


_EVIDENCE = {
    "span": ("evidence", "coverage"),
    "document": ("document_coverage", "value"),
    "passage": ("passage_coverage", "value"),
}
_STATUSES = ("completed", "failed", "incompatible", "interrupted", "skipped")
_OUTCOMES = (
    "strict_component_match",
    "incomplete_component_match",
    "no_component_match",
    "justified_abstention",
    "unjustified_abstention",
    "non_abstention_on_unanswerable",
    "not_evaluated",
)


def _evidence_measures(
    obs: ReplayObservation,
    documents: dict[str, str],
    passages: dict[str, Passage],
) -> dict[str, dict[str, Json]]:
    results: dict[str, dict[str, Json]] = {}
    verified = replay_evidence(obs, documents, passages)
    for name, (key, value_key) in _EVIDENCE.items():
        if not obs.request_attempted or obs.status not in {"completed", "failed"}:
            value = nonnumeric("not_applicable", "no_eligible_request")
        elif name != "span" and obs.annotation.category is None:
            value = nonnumeric("not_applicable", "legacy_metric_not_defined")
        elif not obs.annotation.evidence:
            value = nonnumeric("not_applicable", "no_gold_evidence")
        elif verified is None:
            value = nonnumeric("unavailable", "missing_segments")
        else:
            legacy = as_object(verified[key])
            value = {
                "state": "measured",
                "gold_count": legacy["gold_count"],
                "delivered_count": legacy["delivered_count"],
                "value": legacy[value_key],
            }
        results[name] = value
    return results


def _comparison(
    obs: ReplayObservation,
    gold: set[str],
    ranking: dict[str, Json],
    passage_measure: dict[str, Json],
    passages: dict[str, Passage],
) -> dict[str, Json]:
    states = (ranking["state"], passage_measure["state"])
    for state in ("not_applicable", "unavailable", "not_evaluated"):
        if state in states:
            return nonnumeric(state, "comparison_unavailable")
    assert obs.ranking is not None and obs.delivered_segments is not None
    delivered = {
        pid
        for pid in gold
        if any(
            s.document_id == passages[pid].document_id
            and s.char_start <= passages[pid].char_start <= passages[pid].char_end <= s.char_end
            for s in obs.delivered_segments
        )
    }
    returned = gold.intersection(obs.ranking.selected)
    return {
        "state": "measured",
        "gold_count": len(gold),
        "returned_gold_count": len(returned),
        "delivered_gold_count": len(delivered),
        "returned_gold_missing_from_delivery_count": len(returned - delivered),
    }


def retrieval_and_delivery(
    obs: ReplayObservation,
    documents: dict[str, str],
    passages: dict[str, Passage],
) -> dict[str, Json]:
    gold = {e.passage_id for e in obs.annotation.evidence if e.passage_id is not None}
    ranking = _ranking_measure(obs, gold)
    evidence = _evidence_measures(obs, documents, passages)
    return {
        "ranking": ranking,
        "evidence": dict(evidence),
        "delivery_comparison": _comparison(obs, gold, ranking, evidence["passage"], passages),
    }


def _partition(
    measures: list[dict[str, Json]],
) -> tuple[list[dict[str, Json]], list[Json], dict[str, Json]]:
    measured = [m for m in measures if m["state"] == "measured"]
    excluded = Counter(
        (as_string(m["state"]), as_string(m["reason"]))
        for m in measures
        if m["state"] != "measured"
    )
    exclusions: list[Json] = [
        {"state": state, "reason": reason, "count": n}
        for (state, reason), n in sorted(excluded.items())
    ]
    if measured:
        state_obj: dict[str, Json] = {"state": "measured"}
    elif not measures:
        state_obj = nonnumeric("unavailable", "empty_population")
    elif all(state == "not_applicable" for state, _ in excluded):
        state_obj = nonnumeric("not_applicable", "population_not_applicable")
    elif any(state == "unavailable" for state, _ in excluded):
        state_obj = nonnumeric("unavailable", "population_unavailable")
    else:
        state_obj = nonnumeric("not_evaluated", "population_not_evaluated")
    return measured, exclusions, state_obj


def metric_summary(measures: list[dict[str, Json]], key: str) -> dict[str, Json]:
    measured, exclusions, out = _partition(measures)
    out.update(population=len(measures), denominator=len(measured), exclusions=exclusions)
    if measured:
        out["value"] = mean(as_number(m[key]) for m in measured)
    return out


def _ordinary_rate(eligible: list[tuple[bool, bool]]) -> dict[str, Json]:
    rows = [success for included, success in eligible if included]
    n = len(eligible) - len(rows)
    excluded: list[Json] = (
        [{"state": "not_applicable", "reason": "outside_population", "count": n}] if n else []
    )
    out: dict[str, Json] = {
        "population": len(eligible),
        "denominator": len(rows),
        "exclusions": excluded,
    }
    if rows:
        return out | {"state": "measured", "value": sum(rows) / len(rows)}
    return out | nonnumeric("unavailable", "empty_population")


def _ranking_scope(rows: list[dict[str, Json]]) -> dict[str, Json]:
    measures = [as_object(row["ranking"]) for row in rows]
    measured, exclusions, state = _partition(measures)
    cutoffs = sorted({int(as_number(m["k"])) for m in measured})
    entries: list[Json] = []
    for k in cutoffs:
        selection = [
            nonnumeric("not_applicable", "other_cutoff")
            if m["state"] == "measured" and m["k"] != k
            else m
            for m in measures
        ]
        entries.append(
            {
                "k": k,
                "mean_recall": metric_summary(selection, "recall"),
                "mean_precision_fixed_k": metric_summary(selection, "precision_fixed_k"),
                "mrr": metric_summary(selection, "reciprocal_rank"),
            }
        )
    return state | {
        "population": len(rows),
        "eligible_rows": len(measured),
        "exclusions": exclusions,
        "by_cutoff": entries,
    }


def _delivery_summary(rows: list[dict[str, Json]]) -> dict[str, Json]:
    measured, exclusions, out = _partition([as_object(row["delivery_comparison"]) for row in rows])
    out.update(population=len(rows), eligible_rows=len(measured), exclusions=exclusions)
    if measured:
        for key in (
            "gold_count",
            "returned_gold_count",
            "delivered_gold_count",
            "returned_gold_missing_from_delivery_count",
        ):
            out[key] = sum(int(as_number(m[key])) for m in measured)
    return out


def _view(
    strategy: str,
    route: str | None,
    rows: list[dict[str, Json]],
    answerable: set[str],
) -> dict[str, Json]:
    completed = [row["status"] == "completed" for row in rows]
    eligible = [
        done and as_string(row["question_id"]) in answerable
        for done, row in zip(completed, rows, strict=True)
    ]
    strict = [row["outcome"] == "strict_component_match" for row in rows]
    success = [
        yes or row["outcome"] == "justified_abstention"
        for yes, row in zip(strict, rows, strict=True)
    ]
    status_counts = Counter(as_string(row["status"]) for row in rows)
    outcome_counts = Counter(as_string(row["outcome"]) for row in rows)
    population: dict[str, Json] = {
        "configured": len(rows),
        "completed": sum(completed),
        "completed_answerable": sum(eligible),
        "status_counts": {name: status_counts[name] for name in _STATUSES},
        "outcome_counts": {name: outcome_counts[name] for name in _OUTCOMES},
    }
    if strategy == "hybrid" and route is None:
        population["no_reached_route"] = sum(row["effective_route"] is None for row in rows)
    return {
        "strategy_id": strategy,
        "effective_route": route,
        "population": population,
        "rates": {
            "completion_rate": _ordinary_rate([(True, x) for x in completed]),
            "completed_outcome_rate": _ordinary_rate(list(zip(completed, success, strict=True))),
            "configured_outcome_success": _ordinary_rate([(True, x) for x in success]),
            "completed_answerable_success": _ordinary_rate(
                list(zip(eligible, strict, strict=True))
            ),
            "mean_component_coverage": metric_summary(
                [as_object(r["component"]) for r in rows], "coverage"
            ),
        },
        "ranking": _ranking_scope(rows),
        "evidence": {
            key: metric_summary([as_object(as_object(r["evidence"])[key]) for r in rows], "value")
            for key in _EVIDENCE
        },
        "delivery_comparison": _delivery_summary(rows),
    }


def summarize(
    rows: list[dict[str, Json]],
    strategies: tuple[str, ...],
    answerable: set[str],
) -> list[Json]:
    views: list[Json] = []
    for strategy in strategies:
        selected = [r for r in rows if r["strategy_id"] == strategy]
        views.append(_view(strategy, None, selected, answerable))
        if strategy == "hybrid":
            for route in ("full_context", "lexical_rag"):
                reached = [r for r in selected if r["effective_route"] == route]
                if reached:
                    views.append(_view(strategy, route, reached, answerable))
    return views
