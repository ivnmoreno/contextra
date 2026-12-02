import decimal
from fractions import Fraction
from pathlib import Path

import pytest

from contextra.economics_model import (
    AdmittedObservation,
    CostTotalSummary,
    CpsState,
    CpsSummary,
    EmbeddingUsageFact,
    PopulationSummary,
    PreparationFact,
    Subtotal,
    TokenUsageFact,
    build_configured_workload_entry,
    build_observation_entries,
    build_strategy_prep_entries,
    cps_str,
    reduce_cost_summary,
    reduce_cps,
    reduce_population,
)
from contextra.jsonio import EconomicsError
from contextra.pricing import PricingModel, load_pricing
from tests.helpers_economics import (
    INDEPENDENT_EV_VECTORS,
    M13_TIE_VECTORS,
    oracle_cps_half_even_34,
)


def _pricing(
    tmp_path: Path,
    name: str = "p.json",
    *,
    excluded: list[str] | None = None,
    zero: bool = False,
    partial: bool = False,
) -> PricingModel:
    import json

    excl = set(excluded or [])
    rates = {
        "corpus_embeddings": "0" if zero else "0.10",
        "query_embeddings": "0" if zero else "0.10",
        "generation_input": "0" if zero else "2",
        "generation_output": "0" if zero else "6",
    }
    tok = {
        k: {"unit": "per_million_tokens", "state": "known", "rate": v}
        for k, v in rates.items()
        if k not in excl and not (partial and k == "generation_output")
    }
    charges = []
    if "fixed_preparation" not in excl:
        charges.append(
            {
                "charge_id": "prep",
                "category": "fixed_preparation",
                "trigger": "preparation_started",
                "unit": "per_preparation",
                "state": "known",
                "amount": "0" if zero else "0.50",
            }
        )
    if "declared_infrastructure" not in excl:
        charges.append(
            {
                "charge_id": "gen_infra",
                "category": "declared_infrastructure",
                "trigger": "generation_attempted",
                "unit": "per_generation_attempt",
                "state": "known",
                "amount": "0" if zero else "0.10",
            }
        )
    p = tmp_path / name
    p.write_text(
        json.dumps(
            {
                "schema": "contextra.pricing/1",
                "pricing_id": name,
                "version": "1",
                "currency": "USD",
                "basis_kind": "uniform_hypothetical",
                "basis_description": "CPS unit test pricing.",
                "excluded_categories": sorted(excl),
                "excluded_triggers": []
                if "declared_infrastructure" in excl
                else ["query_started", "configured_strategy_workload"],
                "token_rates": tok,
                "fixed_charges": charges,
            }
        ),
        encoding="utf-8",
    )
    return load_pricing(p)


def _dense_summary(
    tmp_path: Path,
    count: int,
    *,
    zero: bool = False,
    partial: bool = False,
    excl: list[str] | None = None,
) -> CostTotalSummary:
    pricing = _pricing(
        tmp_path,
        f"p_{count}_{zero}_{partial}_{len(excl or [])}.json",
        excluded=excl,
        zero=zero,
        partial=partial,
    )
    prep = PreparationFact(
        "dense_rag",
        "true",
        EmbeddingUsageFact(
            "known", 100_000, "estimated", {"estimated": 100_000}, 0, "offline_fixture"
        ),
        uses_dense_embeddings=True,
        corpus_event_truth="true",
    )
    entries = build_strategy_prep_entries(
        prep, pricing, embedding_execution_source="offline_fixture"
    )
    entries.append(build_configured_workload_entry("dense_rag", "true", pricing))
    for i in range(1, count + 1):
        entries.extend(
            build_observation_entries(
                AdmittedObservation(
                    key=(f"q{i}", "dense_rag"),
                    status="completed",
                    effective_route=None,
                    query_started="true",
                    generation_attempted="true",
                    prompt_tokens=TokenUsageFact(
                        "known", 10_000, "provider_reported", "offline_fixture"
                    ),
                    completion_tokens=TokenUsageFact(
                        "known", 2_000, "provider_reported", "offline_fixture"
                    ),
                    query_embedding_tokens=EmbeddingUsageFact(
                        "known", 1_000, "estimated", {"estimated": 1_000}, 0, "offline_fixture"
                    ),
                    legacy_outcome="correct",
                ),
                pricing,
                generation_execution_source="offline_fixture",
                embedding_execution_source="offline_fixture",
            )
        )
    return reduce_cost_summary(entries, pricing)


def test_cps_vectors_ev001_to_ev004_ev011_ev018_ev020_ev032(tmp_path: Path) -> None:
    assert {s.value for s in CpsState} == {"known", "unavailable", "undefined"}

    # EV-001 (0.6421 / 1)
    s1 = _dense_summary(tmp_path, 1)
    c1 = reduce_cps(s1, 1)
    assert isinstance(c1, CpsSummary)
    assert c1.state == "known"
    assert c1.value == INDEPENDENT_EV_VECTORS["EV-001"].cps_value == "0.6421"
    assert c1.numerator_cost == "0.6421"
    assert c1.denominator_successes == 1
    assert c1.zero_successes is False
    assert c1.reason is None
    assert c1.missing_reasons == ()

    # EV-002 (0.7742 / 1), EV-003 (0.7742 / 2), EV-004 (0.7742 / 0), EV-011 (0.6421 / 0)
    s2 = _dense_summary(tmp_path, 2)
    assert reduce_cps(s2, 1).value == INDEPENDENT_EV_VECTORS["EV-002"].cps_value == "0.7742"
    assert reduce_cps(s2, 2).value == INDEPENDENT_EV_VECTORS["EV-003"].cps_value == "0.3871"
    c4 = reduce_cps(s2, 0)
    assert c4.state == "undefined"
    assert c4.value is None
    assert c4.numerator_cost == "0.7742"
    assert c4.denominator_successes == 0
    assert c4.zero_successes is True
    assert c4.reason == "zero_successful_outcomes"

    c11 = reduce_cps(s1, 0)
    assert c11.state == "undefined"
    assert c11.numerator_cost == "0.6421"

    # EV-018 evaluator difference only (same cost summary 0.7742)
    assert reduce_cps(s2, 1).value == "0.7742"
    assert reduce_cps(s2, 2).value == "0.3871"

    # EV-020 zero total / 1 success -> cps value "0"
    s20 = _dense_summary(tmp_path, 1, zero=True)
    c20 = reduce_cps(s20, 1)
    assert c20.state == "known"
    assert c20.value == "0"
    assert c20.numerator_cost == "0"

    # EV-032 1/3 and 2/3 to 34 significant digits
    assert (
        cps_str(1 * 10**24, 3)
        == oracle_cps_half_even_34(Fraction(1, 3), 1)
        == "0.3333333333333333333333333333333333"
    )
    assert (
        cps_str(2 * 10**24, 3)
        == oracle_cps_half_even_34(Fraction(2, 3), 1)
        == "0.6666666666666666666666666666666667"
    )


def test_cps_precedence_ev027_and_unmodeled(tmp_path: Path) -> None:
    # EV-027: incomplete workload cost beats zero successes, retains zero_successes & reasons
    partial_cost = _dense_summary(tmp_path, 1, partial=True)
    c27 = reduce_cps(partial_cost, 0)
    assert c27.state == "unavailable"
    assert c27.value is None
    assert c27.numerator_cost is None
    assert c27.denominator_successes == 0
    assert c27.zero_successes is True
    assert c27.reason == "incomplete_workload_cost"
    assert c27.missing_reasons == partial_cost.missing_reasons and len(c27.missing_reasons) > 0

    all_excluded = _dense_summary(
        tmp_path,
        1,
        excl=[
            "corpus_embeddings",
            "fixed_preparation",
            "query_embeddings",
            "generation_input",
            "generation_output",
            "declared_infrastructure",
        ],
    )
    c_unmod = reduce_cps(all_excluded, 0)
    assert c_unmod.state == "unavailable"
    assert c_unmod.reason == "unmodeled_workload_cost"
    assert c_unmod.zero_successes is True

    # Complete zero from not_applicable with positive successes yields cps "0"
    na_sub = Subtotal(
        state="not_applicable",
        known_subtotal="0",
        complete_total="0",
        currency="USD",
        entry_count=1,
        known_count=0,
        partial_count=0,
        unavailable_count=0,
        not_applicable_count=1,
        unmodeled_count=0,
        missing_reasons=(),
        zero_origin="no_consumption",
        reason="no_applicable_consumption_in_modeled_scope",
    )
    c_na = reduce_cps(na_sub, 2)
    assert c_na.state == "known"
    assert c_na.value == "0"


def test_m13_exact_half_even_midpoint_ties_and_m11_decimal_trap_invariance() -> None:
    for total_frac, denom, expected in M13_TIE_VECTORS:
        total_24 = int((total_frac * 10**24).numerator)
        assert (total_frac * 10**24).denominator == 1
        assert cps_str(total_24, denom) == expected == oracle_cps_half_even_34(total_frac, denom)

    # Whole integers with trailing zeroes stay intact (e.g. "20", 10^33 -> 34 digits, no e+)
    assert cps_str(20 * 10**24, 1) == "20"
    assert "e" not in cps_str(10**33 * 10**24, 1)

    # M-11: hostile ambient Decimal settings must not alter CPS calculation
    for prec in (1, 4, 28):
        for rounding in (decimal.ROUND_DOWN, decimal.ROUND_UP, decimal.ROUND_HALF_UP):
            with decimal.localcontext() as ctx:
                ctx.prec = prec
                ctx.rounding = rounding
                ctx.traps[decimal.Inexact] = True
                ctx.traps[decimal.Rounded] = True
                ctx.traps[decimal.Overflow] = True
                assert cps_str(2 * 10**24, 3) == "0.6666666666666666666666666666666667"
                for total_frac, denom, expected in M13_TIE_VECTORS:
                    assert cps_str(int((total_frac * 10**24).numerator), denom) == expected


def test_population_alignment_and_noncompleted_exclusion() -> None:
    pop_v1 = reduce_population(
        [
            ("completed", "correct"),
            ("completed", "justified_abstention"),
            ("failed", "not_evaluated"),
            ("incompatible", "not_evaluated"),
            ("interrupted", "not_evaluated"),
            ("skipped", "not_evaluated"),
        ],
        "eval-v1",
        no_reached_route=3,
    )
    assert isinstance(pop_v1, PopulationSummary)
    assert pop_v1.configured == 6
    assert pop_v1.completed == 2
    assert pop_v1.successful_count == 2
    assert set(pop_v1.outcome_counts) == {
        "correct",
        "incorrect",
        "justified_abstention",
        "unjustified_abstention",
        "not_evaluated",
    }
    assert pop_v1.to_dict()["no_reached_route"] == 3

    pop_v2 = reduce_population(
        [("completed", "strict_component_match"), ("completed", "incomplete_component_match")],
        "eval-v2",
    )
    assert pop_v2.successful_count == 1
    assert "no_reached_route" not in pop_v2.to_dict()
    assert set(pop_v2.outcome_counts) == {
        "strict_component_match",
        "incomplete_component_match",
        "no_component_match",
        "justified_abstention",
        "unjustified_abstention",
        "non_abstention_on_unanswerable",
        "not_evaluated",
    }

    with pytest.raises(EconomicsError):
        reduce_population([("failed", "correct")], "eval-v1")
    with pytest.raises(EconomicsError):
        reduce_population([("completed", "strict_component_match")], "eval-v1")
    with pytest.raises(EconomicsError):
        reduce_population([("completed", "correct")], "eval-v3")
