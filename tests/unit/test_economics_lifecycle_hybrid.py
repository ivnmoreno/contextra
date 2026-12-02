import json
from fractions import Fraction
from pathlib import Path

import pytest

from contextra.economics_model import (
    MAX_TOKEN_QUANTITY,
    AdmittedObservation,
    EmbeddingUsageFact,
    HybridReconciliation,
    PreparationFact,
    RouteEconomicSummary,
    StrategyEconomicSummary,
    TokenUsageFact,
    build_configured_workload_entry,
    build_observation_entries,
    build_strategy_prep_entries,
    derive_generation_attempted_truth,
    derive_preparation_truth,
    derive_query_started_truth,
    reduce_cost_summary,
    reduce_cps,
    reduce_hybrid_strategy,
)
from contextra.jsonio import EconomicsError
from contextra.pricing import PricingModel, load_pricing
from tests.helpers_economics import INDEPENDENT_EV_VECTORS, fraction_to_canonical_decimal


def _pricing(
    tmp_path: Path,
    name: str,
    *,
    excluded_categories: list[str] | None = None,
    excluded_triggers: list[str] | None = None,
    token_rates: dict[str, str] | None = None,
    prep_amount: str | None = "0.50",
    query_start_amount: str | None = None,
    gen_attempt_amount: str | None = None,
    workload_amount: str | None = None,
) -> PricingModel:
    excl_cats = set(excluded_categories or [])
    excl_trigs = set(excluded_triggers or [])
    tok = {
        k: {"unit": "per_million_tokens", "state": "known", "rate": v}
        for k, v in (token_rates or {}).items()
        if k not in excl_cats
    }
    charges = []
    specs = [
        ("prep", "fixed_preparation", "preparation_started", "per_preparation", prep_amount),
        (
            "qstart",
            "declared_infrastructure",
            "query_started",
            "per_query_start",
            query_start_amount,
        ),
        (
            "genatt",
            "declared_infrastructure",
            "generation_attempted",
            "per_generation_attempt",
            gen_attempt_amount,
        ),
        (
            "wrk",
            "declared_infrastructure",
            "configured_strategy_workload",
            "per_configured_strategy",
            workload_amount,
        ),
    ]
    for cid, cat, trig, unit, amt in specs:
        if amt is not None and cat not in excl_cats and trig not in excl_trigs:
            charges.append(
                {
                    "charge_id": cid,
                    "category": cat,
                    "trigger": trig,
                    "unit": unit,
                    "state": "known",
                    "amount": amt,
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
                "basis_description": "Lifecycle & Hybrid pure-domain test pricing.",
                "excluded_categories": sorted(excl_cats),
                "excluded_triggers": sorted(excl_trigs),
                "token_rates": tok,
                "fixed_charges": charges,
            }
        ),
        encoding="utf-8",
    )
    return load_pricing(p)


def test_schema_specific_preparation_truth_table_and_contradictions() -> None:
    # Full Context never prepares independently even if earlier prep stop makes timing "unavailable"
    assert (
        derive_preparation_truth(
            strategy_id="full_context",
            schema="contextra.result/3",
            prep_duration_present=False,
            prep_duration_origin="unavailable",
            has_query_loop_entry=False,
            has_later_prep_entry=False,
            has_earlier_prep_stop=True,
        )
        == "false"
    )
    with pytest.raises(EconomicsError):
        derive_preparation_truth(
            strategy_id="full_context",
            schema="contextra.result/2",
            prep_duration_present=True,
            prep_duration_origin="measured",
            has_query_loop_entry=True,
            has_later_prep_entry=False,
            has_earlier_prep_stop=False,
        )

    # Lexical: query entry/later prep => true; earlier stop => false; else unknown
    assert (
        derive_preparation_truth(
            strategy_id="lexical_rag",
            schema="contextra.result/1",
            prep_duration_present=True,
            prep_duration_origin="measured",
            has_query_loop_entry=True,
            has_later_prep_entry=False,
            has_earlier_prep_stop=False,
        )
        == "true"
    )
    assert (
        derive_preparation_truth(
            strategy_id="lexical_rag",
            schema="contextra.result/3",
            prep_duration_present=False,
            prep_duration_origin="unavailable",
            has_query_loop_entry=False,
            has_later_prep_entry=False,
            has_earlier_prep_stop=True,
        )
        == "false"
    )
    assert (
        derive_preparation_truth(
            strategy_id="lexical_rag",
            schema="contextra.result/1",
            prep_duration_present=True,
            prep_duration_origin="measured",
            has_query_loop_entry=False,
            has_later_prep_entry=False,
            has_earlier_prep_stop=False,
        )
        == "unknown"
    )

    # Dense: skipped alone ambiguous -> unknown; earlier Hybrid stop -> false
    assert (
        derive_preparation_truth(
            strategy_id="dense_rag",
            schema="contextra.result/2",
            prep_duration_present=True,
            prep_duration_origin="measured",
            has_query_loop_entry=False,
            has_later_prep_entry=False,
            has_earlier_prep_stop=False,
            dense_prep_status="skipped",
            dense_attempted=False,
        )
        == "unknown"
    )
    assert (
        derive_preparation_truth(
            strategy_id="dense_rag",
            schema="contextra.result/3",
            prep_duration_present=False,
            prep_duration_origin="unavailable",
            has_query_loop_entry=False,
            has_later_prep_entry=False,
            has_earlier_prep_stop=True,
            dense_prep_status="skipped",
            dense_attempted=False,
        )
        == "false"
    )
    assert (
        derive_preparation_truth(
            strategy_id="dense_rag",
            schema="contextra.result/2",
            prep_duration_present=True,
            prep_duration_origin="measured",
            has_query_loop_entry=False,
            has_later_prep_entry=False,
            has_earlier_prep_stop=False,
            dense_prep_status="failed",
            dense_attempted=True,
        )
        == "true"
    )
    # Contradiction: earlier stop AND attempted/completed prep
    with pytest.raises(EconomicsError):
        derive_preparation_truth(
            strategy_id="dense_rag",
            schema="contextra.result/3",
            prep_duration_present=True,
            prep_duration_origin="measured",
            has_query_loop_entry=False,
            has_later_prep_entry=False,
            has_earlier_prep_stop=True,
            dense_prep_status="completed",
            dense_attempted=True,
        )

    # Hybrid /3
    assert (
        derive_preparation_truth(
            strategy_id="hybrid",
            schema="contextra.result/3",
            prep_duration_present=True,
            prep_duration_origin="measured",
            has_query_loop_entry=False,
            has_later_prep_entry=False,
            has_earlier_prep_stop=False,
            hybrid_prep_status="interrupted",
        )
        == "true"
    )
    assert (
        derive_preparation_truth(
            strategy_id="hybrid",
            schema="contextra.result/3",
            prep_duration_present=False,
            prep_duration_origin="unavailable",
            has_query_loop_entry=False,
            has_later_prep_entry=False,
            has_earlier_prep_stop=True,
            hybrid_prep_status="skipped",
        )
        == "false"
    )
    # Unsupported strategy / schema
    with pytest.raises(EconomicsError):
        derive_preparation_truth(
            strategy_id="dense_rag",
            schema="contextra.result/1",
            prep_duration_present=False,
            prep_duration_origin="unavailable",
            has_query_loop_entry=False,
            has_later_prep_entry=False,
            has_earlier_prep_stop=False,
        )


def test_query_started_and_generation_attempted_truth_tables() -> None:
    # EV-025 + schema-specific rules: timing alone never implies query_started = true
    assert (
        derive_query_started_truth(
            schema="contextra.result/2",
            strategy_id="full_context",
            status="interrupted",
            request_attempted=False,
            has_finalized_budget=False,
            has_built_context_or_trace=False,
        )
        == "unknown"
    )
    assert (
        derive_query_started_truth(
            schema="contextra.result/2",
            strategy_id="dense_rag",
            status="failed",
            request_attempted=False,
            failure_stage="corpus_embedding",
            has_finalized_budget=False,
            has_built_context_or_trace=False,
        )
        == "false"
    )
    assert (
        derive_query_started_truth(
            schema="contextra.result/3",
            strategy_id="hybrid",
            status="interrupted",
            request_attempted=False,
            has_finalized_budget=False,
            has_built_context_or_trace=False,
            hybrid_routing_state="not_reached",
        )
        == "false"
    )
    assert (
        derive_query_started_truth(
            schema="contextra.result/3",
            strategy_id="hybrid",
            status="interrupted",
            request_attempted=False,
            has_finalized_budget=False,
            has_built_context_or_trace=False,
            hybrid_routing_state="interrupted",
        )
        == "true"
    )
    assert (
        derive_query_started_truth(
            schema="contextra.result/3",
            strategy_id="lexical_rag",
            status="interrupted",
            request_attempted=False,
            has_finalized_budget=False,
            has_built_context_or_trace=False,
            strictly_after_first_v3_interrupt=True,
        )
        == "false"
    )
    assert (
        derive_query_started_truth(
            schema="contextra.result/2",
            strategy_id="full_context",
            status="incompatible",
            request_attempted=False,
            has_finalized_budget=True,
            has_built_context_or_trace=True,
        )
        == "true"
    )

    # Pure-domain tri-state generation_attempted
    assert derive_generation_attempted_truth(True) == "true"
    assert derive_generation_attempted_truth(False) == "false"
    assert derive_generation_attempted_truth(None) == "unknown"


def test_ev010_ev012_ev013_ev014_ev024_ev025_ev029_ev030_and_m09(tmp_path: Path) -> None:
    # EV-010: incompatible Dense row excludes unsent 10,000 prompt estimate => 0.5101
    p_common = _pricing(
        tmp_path,
        "common.json",
        token_rates={
            "corpus_embeddings": "0.10",
            "query_embeddings": "0.10",
            "generation_input": "2",
            "generation_output": "6",
        },
        prep_amount="0.50",
        gen_attempt_amount="0.10",
        excluded_triggers=["query_started", "configured_strategy_workload"],
    )
    prep_dense = PreparationFact(
        "dense_rag",
        "true",
        EmbeddingUsageFact(
            "known", 100_000, "estimated", {"estimated": 100_000}, 0, "offline_fixture"
        ),
        uses_dense_embeddings=True,
        corpus_event_truth="true",
    )
    obs_ev10 = AdmittedObservation(
        key=("q1", "dense_rag"),
        status="incompatible",
        effective_route=None,
        query_started="true",
        generation_attempted="false",
        prompt_tokens=TokenUsageFact("not_applicable", None, None, "offline_fixture"),
        completion_tokens=TokenUsageFact("not_applicable", None, None, "offline_fixture"),
        query_embedding_tokens=EmbeddingUsageFact(
            "known", 1_000, "estimated", {"estimated": 1_000}, 0, "offline_fixture"
        ),
        legacy_outcome="not_evaluated",
        uses_dense_embeddings=True,
        query_embedding_event_truth="true",
    )
    e10 = (
        build_strategy_prep_entries(
            prep_dense, p_common, embedding_execution_source="offline_fixture"
        )
        + [build_configured_workload_entry("dense_rag", "true", p_common)]
        + build_observation_entries(
            obs_ev10,
            p_common,
            generation_execution_source="offline_fixture",
            embedding_execution_source="offline_fixture",
        )
    )
    s10 = reduce_cost_summary(e10, p_common)
    assert s10.complete_total == INDEPENDENT_EV_VECTORS["EV-010"].complete_total == "0.5101"

    # EV-012: prep performed ("0.51"), zero queries -> "0.51", CPS undefined
    e12 = build_strategy_prep_entries(
        prep_dense, p_common, embedding_execution_source="offline_fixture"
    ) + [build_configured_workload_entry("dense_rag", "true", p_common)]
    s12 = reduce_cost_summary(e12, p_common)
    assert s12.complete_total == "0.51"
    assert reduce_cps(s12, 0).state == "undefined"

    # EV-013: proven prep false -> not_applicable / "0" / no_consumption; ambiguous -> unknown
    prep_na = PreparationFact(
        "dense_rag",
        "false",
        EmbeddingUsageFact("not_applicable", None, None, None, 0, "offline_fixture"),
        uses_dense_embeddings=True,
        corpus_event_truth="false",
    )
    s13_na = reduce_cost_summary(
        build_strategy_prep_entries(prep_na, p_common, embedding_execution_source="offline_fixture")
        + [build_configured_workload_entry("dense_rag", "true", p_common)],
        p_common,
    )
    assert s13_na.state == "not_applicable"
    assert s13_na.complete_total == "0"
    assert s13_na.zero_origin == "no_consumption"

    prep_ambig = PreparationFact(
        "dense_rag",
        "unknown",
        EmbeddingUsageFact("not_applicable", None, None, None, 0, "offline_fixture"),
        uses_dense_embeddings=True,
        corpus_event_truth="false",
    )
    s13_ambig = reduce_cost_summary(
        build_strategy_prep_entries(
            prep_ambig, p_common, embedding_execution_source="offline_fixture"
        ),
        p_common,
    )
    assert s13_ambig.state == "unavailable"
    assert s13_ambig.complete_total is None

    # EV-014 & EV-024 + M-09 fact loss monotonicity
    prep_20k = PreparationFact(
        "dense_rag",
        "true",
        EmbeddingUsageFact(
            "known", 20_000, "estimated", {"estimated": 20_000}, 0, "offline_fixture"
        ),
        uses_dense_embeddings=True,
        corpus_event_truth="true",
    )
    prep_20k_partial = PreparationFact(
        "dense_rag",
        "true",
        EmbeddingUsageFact(
            "partial", 20_000, "estimated", {"estimated": 20_000}, 1, "offline_fixture"
        ),
        uses_dense_embeddings=True,
        corpus_event_truth="true",
    )
    s_known = reduce_cost_summary(
        build_strategy_prep_entries(
            prep_20k, p_common, embedding_execution_source="offline_fixture"
        ),
        p_common,
    )
    s_part = reduce_cost_summary(
        build_strategy_prep_entries(
            prep_20k_partial, p_common, embedding_execution_source="offline_fixture"
        ),
        p_common,
    )
    assert s_known.complete_total == "0.502"
    assert s_part.state == "partial"
    assert s_part.known_subtotal == "0.502"
    assert s_part.complete_total is None

    # EV-025: query_started 0.10 across true / unknown / false
    p_qs = _pricing(
        tmp_path,
        "qs.json",
        excluded_categories=[
            "corpus_embeddings",
            "fixed_preparation",
            "query_embeddings",
            "generation_input",
            "generation_output",
        ],
        excluded_triggers=["generation_attempted", "configured_strategy_workload"],
        query_start_amount="0.10",
    )
    for qs_truth, expected_state, expected_amt in (
        ("true", "known", "0.1"),
        ("unknown", "unavailable", None),
        ("false", "not_applicable", None),
    ):
        qs_entry = build_observation_entries(
            AdmittedObservation(
                key=("q1", "full_context"),
                status="interrupted"
                if qs_truth == "unknown"
                else ("skipped" if qs_truth == "false" else "incompatible"),
                effective_route=None,
                query_started=qs_truth,
                generation_attempted="false",
                prompt_tokens=None,
                completion_tokens=None,
                query_embedding_tokens=None,
                legacy_outcome="not_evaluated",
            ),
            p_qs,
            generation_execution_source="offline_fixture",
            embedding_execution_source=None,
        )[3]
        assert qs_entry.state == expected_state
        assert qs_entry.amount == expected_amt

    # EV-029: configured_strategy_workload 0.30 once per configured strategy even all skipped
    p_wrk = _pricing(
        tmp_path,
        "wrk.json",
        excluded_categories=[
            "corpus_embeddings",
            "fixed_preparation",
            "query_embeddings",
            "generation_input",
            "generation_output",
        ],
        excluded_triggers=["query_started", "generation_attempted"],
        workload_amount="0.30",
    )
    wrk_entry = build_configured_workload_entry("full_context", "true", p_wrk)
    assert wrk_entry.provenance_kind == "modeled_assumption"
    assert wrk_entry.amount == "0.3"
    s29 = reduce_cost_summary([wrk_entry], p_wrk)
    assert s29.complete_total == "0.3"
    assert reduce_cps(s29, 0).state == "undefined"

    # EV-030: unknown event truth with "0.00" charge -> unavailable
    p_zero_prep = _pricing(
        tmp_path,
        "zprep.json",
        excluded_categories=[
            "corpus_embeddings",
            "query_embeddings",
            "generation_input",
            "generation_output",
            "declared_infrastructure",
        ],
        prep_amount="0.00",
    )
    prep_unk = PreparationFact("lexical_rag", "unknown", None)
    e30 = build_strategy_prep_entries(prep_unk, p_zero_prep, embedding_execution_source=None)[1]
    assert e30.rate_or_charge == "0"
    assert e30.state == "unavailable"
    assert reduce_cost_summary([e30], p_zero_prep).complete_total is None


def test_hybrid_reconciliation_ev021_ev022_ev023_and_m10(tmp_path: Path) -> None:
    # EV-023 model-wide setup + per-row query_started 0.03 + variable token rates
    p_hyb = _pricing(
        tmp_path,
        "hybrid.json",
        excluded_categories=["corpus_embeddings", "query_embeddings"],
        excluded_triggers=["generation_attempted", "configured_strategy_workload"],
        token_rates={"generation_input": "2", "generation_output": "6"},
        prep_amount="0.50",
        query_start_amount="0.03",
    )
    prep = PreparationFact("hybrid", "true", None)
    prep_entries = build_strategy_prep_entries(prep, p_hyb, embedding_execution_source=None) + [
        build_configured_workload_entry("hybrid", "true", p_hyb)
    ]

    def _hyb_obs(
        idx: int, route: str | None, *, qs: str = "true", ga: str = "true", prompt: int = 0
    ) -> tuple[AdmittedObservation, str]:
        obs = AdmittedObservation(
            key=(f"q{idx:02d}", "hybrid"),
            status="completed" if route is not None else "interrupted",
            effective_route=route,
            query_started=qs,
            generation_attempted=ga,
            prompt_tokens=(
                TokenUsageFact("known", prompt, "provider_reported", "offline_fixture")
                if ga == "true"
                else None
            ),
            completion_tokens=(
                TokenUsageFact("known", 0, "provider_reported", "offline_fixture")
                if ga == "true"
                else None
            ),
            query_embedding_tokens=None,
            legacy_outcome="correct" if route is not None else "not_evaluated",
        )
        return obs, obs.legacy_outcome

    # 6 Full rows (0.17 + 0.03 = 0.20), 4 Lexical rows (0.07 + 0.03 = 0.10)
    reached = [_hyb_obs(i, "full_context", prompt=85_000) for i in range(1, 7)] + [
        _hyb_obs(i, "lexical_rag", prompt=35_000) for i in range(7, 11)
    ]

    # EV-021: unreached empty -> whole 2.1, unallocated 0.5, full 1.2, lexical 0.4
    sum21, route_views21 = reduce_hybrid_strategy(
        prep_entries=prep_entries,
        observations_with_outcomes=reached,
        pricing=p_hyb,
        evaluator="eval-v1",
        generation_execution_source="offline_fixture",
        embedding_execution_source=None,
    )
    assert isinstance(sum21, StrategyEconomicSummary)
    assert sum21.effective_route is None
    assert sum21.cost.complete_total == "2.1"
    assert isinstance(sum21.hybrid_reconciliation, HybridReconciliation)
    rec21 = sum21.hybrid_reconciliation
    assert rec21.unallocated_strategy.complete_total == "0.5"
    assert rec21.reached_routes["full_context"].complete_total == "1.2"
    assert rec21.reached_routes["lexical_rag"].complete_total == "0.4"
    # Empty unreached slice stays display-unavailable without poisoning whole completeness!
    assert rec21.unreached_observations.state == "unavailable"
    assert rec21.unreached_observations.reason == "empty_ledger"
    assert [rv.effective_route for rv in route_views21] == ["full_context", "lexical_rag"]
    assert isinstance(route_views21[0], RouteEconomicSummary)
    assert "cps" not in route_views21[0].to_dict()
    assert route_views21[0].variable_cost.complete_total == "1.2"

    # EV-022: no lexical reached -> lexical RouteEconomicSummary omitted; whole 1.7
    sum22, route_views22 = reduce_hybrid_strategy(
        prep_entries=prep_entries,
        observations_with_outcomes=reached[:6],
        pricing=p_hyb,
        evaluator="eval-v1",
        generation_execution_source="offline_fixture",
        embedding_execution_source=None,
    )
    assert sum22.cost.complete_total == "1.7"
    assert [rv.effective_route for rv in route_views22] == ["full_context"]
    assert "lexical_rag" not in sum22.hybrid_reconciliation.reached_routes  # type: ignore[union-attr]

    # EV-023: unreached 11th row interrupted with query_started="true" => 0.03 unreached, whole 2.13
    sum23, route_views23 = reduce_hybrid_strategy(
        prep_entries=prep_entries,
        observations_with_outcomes=reached + [_hyb_obs(11, None, qs="true", ga="false")],
        pricing=p_hyb,
        evaluator="eval-v1",
        generation_execution_source="offline_fixture",
        embedding_execution_source=None,
    )
    assert sum23.cost.complete_total == "2.13"
    assert sum23.population.no_reached_route == 1
    assert sum23.hybrid_reconciliation is not None
    assert sum23.hybrid_reconciliation.unreached_observations.complete_total == "0.03"
    assert sum23.hybrid_reconciliation.reached_routes["full_context"].complete_total == "1.2"
    assert sum23.hybrid_reconciliation.reached_routes["lexical_rag"].complete_total == "0.4"
    assert [rv.variable_cost.complete_total for rv in route_views23] == ["1.2", "0.4"]

    # M-10: populated unknown unreached slice MUST make whole cost incomplete (partial)
    sum_unk, _ = reduce_hybrid_strategy(
        prep_entries=prep_entries,
        observations_with_outcomes=reached + [_hyb_obs(11, None, qs="unknown", ga="false")],
        pricing=p_hyb,
        evaluator="eval-v1",
        generation_execution_source="offline_fixture",
        embedding_execution_source=None,
    )
    assert sum_unk.cost.state == "partial"
    assert sum_unk.cost.complete_total is None
    assert sum_unk.cost.known_subtotal == fraction_to_canonical_decimal(
        Fraction("0.5") + Fraction("1.2") + Fraction("0.4")
    )


def test_ir005_05_preparation_truth_table_and_domain_regressions() -> None:
    # Dense interrupted with no attempt or decisive proof MUST be unknown (not true)
    for schema in ("contextra.result/2", "contextra.result/3"):
        assert (
            derive_preparation_truth(
                strategy_id="dense_rag",
                schema=schema,
                prep_duration_present=True,
                prep_duration_origin="measured",
                has_query_loop_entry=False,
                has_later_prep_entry=False,
                has_earlier_prep_stop=False,
                dense_prep_status="interrupted",
                dense_attempted=False,
            )
            == "unknown"
        )

    # Dense interrupted WITH actual embedding attempt -> true
    assert (
        derive_preparation_truth(
            strategy_id="dense_rag",
            schema="contextra.result/2",
            prep_duration_present=True,
            prep_duration_origin="measured",
            has_query_loop_entry=False,
            has_later_prep_entry=False,
            has_earlier_prep_stop=False,
            dense_prep_status="interrupted",
            dense_attempted=True,
        )
        == "true"
    )

    # Hybrid skipped with no contrary evidence MUST be false (explicit runner non-entry marker)
    assert (
        derive_preparation_truth(
            strategy_id="hybrid",
            schema="contextra.result/3",
            prep_duration_present=False,
            prep_duration_origin="unavailable",
            has_query_loop_entry=False,
            has_later_prep_entry=False,
            has_earlier_prep_stop=False,
            hybrid_prep_status="skipped",
        )
        == "false"
    )

    # Contradictory stop status + query loop entry / later prep / measured duration MUST reject
    for bad_kw in (
        {
            "strategy_id": "dense_rag",
            "schema": "contextra.result/2",
            "prep_duration_present": True,
            "prep_duration_origin": "measured",
            "has_query_loop_entry": True,
            "has_later_prep_entry": False,
            "has_earlier_prep_stop": False,
            "dense_prep_status": "skipped",
            "dense_attempted": False,
        },
        {
            "strategy_id": "dense_rag",
            "schema": "contextra.result/3",
            "prep_duration_present": True,
            "prep_duration_origin": "measured",
            "has_query_loop_entry": False,
            "has_later_prep_entry": True,
            "has_earlier_prep_stop": False,
            "dense_prep_status": "interrupted",
            "dense_attempted": False,
        },
        {
            "strategy_id": "hybrid",
            "schema": "contextra.result/3",
            "prep_duration_present": True,
            "prep_duration_origin": "measured",
            "has_query_loop_entry": False,
            "has_later_prep_entry": False,
            "has_earlier_prep_stop": False,
            "hybrid_prep_status": "skipped",
        },
        {
            "strategy_id": "hybrid",
            "schema": "contextra.result/3",
            "prep_duration_present": False,
            "prep_duration_origin": "unavailable",
            "has_query_loop_entry": True,
            "has_later_prep_entry": False,
            "has_earlier_prep_stop": False,
            "hybrid_prep_status": "skipped",
        },
        {
            "strategy_id": "hybrid",
            "schema": "contextra.result/3",
            "prep_duration_present": True,
            "prep_duration_origin": "measured",
            "has_query_loop_entry": True,
            "has_later_prep_entry": False,
            "has_earlier_prep_stop": False,
            "hybrid_prep_status": "interrupted",
        },
    ):
        with pytest.raises(EconomicsError):
            derive_preparation_truth(**bad_kw)  # type: ignore[arg-type]

    # Query started truth edge cases (Contradictions #5, #6, post-interrupt)
    assert (
        derive_query_started_truth(
            schema="contextra.result/2",
            strategy_id="full_context",
            status="interrupted",
            request_attempted=False,
            has_finalized_budget=False,
            has_built_context_or_trace=False,
            end_to_end_measured=True,
        )
        == "unknown"
    )
    assert (
        derive_query_started_truth(
            schema="contextra.result/3",
            strategy_id="hybrid",
            status="interrupted",
            request_attempted=False,
            has_finalized_budget=False,
            has_built_context_or_trace=False,
            hybrid_routing_state="not_reached",
            end_to_end_measured=True,
        )
        == "false"
    )
    with pytest.raises(EconomicsError):
        derive_query_started_truth(
            schema="contextra.result/3",
            strategy_id="full_context",
            status="interrupted",
            request_attempted=True,
            has_finalized_budget=True,
            has_built_context_or_trace=True,
            strictly_after_first_v3_interrupt=True,
        )

    # EmbeddingUsageFact: mixed preserves zero constituent;
    # constituents bounded by MAX_TOKEN_QUANTITY
    mixed_zero = EmbeddingUsageFact(
        "known",
        100,
        "mixed",
        {"provider_reported": 0, "estimated": 100},
        0,
        "endpoint",
    )
    assert mixed_zero.quantity_by_origin == {"estimated": 100, "provider_reported": 0}
    with pytest.raises(EconomicsError):
        EmbeddingUsageFact(
            "known",
            MAX_TOKEN_QUANTITY,
            "mixed",
            {"provider_reported": MAX_TOKEN_QUANTITY + 1, "estimated": 0},
            0,
            "endpoint",
        )
