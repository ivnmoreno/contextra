import decimal
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from contextra.economics_model import (
    AdmittedObservation,
    ChargeTrigger,
    CompletenessState,
    CostCategory,
    CostLedgerEntry,
    CostTotalSummary,
    EffectiveRoute,
    EmbeddingUsageFact,
    EventTruth,
    ExecutionSourceKind,
    LedgerScope,
    PreparationFact,
    QuantityOrigin,
    Subtotal,
    TokenUsageFact,
    build_configured_workload_entry,
    build_observation_entries,
    build_strategy_prep_entries,
    canonical_sort_ledger,
    format_scaled_24,
    reduce_cost_summary,
    reduce_subtotal,
    token_cost_scaled_24,
)
from contextra.jsonio import MAX_LEDGER_ENTRIES, EconomicsError
from contextra.pricing import PricingModel, load_pricing
from tests.helpers_economics import (
    INDEPENDENT_EV_VECTORS,
    fraction_to_canonical_decimal,
    oracle_fixed_cost,
    oracle_token_cost,
)


def _load(tmp_path: Path, payload: dict[str, Any], name: str = "p.json") -> PricingModel:
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return load_pricing(path)


def _common_pricing(
    tmp_path: Path,
    *,
    excluded_categories: list[str] | None = None,
    excluded_triggers: list[str] | None = None,
    omit_output_rate: bool = False,
    zero_all: bool = False,
) -> PricingModel:
    tok = (
        {
            "corpus_embeddings": "0",
            "query_embeddings": "0",
            "generation_input": "0",
            "generation_output": "0",
        }
        if zero_all
        else {
            "corpus_embeddings": "0.10",
            "query_embeddings": "0.10",
            "generation_input": "2",
            "generation_output": "6",
        }
    )
    excluded = set(excluded_categories or [])
    token_rates = {
        k: {"unit": "per_million_tokens", "state": "known", "rate": v}
        for k, v in tok.items()
        if k not in excluded and not (omit_output_rate and k == "generation_output")
    }
    prep_amt = "0" if zero_all else "0.50"
    gen_amt = "0" if zero_all else "0.10"
    tr_excluded = set(
        excluded_triggers
        or (
            ["query_started", "configured_strategy_workload"]
            if "declared_infrastructure" not in excluded
            else []
        )
    )
    charges = []
    if "fixed_preparation" not in excluded:
        charges.append(
            {
                "charge_id": "prep",
                "category": "fixed_preparation",
                "trigger": "preparation_started",
                "unit": "per_preparation",
                "state": "known",
                "amount": prep_amt,
            }
        )
    if "declared_infrastructure" not in excluded and "generation_attempted" not in tr_excluded:
        charges.append(
            {
                "charge_id": "gen_attempt",
                "category": "declared_infrastructure",
                "trigger": "generation_attempted",
                "unit": "per_generation_attempt",
                "state": "known",
                "amount": gen_amt,
            }
        )
    return _load(
        tmp_path,
        {
            "schema": "contextra.pricing/1",
            "pricing_id": "test-common",
            "version": "1",
            "currency": "USD",
            "basis_kind": "uniform_hypothetical",
            "basis_description": "Unit domain test pricing.",
            "excluded_categories": sorted(excluded),
            "excluded_triggers": sorted(tr_excluded),
            "token_rates": token_rates,
            "fixed_charges": charges,
        },
        name=f"common_{len(excluded)}_{omit_output_rate}_{zero_all}.json",
    )


def _dense_obs(
    qid: str,
    *,
    status: str = "completed",
    prompt: TokenUsageFact | None = None,
    completion: TokenUsageFact | None = None,
    query_emb: EmbeddingUsageFact | None = None,
    query_started: str = "true",
    generation_attempted: str = "true",
) -> AdmittedObservation:
    if prompt is None:
        prompt = TokenUsageFact("known", 10_000, "provider_reported", "offline_fixture")
    if completion is None:
        completion = TokenUsageFact("known", 2_000, "provider_reported", "offline_fixture")
    if query_emb is None:
        query_emb = EmbeddingUsageFact(
            "known", 1_000, "estimated", {"estimated": 1_000}, 0, "offline_fixture"
        )
    return AdmittedObservation(
        key=(qid, "dense_rag"),
        status=status,
        effective_route=None,
        query_started=query_started,
        generation_attempted=generation_attempted,
        prompt_tokens=prompt,
        completion_tokens=completion,
        query_embedding_tokens=query_emb,
        legacy_outcome="correct" if status == "completed" else "not_evaluated",
    )


def _dense_prep(
    *,
    truth: str = "true",
    tokens: int | None = 100_000,
    partial_missing: int = 0,
    state: str = "known",
    corp_truth: str = "true",
) -> PreparationFact:
    if state == "not_applicable":
        fact = EmbeddingUsageFact("not_applicable", None, None, None, 0, "offline_fixture")
    elif state == "unavailable":
        fact = EmbeddingUsageFact(
            "unavailable", None, None, None, partial_missing, "offline_fixture"
        )
    else:
        assert tokens is not None
        fact = EmbeddingUsageFact(
            "partial" if partial_missing > 0 else "known",
            tokens,
            "estimated",
            {"estimated": tokens},
            partial_missing,
            "offline_fixture",
        )
    return PreparationFact(
        "dense_rag", truth, fact, uses_dense_embeddings=True, corpus_event_truth=corp_truth
    )


def _strategy_ledger(
    prep: PreparationFact,
    observations: list[AdmittedObservation],
    pricing: PricingModel,
) -> list[CostLedgerEntry]:
    entries: list[CostLedgerEntry] = []
    entries.extend(
        build_strategy_prep_entries(prep, pricing, embedding_execution_source="offline_fixture")
    )
    entries.append(build_configured_workload_entry(prep.strategy_id, "true", pricing))
    for obs in observations:
        entries.extend(
            build_observation_entries(
                obs,
                pricing,
                generation_execution_source="offline_fixture",
                embedding_execution_source="offline_fixture",
            )
        )
    return entries


def test_domain_enums_and_token_quantity_bounds() -> None:
    assert {c.value for c in CostCategory} == {
        "corpus_embeddings",
        "fixed_preparation",
        "query_embeddings",
        "generation_input",
        "generation_output",
        "declared_infrastructure",
    }
    assert {t.value for t in ChargeTrigger} == {
        "preparation_started",
        "query_started",
        "generation_attempted",
        "configured_strategy_workload",
    }
    assert {s.value for s in LedgerScope} == {
        "strategy_preparation",
        "configured_strategy",
        "observation",
    }
    assert {e.value for e in EventTruth} == {"true", "false", "unknown"}
    assert {c.value for c in CompletenessState} == {
        "known",
        "partial",
        "unavailable",
        "not_applicable",
        "unmodeled",
    }
    assert {r.value for r in EffectiveRoute} == {"full_context", "lexical_rag"}
    assert {q.value for q in QuantityOrigin} == {"provider_reported", "estimated", "mixed"}
    assert {k.value for k in ExecutionSourceKind} == {"offline_fixture", "endpoint"}

    assert token_cost_scaled_24(0, 10**36 - 1) == 0
    assert token_cost_scaled_24(1, 1) == 1
    assert format_scaled_24(1) == "0.000000000000000000000001"  # EV-031
    assert format_scaled_24(0) == "0"
    for bad_q in (-1, True, False, 1.5, 10**18):
        with pytest.raises(EconomicsError):
            token_cost_scaled_24(bad_q, 1)  # type: ignore[arg-type]


def test_us1_finite_ev_vectors_and_nonrecursive_subtotal(tmp_path: Path) -> None:
    pricing = _common_pricing(tmp_path)
    prep = _dense_prep()

    # EV-001
    ev1 = reduce_cost_summary(_strategy_ledger(prep, [_dense_obs("q1")], pricing), pricing)
    assert isinstance(ev1, CostTotalSummary)
    assert ev1.state == "known"
    assert ev1.complete_total == INDEPENDENT_EV_VECTORS["EV-001"].complete_total == "0.6421"
    assert ev1.known_subtotal == "0.6421"
    # Non-recursive Subtotal check inside by_category (PR-005-04)
    gen_sub = ev1.by_category["generation_input"]
    assert isinstance(gen_sub, Subtotal)
    assert not hasattr(gen_sub, "by_category")
    assert not hasattr(gen_sub, "excluded_categories")
    assert gen_sub.to_dict().keys() == {
        "state",
        "known_subtotal",
        "complete_total",
        "currency",
        "entry_count",
        "known_count",
        "partial_count",
        "unavailable_count",
        "not_applicable_count",
        "unmodeled_count",
        "missing_reasons",
        "zero_origin",
        "reason",
    }

    # EV-002 (1 completed + 1 failed attempt), EV-003 (2 completed), EV-017 (not 1.2842)
    obs2 = _dense_obs("q2", status="failed", generation_attempted="true")
    ev2 = reduce_cost_summary(_strategy_ledger(prep, [_dense_obs("q1"), obs2], pricing), pricing)
    assert ev2.complete_total == INDEPENDENT_EV_VECTORS["EV-002"].complete_total == "0.7742"
    assert ev2.complete_total != "1.2842"
    assert ev2.by_category["fixed_preparation"].complete_total == "0.5"
    assert ev2.by_category["corpus_embeddings"].complete_total == "0.01"

    # EV-005 (output rate omitted)
    p_no_out = _common_pricing(tmp_path, omit_output_rate=True)
    ev5 = reduce_cost_summary(_strategy_ledger(prep, [_dense_obs("q1")], p_no_out), p_no_out)
    assert ev5.state == "partial"
    assert ev5.known_subtotal == INDEPENDENT_EV_VECTORS["EV-005"].known_subtotal == "0.6301"
    assert ev5.complete_total is None

    # EV-006 (2 queries, 1 missing completion)
    missing_comp = TokenUsageFact("unavailable", None, "estimated", "offline_fixture")
    ev6 = reduce_cost_summary(
        _strategy_ledger(
            prep, [_dense_obs("q1"), _dense_obs("q2", completion=missing_comp)], pricing
        ),
        pricing,
    )
    assert ev6.state == "partial"
    assert ev6.known_subtotal == INDEPENDENT_EV_VECTORS["EV-006"].known_subtotal == "0.7622"
    assert ev6.complete_total is None

    # EV-007 (all applicable rates and charges omitted)
    p_none = _load(
        tmp_path,
        {
            "schema": "contextra.pricing/1",
            "pricing_id": "all-omitted",
            "version": "1",
            "currency": "USD",
            "basis_kind": "uniform_hypothetical",
            "basis_description": "All applicable omitted.",
            "excluded_categories": [],
            "excluded_triggers": [],
            "token_rates": {},
            "fixed_charges": [],
        },
        name="all_omitted.json",
    )
    ev7 = reduce_cost_summary(_strategy_ledger(prep, [_dense_obs("q1")], p_none), p_none)
    assert ev7.state == "unavailable"
    assert ev7.known_subtotal is None
    assert ev7.complete_total is None
    assert len(ev7.missing_reasons) > 0

    # EV-008 & EV-020 (zero rates, known quantities)
    p_zero = _common_pricing(tmp_path, zero_all=True)
    ev8 = reduce_cost_summary(_strategy_ledger(prep, [_dense_obs("q1")], p_zero), p_zero)
    assert ev8.state == "known"
    assert ev8.complete_total == "0"
    assert ev8.zero_origin == "measured_or_zero_price"

    # EV-009 (explicit zero rate with missing quantity -> unavailable)
    ev9 = reduce_cost_summary(
        _strategy_ledger(
            _dense_prep(truth="true", state="unavailable", corp_truth="true"),
            [_dense_obs("q1", completion=missing_comp)],
            p_zero,
        ),
        p_zero,
    )
    assert ev9.state == "partial"  # corpus unavailable + other zero entries known -> partial
    assert ev9.complete_total is None
    # Isolate single unavailable zero-rate entry -> state unavailable
    sub9 = reduce_subtotal(
        [
            e
            for e in _strategy_ledger(prep, [_dense_obs("q1", completion=missing_comp)], p_zero)
            if e.category == "generation_output"
        ],
        "USD",
    )
    assert sub9.state == "unavailable"
    assert sub9.reason == "incomplete_workload_cost"

    # EV-014 (batch 1 20,000 + 0.50 fixed) & EV-024 (20,000 + 1 unavailable component)
    ev14_complete = reduce_cost_summary(
        _strategy_ledger(_dense_prep(tokens=20_000, partial_missing=0), [], pricing), pricing
    )
    assert ev14_complete.state == "known"
    assert (
        ev14_complete.complete_total == INDEPENDENT_EV_VECTORS["EV-014"].complete_total == "0.502"
    )

    ev24 = reduce_cost_summary(
        _strategy_ledger(_dense_prep(tokens=20_000, partial_missing=1), [], pricing), pricing
    )
    assert ev24.state == "partial"
    assert ev24.known_subtotal == INDEPENDENT_EV_VECTORS["EV-024"].known_subtotal == "0.502"
    assert ev24.complete_total is None

    # EV-026 (all 6 excluded vs nonempty modeled scope all not_applicable) & M-14 empty ledger
    empty_sub = reduce_subtotal([], "USD")
    assert empty_sub.state == "unavailable"
    assert empty_sub.reason == "empty_ledger"
    assert empty_sub.known_subtotal is None

    p_excl = _common_pricing(
        tmp_path,
        excluded_categories=[
            "corpus_embeddings",
            "fixed_preparation",
            "query_embeddings",
            "generation_input",
            "generation_output",
            "declared_infrastructure",
        ],
    )
    ev26_excl = reduce_cost_summary(_strategy_ledger(prep, [_dense_obs("q1")], p_excl), p_excl)
    assert ev26_excl.state == "unmodeled"
    assert ev26_excl.reason == "all_categories_excluded"
    assert ev26_excl.known_subtotal is None

    na_prep = _dense_prep(truth="false", state="not_applicable", corp_truth="false")
    ev26_idle = reduce_cost_summary(
        _strategy_ledger(
            na_prep, [], _common_pricing(tmp_path, excluded_categories=["declared_infrastructure"])
        ),
        _common_pricing(tmp_path, excluded_categories=["declared_infrastructure"]),
    )
    assert ev26_idle.state == "not_applicable"
    assert ev26_idle.complete_total == "0"
    assert ev26_idle.zero_origin == "no_consumption"
    assert ev26_idle.reason == "no_applicable_consumption_in_modeled_scope"

    # EV-028 (ignores source cost 0.02; computes 10,000 * 3/M = 0.03)
    p_ev28 = _load(
        tmp_path,
        {
            "schema": "contextra.pricing/1",
            "pricing_id": "ev28",
            "version": "1",
            "currency": "USD",
            "basis_kind": "uniform_hypothetical",
            "basis_description": "Input only.",
            "excluded_categories": [
                "corpus_embeddings",
                "fixed_preparation",
                "query_embeddings",
                "generation_output",
                "declared_infrastructure",
            ],
            "excluded_triggers": [],
            "token_rates": {
                "generation_input": {"unit": "per_million_tokens", "state": "known", "rate": "3"}
            },
            "fixed_charges": [],
        },
        name="ev28.json",
    )
    ev28 = reduce_cost_summary(_strategy_ledger(prep, [_dense_obs("q1")], p_ev28), p_ev28)
    assert ev28.complete_total == INDEPENDENT_EV_VECTORS["EV-028"].complete_total == "0.03"


def test_ambient_decimal_trap_invariance_m11_and_limits_m12(tmp_path: Path) -> None:
    pricing = _common_pricing(tmp_path)
    prep = _dense_prep()
    base = reduce_cost_summary(
        _strategy_ledger(prep, [_dense_obs("q1")], pricing), pricing
    ).to_dict()

    for prec in (1, 5, 100):
        with decimal.localcontext() as ctx:
            ctx.prec = prec
            ctx.rounding = decimal.ROUND_DOWN
            ctx.traps[decimal.Inexact] = True
            ctx.traps[decimal.Rounded] = True
            again = reduce_cost_summary(
                _strategy_ledger(prep, [_dense_obs("q1")], pricing), pricing
            ).to_dict()
            assert again == base

    # M-12 max rate * max tokens < 10^30, and 1,000,000 pass vs 1,000,001 reject
    max_rate = 10**36 - 1
    max_tokens = 10**18 - 1
    assert token_cost_scaled_24(max_tokens, max_rate) == max_tokens * max_rate
    assert format_scaled_24(max_tokens * max_rate) == fraction_to_canonical_decimal(
        oracle_token_cost(max_tokens, ("9" * 18) + "." + ("9" * 18))
    )

    sample = _strategy_ledger(prep, [_dense_obs("q1")], pricing)[4]  # known generation_input entry
    million_entries = [sample] * MAX_LEDGER_ENTRIES
    reduced_m = reduce_subtotal(million_entries, "USD")
    assert reduced_m.entry_count == MAX_LEDGER_ENTRIES
    assert reduced_m.complete_total == "20000"  # 1,000,000 * 0.02

    with pytest.raises(EconomicsError, match="^ledger: workload exceeds entry limit$"):
        reduce_subtotal([sample] * (MAX_LEDGER_ENTRIES + 1), "USD")


@given(
    q_in=st.integers(min_value=0, max_value=10**12),
    q_out=st.integers(min_value=0, max_value=10**12),
    scale=st.integers(min_value=1, max_value=100),
)
@settings(max_examples=25, deadline=None)
def test_property_invariants_m01_m06(
    tmp_path_factory: pytest.TempPathFactory, q_in: int, q_out: int, scale: int
) -> None:
    tmp_path = tmp_path_factory.mktemp("hyp")
    p1 = _common_pricing(tmp_path)
    p2 = _load(
        tmp_path,
        {
            "schema": "contextra.pricing/1",
            "pricing_id": f"scaled-{scale}",
            "version": "1",
            "currency": "USD",
            "basis_kind": "uniform_hypothetical",
            "basis_description": "Scaled pricing.",
            "excluded_categories": [],
            "excluded_triggers": ["query_started", "configured_strategy_workload"],
            "token_rates": {
                "corpus_embeddings": {
                    "unit": "per_million_tokens",
                    "state": "known",
                    "rate": str(scale / 10),
                },
                "query_embeddings": {
                    "unit": "per_million_tokens",
                    "state": "known",
                    "rate": str(scale / 10),
                },
                "generation_input": {
                    "unit": "per_million_tokens",
                    "state": "known",
                    "rate": str(2 * scale),
                },
                "generation_output": {
                    "unit": "per_million_tokens",
                    "state": "known",
                    "rate": str(6 * scale),
                },
            },
            "fixed_charges": [
                {
                    "charge_id": "prep",
                    "category": "fixed_preparation",
                    "trigger": "preparation_started",
                    "unit": "per_preparation",
                    "state": "known",
                    "amount": str(
                        Fraction(scale, 2).numerator / Fraction(scale, 2).denominator
                        if scale % 2 == 1
                        else scale // 2
                    ),
                },
                {
                    "charge_id": "gen_attempt",
                    "category": "declared_infrastructure",
                    "trigger": "generation_attempted",
                    "unit": "per_generation_attempt",
                    "state": "known",
                    "amount": str(scale / 10),
                },
            ],
        },
        name="p2.json",
    )
    obs = _dense_obs(
        "q1",
        prompt=TokenUsageFact("known", q_in, "provider_reported", "offline_fixture"),
        completion=TokenUsageFact("known", q_out, "provider_reported", "offline_fixture"),
    )
    prep = _dense_prep()
    entries = _strategy_ledger(prep, [obs], p1)

    # M-03 permutation invariance
    sorted_a = canonical_sort_ledger(entries, ("dense_rag",), ("q1",))
    sorted_b = canonical_sort_ledger(list(reversed(entries)), ("dense_rag",), ("q1",))
    assert sorted_a == sorted_b

    # M-01, M-02, M-04, M-05, M-06
    sum1 = reduce_cost_summary(entries, p1)
    sum2 = reduce_cost_summary(_strategy_ledger(prep, [obs], p2), p2)
    assert sum1.complete_total is not None and sum2.complete_total is not None

    oracle_total_1 = (
        oracle_token_cost(100_000, "0.10")
        + oracle_fixed_cost("0.50")
        + oracle_token_cost(1_000, "0.10")
        + oracle_token_cost(q_in, "2")
        + oracle_token_cost(q_out, "6")
        + oracle_fixed_cost("0.10")
    )
    assert sum1.complete_total == fraction_to_canonical_decimal(oracle_total_1)
    assert sum2.complete_total == fraction_to_canonical_decimal(scale * oracle_total_1)

    # M-02 partition sums
    by_cat_sum = sum(
        (
            Fraction(sub.complete_total)
            for sub in sum1.by_category.values()
            if sub.complete_total is not None
        ),
        Fraction(0),
    )
    assert fraction_to_canonical_decimal(by_cat_sum) == sum1.complete_total
