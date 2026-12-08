from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from contextra.jsonio import as_array, as_object
from contextra.operational_metrics import (
    AttemptMetricInput,
    LaneMetricInput,
    SlotMetricInput,
    compute_condition_metrics,
    compute_distribution_summary,
    compute_interval_concurrency,
    compute_operational_economics,
    is_quality_success,
)
from contextra.pricing import PricingModel, load_pricing
from contextra.providers import Usage


def _make_pricing(tmp_path: Path) -> PricingModel:
    pfile = tmp_path / "pricing.json"
    pfile.write_text(
        json.dumps(
            {
                "schema": "contextra.pricing/2",
                "pricing_id": "op-test",
                "version": "1.0.0",
                "effective_date": "2026-12-08",
                "currency": "USD",
                "basis_kind": "uniform_hypothetical",
                "basis_description": "Test pricing schedule",
                "excluded_categories": [],
                "excluded_triggers": ["query_started", "configured_strategy_workload"],
                "token_rates": {
                    "corpus_embeddings": {
                        "unit": "per_million_tokens",
                        "state": "known",
                        "rate": "0.10",
                    },
                    "query_embeddings": {
                        "unit": "per_million_tokens",
                        "state": "known",
                        "rate": "0.10",
                    },
                    "generation_input": {
                        "unit": "per_million_tokens",
                        "state": "known",
                        "rate": "2",
                    },
                    "generation_output": {
                        "unit": "per_million_tokens",
                        "state": "known",
                        "rate": "6",
                    },
                    "generation_cache_write": {
                        "unit": "per_million_tokens",
                        "state": "known",
                        "rate": "2.5",
                    },
                    "generation_cache_read": {
                        "unit": "per_million_tokens",
                        "state": "known",
                        "rate": "0.25",
                    },
                },
                "fixed_charges": [],
            }
        ),
        encoding="utf-8",
    )
    return load_pricing(pfile)


def test_timing_throughput_goodput_amplification_recovery_oracle(tmp_path: Path) -> None:
    pricing = _make_pricing(tmp_path)
    lanes = [
        LaneMetricInput(
            prep_status="completed",
            prep_ms=400.0,
            admitted_ns=0,
            finish_ns=1_000_000_000,
        ),
        LaneMetricInput(
            prep_status="completed",
            prep_ms=500.0,
            admitted_ns=500_000_000,
            finish_ns=2_000_000_000,
        ),
    ]
    # 2s makespan, 4 completed slots, 3 quality successes, 5 attempts (slot 1 recovered via retry).
    slots = [
        SlotMetricInput(
            logical_status="completed",
            logical_reason="ok",
            evaluation_status="evaluated",
            quality_success=True,
            attempt_count=2,
            recovered_via_retry=True,
            admitted_ns=0,
            first_start_ns=100_000_000,
            finish_ns=600_000_000,
            logical_service_ns=500_000_000,
            attempts=(
                AttemptMetricInput(
                    attempt_ordinal=1,
                    attempt_origin="simulated_transport",
                    permit_admitted_ns=100_000_000,
                    start_ns=100_000_000,
                    finish_ns=200_000_000,
                    status="failed",
                    failure_category="rate_limit",
                    usage=Usage(1_000, 0),  # 1000 * $2/1M = 0.002
                    cache_usage=None,
                ),
                AttemptMetricInput(
                    attempt_ordinal=2,
                    attempt_origin="simulated_transport",
                    permit_admitted_ns=300_000_000,
                    start_ns=300_000_000,
                    finish_ns=600_000_000,
                    status="completed",
                    failure_category=None,
                    usage=Usage(1_500, 0),  # 1500 * $2/1M = 0.003
                    cache_usage=None,
                ),
            ),
        ),
        SlotMetricInput(
            logical_status="completed",
            logical_reason="ok",
            evaluation_status="evaluated",
            quality_success=True,
            attempt_count=1,
            recovered_via_retry=False,
            admitted_ns=600_000_000,
            first_start_ns=600_000_000,
            finish_ns=900_000_000,
            logical_service_ns=300_000_000,
            attempts=(
                AttemptMetricInput(
                    attempt_ordinal=1,
                    attempt_origin="simulated_transport",
                    permit_admitted_ns=600_000_000,
                    start_ns=600_000_000,
                    finish_ns=900_000_000,
                    status="completed",
                    failure_category=None,
                    usage=Usage(0, 0),
                    cache_usage=None,
                ),
            ),
        ),
        SlotMetricInput(
            logical_status="completed",
            logical_reason="ok",
            evaluation_status="evaluated",
            quality_success=True,
            attempt_count=1,
            recovered_via_retry=False,
            admitted_ns=1_000_000_000,
            first_start_ns=1_000_000_000,
            finish_ns=1_400_000_000,
            logical_service_ns=400_000_000,
            attempts=(
                AttemptMetricInput(
                    attempt_ordinal=1,
                    attempt_origin="simulated_transport",
                    permit_admitted_ns=1_000_000_000,
                    start_ns=1_000_000_000,
                    finish_ns=1_400_000_000,
                    status="completed",
                    failure_category=None,
                    usage=Usage(0, 0),
                    cache_usage=None,
                ),
            ),
        ),
        SlotMetricInput(
            logical_status="completed",
            logical_reason="ok",
            evaluation_status="evaluated",
            quality_success=False,
            attempt_count=1,
            recovered_via_retry=False,
            admitted_ns=1_400_000_000,
            first_start_ns=1_400_000_000,
            finish_ns=2_000_000_000,
            logical_service_ns=600_000_000,
            attempts=(
                AttemptMetricInput(
                    attempt_ordinal=1,
                    attempt_origin="simulated_transport",
                    permit_admitted_ns=1_400_000_000,
                    start_ns=1_400_000_000,
                    finish_ns=2_000_000_000,
                    status="completed",
                    failure_category=None,
                    usage=Usage(0, 0),
                    cache_usage=None,
                ),
            ),
        ),
    ]

    summary = compute_condition_metrics(
        strategy="lexical_rag",
        evaluator="eval-v2",
        pricing=pricing,
        provider_identity=("offline", "extractive-v1"),
        embedding_identity=None,
        lanes=lanes,
        slots=slots,
    )
    timing = as_object(summary["timing"])
    prep = as_object(summary["preparation"])
    assert timing["phase_makespan_ns"] == 2_000_000_000
    assert timing["completion_throughput_per_s"] == pytest.approx(2.0)
    assert timing["goodput_per_s"] == pytest.approx(1.5)
    assert timing["scheduled_success_fraction"] == pytest.approx(0.75)
    assert timing["attempt_starts_per_s"] == pytest.approx(2.5)
    assert timing["retry_amplification"] == pytest.approx(1.25)
    assert timing["retry_recovery_rate"] == pytest.approx(1.0)
    assert prep["replicated_ms_total"] == pytest.approx(900.0)

    # Exact Decimal arithmetic: 0.002 + 0.003 = 0.005 (no double-counting terminal attempt).
    econ = as_object(summary["economics"])
    cpa = as_object(econ["cost_per_attempt"])
    cps = as_object(econ["cost_per_success"])
    assert econ["state"] == "complete"
    assert econ["complete_total"] == "0.005"
    assert cpa["value"] == "0.001"
    # CPS = 0.005 / 3 = 0.001666666666666666666667
    assert cps["state"] == "known"
    assert cps["value"] == "0.001666666666666666666667"


def test_zero_denominators_and_unavailable_evaluator_and_missing_usage(tmp_path: Path) -> None:
    pricing = _make_pricing(tmp_path)
    summary_zero = compute_condition_metrics(
        strategy="full_context",
        evaluator="none",
        pricing=None,
        provider_identity=None,
        embedding_identity=None,
        lanes=[LaneMetricInput("not_applicable", None, 100, 100)],
        slots=[],
    )
    timing_zero = as_object(summary_zero["timing"])
    assert timing_zero["completion_throughput_per_s"] is None
    assert timing_zero["goodput_per_s"] is None
    assert timing_zero["retry_amplification"] is None
    assert timing_zero["retry_recovery_rate"] is None

    slots_missing = [
        SlotMetricInput(
            logical_status="completed",
            logical_reason="ok",
            evaluation_status="evaluated",
            quality_success=True,
            attempt_count=2,
            recovered_via_retry=True,
            admitted_ns=0,
            first_start_ns=0,
            finish_ns=1_000_000_000,
            logical_service_ns=1_000_000_000,
            attempts=(
                AttemptMetricInput(
                    1, "offline_fixture", 0, 0, 200, "failed", "rate_limit", None, None
                ),
                AttemptMetricInput(
                    2,
                    "offline_fixture",
                    300,
                    300,
                    1_000_000_000,
                    "completed",
                    None,
                    Usage(1_000, 0),
                    None,
                ),
            ),
        )
    ]
    econ = compute_operational_economics(
        pricing=pricing,
        strategy="full_context",
        provider_identity=None,
        embedding_identity=None,
        lanes=[LaneMetricInput("not_applicable", None, 0, 1_000_000_000)],
        slots=slots_missing,
        quality_success_count=1,
        evaluation_available=True,
    )
    cps_m = as_object(econ["cost_per_success"])
    assert econ["state"] == "partial"
    assert econ["complete_total"] is None
    assert econ["known_subtotal"] == "0.002"
    assert econ["missing_usage_attempts"] == 1
    assert cps_m["state"] == "unavailable"


def test_interval_sweep_overlap_ties_and_zero_duration() -> None:
    touch = compute_interval_concurrency([(0, 10), (10, 20), (5, 5)])
    assert touch["peak_active"] == 1
    assert touch["time_weighted_avg"] == pytest.approx(1.0)
    assert touch["zero_duration_intervals"] == 1

    overlap = compute_interval_concurrency([(0, 10), (5, 15)])
    assert overlap["peak_active"] == 2
    assert overlap["time_weighted_avg"] == pytest.approx(20.0 / 15.0)

    empty = compute_interval_concurrency([])
    assert empty["peak_active"] == 0
    assert empty["time_weighted_avg"] is None


def test_distribution_type7_quantiles_and_evaluator_outcome_maps() -> None:
    d4 = compute_distribution_summary([4.0, 1.0, 3.0, 2.0])
    w4 = as_array(d4["warnings"])
    assert d4["n"] == 4
    assert d4["p50"] == pytest.approx(2.5)
    assert d4["p95"] == pytest.approx(3.85)
    assert d4["p99"] == pytest.approx(3.97)
    assert "sparse_sample_p95_unstable" in w4
    assert "sparse_sample_p99_unstable" in w4

    d25 = compute_distribution_summary([float(i) for i in range(1, 26)])
    assert d25["warnings"] == ["sparse_sample_p99_unstable"]

    d100 = compute_distribution_summary([float(i) for i in range(1, 101)])
    assert d100["warnings"] == []

    d1 = compute_distribution_summary([7.5])
    assert d1["sd"] is None

    d0 = compute_distribution_summary([])
    assert d0["n"] == 0 and d0["p95"] is None and d0["warnings"] == ["empty_sample"]

    assert is_quality_success("eval-v1", "correct") is True
    assert is_quality_success("eval-v2", "strict_component_match") is True
    assert is_quality_success("eval-v2", "partial_component_match") is False
    assert is_quality_success("code-exact-v1", "exact_match") is True
    assert is_quality_success("none", "correct") is None


def test_operational_economics_bindings_fixed_charges_cache_splits_and_undefined(
    tmp_path: Path,
) -> None:
    from contextra.jsonio import OperationsError

    def _write_p(name: str, body: dict[str, Any]) -> PricingModel:
        pf = tmp_path / name
        pf.write_text(json.dumps(body), encoding="utf-8")
        return load_pricing(pf)

    base_obj: dict[str, Any] = _make_pricing(tmp_path).to_dict()

    gen_mismatch = _write_p(
        "p_gm.json",
        {
            **base_obj,
            "basis_kind": "provider_model_bound",
            "bindings": {"generation": {"provider_kind": "offline", "model": "other-model"}},
        },
    )
    econ_gm = compute_operational_economics(
        pricing=gen_mismatch,
        strategy="full_context",
        provider_identity=("offline", "offline-deterministic-v1"),
        embedding_identity=None,
        lanes=[LaneMetricInput("completed", None, 0, 100)],
        slots=[],
        quality_success_count=0,
        evaluation_available=True,
    )
    assert econ_gm["state"] == "unavailable" and econ_gm["reason"] == "pricing_binding_mismatch"

    emb_mismatch = _write_p(
        "p_em.json",
        {
            **base_obj,
            "basis_kind": "provider_model_bound",
            "bindings": {"embedding": {"provider_kind": "local", "model": "other-emb"}},
        },
    )
    econ_em = compute_operational_economics(
        pricing=emb_mismatch,
        strategy="dense_rag",
        provider_identity=("offline", "offline-deterministic-v1"),
        embedding_identity=("local", "hashing-v1"),
        lanes=[LaneMetricInput("completed", 10, 0, 100)],
        slots=[],
        quality_success_count=0,
        evaluation_available=True,
    )
    assert econ_em["state"] == "unavailable" and econ_em["reason"] == "pricing_binding_mismatch"

    # All 4 fixed charge triggers active + CacheUsage split (ordinary, write, read, output).
    full_pricing = _write_p(
        "p_full.json",
        {
            **base_obj,
            "pricing_id": "op-full-charges",
            "excluded_categories": [],
            "excluded_triggers": [],
            "fixed_charges": [
                {
                    "charge_id": "prep",
                    "trigger": "preparation_started",
                    "category": "fixed_preparation",
                    "unit": "per_preparation",
                    "state": "known",
                    "amount": "0.01",
                },
                {
                    "charge_id": "wk",
                    "trigger": "configured_strategy_workload",
                    "category": "declared_infrastructure",
                    "unit": "per_configured_strategy",
                    "state": "known",
                    "amount": "0.02",
                },
                {
                    "charge_id": "qs",
                    "trigger": "query_started",
                    "category": "declared_infrastructure",
                    "unit": "per_query_start",
                    "state": "known",
                    "amount": "0.005",
                },
                {
                    "charge_id": "ga",
                    "trigger": "generation_attempted",
                    "category": "declared_infrastructure",
                    "unit": "per_generation_attempt",
                    "state": "known",
                    "amount": "0.001",
                },
            ],
        },
    )
    slot_cache = SlotMetricInput(
        logical_status="completed",
        logical_reason="ok",
        evaluation_status="evaluated",
        quality_success=False,
        attempt_count=1,
        recovered_via_retry=False,
        admitted_ns=0,
        first_start_ns=0,
        finish_ns=1_000_000_000,
        logical_service_ns=1_000_000_000,
        attempts=(
            AttemptMetricInput(
                1,
                "endpoint",
                0,
                0,
                1_000_000_000,
                "completed",
                None,
                Usage(100_000, 10_000),
                {"ordinary": 20_000, "write": 30_000, "read": 50_000},
            ),
        ),
        query_embedding_tokens=1_000,
    )
    econ_full = compute_operational_economics(
        pricing=full_pricing,
        strategy="dense_rag",
        provider_identity=None,
        embedding_identity=None,
        lanes=[LaneMetricInput("completed", None, 0, 1_000_000_000, corpus_embedding_tokens=1_000)],
        slots=[slot_cache],
        quality_success_count=0,
        evaluation_available=True,
    )
    assert econ_full["state"] == "complete"
    cps_u = as_object(econ_full["cost_per_success"])
    assert cps_u["state"] == "undefined" and cps_u["reason"] == "zero_quality_successes"
    comps = as_object(econ_full["components"])
    assert float(str(comps["cache_write"])) > 0
    assert float(str(comps["cache_read"])) > 0
    assert float(str(comps["fixed_infrastructure"])) > 0

    # Unavailable evaluation and zero physical attempts -> undefined/unavailable unit economics.
    empty_metrics = compute_condition_metrics(
        strategy="dense_rag",
        evaluator="none",
        pricing=full_pricing,
        provider_identity=None,
        embedding_identity=None,
        lanes=[],
        slots=[],
    )
    econ_e = as_object(empty_metrics["economics"])
    assert as_object(econ_e["cost_per_success"])["reason"] == "evaluation_unavailable"
    assert as_object(econ_e["cost_per_attempt"])["reason"] == "zero_physical_attempts"

    with pytest.raises(OperationsError, match="window_override_ns"):
        compute_condition_metrics(
            strategy="full_context",
            evaluator="none",
            pricing=None,
            provider_identity=None,
            embedding_identity=None,
            lanes=[],
            slots=[],
            window_override_ns=(10, 5),
        )


def test_physical_vs_no_send_populations_and_replicated_preparation_accounting(
    tmp_path: Path,
) -> None:
    pfile = tmp_path / "prep_fixed.json"
    pfile.write_text(
        json.dumps(
            {
                **_make_pricing(tmp_path).to_dict(),
                "pricing_id": "prep-fixed-model",
                "basis_description": "Test per-preparation fixed charges and attempt separation",
                "excluded_categories": ["declared_infrastructure"],
                "excluded_triggers": [],
                "fixed_charges": [
                    {
                        "charge_id": "rebuild-fee",
                        "category": "fixed_preparation",
                        "trigger": "preparation_started",
                        "unit": "per_preparation",
                        "state": "known",
                        "amount": "0.01",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    pricing = load_pricing(pfile)

    slots = [
        # Slot 1: attempt 1 HTTP retryable fail (entered), attempt 2 local_pre_send no-send!
        SlotMetricInput(
            logical_status="failed",
            logical_reason="retry_exhausted",
            evaluation_status="not_evaluated",
            quality_success=None,
            attempt_count=2,
            recovered_via_retry=False,
            admitted_ns=0,
            first_start_ns=0,
            finish_ns=1_000_000_000,
            logical_service_ns=None,
            attempts=(
                AttemptMetricInput(
                    1,
                    "endpoint",
                    0,
                    0,
                    500_000_000,
                    "failed",
                    "rate_limit",
                    None,
                    None,
                    transport_entered=True,
                    provider_invoked=True,
                ),
                AttemptMetricInput(
                    2,
                    "local_pre_send",
                    500_000_000,
                    1_000_000_000,
                    1_000_000_000,
                    "interrupted",
                    None,
                    None,
                    None,
                    transport_entered=False,
                    provider_invoked=False,
                ),
            ),
        ),
        # Slot 2: offline simulated start completing cleanly.
        SlotMetricInput(
            logical_status="completed",
            logical_reason="ok",
            evaluation_status="evaluated",
            quality_success=True,
            attempt_count=1,
            recovered_via_retry=False,
            admitted_ns=1_000_000_000,
            first_start_ns=1_000_000_000,
            finish_ns=2_000_000_000,
            logical_service_ns=1_000_000_000,
            attempts=(
                AttemptMetricInput(
                    1,
                    "offline_fixture",
                    1_000_000_000,
                    1_000_000_000,
                    2_000_000_000,
                    "completed",
                    None,
                    Usage(1_000_000, 500_000),
                    None,
                    transport_entered=False,
                    provider_invoked=True,
                ),
            ),
            evaluation_outcome="correct",
        ),
    ]
    lane = LaneMetricInput(
        prep_status="completed",
        prep_ms=7.0,
        admitted_ns=0,
        finish_ns=2_000_000_000,
        preparation_runs=3,
        preparation_ms_samples=(1.5, 2.5, 3.0),
        preparations_completed=3,
    )
    summary = compute_condition_metrics(
        strategy="lexical_rag",
        evaluator="eval-v1",
        pricing=pricing,
        provider_identity=None,
        embedding_identity=None,
        lanes=[lane],
        slots=slots,
    )
    cnt = as_object(summary["counts"])
    tim = as_object(summary["timing"])
    prep = as_object(summary["preparation"])
    econ = as_object(summary["economics"])

    assert cnt["consumed_attempt_permits"] == 3
    assert cnt["provider_invocations"] == 2
    assert cnt["observed_transport_entries"] == 1
    assert cnt["simulated_starts"] == 1
    assert cnt["no_send_attempts"] == 1
    assert cnt["total_physical_attempts"] == 2
    assert cnt["terminal_attempts"] == 2
    assert tim["attempt_starts_per_s"] == pytest.approx(1.0)
    assert tim["terminal_attempts_per_s"] == pytest.approx(1.0)
    assert tim["output_tokens_per_s"] == pytest.approx(250_000.0)
    assert prep["replicated_ms_total"] == pytest.approx(7.0)
    assert prep["preparation_events_started"] == 3
    assert prep["preparations_completed"] == 3
    # Three preparation runs * $0.01 fixed preparation charge = $0.03!
    assert as_object(econ["components"])["preparation"] == "0.03"
