"""Pure operational timing, interval-sweep concurrency, distribution, and economics math."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, localcontext

from .economics_model import format_scaled_24
from .jsonio import Json, OperationsError
from .pricing import PricingModel
from .providers import Usage
from .statistical_methods import quantile_type7, safe_mean, safe_sample_sd

_NS_PER_SECOND = 1_000_000_000
_NS_PER_MILLISECOND = 1_000_000
_SCALE_24_DEC = Decimal("1000000000000000000000000")

EVAL_V1_SUCCESS_OUTCOMES = frozenset({"correct", "justified_abstention"})
EVAL_V2_SUCCESS_OUTCOMES = frozenset({"strict_component_match", "justified_abstention"})
CODE_EXACT_SUCCESS_OUTCOMES = frozenset({"exact_match", "justified_abstention"})


@dataclass(frozen=True, slots=True)
class LaneMetricInput:
    """Normalized lane-level execution metadata for operational aggregation."""

    prep_status: str
    prep_ms: float | None
    admitted_ns: int
    finish_ns: int
    corpus_embedding_tokens: int | None = None
    corpus_embedding_cost_unknown: bool = False
    preparation_runs: int | None = None
    preparation_ms_samples: tuple[float, ...] = ()
    preparations_completed: int | None = None
    preparations_failed: int = 0
    preparations_interrupted: int = 0
    preparations_not_applicable: int = 0


@dataclass(frozen=True, slots=True)
class AttemptMetricInput:
    """Normalized physical attempt record for operational rate/sweep/economics math."""

    attempt_ordinal: int
    attempt_origin: str
    permit_admitted_ns: int
    start_ns: int
    finish_ns: int
    status: str
    failure_category: str | None
    usage: Usage | None
    cache_usage: dict[str, int] | None
    transport_entered: bool | None = None
    provider_invoked: bool = True


@dataclass(frozen=True, slots=True)
class SlotMetricInput:
    """Normalized logical slot record for operational rate and evaluation aggregation."""

    logical_status: str
    logical_reason: str
    evaluation_status: str
    quality_success: bool | None
    attempt_count: int
    recovered_via_retry: bool
    admitted_ns: int | None
    first_start_ns: int | None
    finish_ns: int | None
    logical_service_ns: int | None
    attempts: tuple[AttemptMetricInput, ...]
    query_embedding_tokens: int | None = None
    query_embedding_cost_unknown: bool = False
    evaluation_outcome: str | None = None


def _is_no_send_attempt(a: AttemptMetricInput) -> bool:
    if not a.provider_invoked or a.attempt_origin == "local_pre_send":
        return True
    if a.attempt_origin == "endpoint" and a.transport_entered is False:
        return True
    return False


def _is_http_transport_entry(a: AttemptMetricInput) -> bool:
    return (not _is_no_send_attempt(a)) and a.attempt_origin == "endpoint"


def _is_simulated_start(a: AttemptMetricInput) -> bool:
    return (not _is_no_send_attempt(a)) and a.attempt_origin in (
        "offline_fixture",
        "simulated_transport",
    )


def _is_physical_start(a: AttemptMetricInput) -> bool:
    return _is_http_transport_entry(a) or _is_simulated_start(a)


def _lane_started_prep_runs(lane: LaneMetricInput) -> int:
    if lane.preparation_runs is not None:
        return lane.preparation_runs
    return 1 if lane.prep_status in ("completed", "failed", "interrupted") else 0


def _lane_prep_ms_samples(lane: LaneMetricInput) -> tuple[float, ...]:
    if lane.preparation_ms_samples:
        return tuple(lane.preparation_ms_samples)
    if lane.prep_ms is not None and lane.prep_status == "completed":
        return (lane.prep_ms,)
    return ()


def is_quality_success(evaluator: str, outcome: str) -> bool | None:
    """Map an evaluator-specific outcome string to binary quality success or ``None``."""
    if evaluator == "none" or outcome in ("not_evaluated", "unavailable"):
        return None
    if evaluator == "eval-v1":
        return outcome in EVAL_V1_SUCCESS_OUTCOMES
    if evaluator == "eval-v2":
        return outcome in EVAL_V2_SUCCESS_OUTCOMES
    if evaluator == "code-exact-v1":
        return outcome in CODE_EXACT_SUCCESS_OUTCOMES
    raise OperationsError(f"unsupported evaluator rule: {evaluator!r}")


def _require_finite_non_neg_float(value: float | int, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise OperationsError(f"{label}: expected numeric value")
    num = float(value)
    if not math.isfinite(num) or num < 0.0:
        raise OperationsError(f"{label}: expected non-negative finite value")
    return num


def compute_distribution_summary(values_ms: Sequence[float]) -> dict[str, Json]:
    """Compute n/min/mean/p50/p95/p99/max/sd using Hyndman-Fan type-7 quantiles."""
    ordered = sorted(_require_finite_non_neg_float(v, "latency_ms") for v in values_ms)
    n = len(ordered)
    if n == 0:
        return {
            "n": 0,
            "min": None,
            "mean": None,
            "p50": None,
            "p95": None,
            "p99": None,
            "max": None,
            "sd": None,
            "quantile_method": "hyndman-fan-type-7",
            "warnings": ["empty_sample"],
        }
    warnings: list[Json] = []
    if n < 20:
        warnings.append("sparse_sample_p95_unstable")
        warnings.append("sparse_sample_p99_unstable")
    elif n < 100:
        warnings.append("sparse_sample_p99_unstable")
    return {
        "n": n,
        "min": ordered[0],
        "mean": safe_mean(ordered),
        "p50": quantile_type7(ordered, 0.50),
        "p95": quantile_type7(ordered, 0.95),
        "p99": quantile_type7(ordered, 0.99),
        "max": ordered[-1],
        "sd": safe_sample_sd(ordered),
        "quantile_method": "hyndman-fan-type-7",
        "warnings": warnings,
    }


def compute_interval_concurrency(
    intervals: Sequence[tuple[int, int]],
    *,
    window_start_ns: int | None = None,
    window_end_ns: int | None = None,
) -> dict[str, Json]:
    """Compute exact peak and time-weighted active concurrency over half-open ``[start, end)``.

    Equal timestamps process interval ends (``-1``) before starts (``+1``), matching exact
    half-open non-overlapping interval boundaries. Zero-duration intervals are counted separately.
    """
    events: list[tuple[int, int]] = []
    zero_duration_count = 0
    positive_count = 0
    min_start: int | None = None
    max_end: int | None = None

    for raw_start, raw_end in intervals:
        if raw_end < raw_start:
            raise OperationsError("interval end_ns must be >= start_ns")
        if raw_end == raw_start:
            zero_duration_count += 1
            continue
        positive_count += 1
        events.append((raw_start, 1))
        events.append((raw_end, -1))
        if min_start is None or raw_start < min_start:
            min_start = raw_start
        if max_end is None or raw_end > max_end:
            max_end = raw_end

    if window_start_ns is not None and window_end_ns is not None:
        if window_end_ns < window_start_ns:
            raise OperationsError("window_end_ns must be >= window_start_ns")
        span_ns = window_end_ns - window_start_ns
    elif min_start is not None and max_end is not None:
        span_ns = max_end - min_start
    else:
        span_ns = 0

    if not events:
        return {
            "interval_count": len(intervals),
            "positive_interval_count": 0,
            "zero_duration_intervals": zero_duration_count,
            "peak_active": 0,
            "time_weighted_avg": None,
            "span_ns": span_ns,
        }

    # Sort by (timestamp, delta) so -1 (end) always runs strictly before +1 (start) at ties.
    events.sort(key=lambda item: (item[0], item[1]))
    active = 0
    peak = 0
    area_ns = 0
    prev_ts: int | None = None
    idx = 0
    total_events = len(events)

    while idx < total_events:
        ts = events[idx][0]
        if prev_ts is not None and ts > prev_ts and active > 0:
            area_ns += active * (ts - prev_ts)
        while idx < total_events and events[idx][0] == ts:
            active += events[idx][1]
            idx += 1
        if active > peak:
            peak = active
        prev_ts = ts

    tw_avg = (area_ns / span_ns) if span_ns > 0 else None
    return {
        "interval_count": len(intervals),
        "positive_interval_count": positive_count,
        "zero_duration_intervals": zero_duration_count,
        "peak_active": peak,
        "time_weighted_avg": tw_avg,
        "span_ns": span_ns,
    }


def _divide_scaled_24_to_decimal_str(scaled_24: int, divisor: int) -> str:
    """Divide exact 10^-24 integer cost by positive integer divisor and return decimal string."""
    with localcontext() as ctx:
        ctx.prec = 60
        value = Decimal(scaled_24) / _SCALE_24_DEC / Decimal(divisor)
        return _format_decimal_clean(value.quantize(Decimal("0.000000000000000000000001")))


def _format_decimal_clean(value: Decimal) -> str:
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def compute_operational_economics(
    *,
    pricing: PricingModel | None,
    strategy: str,
    provider_identity: tuple[str, str] | None,
    embedding_identity: tuple[str, str] | None,
    lanes: Sequence[LaneMetricInput],
    slots: Sequence[SlotMetricInput],
    quality_success_count: int,
    evaluation_available: bool,
) -> dict[str, Json]:
    """Compute exact 10^-24 operational cost totals, breakdowns, provenance, and CPS."""
    if pricing is None:
        return {
            "state": "unavailable",
            "reason": "no_pricing_schedule",
            "currency": None,
            "pricing_id": None,
            "pricing_version": None,
            "complete_total": None,
            "known_subtotal": None,
            "missing_usage_attempts": 0,
            "incomplete_reasons": ["no_pricing_schedule"],
            "components": {},
            "provenance_totals": {},
            "cost_per_success": {
                "state": "unavailable",
                "currency": None,
                "value": None,
                "reason": "no_pricing_schedule",
            },
            "cost_per_attempt": {
                "state": "unavailable",
                "currency": None,
                "value": None,
                "reason": "no_pricing_schedule",
            },
        }

    # Check pricing bindings compatibility when explicitly declared in schedule.
    if pricing.bindings is not None:
        if pricing.bindings.generation is not None and provider_identity is not None:
            gen_kind, gen_model = provider_identity
            bind_gen = pricing.bindings.generation
            if bind_gen.provider_kind != gen_kind or bind_gen.model != gen_model:
                return _unavailable_economics(
                    pricing, "pricing_binding_mismatch", len(slots), slots
                )
        if (
            strategy == "dense_rag"
            and pricing.bindings.embedding is not None
            and embedding_identity is not None
        ):
            emb_kind, emb_model = embedding_identity
            bind_emb = pricing.bindings.embedding
            if bind_emb.provider_kind != emb_kind or bind_emb.model != emb_model:
                return _unavailable_economics(
                    pricing, "pricing_binding_mismatch", len(slots), slots
                )

    currency = pricing.currency
    incomplete_reasons: list[Json] = []
    missing_usage_attempts = 0
    prep_scaled = 0
    query_emb_scaled = 0
    ordinary_gen_scaled = 0
    cache_write_scaled = 0
    cache_read_scaled = 0
    fixed_infra_scaled = 0
    provenance_scaled: dict[str, int] = {}

    def _add_incomplete(reason: str) -> None:
        if reason not in incomplete_reasons:
            incomplete_reasons.append(reason)

    def _require_token_rate(category: str) -> int | None:
        if category in pricing.excluded_categories:
            return None
        spec = pricing.token_rates.get(category)
        if spec is None or spec.state != "known" or spec.rate_scaled_18 is None:
            return None
        return spec.rate_scaled_18

    # 1. Replicated per-preparation / rebuild accounting (isolated from query attempts).
    started_prep_events = sum(_lane_started_prep_runs(lane) for lane in lanes)
    for lane in lanes:
        if strategy == "dense_rag":
            if lane.corpus_embedding_cost_unknown:
                _add_incomplete("corpus_embedding_usage_missing")
            elif lane.corpus_embedding_tokens is not None and lane.corpus_embedding_tokens > 0:
                if "corpus_embeddings" not in pricing.excluded_categories:
                    rate = _require_token_rate("corpus_embeddings")
                    if rate is None:
                        _add_incomplete("missing_corpus_embeddings_rate")
                    else:
                        c_prep = lane.corpus_embedding_tokens * rate
                        prep_scaled += c_prep
                        provenance_scaled["offline_fixture"] = (
                            provenance_scaled.get("offline_fixture", 0) + c_prep
                        )

    for charge in pricing.fixed_charges:
        if (
            charge.trigger in pricing.excluded_triggers
            or charge.category in pricing.excluded_categories
        ):
            continue
        if charge.trigger == "preparation_started":
            if started_prep_events > 0:
                if charge.state != "known" or charge.amount_scaled_24 is None:
                    _add_incomplete("unknown_preparation_fixed_charge")
                else:
                    c_fixed_prep = started_prep_events * charge.amount_scaled_24
                    prep_scaled += c_fixed_prep
                    provenance_scaled["estimated"] = (
                        provenance_scaled.get("estimated", 0) + c_fixed_prep
                    )
        elif charge.trigger == "configured_strategy_workload":
            if charge.state != "known" or charge.amount_scaled_24 is None:
                _add_incomplete("unknown_workload_fixed_charge")
            else:
                fixed_infra_scaled += charge.amount_scaled_24
                provenance_scaled["estimated"] = (
                    provenance_scaled.get("estimated", 0) + charge.amount_scaled_24
                )
        elif charge.trigger == "query_started":
            admitted_slot_count = sum(
                1
                for s in slots
                if s.admitted_ns is not None and s.logical_reason != "rebuild_failed"
            )
            if admitted_slot_count > 0:
                if charge.state != "known" or charge.amount_scaled_24 is None:
                    _add_incomplete("unknown_query_fixed_charge")
                else:
                    c_fixed_q = admitted_slot_count * charge.amount_scaled_24
                    fixed_infra_scaled += c_fixed_q
                    provenance_scaled["estimated"] = (
                        provenance_scaled.get("estimated", 0) + c_fixed_q
                    )
        elif charge.trigger == "generation_attempted":
            attempt_total = sum(1 for s in slots for a in s.attempts if _is_physical_start(a))
            if attempt_total > 0:
                if charge.state != "known" or charge.amount_scaled_24 is None:
                    _add_incomplete("unknown_attempt_fixed_charge")
                else:
                    c_fixed_att = attempt_total * charge.amount_scaled_24
                    fixed_infra_scaled += c_fixed_att
                    provenance_scaled["estimated"] = (
                        provenance_scaled.get("estimated", 0) + c_fixed_att
                    )

    # 2. Query embeddings & ALL started physical generation attempts (excluding no-send blocks).
    total_physical_attempts = 0
    for slot in slots:
        if strategy == "dense_rag":
            if slot.query_embedding_cost_unknown:
                _add_incomplete("query_embedding_usage_missing")
            elif slot.query_embedding_tokens is not None and slot.query_embedding_tokens > 0:
                if "query_embeddings" not in pricing.excluded_categories:
                    q_rate = _require_token_rate("query_embeddings")
                    if q_rate is None:
                        _add_incomplete("missing_query_embeddings_rate")
                    else:
                        c_qemb = slot.query_embedding_tokens * q_rate
                        query_emb_scaled += c_qemb
                        provenance_scaled["offline_fixture"] = (
                            provenance_scaled.get("offline_fixture", 0) + c_qemb
                        )

        for attempt in slot.attempts:
            if not _is_physical_start(attempt):
                continue
            total_physical_attempts += 1
            origin = attempt.attempt_origin
            if attempt.usage is None:
                missing_usage_attempts += 1
                _add_incomplete("attempt_usage_missing")
                continue

            attempt_cost = 0
            in_rate = _require_token_rate("generation_input")
            out_rate = _require_token_rate("generation_output")

            cache_parts = attempt.cache_usage
            uses_cache_split = cache_parts is not None and (
                cache_parts.get("write", 0) > 0 or cache_parts.get("read", 0) > 0
            )
            if uses_cache_split and cache_parts is not None:
                ordinary_toks = cache_parts.get("ordinary", 0)
                write_toks = cache_parts.get("write", 0)
                read_toks = cache_parts.get("read", 0)
                output_toks: int | None = cache_parts.get("output")
                if output_toks is None:
                    output_toks = attempt.usage.output_tokens

                if ordinary_toks > 0 and "generation_input" not in pricing.excluded_categories:
                    if in_rate is None:
                        _add_incomplete("missing_generation_input_rate")
                    else:
                        c = ordinary_toks * in_rate
                        ordinary_gen_scaled += c
                        attempt_cost += c
                if write_toks > 0 and "generation_cache_write" not in pricing.excluded_categories:
                    w_rate = _require_token_rate("generation_cache_write")
                    if w_rate is None:
                        _add_incomplete("missing_cache_write_rate")
                    else:
                        c = write_toks * w_rate
                        cache_write_scaled += c
                        attempt_cost += c
                if read_toks > 0 and "generation_cache_read" not in pricing.excluded_categories:
                    r_rate = _require_token_rate("generation_cache_read")
                    if r_rate is None:
                        _add_incomplete("missing_cache_read_rate")
                    else:
                        c = read_toks * r_rate
                        cache_read_scaled += c
                        attempt_cost += c
                if output_toks is None:
                    missing_usage_attempts += 1
                    _add_incomplete("attempt_output_usage_missing")
                elif output_toks > 0 and "generation_output" not in pricing.excluded_categories:
                    if out_rate is None:
                        _add_incomplete("missing_generation_output_rate")
                    else:
                        c = output_toks * out_rate
                        ordinary_gen_scaled += c
                        attempt_cost += c
            else:
                in_toks = attempt.usage.input_tokens
                out_toks = attempt.usage.output_tokens
                if in_toks is None or out_toks is None:
                    missing_usage_attempts += 1
                    _add_incomplete("attempt_usage_incomplete")
                if in_toks is not None and in_toks > 0:
                    if "generation_input" not in pricing.excluded_categories:
                        if in_rate is None:
                            _add_incomplete("missing_generation_input_rate")
                        else:
                            c = in_toks * in_rate
                            ordinary_gen_scaled += c
                            attempt_cost += c
                if out_toks is not None and out_toks > 0:
                    if "generation_output" not in pricing.excluded_categories:
                        if out_rate is None:
                            _add_incomplete("missing_generation_output_rate")
                        else:
                            c = out_toks * out_rate
                            ordinary_gen_scaled += c
                            attempt_cost += c

            provenance_scaled[origin] = provenance_scaled.get(origin, 0) + attempt_cost

    known_subtotal_scaled = (
        prep_scaled
        + query_emb_scaled
        + ordinary_gen_scaled
        + cache_write_scaled
        + cache_read_scaled
        + fixed_infra_scaled
    )
    complete = len(incomplete_reasons) == 0
    known_subtotal_str = format_scaled_24(known_subtotal_scaled)
    complete_total_str: str | None = known_subtotal_str if complete else None
    state = "complete" if complete else ("partial" if known_subtotal_scaled > 0 else "unavailable")

    if not complete:
        cps: dict[str, Json] = {
            "state": "unavailable",
            "currency": currency,
            "value": None,
            "reason": "incomplete_total_cost",
        }
        cpa: dict[str, Json] = {
            "state": "unavailable",
            "currency": currency,
            "value": None,
            "reason": "incomplete_total_cost",
        }
    else:
        if not evaluation_available:
            cps = {
                "state": "unavailable",
                "currency": currency,
                "value": None,
                "reason": "evaluation_unavailable",
            }
        elif quality_success_count <= 0:
            cps = {
                "state": "undefined",
                "currency": currency,
                "value": None,
                "reason": "zero_quality_successes",
            }
        else:
            cps = {
                "state": "known",
                "currency": currency,
                "value": _divide_scaled_24_to_decimal_str(
                    known_subtotal_scaled, quality_success_count
                ),
                "reason": None,
            }

        if total_physical_attempts <= 0:
            cpa = {
                "state": "undefined",
                "currency": currency,
                "value": None,
                "reason": "zero_physical_attempts",
            }
        else:
            cpa = {
                "state": "known",
                "currency": currency,
                "value": _divide_scaled_24_to_decimal_str(
                    known_subtotal_scaled, total_physical_attempts
                ),
                "reason": None,
            }

    return {
        "state": state,
        "reason": None if complete else incomplete_reasons[0],
        "currency": currency,
        "pricing_id": pricing.pricing_id,
        "pricing_version": pricing.version,
        "complete_total": complete_total_str,
        "known_subtotal": known_subtotal_str,
        "missing_usage_attempts": missing_usage_attempts,
        "incomplete_reasons": incomplete_reasons,
        "components": {
            "preparation": format_scaled_24(prep_scaled),
            "query_embedding": format_scaled_24(query_emb_scaled),
            "generation_ordinary": format_scaled_24(ordinary_gen_scaled),
            "cache_write": format_scaled_24(cache_write_scaled),
            "cache_read": format_scaled_24(cache_read_scaled),
            "fixed_infrastructure": format_scaled_24(fixed_infra_scaled),
        },
        "provenance_totals": {k: format_scaled_24(v) for k, v in sorted(provenance_scaled.items())},
        "cost_per_success": cps,
        "cost_per_attempt": cpa,
    }


def _unavailable_economics(
    pricing: PricingModel,
    reason: str,
    slot_count: int,
    slots: Sequence[SlotMetricInput],
) -> dict[str, Json]:
    del slot_count
    missing_usage = sum(
        1
        for slot in slots
        for attempt in slot.attempts
        if _is_physical_start(attempt) and attempt.usage is None
    )
    return {
        "state": "unavailable",
        "reason": reason,
        "currency": pricing.currency,
        "pricing_id": pricing.pricing_id,
        "pricing_version": pricing.version,
        "complete_total": None,
        "known_subtotal": None,
        "missing_usage_attempts": missing_usage,
        "incomplete_reasons": [reason],
        "components": {},
        "provenance_totals": {},
        "cost_per_success": {
            "state": "unavailable",
            "currency": pricing.currency,
            "value": None,
            "reason": reason,
        },
        "cost_per_attempt": {
            "state": "unavailable",
            "currency": pricing.currency,
            "value": None,
            "reason": reason,
        },
    }


def compute_condition_metrics(
    *,
    strategy: str,
    evaluator: str,
    pricing: PricingModel | None,
    provider_identity: tuple[str, str] | None,
    embedding_identity: tuple[str, str] | None,
    lanes: Sequence[LaneMetricInput],
    slots: Sequence[SlotMetricInput],
    window_override_ns: tuple[int, int] | None = None,
) -> dict[str, Json]:
    """Derive pure operational timings, sweeps, quantiles, reliability, and economics."""
    scheduled_slots = len(slots)
    completed_slots = sum(1 for s in slots if s.logical_status == "completed")
    failed_slots = sum(1 for s in slots if s.logical_status == "failed")
    incompatible_slots = sum(1 for s in slots if s.logical_status == "incompatible")
    skipped_slots = sum(1 for s in slots if s.logical_status == "skipped")
    interrupted_slots = sum(1 for s in slots if s.logical_status == "interrupted")
    unstarted_slots = sum(1 for s in slots if s.logical_status == "unstarted")
    admitted_slots = sum(
        1
        for s in slots
        if s.admitted_ns is not None
        and s.logical_status not in ("unstarted",)
        and s.logical_reason != "rebuild_failed"
    )
    attempts: list[AttemptMetricInput] = [a for s in slots for a in s.attempts]
    consumed_attempt_permits = len(attempts)
    provider_invocations = sum(1 for a in attempts if a.provider_invoked)
    observed_transport_entries = sum(1 for a in attempts if _is_http_transport_entry(a))
    simulated_starts = sum(1 for a in attempts if _is_simulated_start(a))
    no_send_attempts = sum(1 for a in attempts if _is_no_send_attempt(a))
    started_attempts = [a for a in attempts if _is_physical_start(a)]

    attempted_slots = sum(1 for s in slots if any(_is_physical_start(a) for a in s.attempts))
    total_physical_attempts = len(started_attempts)
    completed_attempts = sum(1 for a in started_attempts if a.status == "completed")
    failed_attempts = sum(1 for a in started_attempts if a.status == "failed")
    terminal_attempts = completed_attempts + failed_attempts
    interrupted_attempts = sum(1 for a in attempts if a.status == "interrupted")
    rate_limit_failures = sum(
        1 for a in started_attempts if a.status == "failed" and a.failure_category == "rate_limit"
    )
    timeout_failures = sum(
        1 for a in started_attempts if a.status == "failed" and a.failure_category == "timeout"
    )
    fatal_failures = sum(
        1
        for a in attempts
        if a.status == "failed" and a.failure_category in ("authentication", "access_denied")
    )
    recovered_via_retry_slots = sum(1 for s in slots if s.recovered_via_retry)
    retry_attempts = sum(
        max(0, sum(1 for a in s.attempts if _is_physical_start(a)) - 1) for s in slots
    )
    initial_failure_slots = sum(
        1
        for s in slots
        if any(_is_physical_start(a) for a in s.attempts)
        and next(a for a in s.attempts if _is_physical_start(a)).status == "failed"
    )

    evaluated_slots = [s for s in slots if s.evaluation_status == "evaluated"]
    quality_success_count = sum(1 for s in evaluated_slots if s.quality_success is True)
    quality_failure_count = len(evaluated_slots) - quality_success_count
    evaluation_unavailable_slots = sum(1 for s in slots if s.evaluation_status == "unavailable")
    justified_abstention_count = sum(
        1 for s in evaluated_slots if s.evaluation_outcome == "justified_abstention"
    )
    evaluation_available = evaluator != "none" and evaluation_unavailable_slots == 0

    known_output_tokens_total = 0
    known_output_token_attempt_count = 0
    completed_started = [a for a in started_attempts if a.status == "completed"]
    for a in completed_started:
        out_tok: int | None = None
        if a.cache_usage is not None and isinstance(a.cache_usage.get("output"), int):
            out_tok = int(a.cache_usage["output"])
        elif a.usage is not None and a.usage.output_tokens is not None:
            out_tok = a.usage.output_tokens
        if out_tok is not None:
            known_output_token_attempt_count += 1
            known_output_tokens_total += out_tok

    if not completed_started or known_output_token_attempt_count == 0:
        output_token_completeness = "unavailable"
    elif known_output_token_attempt_count < len(completed_started):
        output_token_completeness = "partial"
    else:
        output_token_completeness = "complete"

    if window_override_ns is not None:
        phase_start_ns, phase_finish_ns = window_override_ns
        if phase_finish_ns < phase_start_ns:
            raise OperationsError("window_override_ns finish must be >= start")
    elif lanes:
        phase_start_ns = min(lane.admitted_ns for lane in lanes)
        phase_finish_ns = max(lane.finish_ns for lane in lanes)
    elif attempts:
        phase_start_ns = min(a.start_ns for a in attempts)
        phase_finish_ns = max(a.finish_ns for a in attempts)
    else:
        phase_start_ns = 0
        phase_finish_ns = 0

    phase_makespan_ns = max(0, phase_finish_ns - phase_start_ns)
    phase_makespan_s = phase_makespan_ns / _NS_PER_SECOND

    lane_intervals = [(lane.admitted_ns, lane.finish_ns) for lane in lanes]
    attempt_intervals = [(a.start_ns, a.finish_ns) for a in started_attempts]
    lane_sweep = compute_interval_concurrency(
        lane_intervals,
        window_start_ns=phase_start_ns if lane_intervals else None,
        window_end_ns=phase_finish_ns if lane_intervals else None,
    )
    attempt_sweep = compute_interval_concurrency(
        attempt_intervals,
        window_start_ns=phase_start_ns if attempt_intervals else None,
        window_end_ns=phase_finish_ns if attempt_intervals else None,
    )

    logical_service_ms_values = [
        s.logical_service_ns / _NS_PER_MILLISECOND
        for s in slots
        if s.logical_status == "completed" and s.logical_service_ns is not None
    ]
    logical_service_right_censored_count = sum(
        1
        for s in slots
        if s.logical_status == "interrupted"
        or (s.logical_status == "skipped" and s.admitted_ns is not None)
    )
    attempt_success_ms_values = [
        max(0, a.finish_ns - a.start_ns) / _NS_PER_MILLISECOND
        for a in started_attempts
        if a.status == "completed"
    ]
    attempt_failed_ms_values = [
        max(0, a.finish_ns - a.start_ns) / _NS_PER_MILLISECOND
        for a in started_attempts
        if a.status == "failed"
    ]
    attempt_incomplete_count = interrupted_attempts
    prep_ms_values: list[float] = [
        sample for lane in lanes for sample in _lane_prep_ms_samples(lane)
    ]
    queue_delay_ms_values = [
        max(0, s.first_start_ns - s.admitted_ns) / _NS_PER_MILLISECOND
        for s in slots
        if s.admitted_ns is not None
        and s.first_start_ns is not None
        and any(_is_physical_start(a) for a in s.attempts)
    ]

    prep_replicated_ms_total = math.fsum(prep_ms_values)
    prep_lanes_completed = sum(1 for lane in lanes if lane.prep_status == "completed")
    prep_lanes_failed = sum(1 for lane in lanes if lane.prep_status == "failed")
    prep_lanes_na = sum(1 for lane in lanes if lane.prep_status == "not_applicable")
    prep_lanes_interrupted = sum(
        1 for lane in lanes if lane.prep_status in ("interrupted", "skipped", "unstarted")
    )
    preparation_events_started = sum(_lane_started_prep_runs(lane) for lane in lanes)
    preparations_completed = sum(
        (
            lane.preparations_completed
            if lane.preparations_completed is not None
            else (1 if lane.prep_status == "completed" else 0)
        )
        for lane in lanes
    )
    preparations_failed = sum(
        (
            lane.preparations_failed
            if lane.preparations_completed is not None
            else (1 if lane.prep_status == "failed" else 0)
        )
        for lane in lanes
    )
    preparations_interrupted = sum(
        (
            lane.preparations_interrupted
            if lane.preparations_completed is not None
            else (1 if lane.prep_status in ("interrupted", "skipped", "unstarted") else 0)
        )
        for lane in lanes
    )
    preparations_na = sum(
        (
            lane.preparations_not_applicable
            if lane.preparations_completed is not None
            else (1 if lane.prep_status == "not_applicable" else 0)
        )
        for lane in lanes
    )

    throughput = (completed_slots / phase_makespan_s) if phase_makespan_ns > 0 else None
    goodput = (
        (quality_success_count / phase_makespan_s)
        if phase_makespan_ns > 0 and evaluation_available
        else None
    )
    scheduled_success_fraction = (
        (quality_success_count / scheduled_slots)
        if scheduled_slots > 0 and evaluation_available
        else None
    )
    execution_completion_fraction = (
        (completed_slots / scheduled_slots) if scheduled_slots > 0 else None
    )
    attempt_starts_per_s = (
        (total_physical_attempts / phase_makespan_s) if phase_makespan_ns > 0 else None
    )
    terminal_attempts_per_s = (
        (terminal_attempts / phase_makespan_s) if phase_makespan_ns > 0 else None
    )
    output_tokens_per_s = (
        (known_output_tokens_total / phase_makespan_s)
        if phase_makespan_ns > 0 and known_output_token_attempt_count > 0
        else None
    )
    retry_amplification = (
        (total_physical_attempts / attempted_slots) if attempted_slots > 0 else None
    )
    retry_recovery_rate = (
        (recovered_via_retry_slots / initial_failure_slots) if initial_failure_slots > 0 else None
    )
    rate_limit_failure_rate = (
        (rate_limit_failures / total_physical_attempts) if total_physical_attempts > 0 else None
    )
    timeout_failure_rate = (
        (timeout_failures / total_physical_attempts) if total_physical_attempts > 0 else None
    )

    economics = compute_operational_economics(
        pricing=pricing,
        strategy=strategy,
        provider_identity=provider_identity,
        embedding_identity=embedding_identity,
        lanes=lanes,
        slots=slots,
        quality_success_count=quality_success_count,
        evaluation_available=evaluation_available,
    )

    return {
        "counts": {
            "scheduled_slots": scheduled_slots,
            "admitted_slots": admitted_slots,
            "attempted_slots": attempted_slots,
            "completed_slots": completed_slots,
            "failed_slots": failed_slots,
            "incompatible_slots": incompatible_slots,
            "skipped_slots": skipped_slots,
            "interrupted_slots": interrupted_slots,
            "unstarted_slots": unstarted_slots,
            "evaluated_slots": len(evaluated_slots),
            "quality_success_count": quality_success_count,
            "quality_failure_count": quality_failure_count,
            "evaluation_unavailable_slots": evaluation_unavailable_slots,
            "justified_abstention_count": justified_abstention_count,
            "consumed_attempt_permits": consumed_attempt_permits,
            "provider_invocations": provider_invocations,
            "observed_transport_entries": observed_transport_entries,
            "simulated_starts": simulated_starts,
            "no_send_attempts": no_send_attempts,
            "total_physical_attempts": total_physical_attempts,
            "completed_attempts": completed_attempts,
            "failed_attempts": failed_attempts,
            "terminal_attempts": terminal_attempts,
            "interrupted_attempts": interrupted_attempts,
            "rate_limit_failures": rate_limit_failures,
            "timeout_failures": timeout_failures,
            "fatal_failures": fatal_failures,
            "retry_attempts": retry_attempts,
            "recovered_via_retry_slots": recovered_via_retry_slots,
            "initial_failure_slots": initial_failure_slots,
            "known_output_tokens_total": known_output_tokens_total,
            "known_output_token_attempt_count": known_output_token_attempt_count,
            "output_token_population_completeness": output_token_completeness,
        },
        "timing": {
            "phase_start_ns": phase_start_ns,
            "phase_finish_ns": phase_finish_ns,
            "phase_makespan_ns": phase_makespan_ns,
            "phase_makespan_s": phase_makespan_s,
            "execution_completion_fraction": execution_completion_fraction,
            "completion_throughput_per_s": throughput,
            "goodput_per_s": goodput,
            "scheduled_success_fraction": scheduled_success_fraction,
            "attempt_starts_per_s": attempt_starts_per_s,
            "terminal_attempts_per_s": terminal_attempts_per_s,
            "output_tokens_per_s": output_tokens_per_s,
            "output_tokens_throughput_completeness": output_token_completeness,
            "retry_amplification": retry_amplification,
            "retry_recovery_rate": retry_recovery_rate,
            "rate_limit_failure_rate": rate_limit_failure_rate,
            "timeout_failure_rate": timeout_failure_rate,
        },
        "concurrency": {
            "peak_active_lanes": lane_sweep["peak_active"],
            "tw_avg_active_lanes": lane_sweep["time_weighted_avg"],
            "zero_duration_lane_intervals": lane_sweep["zero_duration_intervals"],
            "peak_active_attempts": attempt_sweep["peak_active"],
            "tw_avg_active_attempts": attempt_sweep["time_weighted_avg"],
            "zero_duration_attempt_intervals": attempt_sweep["zero_duration_intervals"],
        },
        "preparation": {
            "replicated_ms_total": prep_replicated_ms_total,
            "lanes_completed": prep_lanes_completed,
            "lanes_failed": prep_lanes_failed,
            "lanes_not_applicable": prep_lanes_na,
            "lanes_interrupted": prep_lanes_interrupted,
            "preparation_events_started": preparation_events_started,
            "preparations_completed": preparations_completed,
            "preparations_failed": preparations_failed,
            "preparations_interrupted": preparations_interrupted,
            "preparations_not_applicable": preparations_na,
        },
        "distributions": {
            "logical_service_ms": compute_distribution_summary(logical_service_ms_values),
            "logical_service_right_censored_count": logical_service_right_censored_count,
            "attempt_success_ms": compute_distribution_summary(attempt_success_ms_values),
            "attempt_failed_ms": compute_distribution_summary(attempt_failed_ms_values),
            "attempt_incomplete_count": attempt_incomplete_count,
            "preparation_lane_ms": compute_distribution_summary(prep_ms_values),
            "queue_admission_delay_ms": compute_distribution_summary(queue_delay_ms_values),
        },
        "economics": economics,
    }
