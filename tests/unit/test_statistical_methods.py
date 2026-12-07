"""Unit tests for pure Feature 013 statistical methods and independent exact oracles."""

from __future__ import annotations

import hashlib
import math
import random
from fractions import Fraction
from itertools import product

import pytest

from contextra.jsonio import StatisticsError, canonical
from contextra.statistical_methods import (
    BOOTSTRAP_METHOD,
    BREAK_EVEN_METHOD,
    HOLM_METHOD,
    MCNEMAR_METHOD,
    PARETO_METHOD,
    PERMUTATION_METHOD,
    RNG_ALGORITHM,
    HypothesisInput,
    PairedBlockObservation,
    ParetoArmPoint,
    Random53RejectionRNG,
    binary_sensitivity_bounds,
    compute_paired_bootstrap_raw,
    conditional_point_pareto,
    derive_contrast_seed,
    holm_step_down,
    linear_scoped_cost_breakeven,
    mcnemar_exact_conditional,
    paired_effect_summary,
    paired_percentile_bootstrap,
    paired_sign_flip_permutation,
    quantile_type7,
    reduce_unit_clusters,
    safe_mean,
    safe_sample_sd,
    summarize_distribution,
)


def _oracle_type7(sorted_vals: list[float], p: float) -> float:
    n = len(sorted_vals)
    h = (n - 1) * p
    j = math.floor(h)
    g = h - j
    if j >= n - 1:
        return sorted_vals[-1]
    return sorted_vals[j] + g * (sorted_vals[j + 1] - sorted_vals[j])


def _oracle_seed(base_seed: int, contrast_id: str, method_id: str) -> int:
    payload = canonical(
        {
            "algorithm": RNG_ALGORITHM,
            "contrast_id": contrast_id,
            "method_id": method_id,
            "seed": base_seed,
        }
    )
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest(), "big")


def test_safe_mean_sd_and_quantiles_match_independent_reference() -> None:
    vals = [10.0, 2.0, 4.0, 8.0, 6.0]
    assert safe_mean(vals) == pytest.approx(6.0, abs=1e-12)
    assert safe_sample_sd(vals) == pytest.approx(math.sqrt(10.0), abs=1e-12)
    assert safe_sample_sd([5.0]) is None
    with pytest.raises(StatisticsError):
        safe_mean([])
    with pytest.raises(StatisticsError):
        safe_mean([float("nan")])
    with pytest.raises(StatisticsError):
        safe_mean([True])

    s = sorted(vals)
    for prob in (0.0, 0.25, 0.5, 0.75, 1.0):
        assert quantile_type7(vals, prob) == pytest.approx(_oracle_type7(s, prob), abs=1e-12)

    # Overflow-safe mean near 1e308
    huge = [1e308, 1e308, 1e308]
    assert safe_mean(huge) == pytest.approx(1e308, rel=1e-12)

    summary = summarize_distribution(vals)
    assert summary["n"] == 5
    assert summary["median"] == pytest.approx(6.0)
    assert summary["iqr"] == pytest.approx(4.0)
    assert summary["p05"] is not None
    assert summary["p95"] is not None


def test_cluster_unit_reduction_equal_hierarchy_and_reordering_invariance() -> None:
    # Two clusters:
    # c1 has 2 questions: q1 (2 blocks: +1.0, +3.0 -> q mean +2.0) and q2 (1 block: +4.0)
    #   -> c1 mean delta = (2 + 4)/2 = 3.0
    # c2 has 1 question q3 (1 block: +1.0)
    #   -> c2 mean delta = 1.0
    # Unit-weighted (equal cluster) delta = (3.0 + 1.0)/2 = 2.0
    # Question-weighted (equal question) delta = (2.0 + 4.0 + 1.0)/3 = 7/3
    # Raw pair mean delta = (1 + 3 + 4 + 1)/4 = 2.25
    obs = [
        PairedBlockObservation("c1", "q1", "b1", 10.0, 11.0),
        PairedBlockObservation("c1", "q1", "b2", 10.0, 13.0),
        PairedBlockObservation("c1", "q2", "b1", 10.0, 14.0),
        PairedBlockObservation("c2", "q3", "b1", 10.0, 11.0),
    ]
    red1 = reduce_unit_clusters(obs)
    red2 = reduce_unit_clusters(list(reversed(obs)))
    assert red1.raw_pairs_count == 4
    assert red1.question_count == 3
    assert red1.cluster_count == 2
    assert red1.unit_weighted_mean_delta == pytest.approx(2.0, abs=1e-12)
    assert red1.question_weighted_mean_delta == pytest.approx(7.0 / 3.0, abs=1e-12)
    assert red1.unit_deltas == red2.unit_deltas
    assert red1.unit_ids == ("c1", "c2")

    eff = paired_effect_summary(
        [10.0, 10.0, 10.0, 10.0],
        [11.0, 13.0, 14.0, 11.0],
        metric_direction="higher_better",
        is_binary=False,
        is_proportion=False,
        is_ratio_scale=False,
        unit_deltas=red1.unit_deltas,
        include_dz=True,
    )
    assert eff["mean_delta_b_minus_a"] == pytest.approx(2.25, abs=1e-12)
    assert eff["paired_dz"] is not None
    assert eff["median_delta_b_minus_a"] == pytest.approx(2.0, abs=1e-12)


def test_golden_rng_determinism_matches_spec_on_python_runtime() -> None:
    seed = derive_contrast_seed(42, "cnt-golden", BOOTSTRAP_METHOD)
    assert seed == _oracle_seed(42, "cnt-golden", BOOTSTRAP_METHOD)
    rng = Random53RejectionRNG(seed)
    ref = random.Random(seed)

    # Golden independent draw check using exact spec algorithm
    for _ in range(10):
        r_ref = int(ref.random() * (1 << 53))
        assert rng.draw_53bit() == r_ref

    rng2 = Random53RejectionRNG(seed)
    idx_samples = [rng2.draw_index(17) for _ in range(25)]
    signs = [rng2.draw_sign() for _ in range(25)]
    assert all(0 <= i < 17 for i in idx_samples)
    assert all(s in (-1, 1) for s in signs)


def test_paired_percentile_bootstrap_guards_and_degeneracy() -> None:
    # n = 19 suppressed publicly, allowed only on internal raw helper
    deltas_19 = [float(i) for i in range(19)]
    res_19 = paired_percentile_bootstrap(
        deltas_19, base_seed=0, contrast_id="c19", confidence=0.95, iterations=1000
    )
    assert res_19["status"] == "not_eligible"
    assert res_19["reason"] == "insufficient_independent_units_min_20"
    assert res_19["ci_low"] is None
    raw_19 = compute_paired_bootstrap_raw(
        deltas_19, base_seed=0, contrast_id="c19", confidence=0.95, iterations=1000
    )
    assert raw_19["status"] == "computed"
    assert float(raw_19["ci_low"]) <= float(raw_19["observed_mean"]) <= float(raw_19["ci_high"])  # type: ignore[arg-type]

    # n = 20 runs and warns (20 <= n <= 49)
    deltas_20 = [float(i + 1) for i in range(20)]
    res_20 = paired_percentile_bootstrap(
        deltas_20, base_seed=7, contrast_id="c20", confidence=0.95, iterations=1000
    )
    assert res_20["status"] == "computed"
    assert "small_sample_20_49" in res_20["warnings"]  # type: ignore[operator]
    # Monotonic nesting between 90% and 99% confidence for same seed
    res_90 = paired_percentile_bootstrap(
        deltas_20, base_seed=7, contrast_id="c20", confidence=0.90, iterations=1000
    )
    res_99 = paired_percentile_bootstrap(
        deltas_20, base_seed=7, contrast_id="c20", confidence=0.99, iterations=1000
    )
    assert float(res_99["ci_low"]) <= float(res_90["ci_low"])  # type: ignore[arg-type]
    assert float(res_90["ci_high"]) <= float(res_99["ci_high"])  # type: ignore[arg-type]

    # n = 50 has no <50 warning
    deltas_50 = [float((i % 7) - 3) for i in range(50)]
    res_50 = paired_percentile_bootstrap(
        deltas_50, base_seed=1, contrast_id="c50", confidence=0.95, iterations=1000
    )
    assert res_50["status"] == "computed"
    assert "small_sample_20_49" not in res_50["warnings"]  # type: ignore[operator]

    # Degenerate zero-variance distribution suppressed
    zeros = [0.0] * 25
    deg = paired_percentile_bootstrap(zeros, base_seed=0, contrast_id="deg", iterations=1000)
    assert deg["status"] == "unavailable"
    assert deg["reason"] == "degenerate_distribution"
    assert deg["ci_low"] is None


def test_mcnemar_exact_conditional_rational_and_large_m_overflow_safety() -> None:
    # a_only=1, b_only=7 -> m=8, k=1 -> 2*(C(8,0)+C(8,1))/2^8 = 2*9/256 = 18/256 = 9/128
    res, frac = mcnemar_exact_conditional(both_success=10, a_only=1, b_only=7, neither=2)
    assert res["method_id"] == MCNEMAR_METHOD
    assert frac == Fraction(18, 256)
    assert res["p_value"] == pytest.approx(18.0 / 256.0, abs=1e-12)
    assert res["odds_ratio_state"] == "reported_discordant_ratio"

    # Zero discordant -> p = 1, warning not_equivalence
    res0, frac0 = mcnemar_exact_conditional(both_success=5, a_only=0, b_only=0, neither=5)
    assert frac0 == Fraction(1, 1)
    assert "no_discordant_pairs_not_equivalence" in res0["warnings"]  # type: ignore[operator]

    # Boundary a_only=0, b_only=5 -> 2/32 = 1/16 = 0.0625
    res5, frac5 = mcnemar_exact_conditional(both_success=0, a_only=0, b_only=5, neither=0)
    assert frac5 == Fraction(1, 16)
    assert res5["p_value"] == pytest.approx(0.0625, abs=1e-12)
    assert res5["odds_ratio_state"] == "undefined_zero_discordant_denominator"

    # Large discordant count m=2000 (> 1024 binary64 exponent overflow limit)
    res_big, frac_big = mcnemar_exact_conditional(
        both_success=100, a_only=900, b_only=1100, neither=100
    )
    assert res_big["status"] == "computed"
    assert math.isfinite(float(res_big["p_value"]))  # type: ignore[arg-type]
    assert Fraction(0) < frac_big < Fraction(1, 1000)


def test_paired_sign_flip_exact_and_mc_with_binary64_rational_ties() -> None:
    # Exact n=4 vs brute-force Fraction enumeration
    deltas = [0.1, 0.2, 0.4, -0.3]
    res, frac = paired_sign_flip_permutation(deltas, base_seed=0, contrast_id="p4", iterations=1000)
    assert res["method_id"] == PERMUTATION_METHOD
    assert res["exact_enumeration"] is True
    exact_d = [Fraction(d) for d in deltas]
    obs_abs = abs(sum(exact_d, Fraction(0)))
    ge_count = sum(
        1
        for signs in product((-1, 1), repeat=4)
        if abs(sum((s * d for s, d in zip(signs, exact_d, strict=True)), Fraction(0))) >= obs_abs
    )
    assert frac == Fraction(ge_count, 1 << 4)
    assert res["p_value"] == pytest.approx(float(frac), abs=1e-12)

    # Classic floating-point rounding pitfall: 0.1 + 0.2 vs 0.3
    # In binary64 floats, Fraction(0.1) + Fraction(0.2) > Fraction(0.3) by ~2.77e-17!
    # Our exact binary64 rational comparator preserves the exact sign-flip symmetry.
    tie_deltas = [0.1, 0.2, 0.3]
    res_t, frac_t = paired_sign_flip_permutation(
        tie_deltas, base_seed=0, contrast_id="tie3", iterations=1000
    )
    # 0.1+0.2+0.3 is strictly largest when all 3 signs align: (+1,+1,+1) and (-1,-1,-1) => 2/8 = 1/4
    assert frac_t == Fraction(2, 8)
    assert res_t["p_value"] == pytest.approx(0.25, abs=1e-12)

    # All-zero differences -> p = 1 exact
    res_z, frac_z = paired_sign_flip_permutation(
        [0.0] * 10, base_seed=0, contrast_id="z10", iterations=1000
    )
    assert frac_z == Fraction(1, 1)

    # Boundary n=16 exact vs n=17 Monte Carlo plus-one
    res_16, _ = paired_sign_flip_permutation(
        [1.0] * 16, base_seed=3, contrast_id="b16", iterations=1000
    )
    assert res_16["exact_enumeration"] is True
    assert res_16["p_value"] == pytest.approx(2.0 / (1 << 16), abs=1e-12)

    res_17, frac_17 = paired_sign_flip_permutation(
        [1.0] * 17, base_seed=3, contrast_id="b17", iterations=1000
    )
    assert res_17["exact_enumeration"] is False
    assert frac_17.denominator == 1001 or (1001 % frac_17.denominator == 0)
    assert float(res_17["attainable_min_p"]) == pytest.approx(1.0 / 1001.0, abs=1e-12)  # type: ignore[arg-type]


def test_holm_step_down_preserves_planned_m_and_handles_missing_hypotheses() -> None:
    hyps = [
        HypothesisInput("h1", "cnt-001", MCNEMAR_METHOD, "computed", None, 0.01, Fraction(1, 100)),
        HypothesisInput("h2", "cnt-002", MCNEMAR_METHOD, "computed", None, 0.02, Fraction(2, 100)),
        HypothesisInput(
            "h3", "cnt-003", MCNEMAR_METHOD, "not_eligible", "single_cluster", None, None
        ),
        HypothesisInput("h4", "cnt-004", MCNEMAR_METHOD, "computed", None, 0.04, Fraction(4, 100)),
    ]
    out = holm_step_down(hyps, alpha=0.05, claim_mode="exploratory")
    assert out["method_id"] == HOLM_METHOD
    assert out["planned_m"] == 4
    assert out["computed_m"] == 3
    assert out["excluded_m"] == 1
    from contextra.jsonio import as_array, as_object

    rows = [as_object(r) for r in as_array(out["hypotheses"])]
    # m = 4 (including excluded h3 counted as p=1 placeholder in multiplicity):
    # sorted p: h1(0.01)*4 = 0.04 <= 0.05 (sig=True)
    #           h2(0.02)*3 = 0.06 > 0.05 (sig=False)
    #           h4(0.04)*2 = 0.08 > 0.05 (sig=False)
    #           h3 = None
    assert rows[0]["adjusted_p"] == pytest.approx(0.04, abs=1e-12)
    assert rows[0]["significant_at_alpha"] is True
    assert rows[1]["adjusted_p"] == pytest.approx(0.06, abs=1e-12)
    assert rows[1]["significant_at_alpha"] is False
    assert rows[2]["raw_p"] is None
    assert rows[2]["adjusted_p"] is None
    assert rows[3]["adjusted_p"] == pytest.approx(0.08, abs=1e-12)


def test_binary_sensitivity_bounds() -> None:
    slots = [
        (1, 0),
        (0, 1),
        (1, None),
        (None, 0),
        (None, None),
    ]
    bounds = binary_sensitivity_bounds(slots)
    assert bounds["scheduled_applicable_pairs"] == 5
    # A: min=(1+0+1+0+0)/5=0.4, max=(1+0+1+1+1)/5=0.8
    # B: min=(0+1+0+0+0)/5=0.2, max=(0+1+1+0+1)/5=0.6
    # diff_min (B-A): B_min - A_max? No! diff lower is min(B-A), achieved when A=1, B=0 on unknowns:
    # Pairwise worst B-A: (0-1)=-1, (1-0)=+1, (0-1)=-1, (0-1)=-1, (0-1)=-1 => -3/5 = -0.6
    # Pairwise best B-A:  (0-1)=-1, (1-0)=+1, (1-1)=0, (0-0)=0, (1-0)=+1 => +1/5 = +0.2
    assert bounds["arm_a_lower"] == pytest.approx(0.4, abs=1e-12)
    assert bounds["arm_a_upper"] == pytest.approx(0.8, abs=1e-12)
    assert bounds["arm_b_lower"] == pytest.approx(0.2, abs=1e-12)
    assert bounds["arm_b_upper"] == pytest.approx(0.6, abs=1e-12)
    assert bounds["delta_b_minus_a_lower"] == pytest.approx(-0.6, abs=1e-12)
    assert bounds["delta_b_minus_a_upper"] == pytest.approx(0.2, abs=1e-12)


def test_linear_scoped_cost_breakeven_all_regimes() -> None:
    scale = 10**24
    # Exact integer crossing: S_A=10, Q_A=1; S_B=0, Q_B=3 => r = 5
    r1 = linear_scoped_cost_breakeven(
        setup_a_scaled24=10 * scale,
        obs_a_scaled24=2 * 1 * scale,
        attempts_a=2,
        setup_b_scaled24=0,
        obs_b_scaled24=2 * 3 * scale,
        attempts_b=2,
        currency="USD",
        horizons=(1, 5, 6),
        quality_gate_passed=True,
        quality_gate_reason=None,
    )
    assert r1["method_id"] == BREAK_EVEN_METHOD
    assert r1["status"] == "computed"
    assert r1["relation"] == "crossing_positive_b_cheaper_after" or (
        r1["relation"] == "crossing_positive_a_cheaper_after"
    )
    assert r1["crossing_decimal"] == "5"
    assert r1["equality_integer_n"] == 5
    assert r1["first_strict_cheaper_n_arm_a"] == 6
    assert r1["first_strict_cheaper_n_arm_b"] == 0
    from contextra.jsonio import as_array, as_object

    hevals = [as_object(h) for h in as_array(r1["horizons"])]
    assert hevals[1]["cheaper_arm"] == "arm_b"
    assert hevals[2]["cheaper_arm"] == "tie"
    assert hevals[3]["cheaper_arm"] == "arm_a"

    # Fractional crossing: S_A=5, Q_A=1; S_B=0, Q_B=3 => r = 2.5
    r2 = linear_scoped_cost_breakeven(
        setup_a_scaled24=5 * scale,
        obs_a_scaled24=1 * scale,
        attempts_a=1,
        setup_b_scaled24=0,
        obs_b_scaled24=3 * scale,
        attempts_b=1,
        currency="USD",
        horizons=(2, 3),
        quality_gate_passed=True,
    )
    assert r2["crossing_decimal"] == "2.5"
    assert r2["equality_integer_n"] is None
    assert r2["first_strict_cheaper_n_arm_a"] == 3
    assert r2["first_strict_cheaper_n_arm_b"] == 0

    # Parallel & Identical
    par = linear_scoped_cost_breakeven(
        setup_a_scaled24=1 * scale,
        obs_a_scaled24=2 * scale,
        attempts_a=1,
        setup_b_scaled24=5 * scale,
        obs_b_scaled24=2 * scale,
        attempts_b=1,
        currency="USD",
        horizons=(0, 1_000_000_000),
    )
    assert par["relation"] == "parallel_a_always_cheaper"
    assert par["first_strict_cheaper_n_arm_a"] == 0

    ident = linear_scoped_cost_breakeven(
        setup_a_scaled24=5 * scale,
        obs_a_scaled24=2 * scale,
        attempts_a=1,
        setup_b_scaled24=5 * scale,
        obs_b_scaled24=2 * scale,
        attempts_b=1,
        currency="USD",
        horizons=(10,),
    )
    assert ident["relation"] == "identical_cost_all_n"

    # Negative crossing
    neg = linear_scoped_cost_breakeven(
        setup_a_scaled24=0,
        obs_a_scaled24=1 * scale,
        attempts_a=1,
        setup_b_scaled24=5 * scale,
        obs_b_scaled24=3 * scale,
        attempts_b=1,
        currency="USD",
        horizons=(1,),
    )
    assert neg["relation"] == "crossing_negative_a_always_cheaper"
    assert neg["first_strict_cheaper_n_arm_a"] == 0


def test_conditional_point_pareto_ties_dominance_and_exclusions() -> None:
    pts = [
        ParetoArmPoint(
            "arm-a", {"q": Fraction(9, 10), "c": Fraction(5, 1)}, {"q": "0.9", "c": "5"}
        ),
        ParetoArmPoint(
            "arm-b", {"q": Fraction(7, 10), "c": Fraction(2, 1)}, {"q": "0.7", "c": "2"}
        ),
        ParetoArmPoint(
            "arm-c", {"q": Fraction(7, 10), "c": Fraction(4, 1)}, {"q": "0.7", "c": "4"}
        ),
        ParetoArmPoint(
            "arm-d", {"q": Fraction(9, 10), "c": Fraction(5, 1)}, {"q": "0.9", "c": "5"}
        ),
    ]
    res = conditional_point_pareto(
        pts,
        directions={"q": "maximize", "c": "minimize"},
        excluded_arms=[{"arm_alias": "arm-e", "reason": "below_min_q"}],
        common_support_n=25,
    )
    assert res["method_id"] == PARETO_METHOD
    assert res["status"] == "computed"
    # arm-b strictly dominates arm-c; arm-a and arm-d tie and are both nondominated
    assert res["nondominated_frontier"] == ["arm-a", "arm-b", "arm-d"]
    assert res["dominated_arms"] == ["arm-c"]
    assert res["excluded_arms"] == [{"arm_alias": "arm-e", "reason": "below_min_q"}]

    # Fewer than two eligible arms
    res1 = conditional_point_pareto(
        pts[:1],
        directions={"q": "maximize"},
        excluded_arms=[{"arm_alias": "arm-b", "reason": "unexecuted_source"}],
        common_support_n=10,
    )
    assert res1["status"] == "not_eligible"
    assert res1["reason"] == "fewer_than_two_comparable_eligible_arms"
