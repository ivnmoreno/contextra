"""Pure numerical, resampling, exact-test, economic, and Pareto methods for Feature 013.

Zero filesystem I/O, network, provider, or CLI dependencies.
"""

from __future__ import annotations

import decimal
import hashlib
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

from .jsonio import Json, StatisticsError, canonical

QUANTILE_METHOD = "hyndman-fan-type7-v1"
RNG_ALGORITHM = "python-random-random53-rejection-v1"
BOOTSTRAP_METHOD = "paired-unit-percentile-v1"
MCNEMAR_METHOD = "mcnemar-exact-conditional-v1"
PERMUTATION_METHOD = "paired-sign-flip-mean-v1"
HOLM_METHOD = "holm-step-down-v1"
BREAK_EVEN_METHOD = "linear-scoped-cost-v1"
PARETO_METHOD = "conditional-point-pareto-v1"
UNIT_WEIGHTING_METHOD = "equal-cluster-question-block-v1"

DEFAULT_SEED = 0
MAX_SEED = (1 << 64) - 1
DEFAULT_CONFIDENCE = 0.95
MIN_CONFIDENCE = 0.90
MAX_CONFIDENCE = 0.99
DEFAULT_RESAMPLES = 10_000
MIN_RESAMPLES = 1_000
MAX_RESAMPLES = 50_000
DEFAULT_ALPHA = 0.05
MIN_BOOTSTRAP_UNITS = 20
WARN_BOOTSTRAP_UNITS = 50
MAX_EXACT_PERMUTATION_UNITS = 16
MAX_UNITS_PER_CONTRAST = 10_000
MAX_TOTAL_RESAMPLE_WORK = 20_000_000
MAX_MCNEMAR_EXACT_M = 10_000
MAX_BREAK_EVEN_HORIZON = 1_000_000_000

_SCALE_24 = 10**24
_MANTISSA_53 = 1 << 53
_DEC_RATIO_CTX = decimal.Context(
    prec=50,
    rounding=decimal.ROUND_HALF_EVEN,
    Emin=-999_999,
    Emax=999_999,
    traps=[],
)
_DEC_DISPLAY_CTX = decimal.Context(
    prec=34,
    rounding=decimal.ROUND_HALF_EVEN,
    Emin=-999_999,
    Emax=999_999,
    traps=[],
)


def _clean_float(value: float) -> float:
    if not math.isfinite(value):
        raise StatisticsError("numeric result is not finite")
    return 0.0 if value == 0.0 else float(value)


def _require_finite_num(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise StatisticsError(f"{label}: expected finite number")
    out = float(value)
    if not math.isfinite(out):
        raise StatisticsError(f"{label}: non-finite number")
    return 0.0 if out == 0.0 else out


def safe_mean(values: Sequence[float]) -> float:
    """Compute overflow-safe arithmetic mean of finite values."""
    n = len(values)
    if n == 0:
        raise StatisticsError("mean requires at least one value")
    checked = [_require_finite_num(v, "mean") for v in values]
    if n == 1:
        return checked[0]
    max_abs = max(abs(x) for x in checked)
    if max_abs == 0.0:
        return 0.0
    _, exp = math.frexp(max_abs)
    scale = exp - 100 if exp > 100 else 0
    if scale == 0:
        total = math.fsum(checked)
        if math.isfinite(total):
            return _clean_float(total / n)
        scale = exp
    scaled_sum = math.fsum(math.ldexp(x, -scale) for x in checked)
    return _clean_float(math.ldexp(scaled_sum / n, scale))


def safe_sample_sd(values: Sequence[float]) -> float | None:
    """Compute overflow-safe sample standard deviation (ddof=1), or None if n < 2 or overflow."""
    n = len(values)
    if n < 2:
        return None
    checked = [_require_finite_num(v, "sd") for v in values]
    max_abs = max(abs(x) for x in checked)
    if max_abs == 0.0:
        return 0.0
    _, exp = math.frexp(max_abs)
    scale = exp if (exp > 100 or exp < -100) else 0
    sx = [math.ldexp(x, -scale) for x in checked] if scale else checked
    mu = math.fsum(sx) / n
    ss = math.fsum((x - mu) * (x - mu) for x in sx)
    try:
        sd = math.ldexp(math.sqrt(ss / (n - 1)), scale)
    except OverflowError:
        return None
    if not math.isfinite(sd):
        return None
    return _clean_float(sd)


def quantile_type7(values: Sequence[float], p: float) -> float:
    """Compute Hyndman-Fan type 7 quantile on a non-empty sequence of finite floats."""
    n = len(values)
    if n == 0:
        raise StatisticsError("quantile requires at least one value")
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not (0.0 <= float(p) <= 1.0):
        raise StatisticsError("quantile probability must be in [0, 1]")
    ordered = sorted(_require_finite_num(v, "quantile") for v in values)
    prob = float(p)
    if n == 1 or prob <= 0.0:
        return ordered[0]
    if prob >= 1.0:
        return ordered[-1]
    h = (n - 1) * prob
    j = math.floor(h)
    if j >= n - 1:
        return ordered[-1]
    gamma = h - j
    lo = ordered[j]
    hi = ordered[j + 1]
    if gamma == 0.0 or lo == hi:
        return _clean_float(lo)
    if abs(lo) <= 1e150 and abs(hi) <= 1e150:
        return _clean_float(lo + gamma * (hi - lo))
    return _clean_float((1.0 - gamma) * lo + gamma * hi)


def summarize_distribution(values: Sequence[float]) -> dict[str, Json]:
    """Summarize a numeric sample with Hyndman-Fan type 7 quantiles and sample SD."""
    if not values:
        return {
            "state": "unavailable",
            "reason": "empty_population",
            "n": 0,
            "mean": None,
            "median": None,
            "min": None,
            "max": None,
            "q1": None,
            "q3": None,
            "iqr": None,
            "p05": None,
            "p95": None,
            "sd": None,
        }
    ordered = sorted(_require_finite_num(v, "distribution") for v in values)
    q1 = quantile_type7(ordered, 0.25)
    q3 = quantile_type7(ordered, 0.75)
    iqr_val: float | None = None
    try:
        diff = q3 - q1
        if math.isfinite(diff):
            iqr_val = _clean_float(diff)
    except OverflowError:
        iqr_val = None
    return {
        "state": "known",
        "reason": None,
        "n": len(ordered),
        "mean": safe_mean(ordered),
        "median": quantile_type7(ordered, 0.50),
        "min": ordered[0],
        "max": ordered[-1],
        "q1": q1,
        "q3": q3,
        "iqr": iqr_val,
        "p05": quantile_type7(ordered, 0.05),
        "p95": quantile_type7(ordered, 0.95),
        "sd": safe_sample_sd(ordered),
    }


def paired_effect_summary(
    a_values: Sequence[float],
    b_values: Sequence[float],
    *,
    metric_direction: str,
    is_binary: bool,
    is_proportion: bool,
    is_ratio_scale: bool,
    unit_deltas: Sequence[float] | None = None,
    include_dz: bool = False,
) -> dict[str, Json]:
    """Compute paired B - A descriptive effect summaries without fabricating missing values."""
    if len(a_values) != len(b_values):
        raise StatisticsError("paired arrays must have identical length")
    if not a_values:
        return {
            "state": "unavailable",
            "reason": "empty_paired_support",
            "n_pairs": 0,
            "mean_a": None,
            "mean_b": None,
            "mean_delta_b_minus_a": None,
            "median_delta_b_minus_a": None,
            "percentage_points_b_minus_a": None,
            "relative_difference": None,
            "paired_dz": None,
            "favoring": "none",
            "binary_table": None,
        }
    deltas: list[float] = []
    for a, b in zip(a_values, b_values, strict=True):
        fa = _require_finite_num(a, "arm_a")
        fb = _require_finite_num(b, "arm_b")
        deltas.append(_clean_float(fb - fa))
    mean_a = safe_mean(a_values)
    mean_b = safe_mean(b_values)
    mean_delta = safe_mean(deltas)
    ordered_deltas = sorted(deltas)
    median_delta = quantile_type7(ordered_deltas, 0.50)

    pct_points: float | None = _clean_float(mean_delta * 100.0) if is_proportion else None
    rel_diff: float | None = None
    if is_ratio_scale and mean_a > 0.0:
        raw_rel = (mean_b - mean_a) / mean_a
        if math.isfinite(raw_rel):
            rel_diff = _clean_float(raw_rel)

    if mean_delta == 0.0:
        favoring = "tie"
    elif metric_direction == "higher_better":
        favoring = "arm_b" if mean_delta > 0.0 else "arm_a"
    else:
        favoring = "arm_b" if mean_delta < 0.0 else "arm_a"

    dz_val: float | None = None
    if include_dz and not is_binary:
        source_d = list(unit_deltas) if unit_deltas is not None else deltas
        if len(source_d) >= 2:
            unit_mean = safe_mean(source_d)
            unit_sd = safe_sample_sd(source_d)
            if unit_sd is not None and unit_sd > 0.0:
                raw_dz = unit_mean / unit_sd
                if math.isfinite(raw_dz):
                    dz_val = _clean_float(raw_dz)

    binary_table: dict[str, Json] | None = None
    if is_binary:
        both = a_only = b_only = neither = 0
        for a, b in zip(a_values, b_values, strict=True):
            ia = int(round(a))
            ib = int(round(b))
            if ia not in (0, 1) or ib not in (0, 1) or a != float(ia) or b != float(ib):
                raise StatisticsError("binary metric expects exact 0/1 observations")
            if ia == 1 and ib == 1:
                both += 1
            elif ia == 1 and ib == 0:
                a_only += 1
            elif ia == 0 and ib == 1:
                b_only += 1
            else:
                neither += 1
        binary_table = {
            "both_success": both,
            "a_only": a_only,
            "b_only": b_only,
            "neither": neither,
            "discordant": a_only + b_only,
            "risk_difference_b_minus_a": _clean_float((b_only - a_only) / len(a_values)),
        }

    return {
        "state": "known",
        "reason": None,
        "n_pairs": len(deltas),
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_delta_b_minus_a": mean_delta,
        "median_delta_b_minus_a": median_delta,
        "percentage_points_b_minus_a": pct_points,
        "relative_difference": rel_diff,
        "paired_dz": dz_val,
        "favoring": favoring,
        "binary_table": binary_table,
    }


@dataclass(frozen=True, slots=True)
class PairedBlockObservation:
    """One complete eligible matched pair bound to cluster, question, and block."""

    cluster_id: str
    question_key: str
    block_id: str
    value_a: float
    value_b: float


@dataclass(frozen=True, slots=True)
class UnitClusterReduction:
    """Equal-cluster, equal-question, equal-block contrast reduction."""

    unit_ids: tuple[str, ...]
    unit_deltas: tuple[float, ...]
    question_deltas: tuple[float, ...]
    raw_pair_deltas: tuple[float, ...]
    raw_pairs_count: int
    question_count: int
    cluster_count: int
    pairs_per_question_min: int
    pairs_per_question_max: int
    questions_per_cluster_min: int
    questions_per_cluster_max: int
    unit_weighted_mean_delta: float | None
    question_weighted_mean_delta: float | None


def reduce_unit_clusters(pairs: Sequence[PairedBlockObservation]) -> UnitClusterReduction:
    """Reduce paired observations equally over blocks -> questions -> clusters."""
    if not pairs:
        return UnitClusterReduction(
            unit_ids=(),
            unit_deltas=(),
            question_deltas=(),
            raw_pair_deltas=(),
            raw_pairs_count=0,
            question_count=0,
            cluster_count=0,
            pairs_per_question_min=0,
            pairs_per_question_max=0,
            questions_per_cluster_min=0,
            questions_per_cluster_max=0,
            unit_weighted_mean_delta=None,
            question_weighted_mean_delta=None,
        )

    by_cluster_question: dict[str, dict[str, list[PairedBlockObservation]]] = {}
    for item in pairs:
        by_cluster_question.setdefault(item.cluster_id, {}).setdefault(
            item.question_key, []
        ).append(item)

    unit_ids: list[str] = []
    unit_deltas: list[float] = []
    question_deltas: list[float] = []
    raw_deltas: list[float] = []
    pairs_per_q: list[int] = []
    qs_per_cluster: list[int] = []

    for cluster_id in sorted(by_cluster_question):
        q_map = by_cluster_question[cluster_id]
        cluster_q_deltas: list[float] = []
        for q_key in sorted(q_map):
            block_obs = sorted(q_map[q_key], key=lambda row: row.block_id)
            block_deltas = [
                _clean_float(
                    _require_finite_num(row.value_b, "value_b")
                    - _require_finite_num(row.value_a, "value_a")
                )
                for row in block_obs
            ]
            raw_deltas.extend(block_deltas)
            pairs_per_q.append(len(block_deltas))
            q_mean = safe_mean(block_deltas)
            question_deltas.append(q_mean)
            cluster_q_deltas.append(q_mean)
        qs_per_cluster.append(len(cluster_q_deltas))
        unit_ids.append(cluster_id)
        unit_deltas.append(safe_mean(cluster_q_deltas))

    return UnitClusterReduction(
        unit_ids=tuple(unit_ids),
        unit_deltas=tuple(unit_deltas),
        question_deltas=tuple(question_deltas),
        raw_pair_deltas=tuple(raw_deltas),
        raw_pairs_count=len(raw_deltas),
        question_count=len(question_deltas),
        cluster_count=len(unit_deltas),
        pairs_per_question_min=min(pairs_per_q),
        pairs_per_question_max=max(pairs_per_q),
        questions_per_cluster_min=min(qs_per_cluster),
        questions_per_cluster_max=max(qs_per_cluster),
        unit_weighted_mean_delta=safe_mean(unit_deltas),
        question_weighted_mean_delta=safe_mean(question_deltas),
    )


def binary_sensitivity_bounds(
    applicable_slots: Sequence[tuple[int | None, int | None]],
) -> dict[str, Json]:
    """Compute worst/best identification sensitivity bounds over scheduled binary slots."""
    n = len(applicable_slots)
    if n == 0:
        return {
            "state": "unavailable",
            "reason": "no_scheduled_applicable_pairs",
            "kind": "identification_sensitivity_bounds_not_ci",
            "scheduled_applicable_pairs": 0,
            "unknown_a_count": 0,
            "unknown_b_count": 0,
            "arm_a_lower": None,
            "arm_a_upper": None,
            "arm_b_lower": None,
            "arm_b_upper": None,
            "delta_b_minus_a_lower": None,
            "delta_b_minus_a_upper": None,
        }
    a_min_sum = a_max_sum = b_min_sum = b_max_sum = 0
    d_min_sum = d_max_sum = 0
    unk_a = unk_b = 0
    for va, vb in applicable_slots:
        if va is None:
            unk_a += 1
            a_lo, a_hi = 0, 1
        else:
            if va not in (0, 1):
                raise StatisticsError("binary sensitivity requires 0/1 or None")
            a_lo = a_hi = va
        if vb is None:
            unk_b += 1
            b_lo, b_hi = 0, 1
        else:
            if vb not in (0, 1):
                raise StatisticsError("binary sensitivity requires 0/1 or None")
            b_lo = b_hi = vb
        a_min_sum += a_lo
        a_max_sum += a_hi
        b_min_sum += b_lo
        b_max_sum += b_hi
        d_min_sum += b_lo - a_hi
        d_max_sum += b_hi - a_lo

    return {
        "state": "known",
        "reason": None,
        "kind": "identification_sensitivity_bounds_not_ci",
        "scheduled_applicable_pairs": n,
        "unknown_a_count": unk_a,
        "unknown_b_count": unk_b,
        "arm_a_lower": _clean_float(a_min_sum / n),
        "arm_a_upper": _clean_float(a_max_sum / n),
        "arm_b_lower": _clean_float(b_min_sum / n),
        "arm_b_upper": _clean_float(b_max_sum / n),
        "delta_b_minus_a_lower": _clean_float(d_min_sum / n),
        "delta_b_minus_a_upper": _clean_float(d_max_sum / n),
    }


def derive_contrast_seed(base_seed: int, contrast_id: str, method_id: str) -> int:
    """Derive a deterministic 256-bit unsigned integer seed from base seed + stable identities."""
    if type(base_seed) is not int or not (0 <= base_seed <= MAX_SEED):
        raise StatisticsError("seed must be unsigned 64-bit integer")
    payload = canonical(
        {
            "algorithm": RNG_ALGORITHM,
            "contrast_id": contrast_id,
            "method_id": method_id,
            "seed": base_seed,
        }
    )
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest, "big")


class Random53RejectionRNG:
    """Local deterministic 53-bit rejection-sampling RNG (`python-random-random53-rejection-v1`)."""

    def __init__(self, seed: int) -> None:
        if type(seed) is not int or seed < 0:
            raise StatisticsError("derived seed must be a non-negative integer")
        self._rng = random.Random(seed)

    def draw_53bit(self) -> int:
        return int(self._rng.random() * _MANTISSA_53)

    def draw_index(self, n: int) -> int:
        if type(n) is not int or n < 1 or n > _MANTISSA_53:
            raise StatisticsError("index upper bound out of range")
        if n == 1:
            return 0
        limit = (_MANTISSA_53 // n) * n
        while True:
            r53 = self.draw_53bit()
            if r53 < limit:
                return r53 % n

    def draw_sign(self) -> int:
        return 1 if (self.draw_53bit() & 1) == 0 else -1


def compute_paired_bootstrap_raw(
    unit_deltas: Sequence[float],
    *,
    base_seed: int,
    contrast_id: str,
    confidence: float = DEFAULT_CONFIDENCE,
    iterations: int = DEFAULT_RESAMPLES,
) -> dict[str, Json]:
    """Pure percentile bootstrap algorithm over canonically ordered unit deltas.

    Caller or public wrapper enforces the n >= 20 eligibility guard; this raw helper
    supports both guarded public inference and small-n independent oracle tests.
    """
    n = len(unit_deltas)
    if n < 1 or n > MAX_UNITS_PER_CONTRAST:
        raise StatisticsError("unit count out of bootstrap bounds")
    if type(iterations) is not int or not (MIN_RESAMPLES <= iterations <= MAX_RESAMPLES):
        raise StatisticsError("bootstrap iterations out of allowed [1000, 50000] range")
    conf = _require_finite_num(confidence, "confidence")
    if not (MIN_CONFIDENCE <= conf <= MAX_CONFIDENCE):
        raise StatisticsError("confidence out of allowed [0.90, 0.99] range")
    if n * iterations > MAX_TOTAL_RESAMPLE_WORK:
        raise StatisticsError("bootstrap work budget exceeded")

    checked = [_require_finite_num(d, "unit_delta") for d in unit_deltas]
    observed_mean = safe_mean(checked)
    derived_seed = derive_contrast_seed(base_seed, contrast_id, BOOTSTRAP_METHOD)
    if min(checked) == max(checked):
        return {
            "method_id": BOOTSTRAP_METHOD,
            "algorithm_version": RNG_ALGORITHM,
            "status": "unavailable",
            "reason": "degenerate_distribution",
            "n_units": n,
            "observed_mean": observed_mean,
            "ci_low": None,
            "ci_high": None,
            "confidence": conf,
            "iterations": iterations,
            "base_seed": base_seed,
            "derived_seed_sha256_prefix": f"{derived_seed:064x}"[:16],
            "warnings": ["degenerate_constant_unit_deltas"],
            "limitations": [
                "nominal_coverage_not_guaranteed",
                "monte_carlo_resampling_approximation",
            ],
        }

    rng = Random53RejectionRNG(derived_seed)
    replicates: list[float] = []
    for _ in range(iterations):
        sample = [checked[rng.draw_index(n)] for _ in range(n)]
        replicates.append(safe_mean(sample))
    replicates.sort()
    if replicates[0] == replicates[-1]:
        return {
            "method_id": BOOTSTRAP_METHOD,
            "algorithm_version": RNG_ALGORITHM,
            "status": "unavailable",
            "reason": "degenerate_distribution",
            "n_units": n,
            "observed_mean": observed_mean,
            "ci_low": None,
            "ci_high": None,
            "confidence": conf,
            "iterations": iterations,
            "base_seed": base_seed,
            "derived_seed_sha256_prefix": f"{derived_seed:064x}"[:16],
            "warnings": ["degenerate_bootstrap_replicates"],
            "limitations": [
                "nominal_coverage_not_guaranteed",
                "monte_carlo_resampling_approximation",
            ],
        }

    tail = (1.0 - conf) / 2.0
    ci_low = quantile_type7(replicates, tail)
    ci_high = quantile_type7(replicates, 1.0 - tail)
    warnings: list[str] = []
    if n < MIN_BOOTSTRAP_UNITS:
        warnings.append("below_min_guard_internal_oracle_only")
    elif n < WARN_BOOTSTRAP_UNITS:
        warnings.append("small_sample_20_49")
    unique_vals = set(checked)
    if len(unique_vals) <= 5 or unique_vals.issubset({-1.0, 0.0, 1.0}):
        warnings.append("discrete_or_boundary_distribution")

    return {
        "method_id": BOOTSTRAP_METHOD,
        "algorithm_version": RNG_ALGORITHM,
        "status": "computed",
        "reason": None,
        "n_units": n,
        "observed_mean": observed_mean,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "confidence": conf,
        "iterations": iterations,
        "base_seed": base_seed,
        "derived_seed_sha256_prefix": f"{derived_seed:064x}"[:16],
        "warnings": list[Json](warnings),
        "limitations": [
            "nominal_coverage_not_guaranteed",
            "monte_carlo_resampling_approximation",
            "no_p_value_inferred_from_ci",
        ],
    }


def paired_percentile_bootstrap(
    unit_deltas: Sequence[float],
    *,
    base_seed: int,
    contrast_id: str,
    confidence: float = DEFAULT_CONFIDENCE,
    iterations: int = DEFAULT_RESAMPLES,
) -> dict[str, Json]:
    """Public guarded paired-unit percentile bootstrap enforcing n >= 20."""
    n = len(unit_deltas)
    if n < MIN_BOOTSTRAP_UNITS:
        observed = safe_mean(unit_deltas) if n > 0 else None
        return {
            "method_id": BOOTSTRAP_METHOD,
            "algorithm_version": RNG_ALGORITHM,
            "status": "not_eligible",
            "reason": "insufficient_independent_units_min_20",
            "n_units": n,
            "observed_mean": observed,
            "ci_low": None,
            "ci_high": None,
            "confidence": _require_finite_num(confidence, "confidence"),
            "iterations": iterations,
            "base_seed": base_seed,
            "derived_seed_sha256_prefix": None,
            "warnings": [],
            "limitations": [
                "nominal_coverage_not_guaranteed",
                "monte_carlo_resampling_approximation",
            ],
        }
    return compute_paired_bootstrap_raw(
        unit_deltas,
        base_seed=base_seed,
        contrast_id=contrast_id,
        confidence=confidence,
        iterations=iterations,
    )


def _fraction_to_finite_float(frac: Fraction) -> float:
    if frac.numerator == 0:
        return 0.0
    dec = _DEC_RATIO_CTX.divide(decimal.Decimal(frac.numerator), decimal.Decimal(frac.denominator))
    return _clean_float(float(dec))


def _fraction_to_decimal_str(frac: Fraction) -> str:
    if frac.numerator == 0:
        return "0"
    dec = _DEC_DISPLAY_CTX.divide(
        decimal.Decimal(frac.numerator), decimal.Decimal(frac.denominator)
    )
    raw = format(dec, "f")
    if "." in raw:
        raw = raw.rstrip("0").rstrip(".")
    return "0" if raw == "-0" else raw


def mcnemar_exact_conditional(
    both_success: int,
    a_only: int,
    b_only: int,
    neither: int,
) -> tuple[dict[str, Json], Fraction]:
    """Compute exact conditional two-sided McNemar test using exact integer arithmetic."""
    for name, val in (
        ("both_success", both_success),
        ("a_only", a_only),
        ("b_only", b_only),
        ("neither", neither),
    ):
        if type(val) is not int or val < 0:
            raise StatisticsError(f"mcnemar {name} must be non-negative integer")
    n = both_success + a_only + b_only + neither
    if n < 1 or n > MAX_UNITS_PER_CONTRAST:
        raise StatisticsError("mcnemar unit count out of bounds")
    m = a_only + b_only
    if m > MAX_MCNEMAR_EXACT_M:
        raise StatisticsError("mcnemar discordant count exceeds exact budget")

    warnings: list[str] = ["exact_conditional_conservative_low_power"]
    if n < MIN_BOOTSTRAP_UNITS:
        warnings.append("small_sample_limited_power")

    if m == 0:
        frac = Fraction(1, 1)
        p_val = 1.0
        warnings.append("no_discordant_pairs_not_equivalence")
        raw_num_str = "1"
        raw_den_str = "1"
    else:
        k = min(a_only, b_only)
        tail_sum = sum(math.comb(m, i) for i in range(k + 1))
        den = 1 << m
        num = min(den, 2 * tail_sum)
        frac = Fraction(num, den)
        p_val = _fraction_to_finite_float(frac)
        raw_num_str = str(num)
        raw_den_str = str(den)

    risk_diff = _clean_float((b_only - a_only) / n)
    out: dict[str, Json] = {
        "method_id": MCNEMAR_METHOD,
        "status": "computed",
        "reason": None,
        "null_hypothesis": "marginal_homogeneity_equal_discordant_probabilities",
        "n_units": n,
        "table": {
            "both_success": both_success,
            "a_only": a_only,
            "b_only": b_only,
            "neither": neither,
        },
        "discordant_m": m,
        "p_value": p_val,
        "p_value_rational": {
            "numerator": str(frac.numerator),
            "denominator": str(frac.denominator),
            "binomial_numerator": raw_num_str,
            "binomial_denominator": raw_den_str,
        },
        "risk_difference_b_minus_a": risk_diff,
        "odds_ratio_state": "undefined_zero_discordant_denominator"
        if (a_only == 0 or b_only == 0)
        else "reported_discordant_ratio",
        "warnings": list[Json](warnings),
    }
    return out, frac


def paired_sign_flip_permutation(
    unit_deltas: Sequence[float],
    *,
    base_seed: int,
    contrast_id: str,
    iterations: int = DEFAULT_RESAMPLES,
) -> tuple[dict[str, Json], Fraction]:
    """Two-sided paired sign-flip test on abs(mean(unit_deltas)) via exact binary64 rationals."""
    n = len(unit_deltas)
    if n < 1 or n > MAX_UNITS_PER_CONTRAST:
        raise StatisticsError("permutation unit count out of bounds")
    checked = [_require_finite_num(d, "unit_delta") for d in unit_deltas]
    ratios = [d.as_integer_ratio() for d in checked]
    exps = [den.bit_length() - 1 for _, den in ratios]
    max_exp = max(exps)
    scaled = [num << (max_exp - exp) for (num, _), exp in zip(ratios, exps, strict=True)]
    obs_abs = abs(sum(scaled))
    obs_mean = safe_mean(checked)

    if all(val == 0 for val in scaled):
        frac = Fraction(1, 1)
        exact_mode = n <= MAX_EXACT_PERMUTATION_UNITS
        return (
            {
                "method_id": PERMUTATION_METHOD,
                "algorithm_version": None if exact_mode else RNG_ALGORITHM,
                "status": "computed",
                "reason": None,
                "null_hypothesis": "sharp_paired_exchangeability_or_independent_sign_symmetry",
                "n_units": n,
                "observed_mean_delta": 0.0,
                "exact_enumeration": exact_mode,
                "permutations_evaluated": (1 << n) if exact_mode else iterations,
                "exceedance_count": (1 << n) if exact_mode else iterations,
                "p_value": 1.0,
                "p_value_rational": {"numerator": "1", "denominator": "1"},
                "attainable_min_p": (
                    _clean_float(1.0 / (1 << n))
                    if exact_mode
                    else _clean_float(1.0 / (iterations + 1))
                ),
                "mc_raw_exceedance": None,
                "mc_exceedance_se": None,
                "base_seed": None if exact_mode else base_seed,
                "warnings": ["all_zero_differences_not_equivalence"],
            },
            frac,
        )

    if n <= MAX_EXACT_PERMUTATION_UNITS:
        total_perms = 1 << n
        signs = [1] * n
        cur_sum = sum(scaled)
        exceed = 1 if abs(cur_sum) >= obs_abs else 0
        for step in range(1, total_perms):
            bit = (step & -step).bit_length() - 1
            signs[bit] = -signs[bit]
            cur_sum += 2 * signs[bit] * scaled[bit]
            if abs(cur_sum) >= obs_abs:
                exceed += 1
        frac = Fraction(exceed, total_perms)
        return (
            {
                "method_id": PERMUTATION_METHOD,
                "algorithm_version": None,
                "status": "computed",
                "reason": None,
                "null_hypothesis": "sharp_paired_exchangeability_or_independent_sign_symmetry",
                "n_units": n,
                "observed_mean_delta": obs_mean,
                "exact_enumeration": True,
                "permutations_evaluated": total_perms,
                "exceedance_count": exceed,
                "p_value": _fraction_to_finite_float(frac),
                "p_value_rational": {
                    "numerator": str(frac.numerator),
                    "denominator": str(frac.denominator),
                },
                "attainable_min_p": _clean_float(1.0 / total_perms),
                "mc_raw_exceedance": None,
                "mc_exceedance_se": None,
                "base_seed": None,
                "warnings": [],
            },
            frac,
        )

    if type(iterations) is not int or not (MIN_RESAMPLES <= iterations <= MAX_RESAMPLES):
        raise StatisticsError("permutation iterations out of allowed [1000, 50000] range")
    if n * iterations > MAX_TOTAL_RESAMPLE_WORK:
        raise StatisticsError("permutation work budget exceeded")
    derived_seed = derive_contrast_seed(base_seed, contrast_id, PERMUTATION_METHOD)
    rng = Random53RejectionRNG(derived_seed)
    exceed = 0
    for _ in range(iterations):
        cur_sum = sum(val if rng.draw_sign() > 0 else -val for val in scaled)
        if abs(cur_sum) >= obs_abs:
            exceed += 1
    frac = Fraction(exceed + 1, iterations + 1)
    mc_prop = exceed / iterations
    mc_se = _clean_float(math.sqrt(mc_prop * (1.0 - mc_prop) / iterations))
    return (
        {
            "method_id": PERMUTATION_METHOD,
            "algorithm_version": RNG_ALGORITHM,
            "status": "computed",
            "reason": None,
            "null_hypothesis": "sharp_paired_exchangeability_or_independent_sign_symmetry",
            "n_units": n,
            "observed_mean_delta": obs_mean,
            "exact_enumeration": False,
            "permutations_evaluated": iterations,
            "exceedance_count": exceed,
            "p_value": _fraction_to_finite_float(frac),
            "p_value_rational": {
                "numerator": str(frac.numerator),
                "denominator": str(frac.denominator),
            },
            "attainable_min_p": _clean_float(1.0 / (iterations + 1)),
            "mc_raw_exceedance": _clean_float(mc_prop),
            "mc_exceedance_se": mc_se,
            "base_seed": base_seed,
            "warnings": ["monte_carlo_se_exceedance_only_not_sampling_ci"],
        },
        frac,
    )


@dataclass(frozen=True, slots=True)
class HypothesisInput:
    """One planned hypothesis in a Holm step-down family."""

    hypothesis_id: str
    contrast_id: str
    method_id: str
    status: str
    reason: str | None
    p_value: float | None
    p_fraction: Fraction | None


def holm_step_down(
    hypotheses: Sequence[HypothesisInput],
    *,
    alpha: float = DEFAULT_ALPHA,
    claim_mode: str = "exploratory",
) -> dict[str, Json]:
    """Adjust planned hypotheses via Holm step-down, retaining excluded hypotheses in m."""
    if not hypotheses:
        raise StatisticsError("holm family requires at least one planned hypothesis")
    a_val = _require_finite_num(alpha, "alpha")
    if not (0.0 < a_val < 1.0):
        raise StatisticsError("alpha must satisfy 0 < alpha < 1")
    alpha_frac = Fraction(str(a_val))

    m = len(hypotheses)
    computed: list[tuple[Fraction, str, HypothesisInput]] = []
    seen_ids: set[str] = set()
    for h in hypotheses:
        if h.hypothesis_id in seen_ids:
            raise StatisticsError("duplicate hypothesis_id in family")
        seen_ids.add(h.hypothesis_id)
        if h.status == "computed":
            if h.p_fraction is not None:
                p_frac = h.p_fraction
            elif h.p_value is not None:
                p_frac = Fraction(str(_require_finite_num(h.p_value, "p_value")))
            else:
                raise StatisticsError("computed hypothesis requires p_value")
            if not (Fraction(0) <= p_frac <= Fraction(1)):
                raise StatisticsError("p_value must lie in [0, 1]")
            computed.append((p_frac, h.hypothesis_id, h))

    computed.sort(key=lambda item: (item[0], item[1]))
    adjusted_by_id: dict[str, tuple[Fraction, Fraction]] = {}
    running_max = Fraction(0, 1)
    for idx, (p_frac, hid, _h) in enumerate(computed):
        multiplier = m - idx
        candidate = min(Fraction(1, 1), multiplier * p_frac)
        running_max = max(running_max, candidate)
        adj = min(Fraction(1, 1), running_max)
        adjusted_by_id[hid] = (p_frac, adj)

    entries: list[Json] = []
    for h in hypotheses:
        if h.hypothesis_id in adjusted_by_id:
            raw_f, adj_f = adjusted_by_id[h.hypothesis_id]
            entries.append(
                {
                    "hypothesis_id": h.hypothesis_id,
                    "contrast_id": h.contrast_id,
                    "method_id": h.method_id,
                    "status": "computed",
                    "reason": None,
                    "raw_p": _fraction_to_finite_float(raw_f),
                    "adjusted_p": _fraction_to_finite_float(adj_f),
                    "raw_p_rational": {
                        "numerator": str(raw_f.numerator),
                        "denominator": str(raw_f.denominator),
                    },
                    "adjusted_p_rational": {
                        "numerator": str(adj_f.numerator),
                        "denominator": str(adj_f.denominator),
                    },
                    "significant_at_alpha": adj_f <= alpha_frac,
                }
            )
        else:
            entries.append(
                {
                    "hypothesis_id": h.hypothesis_id,
                    "contrast_id": h.contrast_id,
                    "method_id": h.method_id,
                    "status": h.status,
                    "reason": h.reason,
                    "raw_p": None,
                    "adjusted_p": None,
                    "raw_p_rational": None,
                    "adjusted_p_rational": None,
                    "significant_at_alpha": None,
                }
            )

    return {
        "method_id": HOLM_METHOD,
        "claim_mode": claim_mode,
        "alpha": a_val,
        "planned_m": m,
        "computed_m": len(computed),
        "excluded_m": m - len(computed),
        "hypotheses": entries,
        "limitations": [
            "controls_fwer_conditional_on_valid_individual_p_values",
            "does_not_repair_within_test_dependence_or_post_hoc_selection",
            "bootstrap_intervals_remain_marginal_unadjusted",
        ],
    }


def _scaled24_to_decimal_str(scaled_24: int) -> str:
    return _fraction_to_decimal_str(Fraction(scaled_24, _SCALE_24))


def linear_scoped_cost_breakeven(
    *,
    setup_a_scaled24: int,
    obs_a_scaled24: int,
    attempts_a: int,
    setup_b_scaled24: int,
    obs_b_scaled24: int,
    attempts_b: int,
    currency: str,
    horizons: Sequence[int] = (),
    quality_gate_passed: bool | None = None,
    quality_gate_reason: str | None = None,
) -> dict[str, Json]:
    """Exact rational break-even C(N) = S + N*Q from verified 10^-24 ledger integers."""
    for label, val in (
        ("setup_a_scaled24", setup_a_scaled24),
        ("obs_a_scaled24", obs_a_scaled24),
        ("setup_b_scaled24", setup_b_scaled24),
        ("obs_b_scaled24", obs_b_scaled24),
    ):
        if type(val) is not int or val < 0:
            raise StatisticsError(f"breakeven {label} must be non-negative integer")
    for label, cnt in (("attempts_a", attempts_a), ("attempts_b", attempts_b)):
        if type(cnt) is not int or cnt <= 0:
            raise StatisticsError(f"breakeven {label} must be positive integer")
    for horizon in horizons:
        if type(horizon) is not int or not (0 <= horizon <= MAX_BREAK_EVEN_HORIZON):
            raise StatisticsError("breakeven horizon must be integer in [0, 10^9]")

    s_a = Fraction(setup_a_scaled24, _SCALE_24)
    s_b = Fraction(setup_b_scaled24, _SCALE_24)
    q_a = Fraction(obs_a_scaled24, attempts_a * _SCALE_24)
    q_b = Fraction(obs_b_scaled24, attempts_b * _SCALE_24)

    crossing: Fraction | None = None
    equality_int: int | None = None
    first_strict_a: int | None = None
    first_strict_b: int | None = None

    if q_a == q_b:
        if s_a == s_b:
            relation = "identical_cost_all_n"
        elif s_a < s_b:
            relation = "parallel_a_always_cheaper"
            first_strict_a = 0
        else:
            relation = "parallel_b_always_cheaper"
            first_strict_b = 0
        direction_before = "tie" if s_a == s_b else ("arm_a" if s_a < s_b else "arm_b")
        direction_after = direction_before
    else:
        crossing = (s_b - s_a) / (q_a - q_b)
        if crossing.denominator == 1 and crossing >= 0:
            equality_int = int(crossing)
        if q_a > q_b:
            # A has higher marginal cost; B is cheaper after crossing.
            direction_before = "arm_a"
            direction_after = "arm_b"
            if crossing > 0:
                relation = "crossing_positive_b_cheaper_after"
                first_strict_a = 0
                first_strict_b = math.floor(crossing) + 1
            elif crossing == 0:
                relation = "crossing_zero_b_cheaper_positive_n"
                first_strict_a = None
                first_strict_b = 1
            else:
                relation = "crossing_negative_b_always_cheaper"
                first_strict_a = None
                first_strict_b = 0
        else:
            # B has higher marginal cost; A is cheaper after crossing.
            direction_before = "arm_b"
            direction_after = "arm_a"
            if crossing > 0:
                relation = "crossing_positive_a_cheaper_after"
                first_strict_b = 0
                first_strict_a = math.floor(crossing) + 1
            elif crossing == 0:
                relation = "crossing_zero_a_cheaper_positive_n"
                first_strict_b = None
                first_strict_a = 1
            else:
                relation = "crossing_negative_a_always_cheaper"
                first_strict_b = None
                first_strict_a = 0

    all_horizons = sorted({0, *horizons})
    max_h = max(all_horizons)
    crossing_in_horizon = bool(crossing is not None and 0 <= crossing <= max_h)
    horizon_rows: list[Json] = []
    for n_val in all_horizons:
        c_a = s_a + n_val * q_a
        c_b = s_b + n_val * q_b
        cheaper = "tie" if c_a == c_b else ("arm_a" if c_a < c_b else "arm_b")
        horizon_rows.append(
            {
                "n": n_val,
                "cost_a_decimal": _fraction_to_decimal_str(c_a),
                "cost_b_decimal": _fraction_to_decimal_str(c_b),
                "cheaper_arm": cheaper,
            }
        )

    if quality_gate_passed is False:
        recommendation_state = "withheld_quality_floor_failed"
    elif quality_gate_passed is None and quality_gate_reason is not None:
        recommendation_state = "withheld_quality_gate_unknown"
    else:
        recommendation_state = "conditional_cost_comparison_only"

    return {
        "method_id": BREAK_EVEN_METHOD,
        "status": "computed",
        "reason": None,
        "currency": currency,
        "s_a_decimal": _scaled24_to_decimal_str(setup_a_scaled24),
        "s_b_decimal": _scaled24_to_decimal_str(setup_b_scaled24),
        "q_a_decimal": _fraction_to_decimal_str(q_a),
        "q_b_decimal": _fraction_to_decimal_str(q_b),
        "q_a_rational": {"numerator": str(q_a.numerator), "denominator": str(q_a.denominator)},
        "q_b_rational": {"numerator": str(q_b.numerator), "denominator": str(q_b.denominator)},
        "relation": relation,
        "direction_before_crossing": direction_before,
        "direction_after_crossing": direction_after,
        "crossing_rational": (
            {"numerator": str(crossing.numerator), "denominator": str(crossing.denominator)}
            if crossing is not None
            else None
        ),
        "crossing_decimal": _fraction_to_decimal_str(crossing) if crossing is not None else None,
        "equality_integer_n": equality_int,
        "first_strict_cheaper_n_arm_a": first_strict_a,
        "first_strict_cheaper_n_arm_b": first_strict_b,
        "crossing_within_requested_horizon": crossing_in_horizon,
        "horizons": horizon_rows,
        "quality_gate": {
            "passed": quality_gate_passed,
            "reason": quality_gate_reason,
            "recommendation_state": recommendation_state,
        },
        "limitations": [
            "modeled_not_billed",
            "stationary_marginal_cost_assumed",
            "rounding_display_34_digits_half_even_rational_exact",
        ],
    }


@dataclass(frozen=True, slots=True)
class ParetoArmPoint:
    """Complete finite objective vector for one eligible Pareto arm on common support."""

    arm_id: str
    objectives: Mapping[str, Fraction]
    display_values: Mapping[str, str]


def conditional_point_pareto(
    points: Sequence[ParetoArmPoint],
    *,
    directions: Mapping[str, str],
    excluded_arms: Sequence[Mapping[str, Json]] = (),
    common_support_n: int,
) -> dict[str, Json]:
    """Compute observed conditional point Pareto frontier over exact comparable objective points."""
    for _obj, d in directions.items():
        if d not in ("maximize", "minimize"):
            raise StatisticsError("invalid Pareto objective direction")
    if len(points) < 2:
        return {
            "method_id": PARETO_METHOD,
            "classification": "conditional_observed_point_frontier_only",
            "status": "not_eligible",
            "reason": "fewer_than_two_comparable_eligible_arms",
            "common_support_n": common_support_n,
            "objectives": dict[str, Json](directions),
            "eligible_arms": [
                {
                    "arm_id": p.arm_id,
                    "values": dict[str, Json](p.display_values),
                }
                for p in points
            ],
            "excluded_arms": [dict[str, Json](e) for e in excluded_arms],
            "dominance_edges": [],
            "nondominated_frontier": [],
            "dominated_arms": [],
            "limitations": [
                "observed_point_frontier_not_uncertainty_aware",
                "no_global_winner_or_cross_workload_ranking",
            ],
        }

    obj_keys = sorted(directions)
    for p in points:
        if set(p.objectives) != set(obj_keys):
            raise StatisticsError("Pareto arm missing required objective")

    dominance_edges: list[dict[str, Json]] = []
    dominated_set: set[str] = set()
    for a in points:
        for b in points:
            if a.arm_id == b.arm_id:
                continue
            no_worse = True
            strictly_better = False
            better_on: list[str] = []
            for key in obj_keys:
                va = a.objectives[key]
                vb = b.objectives[key]
                if directions[key] == "maximize":
                    if va < vb:
                        no_worse = False
                        break
                    if va > vb:
                        strictly_better = True
                        better_on.append(key)
                else:
                    if va > vb:
                        no_worse = False
                        break
                    if va < vb:
                        strictly_better = True
                        better_on.append(key)
            if no_worse and strictly_better:
                dominated_set.add(b.arm_id)
                dominance_edges.append(
                    {
                        "dominator": a.arm_id,
                        "dominated": b.arm_id,
                        "strictly_better_objectives": list[Json](better_on),
                    }
                )

    frontier = [p.arm_id for p in points if p.arm_id not in dominated_set]
    dominated = [p.arm_id for p in points if p.arm_id in dominated_set]
    return {
        "method_id": PARETO_METHOD,
        "classification": "conditional_observed_point_frontier_only",
        "status": "computed",
        "reason": None,
        "common_support_n": common_support_n,
        "objectives": dict[str, Json](directions),
        "eligible_arms": [
            {
                "arm_id": p.arm_id,
                "values": dict[str, Json](p.display_values),
            }
            for p in points
        ],
        "excluded_arms": [dict[str, Json](e) for e in excluded_arms],
        "dominance_edges": list[Json](dominance_edges),
        "nondominated_frontier": list[Json](frontier),
        "dominated_arms": list[Json](dominated),
        "limitations": [
            "observed_point_frontier_not_uncertainty_aware",
            "overlapping_intervals_not_proof_of_equivalence",
            "no_global_winner_or_cross_workload_ranking",
        ],
    }
