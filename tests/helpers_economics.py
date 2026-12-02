"""Independent exact rational arithmetic oracle for Feature 005 economics tests.

Strictly stdlib-only: must never import any ``contextra`` production module.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction

_SUPPLIED_MONEY_RE = re.compile(r"^(?:0|[1-9][0-9]{0,17})(?:\.[0-9]{1,18})?$")
_SCALE_24 = 10**24
_SCALE_6 = Fraction(1, 1_000_000)


def parse_oracle_decimal(value: object) -> Fraction:
    """Parse an admissible unsigned decimal string into an exact ``Fraction``."""
    if not isinstance(value, str) or _SUPPLIED_MONEY_RE.fullmatch(value) is None:
        raise ValueError(f"invalid oracle money string: {value!r}")
    if "." not in value:
        return Fraction(int(value), 1)
    whole, frac = value.split(".", 1)
    denom = 10 ** len(frac)
    return Fraction(int(whole) * denom + int(frac), denom)


def normalize_oracle_money(value: object) -> str:
    """Normalize an admissible money string to canonical unrounded representation."""
    return fraction_to_canonical_decimal(parse_oracle_decimal(value))


def fraction_to_canonical_decimal(amount: Fraction) -> str:
    """Format a finite terminating nonnegative ``Fraction`` without exponents."""
    if amount < 0:
        raise ValueError(f"negative amount unsupported: {amount!r}")
    if amount == 0:
        return "0"
    scaled = amount * _SCALE_24
    if scaled.denominator != 1:
        raise ValueError(f"non-terminating at 1e-24 scale: {amount!r}")
    integer_part, frac_part = divmod(scaled.numerator, _SCALE_24)
    if frac_part == 0:
        return str(integer_part)
    frac_str = f"{frac_part:024d}".rstrip("0")
    return f"{integer_part}.{frac_str}"


def oracle_token_cost(quantity: int, rate_per_million: str) -> Fraction:
    """Compute exact token expenditure using ``fractions.Fraction``."""
    if isinstance(quantity, bool) or not isinstance(quantity, int) or quantity < 0:
        raise ValueError(f"invalid oracle token quantity: {quantity!r}")
    if quantity >= 10**18:
        raise ValueError(f"token quantity exceeds bound: {quantity!r}")
    return Fraction(quantity) * parse_oracle_decimal(rate_per_million) * _SCALE_6


def oracle_fixed_cost(amount: str) -> Fraction:
    """Compute exact fixed charge expenditure using ``fractions.Fraction``."""
    return parse_oracle_decimal(amount)


def oracle_cps_half_even_34(total: Fraction, successes: int) -> str:
    """Compute CPS via pure integer rational rounding (ROUND_HALF_EVEN, 34 sig figs).

    Uses ``fractions.Fraction`` and exact integer powers of 10 with no imports
    from ``decimal`` or production ``contextra`` modules.
    """
    if isinstance(successes, bool) or not isinstance(successes, int) or successes <= 0:
        raise ValueError(f"successes must be positive int, got {successes!r}")
    if total < 0:
        raise ValueError(f"negative total unsupported: {total!r}")
    if total == 0:
        return "0"

    ratio = total / Fraction(successes)
    sig_digits = 34
    lower_bound = Fraction(10 ** (sig_digits - 1), 1)
    upper_bound = Fraction(10**sig_digits, 1)

    num_len = len(str(ratio.numerator))
    den_len = len(str(ratio.denominator))
    shift = sig_digits - 1 - (num_len - den_len)

    def _shift_value(val: Fraction, power: int) -> Fraction:
        if power >= 0:
            factor = int("1" + "0" * power)
            return val * factor
        factor = int("1" + "0" * (-power))
        return val / Fraction(factor, 1)

    scaled = _shift_value(ratio, shift)
    while scaled < lower_bound:
        shift += 1
        scaled = _shift_value(ratio, shift)
    while scaled >= upper_bound:
        shift -= 1
        scaled = _shift_value(ratio, shift)

    quotient, remainder = divmod(scaled.numerator, scaled.denominator)
    twice_rem = 2 * remainder
    if twice_rem > scaled.denominator or (twice_rem == scaled.denominator and quotient % 2 == 1):
        quotient += 1
    if quotient == 10**sig_digits:
        quotient //= 10
        shift -= 1

    if shift <= 0:
        return f"{quotient}{'0' * (-shift)}"
    digits = str(quotient)
    if len(digits) <= shift:
        raw = f"0.{'0' * (shift - len(digits))}{digits}"
    else:
        split_at = len(digits) - shift
        raw = f"{digits[:split_at]}.{digits[split_at:]}"
    stripped = raw.rstrip("0").rstrip(".")
    return stripped or "0"


def oracle_common_fixture_query_cost() -> Fraction:
    """Return independent exact cost of one EV-001 common-fixture query."""
    return (
        oracle_token_cost(1_000, "0.10")
        + oracle_token_cost(10_000, "2")
        + oracle_token_cost(2_000, "6")
        + oracle_fixed_cost("0.10")
    )


def oracle_common_fixture_setup_cost() -> Fraction:
    """Return independent exact cost of the EV-001 Dense setup."""
    return oracle_token_cost(100_000, "0.10") + oracle_fixed_cost("0.50")


@dataclass(frozen=True)
class ExpectedVector:
    """Independent expected properties for an acceptance vector or tie case."""

    vector_id: str
    layer: str
    cost_state: str
    known_subtotal: str | None
    complete_total: str | None
    cps_state: str | None
    cps_value: str | None = None
    cps_reason: str | None = None
    denominator_successes: int | None = None
    zero_origin: str | None = None
    expected_error: str | None = None
    notes: str = ""


_COMMON_SETUP = oracle_common_fixture_setup_cost()
_COMMON_QUERY = oracle_common_fixture_query_cost()

INDEPENDENT_EV_VECTORS: dict[str, ExpectedVector] = {
    "EV-001": ExpectedVector(
        vector_id="EV-001",
        layer="domain+persisted_v2",
        cost_state="known",
        known_subtotal=fraction_to_canonical_decimal(_COMMON_SETUP + _COMMON_QUERY),
        complete_total=fraction_to_canonical_decimal(_COMMON_SETUP + _COMMON_QUERY),
        cps_state="known",
        cps_value=oracle_cps_half_even_34(_COMMON_SETUP + _COMMON_QUERY, 1),
        denominator_successes=1,
        notes="0.51 setup + 0.1321 query = 0.6421",
    ),
    "EV-002": ExpectedVector(
        vector_id="EV-002",
        layer="domain+persisted_v2",
        cost_state="known",
        known_subtotal=fraction_to_canonical_decimal(_COMMON_SETUP + 2 * _COMMON_QUERY),
        complete_total=fraction_to_canonical_decimal(_COMMON_SETUP + 2 * _COMMON_QUERY),
        cps_state="known",
        cps_value=oracle_cps_half_even_34(_COMMON_SETUP + 2 * _COMMON_QUERY, 1),
        denominator_successes=1,
        notes="1 completed + 1 attempted failed; setup counted once = 0.7742",
    ),
    "EV-003": ExpectedVector(
        vector_id="EV-003",
        layer="domain+persisted_v2",
        cost_state="known",
        known_subtotal=fraction_to_canonical_decimal(_COMMON_SETUP + 2 * _COMMON_QUERY),
        complete_total=fraction_to_canonical_decimal(_COMMON_SETUP + 2 * _COMMON_QUERY),
        cps_state="known",
        cps_value=oracle_cps_half_even_34(_COMMON_SETUP + 2 * _COMMON_QUERY, 2),
        denominator_successes=2,
        notes="0.7742 / 2 = 0.3871",
    ),
    "EV-004": ExpectedVector(
        vector_id="EV-004",
        layer="domain+persisted_v2",
        cost_state="known",
        known_subtotal=fraction_to_canonical_decimal(_COMMON_SETUP + 2 * _COMMON_QUERY),
        complete_total=fraction_to_canonical_decimal(_COMMON_SETUP + 2 * _COMMON_QUERY),
        cps_state="undefined",
        cps_value=None,
        cps_reason="zero_successful_outcomes",
        denominator_successes=0,
    ),
    "EV-005": ExpectedVector(
        vector_id="EV-005",
        layer="domain+persisted_v2",
        cost_state="partial",
        known_subtotal=fraction_to_canonical_decimal(
            _COMMON_SETUP + _COMMON_QUERY - oracle_token_cost(2_000, "6")
        ),
        complete_total=None,
        cps_state="unavailable",
        cps_value=None,
        cps_reason="incomplete_workload_cost",
        denominator_successes=1,
        notes="output rate unavailable => known_subtotal 0.6301",
    ),
    "EV-006": ExpectedVector(
        vector_id="EV-006",
        layer="domain+persisted_v2",
        cost_state="partial",
        known_subtotal=fraction_to_canonical_decimal(
            _COMMON_SETUP + 2 * _COMMON_QUERY - oracle_token_cost(2_000, "6")
        ),
        complete_total=None,
        cps_state="unavailable",
        cps_value=None,
        cps_reason="incomplete_workload_cost",
        denominator_successes=1,
        notes="2 queries, 1 missing completion => known_subtotal 0.7622",
    ),
    "EV-007": ExpectedVector(
        vector_id="EV-007",
        layer="domain+persisted_v2",
        cost_state="unavailable",
        known_subtotal=None,
        complete_total=None,
        cps_state="unavailable",
        cps_value=None,
        cps_reason="incomplete_workload_cost",
        denominator_successes=1,
    ),
    "EV-008": ExpectedVector(
        vector_id="EV-008",
        layer="domain+persisted_v1_v2",
        cost_state="known",
        known_subtotal="0",
        complete_total="0",
        cps_state="known",
        cps_value="0",
        denominator_successes=1,
        zero_origin="measured_or_zero_price",
    ),
    "EV-009": ExpectedVector(
        vector_id="EV-009",
        layer="domain+persisted_v1_v2",
        cost_state="unavailable",
        known_subtotal=None,
        complete_total=None,
        cps_state="unavailable",
        cps_reason="incomplete_workload_cost",
        notes="explicit zero rate with missing quantity stays unavailable",
    ),
    "EV-010": ExpectedVector(
        vector_id="EV-010",
        layer="domain+persisted_v2",
        cost_state="known",
        known_subtotal=fraction_to_canonical_decimal(
            _COMMON_SETUP + oracle_token_cost(1_000, "0.10")
        ),
        complete_total=fraction_to_canonical_decimal(
            _COMMON_SETUP + oracle_token_cost(1_000, "0.10")
        ),
        cps_state="undefined",
        cps_reason="zero_successful_outcomes",
        denominator_successes=0,
        notes="incompatible dense row excludes unsent candidate 10000 prompt => 0.5101",
    ),
    "EV-011": ExpectedVector(
        vector_id="EV-011",
        layer="domain+persisted_v2",
        cost_state="known",
        known_subtotal=fraction_to_canonical_decimal(_COMMON_SETUP + _COMMON_QUERY),
        complete_total=fraction_to_canonical_decimal(_COMMON_SETUP + _COMMON_QUERY),
        cps_state="undefined",
        cps_reason="zero_successful_outcomes",
        denominator_successes=0,
    ),
    "EV-012": ExpectedVector(
        vector_id="EV-012",
        layer="domain+persisted_v3",
        cost_state="known",
        known_subtotal=fraction_to_canonical_decimal(_COMMON_SETUP),
        complete_total=fraction_to_canonical_decimal(_COMMON_SETUP),
        cps_state="undefined",
        cps_reason="zero_successful_outcomes",
        denominator_successes=0,
        notes="setup 0.51, zero executed queries",
    ),
    "EV-013": ExpectedVector(
        vector_id="EV-013",
        layer="domain+persisted_v3",
        cost_state="not_applicable",
        known_subtotal="0",
        complete_total="0",
        cps_state="undefined",
        cps_reason="zero_successful_outcomes",
        denominator_successes=0,
        zero_origin="no_consumption",
        notes="preparation never started; ambiguous skipped yields unknown fixed prep",
    ),
    "EV-014": ExpectedVector(
        vector_id="EV-014",
        layer="domain+persisted_v2",
        cost_state="known",
        known_subtotal=fraction_to_canonical_decimal(
            oracle_token_cost(20_000, "0.10") + oracle_fixed_cost("0.50")
        ),
        complete_total=fraction_to_canonical_decimal(
            oracle_token_cost(20_000, "0.10") + oracle_fixed_cost("0.50")
        ),
        cps_state="undefined",
        cps_reason="zero_successful_outcomes",
        denominator_successes=0,
        notes="setup partial batch 0.502 complete or partial depending on missing count",
    ),
    "EV-015": ExpectedVector(
        vector_id="EV-015",
        layer="pricing+cli+api",
        cost_state="reject",
        known_subtotal=None,
        complete_total=None,
        cps_state=None,
        expected_error="EconomicsError",
        notes="mixed currency USD vs EUR rejected",
    ),
    "EV-016": ExpectedVector(
        vector_id="EV-016",
        layer="pricing+source",
        cost_state="reject",
        known_subtotal=None,
        complete_total=None,
        cps_state=None,
        expected_error="EconomicsError",
        notes="invalid numeric / bounds rejected cleanly",
    ),
    "EV-017": ExpectedVector(
        vector_id="EV-017",
        layer="domain+persisted_v2",
        cost_state="known",
        known_subtotal=fraction_to_canonical_decimal(_COMMON_SETUP + 2 * _COMMON_QUERY),
        complete_total=fraction_to_canonical_decimal(_COMMON_SETUP + 2 * _COMMON_QUERY),
        cps_state="known",
        cps_value=oracle_cps_half_even_34(_COMMON_SETUP + 2 * _COMMON_QUERY, 2),
        denominator_successes=2,
        notes=(
            "0.7742 not " + fraction_to_canonical_decimal(2 * _COMMON_SETUP + 2 * _COMMON_QUERY)
        ),
    ),
    "EV-018": ExpectedVector(
        vector_id="EV-018",
        layer="persisted_v2",
        cost_state="known",
        known_subtotal=fraction_to_canonical_decimal(_COMMON_SETUP + 2 * _COMMON_QUERY),
        complete_total=fraction_to_canonical_decimal(_COMMON_SETUP + 2 * _COMMON_QUERY),
        cps_state="known",
        cps_value=oracle_cps_half_even_34(_COMMON_SETUP + 2 * _COMMON_QUERY, 2),
        denominator_successes=2,
        notes="eval-v1 1 success => 0.7742 vs eval-v2 2 successes => 0.3871",
    ),
    "EV-019": ExpectedVector(
        vector_id="EV-019",
        layer="persisted_v2",
        cost_state="known",
        known_subtotal=fraction_to_canonical_decimal(2 * (_COMMON_SETUP + 2 * _COMMON_QUERY)),
        complete_total=fraction_to_canonical_decimal(2 * (_COMMON_SETUP + 2 * _COMMON_QUERY)),
        cps_state="known",
        cps_value=oracle_cps_half_even_34(2 * (_COMMON_SETUP + 2 * _COMMON_QUERY), 2),
        denominator_successes=2,
        notes="doubled pricing => 1.5484",
    ),
    "EV-020": ExpectedVector(
        vector_id="EV-020",
        layer="domain+persisted_v2",
        cost_state="known",
        known_subtotal="0",
        complete_total="0",
        cps_state="known",
        cps_value="0",
        denominator_successes=1,
        zero_origin="measured_or_zero_price",
    ),
    "EV-021": ExpectedVector(
        vector_id="EV-021",
        layer="domain+persisted_v3",
        cost_state="known",
        known_subtotal=fraction_to_canonical_decimal(
            oracle_fixed_cost("0.50")
            + 6 * oracle_fixed_cost("0.20")
            + 4 * oracle_fixed_cost("0.10")
        ),
        complete_total=fraction_to_canonical_decimal(
            oracle_fixed_cost("0.50")
            + 6 * oracle_fixed_cost("0.20")
            + 4 * oracle_fixed_cost("0.10")
        ),
        cps_state="undefined",
        notes="whole 2.1, unallocated 0.5, full_context 1.2, lexical_rag 0.4",
    ),
    "EV-022": ExpectedVector(
        vector_id="EV-022",
        layer="domain+persisted_v3",
        cost_state="known",
        known_subtotal=fraction_to_canonical_decimal(
            oracle_fixed_cost("0.50") + 6 * oracle_fixed_cost("0.20")
        ),
        complete_total=fraction_to_canonical_decimal(
            oracle_fixed_cost("0.50") + 6 * oracle_fixed_cost("0.20")
        ),
        cps_state="undefined",
        notes="whole 1.7, unused prep 0.5, full_context 1.2",
    ),
    "EV-023": ExpectedVector(
        vector_id="EV-023",
        layer="domain+persisted_v3",
        cost_state="known",
        known_subtotal=fraction_to_canonical_decimal(
            oracle_fixed_cost("0.50")
            + 6 * oracle_fixed_cost("0.20")
            + 4 * oracle_fixed_cost("0.10")
            + oracle_fixed_cost("0.03")
        ),
        complete_total=fraction_to_canonical_decimal(
            oracle_fixed_cost("0.50")
            + 6 * oracle_fixed_cost("0.20")
            + 4 * oracle_fixed_cost("0.10")
            + oracle_fixed_cost("0.03")
        ),
        cps_state="undefined",
        notes="whole 2.13, unreached 0.03, full 1.2, lexical 0.4",
    ),
    "EV-024": ExpectedVector(
        vector_id="EV-024",
        layer="domain+persisted_v2",
        cost_state="partial",
        known_subtotal=fraction_to_canonical_decimal(
            oracle_token_cost(20_000, "0.10") + oracle_fixed_cost("0.50")
        ),
        complete_total=None,
        cps_state="unavailable",
        cps_reason="incomplete_workload_cost",
        notes="partial corpus 0.002 + prep 0.5 => known_subtotal 0.502",
    ),
    "EV-025": ExpectedVector(
        vector_id="EV-025",
        layer="domain+persisted_v1_v3",
        cost_state="known",
        known_subtotal=fraction_to_canonical_decimal(oracle_fixed_cost("0.10")),
        complete_total=fraction_to_canonical_decimal(oracle_fixed_cost("0.10")),
        cps_state="undefined",
        notes="true->0.1, unknown->unavailable, false->not_applicable",
    ),
    "EV-026": ExpectedVector(
        vector_id="EV-026",
        layer="domain+persisted",
        cost_state="unmodeled",
        known_subtotal=None,
        complete_total=None,
        cps_state="unavailable",
        cps_reason="unmodeled_workload_cost",
        notes="all excluded => unmodeled/null; nonempty idle => not_applicable/0/no_consumption",
    ),
    "EV-027": ExpectedVector(
        vector_id="EV-027",
        layer="domain+persisted",
        cost_state="partial",
        known_subtotal=fraction_to_canonical_decimal(_COMMON_SETUP),
        complete_total=None,
        cps_state="unavailable",
        cps_reason="incomplete_workload_cost",
        denominator_successes=0,
    ),
    "EV-028": ExpectedVector(
        vector_id="EV-028",
        layer="domain+persisted",
        cost_state="known",
        known_subtotal=fraction_to_canonical_decimal(oracle_token_cost(10_000, "3")),
        complete_total=fraction_to_canonical_decimal(oracle_token_cost(10_000, "3")),
        cps_state="known",
        cps_value=oracle_cps_half_even_34(oracle_token_cost(10_000, "3"), 1),
        denominator_successes=1,
        notes="ignores source saved cost 0.02; modeled total 0.03",
    ),
    "EV-029": ExpectedVector(
        vector_id="EV-029",
        layer="domain+persisted",
        cost_state="known",
        known_subtotal=fraction_to_canonical_decimal(oracle_fixed_cost("0.30")),
        complete_total=fraction_to_canonical_decimal(oracle_fixed_cost("0.30")),
        cps_state="undefined",
        cps_reason="zero_successful_outcomes",
        denominator_successes=0,
    ),
    "EV-030": ExpectedVector(
        vector_id="EV-030",
        layer="domain+persisted_v1_v2",
        cost_state="unavailable",
        known_subtotal=None,
        complete_total=None,
        cps_state="unavailable",
        cps_reason="incomplete_workload_cost",
        notes="unknown event truth with 0.00 charge stays unavailable",
    ),
    "EV-031": ExpectedVector(
        vector_id="EV-031",
        layer="domain+persisted",
        cost_state="known",
        known_subtotal=fraction_to_canonical_decimal(oracle_token_cost(1, "0.000000000000000001")),
        complete_total=fraction_to_canonical_decimal(oracle_token_cost(1, "0.000000000000000001")),
        cps_state="known",
        cps_value="0.000000000000000000000001",
        denominator_successes=1,
    ),
    "EV-032": ExpectedVector(
        vector_id="EV-032",
        layer="domain+persisted",
        cost_state="known",
        known_subtotal="2",
        complete_total="2",
        cps_state="known",
        cps_value=oracle_cps_half_even_34(Fraction(2, 1), 3),
        denominator_successes=3,
        notes="1/3 -> 0.333...33 and 2/3 -> 0.666...67",
    ),
}

M13_TIE_VECTORS: tuple[tuple[Fraction, int, str], ...] = (
    (
        Fraction(10**10, 1) + Fraction(5, 10**24),
        2,
        "5000000000.000000000000000000000002",
    ),
    (
        Fraction(10**10, 1) + Fraction(7, 10**24),
        2,
        "5000000000.000000000000000000000004",
    ),
    (
        Fraction(2 * 10**33 + 1, 1),
        2,
        "1000000000000000000000000000000000",
    ),
    (
        Fraction(2 * 10**33 + 3, 1),
        2,
        "1000000000000000000000000000000002",
    ),
)
