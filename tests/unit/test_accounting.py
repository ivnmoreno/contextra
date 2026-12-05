from contextra.accounting import cost, estimate, prompt_estimate, token_measurements
from contextra.jsonio import Json, as_object
from contextra.providers import Usage


def test_estimate_and_separate_rounding() -> None:
    assert estimate("") == 0
    assert estimate("ééé") == 2
    assert prompt_estimate("a", "b") == 2
    assert estimate("ab") == 1


def test_tokens_partial_cost_and_no_submission() -> None:
    tokens = token_measurements("a", "b", "", None, Usage(1_000_000, None), True, "endpoint")
    prices: dict[str, Json] = {
        "pricing_id": "unit",
        "currency": "USD",
        "input_per_million_tokens": 2.0,
        "output_per_million_tokens": 4.0,
    }
    calculated = cost(tokens, prices, True, False)
    total = as_object(calculated["total"])
    assert total["value"] == 2.0
    assert total["completeness"] == "partial"
    assert total["missing_components"] == ["output"]
    assert as_object(cost(tokens, None, True, False)["total"])["origin"] == "unavailable"
    unsent = token_measurements("a", "b", "context", None, None, False, "offline_fixture")
    assert as_object(unsent["prompt"])["scope"] == "not_submitted"
    assert as_object(cost(unsent, prices, False, True)["total"])["origin"] == "not_applicable"


def test_output_estimates_and_valid_zero_prices() -> None:
    tokens = token_measurements("a", "b", "context", "four", None, True, "offline_fixture")
    assert as_object(tokens["prompt"])["value"] == 2
    assert as_object(tokens["completion"])["value"] == 1
    prices: dict[str, Json] = {
        "pricing_id": "free",
        "currency": "USD",
        "input_per_million_tokens": 0,
        "output_per_million_tokens": 0,
    }
    assert as_object(cost(tokens, prices, True, True)["total"])["value"] == 0


def test_cost_total_overflow_falls_back_to_unavailable() -> None:
    tokens = token_measurements("a", "b", "c", "d", Usage(1_000_000, 1_000_000), True, "endpoint")
    prices: dict[str, Json] = {
        "pricing_id": "huge",
        "currency": "USD",
        "input_per_million_tokens": 1e308,
        "output_per_million_tokens": 1e308,
    }
    calculated = cost(tokens, prices, True, False)
    assert as_object(calculated["input"])["value"] == 1e308
    assert as_object(calculated["output"])["value"] == 1e308
    total = as_object(calculated["total"])
    assert total["origin"] == "unavailable"
    assert "finite numeric range" in str(total["reason"])
