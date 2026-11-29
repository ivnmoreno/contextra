from contextra.accounting import embedding_cost, embedding_tokens, sum_embedding_measurements
from contextra.jsonio import Json


def test_known_usage_and_price_keep_origins_and_zero_distinct() -> None:
    reported = embedding_tokens(("ignored for reported size",), 6, False)
    estimated = embedding_tokens(("🙂x", "1234"), None, False)
    assert reported["value"] == 6 and reported["origin"] == "provider_reported"
    assert estimated["value"] == 3 and estimated["origin"] == "estimated"
    combined = sum_embedding_measurements([reported, estimated])
    assert combined["value"] == 9
    assert combined["by_origin"] == {"provider_reported": 6, "estimated": 3}
    assert embedding_cost(combined, None, False)["origin"] == "unavailable"
    priced: dict[str, Json] = {
        "pricing_id": "usd",
        "currency": "USD",
        "embedding_per_million_tokens": 200000,
    }
    assert embedding_cost(combined, priced, False)["value"] == 1.8
    assert (
        embedding_cost(combined, priced | {"embedding_per_million_tokens": 0}, True)["value"] == 0
    )
