"""Token estimates and supplied-price component costs, independent of quality status."""

import math

from .cache import CacheUsage
from .jsonio import Json, as_number, as_object, as_string
from .providers import Usage

ESTIMATOR = "utf8-bytes-div4-v1"


def estimate(text: str) -> int:
    return (len(text.encode("utf-8")) + 3) // 4


def prompt_estimate(system_message: str, user_message: str) -> int:
    return estimate(system_message) + estimate(user_message)


def missing(origin: str, reason: str) -> dict[str, Json]:
    return {"origin": origin, "reason": reason}


def measured(value: float) -> dict[str, Json]:
    return {"value": value, "origin": "measured"}


def token_measurements(
    system: str,
    user: str,
    context: str,
    answer: str | None,
    usage: Usage | None,
    attempted: bool,
    source: str,
) -> dict[str, Json]:
    scope = "attempted_request" if attempted else "not_submitted"
    result: dict[str, Json] = {
        "context": {
            "value": estimate(context),
            "origin": "estimated",
            "method": ESTIMATOR,
            "scope": "context_size",
        }
    }
    for name, reported, estimated in (
        ("prompt", usage.input_tokens if usage else None, prompt_estimate(system, user)),
        (
            "completion",
            usage.output_tokens if usage else None,
            estimate(answer) if answer is not None else None,
        ),
    ):
        if reported is not None and attempted:
            result[name] = {
                "value": reported,
                "origin": "provider_reported",
                "source": source,
                "scope": scope,
            }
        elif estimated is not None:
            result[name] = {
                "value": estimated,
                "origin": "estimated",
                "method": ESTIMATOR,
                "scope": scope,
            }
        else:
            result[name] = missing(
                "unavailable" if attempted else "not_applicable", "no usage or usable response text"
            )
    return result


def cost(
    tokens: dict[str, Json],
    prices: dict[str, Json] | None,
    attempted: bool,
    offline: bool,
    *,
    cache_usage: CacheUsage | None = None,
    cache_source: Json = None,
) -> dict[str, Json]:
    result: dict[str, Json] = {
        "included": [],
        "excluded": {
            "preparation": "unmodeled",
            "retrieval_infrastructure": "unmodeled",
            "evaluator": "outside generation cost",
            "embeddings": "not used",
            "retries": "not performed",
        },
        "labeling": "illustrative_offline" if offline else "calculated_from_supplied_pricing",
    }
    basis: dict[str, Json] = {
        "pricing_id": prices["pricing_id"] if prices else None,
        "unit": "per_million_tokens",
    }
    known = []
    absent = []
    included: list[Json] = []
    components = {
        "input": as_object(tokens["prompt"]),
        "output": as_object(tokens["completion"]),
    }
    if cache_usage is not None:
        components = {}
        for component, quantity in (
            ("input", cache_usage.ordinary),
            ("cache_write", cache_usage.write),
            ("cache_read", cache_usage.read),
            ("output", cache_usage.output),
        ):
            components[component] = (
                {"value": quantity, "origin": cache_source}
                if quantity is not None
                else missing("unavailable", "no valid cache usage")
            )
    for component, token in components.items():
        basis[component] = token["origin"]
        rate = prices.get(component + "_per_million_tokens") if prices is not None else None
        free_zero = cache_usage is not None and token.get("value") == 0 and prices is not None
        if not attempted:
            result[component] = missing("not_applicable", "no request attempted")
        elif prices is None or "value" not in token or (rate is None and not free_zero):
            result[component] = missing(
                "unavailable",
                "no pricing"
                if prices is None or (rate is None and "value" in token)
                else "no valid token usage or estimate",
            )
            absent.append(component)
        else:
            try:
                value = as_number(
                    as_number(token["value"]) / 1_000_000 * as_number(0 if free_zero else rate)
                )
            except (ValueError, OverflowError):
                result[component] = missing(
                    "unavailable", "cost calculation exceeds finite numeric range"
                )
                absent.append(component)
                continue
            result[component] = {
                "value": value,
                "currency": prices["currency"],
                "origin": "calculated_estimate",
            }
            known.append(value)
            included.append(component)
    result["basis"] = basis
    result["included"] = included
    excluded = as_object(result["excluded"])
    for component in components:
        observation = as_object(result[component])
        if "value" not in observation:
            excluded[component] = as_string(observation["reason"])
    if known and prices is not None:
        try:
            total_value = as_number(math.fsum(known))
        except (ValueError, OverflowError):
            result["total"] = missing(
                "unavailable", "cost calculation exceeds finite numeric range"
            )
        else:
            result["total"] = {
                "value": total_value,
                "currency": prices["currency"],
                "origin": "calculated_estimate",
                "completeness": "partial" if absent else "complete",
                "missing_components": list(absent),
            }
    else:
        result["total"] = missing(
            "unavailable" if attempted else "not_applicable", "no known applicable cost components"
        )
    return result


_EMBEDDING_SOURCES = frozenset(
    {"endpoint", "simulated_transport", "injected_provider", "offline_fixture"}
)


def embedding_tokens(
    inputs: tuple[str, ...],
    reported: int | None,
    offline: bool,
    *,
    source: str = "endpoint",
) -> dict[str, Json]:
    """An attempted embedding batch, counted separately from generation."""
    if source not in _EMBEDDING_SOURCES:
        raise ValueError("invalid embedding token source")
    if reported is not None and not offline:
        return {
            "value": reported,
            "origin": "provider_reported",
            "source": source,
            "unit": "tokens",
        }
    return {
        "value": sum(estimate(text) for text in inputs),
        "origin": "estimated",
        "method": ESTIMATOR,
        "unit": "tokens",
    }


def sum_embedding_measurements(parts: list[dict[str, Json]]) -> dict[str, Json]:
    origins: dict[str, int] = {}
    reported_sources: set[str] = set()
    unavailable = 0
    for part in parts:
        origin = as_string(part["origin"])
        if origin == "not_applicable":
            continue
        if "value" not in part:
            unavailable += int(as_number(part.get("unavailable_components", 1)))
            continue
        if "source" in part and part["source"] is not None:
            src = as_string(part["source"])
            if src not in _EMBEDDING_SOURCES:
                raise ValueError("invalid embedding token source")
            reported_sources.add(src)
        by_origin = as_object(part.get("by_origin", {origin: part["value"]}))
        for name, value in by_origin.items():
            if type(value) is not int or value < 0:
                raise ValueError("invalid embedding token total")
            origins[name] = origins.get(name, 0) + value
        unavailable += int(as_number(part.get("unavailable_components", 0)))
    if not origins:
        if unavailable:
            return missing("unavailable", "no known token count") | {
                "unavailable_components": unavailable
            }
        return missing("not_applicable", "no embedding request attempted")
    if len(reported_sources) > 1:
        raise ValueError("mixed simulated and endpoint embedding sources in one run")
    total: dict[str, Json] = {
        "origin": next(iter(origins)) if len(origins) == 1 else "mixed",
        "value": sum(origins.values()),
        "unit": "tokens",
        "by_origin": dict[str, Json](origins),
        "unavailable_components": unavailable,
        "completeness": "partial" if unavailable else "complete",
    }
    if "estimated" in origins:
        total["method"] = ESTIMATOR
    if "provider_reported" in origins:
        total["source"] = next(iter(reported_sources), "endpoint")
    return total


def embedding_cost(
    tokens: dict[str, Json], prices: dict[str, Json] | None, offline: bool
) -> dict[str, Json]:
    if tokens["origin"] == "not_applicable":
        return missing("not_applicable", "no embedding request attempted")
    if prices is None:
        return missing("unavailable", "no embedding price configured")
    if "value" not in tokens:
        return missing("unavailable", "embedding token count unavailable")
    try:
        value = as_number(
            as_number(tokens["value"])
            / 1_000_000
            * as_number(prices["embedding_per_million_tokens"])
        )
    except (OverflowError, ValueError):
        return missing("unavailable", "cost calculation exceeds finite numeric range")
    return {
        "value": value,
        "origin": "calculated_estimate",
        "currency": prices["currency"],
        "pricing_id": prices["pricing_id"],
        "unit": "currency_per_million_tokens",
        "rate_per_million_tokens": prices["embedding_per_million_tokens"],
        "token_origin": tokens["origin"],
        "labeling": "illustrative_offline" if offline else "calculated_from_supplied_pricing",
        "completeness": tokens.get("completeness", "complete"),
        "missing_components": tokens.get("unavailable_components", 0),
    }
