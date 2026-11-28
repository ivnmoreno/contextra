"""Token estimates and supplied-price component costs, independent of quality status."""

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
    tokens: dict[str, Json], prices: dict[str, Json] | None, attempted: bool, offline: bool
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
    for component, name in (("input", "prompt"), ("output", "completion")):
        token = as_object(tokens[name])
        basis[component] = token["origin"]
        if not attempted:
            result[component] = missing("not_applicable", "no request attempted")
        elif prices is None or "value" not in token:
            result[component] = missing(
                "unavailable",
                "no pricing" if prices is None else "no valid token usage or estimate",
            )
            absent.append(component)
        else:
            try:
                value = as_number(
                    as_number(token["value"])
                    / 1_000_000
                    * as_number(prices[component + "_per_million_tokens"])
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
    for component in ("input", "output"):
        observation = as_object(result[component])
        if "value" not in observation:
            excluded[component] = as_string(observation["reason"])
    if known and prices is not None:
        result["total"] = {
            "value": as_number(sum(known)),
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
