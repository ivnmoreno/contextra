"""Generation prefix policy and normalized cache evidence."""

import statistics
from collections import Counter
from dataclasses import dataclass
from typing import Literal

from .jsonio import Json, as_number, as_object, fields, fingerprint

CachePolicy = Literal["not_requested", "explicit_prefix"]
CacheSource = Literal["simulated_prefix", "simulated_transport", "endpoint"]
CACHE_SOURCES: tuple[CacheSource, ...] = ("simulated_prefix", "simulated_transport", "endpoint")
CACHE_SCHEMA = "contextra.result/4"
CACHE_METHOD = "generation-prefix-v1"
TTL_SECONDS = 300
TTL_NS = TTL_SECONDS * 1_000_000_000
SIMULATED_MIN_WORDS = 64
MAX_COUNT = 10**18 - 1
COMPONENTS = ("ordinary", "write", "read", "output")


@dataclass(frozen=True)
class CacheUsage:
    ordinary: int | None = None
    write: int | None = None
    read: int | None = None
    output: int | None = None

    def __post_init__(self) -> None:
        for value in (self.ordinary, self.write, self.read, self.output):
            if value is not None and (type(value) is not int or not 0 <= value <= MAX_COUNT):
                raise ValueError("cache usage must contain bounded nonnegative counts or null")
        if self.logical_input is not None and self.logical_input > MAX_COUNT:
            raise ValueError("logical input exceeds supported range")

    @property
    def logical_input(self) -> int | None:
        if self.ordinary is None or self.write is None or self.read is None:
            return None
        return self.ordinary + self.write + self.read

    @property
    def activity(self) -> str:
        if self.write is None or self.read is None:
            return "unknown"
        if self.read and self.write:
            return "mixed"
        if self.read:
            return "read"
        return "write" if self.write else "no_activity"

    def to_dict(self) -> dict[str, Json]:
        return {
            "ordinary": self.ordinary,
            "write": self.write,
            "read": self.read,
            "output": self.output,
        }

    @classmethod
    def from_dict(cls, raw: Json) -> "CacheUsage":
        value = as_object(raw)
        fields(value, set(COMPONENTS))
        counts: list[int | None] = []
        for key in COMPONENTS:
            count = value[key]
            if count is not None and type(count) is not int:
                raise ValueError("invalid cache usage count")
            counts.append(count)
        return cls(*counts)


def prefix_sha256(
    *,
    dataset: dict[str, Json],
    ordered_segments: Json,
    system: str,
    native: bool,
    model: str,
    generation: dict[str, Json],
) -> str:
    """The renderer revision and ordered segment hashes identify the context block."""
    return fingerprint(
        {
            "method": CACHE_METHOD,
            "policy": "explicit_prefix",
            "ttl_seconds": TTL_SECONDS,
            "provider_rendering": "anthropic-messages-2026-10-21" if native else "offline",
            "model": model,
            "effective_generation": generation,
            "dataset_id": dataset["dataset_id"],
            "corpus_version": dataset["version"],
            "system": system,
            "context_segments": ordered_segments,
        }
    )


@dataclass
class PrefixSimulator:
    """Exact-prefix-only simulator owned by one execution."""

    prefix: str | None = None
    deadline: int = 0

    def observe(
        self,
        now: int,
        prefix: str | None,
        prefix_words: int,
        input_tokens: int | None,
        output_tokens: int | None,
    ) -> CacheUsage:
        if input_tokens is None:
            return CacheUsage(output=output_tokens)
        if prefix is None or prefix_words < SIMULATED_MIN_WORDS:
            return CacheUsage(input_tokens, 0, 0, output_tokens)
        reused = self.prefix == prefix and now < self.deadline
        self.prefix = prefix
        self.deadline = now + TTL_NS
        return CacheUsage(
            input_tokens - prefix_words,
            0 if reused else prefix_words,
            prefix_words if reused else 0,
            output_tokens,
        )


def evidence(
    policy: CachePolicy,
    source: CacheSource,
    prefix: str | None,
    attempt: int | None,
    attempted: bool,
    usage: CacheUsage,
    resolved_model: str | None,
    simulated_prefix_words: int | None,
) -> dict[str, Json]:
    return {
        "policy": policy,
        "source": source,
        "prefix_sha256": prefix,
        "attempt": attempt,
        "activity": usage.activity if attempted else "not_applicable",
        "usage": usage.to_dict(),
        "resolved_model": resolved_model,
        "simulated_prefix_words": simulated_prefix_words,
    }


def _latency(rows: list[dict[str, Json]], component: str) -> dict[str, Json]:
    values = [
        as_number(measure["value"])
        for row in rows
        if "value" in (measure := as_object(as_object(row["timings"])[component]))
    ]
    return {
        "samples": len(values),
        "missing": len(rows) - len(values),
        "mean_ms": statistics.mean(values) if values else None,
    }


def _observed_latency_prefix(rows: list[dict[str, Json]]) -> list[Json]:
    totals = {"generation_ms": 0.0, "end_to_end_ms": 0.0}
    samples = dict.fromkeys(totals, 0)
    attempted = 0
    result: list[Json] = []
    for scheduled, row in enumerate(rows, start=1):
        timings = as_object(row["timings"])
        if row["request_attempted"] is True:
            attempted += 1
            for name in totals:
                measure = as_object(timings[name])
                if "value" in measure:
                    totals[name] = as_number(totals[name] + as_number(measure["value"]))
                    samples[name] += 1
        result.append(
            {
                "scheduled": scheduled,
                "attempted": attempted,
                **{
                    name: {
                        "known_subtotal": totals[name] if samples[name] else None,
                        "samples": samples[name],
                        "missing": attempted - samples[name],
                    }
                    for name in totals
                },
            }
        )
    return result


def summarize_cache(rows: list[dict[str, Json]]) -> dict[str, Json]:
    attempted = [row for row in rows if row["request_attempted"] is True]
    saved_usage = [CacheUsage.from_dict(as_object(row["cache"])["usage"]) for row in attempted]
    read_known = [usage.read for usage in saved_usage if usage.read is not None]
    complete = [
        (usage.read, total)
        for usage in saved_usage
        if usage.read is not None and (total := usage.logical_input) is not None
    ]
    complete_read = sum(read for read, _ in complete)
    complete_total = sum(total for _, total in complete)
    hits = sum(read > 0 for read in read_known)
    first = [row for row in attempted if as_object(row["cache"])["attempt"] == 1]
    later = [row for row in attempted if as_object(row["cache"])["attempt"] not in (1, None)]
    usage_totals: dict[str, Json] = {}
    for key in (*COMPONENTS, "logical_input"):
        counts = [
            count
            for usage in saved_usage
            if (count := usage.logical_input if key == "logical_input" else usage.to_dict()[key])
            is not None
            and type(count) is int
        ]
        usage_totals[key] = {
            "total": sum(counts) if counts else None,
            "known": len(counts),
            "missing": len(attempted) - len(counts),
        }
    activity = Counter(usage.activity for usage in saved_usage)
    strata = {"first": first, "subsequent": later}
    for state in ("read", "write", "mixed", "no_activity", "unknown"):
        strata[state] = [row for row in attempted if as_object(row["cache"])["activity"] == state]
    return {
        "scheduled": len(rows),
        "attempted": len(attempted),
        "status_counts": dict(Counter(str(row["status"]) for row in rows)),
        "activity": {
            state: activity[state] for state in strata if state not in ("first", "subsequent")
        },
        "first_attempts": len(first),
        "subsequent_attempts": len(later),
        "confirmed_models": sum(
            evidence.get("resolved_model") is not None or evidence.get("model_confirmed") is True
            for row in attempted
            for evidence in (as_object(row["cache"]),)
        ),
        "hit_rate": {
            "hits": hits,
            "known": len(read_known),
            "unknown": len(attempted) - len(read_known),
            "value": hits / len(read_known) if read_known else None,
        },
        "cache_read_fraction": {
            "read_tokens": complete_read,
            "logical_input_tokens": complete_total,
            "complete_attempts": len(complete),
            "value": complete_read / complete_total if complete_total else None,
        },
        "tokens": usage_totals,
        "observed_latency_prefix": _observed_latency_prefix(rows),
        "latency": {
            name: {key: _latency(group, key) for key in ("generation_ms", "end_to_end_ms")}
            for name, group in strata.items()
        },
    }
