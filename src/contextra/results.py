"""Immutable result snapshots, simple aggregates, strict persistence and fingerprints."""

import math
import re
import statistics
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TextIO
from uuid import UUID

from .accounting import ESTIMATOR, embedding_cost, missing, sum_embedding_measurements
from .embeddings import EMBEDDING_CATEGORIES, ResolvedIdentity
from .jsonio import (
    ContextraError,
    Json,
    as_array,
    as_number,
    as_object,
    as_string,
    canonical,
    fields,
    fingerprint,
    loads,
    nonempty,
)

STATUSES = ("completed", "failed", "incompatible", "skipped", "interrupted")
OUTCOMES = ("correct", "incorrect", "justified_abstention", "unjustified_abstention")
_FloatSum = Callable[[Iterable[float]], float]
METHODS: Mapping[str, Json] = MappingProxyType(
    {
        "segmentation": "paragraph-v1",
        "tokenizer": "lexical-v1",
        "retrieval": "bm25(k1=1.5,b=0.75)",
        "token_estimator": "utf8-bytes-div4-v1",
        "normalization": "norm-v1",
        "abstention": "sentinel-exact-v1",
        "evaluation": "eval-v1",
    }
)

LIMITATIONS = (
    "Offline results verify software behavior only, not real model performance.",
    "Lexical BM25 is a baseline, not representative of all RAG implementations.",
    "Variant containment is not semantic correctness and cannot detect negation or contradictions.",
    "Exact sentinel recognition misses paraphrases, punctuation and internal whitespace changes.",
    "Evidence quotes crossing segment boundaries are counted undelivered.",
    "UTF-8 bytes/4 may under- or overestimate tokens; provider framing is omitted.",
    "Attempted-request estimates do not confirm provider processing or billing.",
    "Cost covers supplied-price generation tokens only; other experiment costs are excluded.",
    "A small original fixture supports no general architecture-superiority claim.",
    "Injected Python is trusted arbitrary code; preflight is not a sandbox.",
    "External generation may remain nondeterministic even with a seed.",
)


class ResultError(ContextraError):
    """Invalid or unsupported saved result."""


@dataclass(frozen=True)
class Observation:
    snapshot: str

    def to_dict(self) -> dict[str, Json]:
        return as_object(loads(self.snapshot))


@dataclass(frozen=True)
class ExperimentResult:
    snapshot: str

    def __post_init__(self) -> None:
        as_object(loads(self.snapshot))

    def to_dict(self) -> dict[str, Json]:
        return as_object(loads(self.snapshot))

    @property
    def run(self) -> dict[str, Json]:
        return as_object(self.to_dict()["run"])

    @property
    def observations(self) -> tuple[Observation, ...]:
        return tuple(Observation(canonical(v)) for v in as_array(self.to_dict()["observations"]))


class OutputError(ContextraError):
    def __init__(
        self,
        message: str,
        *,
        result: ExperimentResult | None = None,
        written_paths: tuple[Path, ...] = (),
    ) -> None:
        self.result = result
        self.written_paths = written_paths
        super().__init__(message)


def deterministic_fingerprint(result: dict[str, Json]) -> str:
    projected = as_object(loads(canonical(result)))
    for name in ("deterministic_content_sha256", "artifacts", "strategy_preparation_ms"):
        projected.pop(name, None)
    if projected["schema"] == "contextra.result/2":
        projected.pop("embedding_preparation_timings", None)
    run = as_object(projected["run"])
    for name in ("run_id", "started_at", "finished_at", "python_version", "platform"):
        run.pop(name, None)
    for value in as_array(projected["observations"]):
        as_object(value).pop("timings", None)
    for value in as_object(projected["aggregates"]).values():
        strategy = as_object(value)
        strategy.pop("latency_ms", None)
        strategy.pop("attempted_execution_ms", None)
        if projected["schema"] == "contextra.result/2":
            strategy.pop("embedding_timings", None)
    return fingerprint(projected)


def _pair(row: dict[str, Json]) -> tuple[str, str]:
    return as_string(row["question_id"]), as_string(row["strategy_id"])


def _metadata(
    rows: list[dict[str, Json]],
    chosen: list[dict[str, Json]],
    formula: str,
    unit: str,
    denominator: int | None = None,
) -> dict[str, Json]:
    included = {_pair(row) for row in chosen}
    excluded = Counter(as_string(row["status"]) for row in rows if _pair(row) not in included)
    result: dict[str, Json] = {
        "formula": formula,
        "origin": "calculated",
        "n": len(chosen),
        "unit": unit,
        "included_observations": [list(_pair(row)) for row in chosen],
        "excluded": dict(excluded),
        "exclusion_reason": "not applicable or unavailable for this metric",
    }
    if denominator is not None:
        result["denominator"] = denominator
    return result


def _mean(
    rows: list[dict[str, Json]],
    chosen: list[dict[str, Json]],
    values: list[float],
    formula: str,
    unit: str = "ratio",
) -> dict[str, Json]:
    meta = _metadata(rows, chosen, formula, unit, len(chosen) if unit == "ratio" else None)
    if values:
        meta.update({"value": statistics.mean(values), "origin": "calculated"})
    else:
        meta.update(missing("unavailable", "no applicable numeric observations"))
    return meta


def _timing(row: dict[str, Json], component: str) -> dict[str, Json]:
    return as_object(as_object(row["timings"])[component])


def _generation_token_total(counts: list[int], legacy_sum: _FloatSum | None) -> int | float:
    total = sum(counts)
    if total <= 2**53:
        # Preserve the historical JSON representation and fingerprint for exactly
        # representable totals. Every intermediate count was exact in this range.
        return float(total)
    if legacy_sum is not None:
        # Older writers summed float conversions of these integer counts.
        return legacy_sum(map(float, counts))
    return total


def aggregate(
    observations: list[dict[str, Json]],
    evaluations: list[dict[str, Json]],
    *,
    _legacy_sum: _FloatSum | None = None,
) -> dict[str, Json]:
    sum_measurements = math.fsum if _legacy_sum is None else _legacy_sum
    by_pair = {_pair(e): e for e in evaluations}
    result: dict[str, Json] = {}
    for strategy_id in dict.fromkeys(as_string(o["strategy_id"]) for o in observations):
        rows = [o for o in observations if o["strategy_id"] == strategy_id]
        completed = [o for o in rows if o["status"] == "completed"]
        counts: dict[str, Json] = {
            status: sum(o["status"] == status for o in rows) for status in STATUSES
        }
        counts["total"] = len(rows)
        outcomes: dict[str, Json] = {
            outcome: sum(by_pair[_pair(o)]["outcome"] == outcome for o in completed)
            for outcome in OUTCOMES
        }
        group: dict[str, Json] = {
            "status_counts": _metadata(rows, rows, "count by status", "observations")
            | {"value": counts},
            "outcome_counts": _metadata(
                rows, completed, "count completed by outcome", "observations"
            )
            | {"value": outcomes},
        }
        correct = as_number(outcomes["correct"]) + as_number(outcomes["justified_abstention"])
        group["outcome_correct_rate"] = _metadata(
            rows, completed, "(correct + justified_abstention) / completed", "ratio", len(completed)
        ) | (
            {"value": correct / len(completed)}
            if completed
            else missing("unavailable", "no completed observations")
        )
        answerable = [
            o for o in completed if as_object(by_pair[_pair(o)]["reference"])["answerable"] is True
        ]
        group["answerable_correct_rate"] = _metadata(
            rows, answerable, "correct / completed answerable", "ratio", len(answerable)
        ) | (
            {"value": as_number(outcomes["correct"]) / len(answerable)}
            if answerable
            else missing("unavailable", "no completed answerable observations")
        )
        evidence_rows = [
            o
            for o in rows
            if o["status"] in {"completed", "failed"}
            and "coverage" in as_object(by_pair[_pair(o)]["evidence"])
        ]
        group["evidence_coverage_mean"] = _mean(
            rows,
            evidence_rows,
            [
                as_number(as_object(by_pair[_pair(o)]["evidence"])["coverage"])
                for o in evidence_rows
            ],
            "mean(applicable numeric evidence coverage)",
        )
        latency: dict[str, Json] = {}
        attempted: dict[str, Json] = {}
        for component in ("end_to_end_ms", "retrieval_ms", "generation_ms"):
            all_measured = [o for o in rows if "value" in _timing(o, component)]
            selected = [o for o in completed if "value" in _timing(o, component)]
            values = [as_number(_timing(o, component)["value"]) for o in selected]
            summary = _metadata(rows, selected, f"min/median/mean/max completed {component}", "ms")
            if values:
                summary.update(
                    {
                        "min": min(values),
                        "median": statistics.median(values),
                        "mean": statistics.mean(values),
                        "max": max(values),
                        "origin": "measured",
                    }
                )
            else:
                summary.update(
                    missing(
                        "not_applicable"
                        if component == "retrieval_ms" and strategy_id == "full_context"
                        else "unavailable",
                        "no applicable measured observations",
                    )
                )
            if component == "end_to_end_ms":
                latency.update(summary)
            else:
                latency[component] = summary
            total = _metadata(rows, all_measured, f"sum(all measured {component})", "ms")
            total.update(
                {
                    "value": sum_measurements(
                        as_number(_timing(o, component)["value"]) for o in all_measured
                    ),
                    "origin": "measured",
                }
                if all_measured
                else missing(
                    "not_applicable"
                    if component == "retrieval_ms" and strategy_id == "full_context"
                    else "unavailable",
                    "no applicable measured attempts",
                )
            )
            attempted[component] = total
        group["latency_ms"], group["attempted_execution_ms"] = latency, attempted
        token_aggregates: dict[str, Json] = {}
        for component in ("prompt", "completion", "context"):
            selected = [
                o
                for o in rows
                if "value" in as_object(as_object(o["tokens"])[component])
                and (component == "context" or o["request_attempted"] is True)
            ]
            meta = _metadata(
                rows,
                selected,
                "mean(context size)"
                if component == "context"
                else f"sum(known attempted {component} tokens) by origin",
                "tokens",
            )
            values_by_origin: dict[str, list[int]] = {"provider_reported": [], "estimated": []}
            for o in selected:
                token = as_object(as_object(o["tokens"])[component])
                values_by_origin[as_string(token["origin"])].append(_count(token["value"]))
            for origin, amounts in values_by_origin.items():
                meta[origin] = (
                    _generation_token_total(amounts, _legacy_sum)
                    if amounts
                    else missing("unavailable", "no observations from this origin")
                )
            meta["unavailable_count"] = sum(
                o["request_attempted"] is True
                and "value" not in as_object(as_object(o["tokens"])[component])
                for o in rows
            )
            if component == "context":
                meta.update(
                    {
                        "value": statistics.mean(
                            as_number(as_object(as_object(o["tokens"])[component])["value"])
                            for o in selected
                        )
                    }
                    if selected
                    else missing("unavailable", "no context sizes")
                )
            token_aggregates[component] = meta
        group["tokens"] = token_aggregates
        cost_rows = [o for o in rows if "value" in as_object(as_object(o["cost"])["total"])]
        currency = (
            as_object(as_object(cost_rows[0]["cost"])["total"])["currency"]
            if cost_rows
            else "currency_unavailable"
        )
        cost_summary = _metadata(
            rows,
            cost_rows,
            "sum(known input/output costs over applicable attempts)",
            as_string(currency),
        )
        absent: list[Json] = []
        bases: list[Json] = []
        for o in rows:
            row_cost = as_object(o["cost"])
            if o["request_attempted"] is True:
                components: list[Json] = [
                    c for c in ("input", "output") if "value" not in as_object(row_cost[c])
                ]
                if components:
                    absent.append({"observation": list(_pair(o)), "components": components})
                bases.append({"observation": list(_pair(o)), "basis": row_cost["basis"]})
        cost_summary.update(
            {
                "basis": bases,
                "missing_components": absent,
                "scope": "token-based generation only",
                "excluded_categories": [
                    "preparation",
                    "retrieval_infrastructure",
                    "evaluator",
                    "embeddings",
                    "retries",
                ],
                "labeling": as_object(rows[0]["cost"])["labeling"],
            }
        )
        if cost_rows:
            cost_summary.update(
                {
                    "value": as_number(
                        sum_measurements(
                            as_number(as_object(as_object(o["cost"])["total"])["value"])
                            for o in cost_rows
                        )
                    ),
                    "origin": "calculated_estimate",
                    "completeness": "partial" if absent else "complete",
                }
            )
        else:
            cost_summary.update(missing("unavailable", "no known applicable costs"))
        group["cost"] = cost_summary
        result[strategy_id] = group
    return result


def reserve_output(output_dir: Path, run_id: str) -> tuple[Path, TextIO, TextIO]:
    paths: tuple[Path, ...] = ()
    first: TextIO | None = None
    try:
        if str(UUID(run_id)) != run_id:
            raise ValueError("noncanonical run id")
        output_dir.mkdir(parents=True, exist_ok=True)
        destination = output_dir / run_id
        destination.mkdir()
        paths = (destination / "result.json", destination / "report.md")
        first = paths[0].open("x", encoding="utf-8")
        second = paths[1].open("x", encoding="utf-8")
        return destination, first, second
    except (OSError, ValueError):
        if first is not None:
            first.close()
        raise OutputError(
            "output destination cannot be exclusively reserved", written_paths=paths
        ) from None


def save_reserved(result: ExperimentResult, reserved: tuple[Path, TextIO, TextIO]) -> Path:
    from .report import render_report

    destination, json_file, report_file = reserved
    try:
        json_file.write(canonical(result.to_dict()) + "\n")
        report_file.write(render_report(result))
        json_file.flush()
        report_file.flush()
        json_file.close()
        report_file.close()
    except (OSError, ValueError):
        raise OutputError(
            "storage failed; reserved or partial artifacts remain",
            result=result,
            written_paths=(destination / "result.json", destination / "report.md"),
        ) from None
    finally:
        for stream in (json_file, report_file):
            if not stream.closed:
                try:
                    stream.close()
                except OSError:
                    pass  # Original storage failure has already been reported with its result.
    return destination / "report.md"


def write_result(result: ExperimentResult, output_dir: Path) -> Path:
    return save_reserved(result, reserve_output(Path(output_dir), as_string(result.run["run_id"])))


def aggregate_v2(
    rows: list[dict[str, Json]],
    evaluations: list[dict[str, Json]],
    preparation: dict[str, Json],
    prices: dict[str, Json] | None,
    fixture: bool,
    *,
    _legacy_sum: _FloatSum | None = None,
) -> dict[str, Json]:
    result = aggregate(rows, evaluations, _legacy_sum=_legacy_sum)
    by_pair = {_pair(e): e for e in evaluations}
    for strategy, raw in result.items():
        group = as_object(raw)
        selected = [row for row in rows if row["strategy_id"] == strategy]
        breakdown: dict[str, Counter[str]] = {}
        for row in selected:
            if row["status"] != "completed":
                stage = as_string(row.get("failure_stage", row["status"]))
                category = as_string(row.get("failure_category", row["reason"]))
                breakdown.setdefault(stage, Counter())[category] += 1
        group["failure_breakdown"] = {
            stage: dict[str, Json](counts) for stage, counts in breakdown.items()
        }
        for name in ("document_coverage", "passage_coverage"):
            if not any(name in by_pair[_pair(row)] for row in selected):
                continue
            applicable = [
                row for row in selected if "value" in as_object(by_pair[_pair(row)][name])
            ]
            group[name] = _mean(
                selected,
                applicable,
                [as_number(as_object(by_pair[_pair(row)][name])["value"]) for row in applicable],
                f"mean of applicable per-observation {name} ratios",
            )
        if strategy != "dense_rag":
            continue
        corpus_tokens = as_object(preparation["tokens"])
        query_tokens = sum_embedding_measurements(
            [as_object(as_object(row["embedding"])["tokens"]) for row in selected]
        )
        combined = sum_embedding_measurements([corpus_tokens, query_tokens])
        scopes = {"corpus": corpus_tokens, "query": query_tokens, "total": combined}
        group["embedding"] = {
            "tokens": dict[str, Json](scopes),
            "cost": {
                name: embedding_cost(tokens, prices, fixture) for name, tokens in scopes.items()
            },
        }
        query_timings: dict[str, Json] = {}
        for name in ("query_embedding_ms", "similarity_search_ms"):
            included = [row for row in selected if "value" in _timing(row, name)]
            query_timings[name] = _mean(
                selected,
                included,
                [as_number(_timing(row, name)["value"]) for row in included],
                "mean measured stage duration",
                "ms",
            )
        group["embedding_timings"] = query_timings
    return result


def _count(value: Json) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("invalid result count")
    return value


def _missing_value(value: Json, origin: str) -> None:
    obj = as_object(value)
    fields(obj, {"origin", "reason"})
    if obj["origin"] != origin:
        raise ValueError("wrong missing value origin")
    nonempty(obj["reason"])


def _vector_hash(value: Json) -> None:
    if not re.fullmatch(r"[0-9a-f]{64}", as_string(value)):
        raise ValueError("invalid vector fingerprint")


def _stage_time(value: Json) -> None:
    data = as_object(value)
    if "value" in data:
        fields(data, {"value", "origin"})
        if data["origin"] != "measured" or as_number(data["value"]) < 0:
            raise ValueError("invalid stage duration")
    else:
        _missing_value(value, "unavailable")


def _validate_embedding_usage(
    obj: dict[str, Json], attempted: bool, prices: dict[str, Json] | None, fixture: bool
) -> None:
    tokens = as_object(obj["tokens"])
    origin = tokens["origin"]
    if not attempted:
        _missing_value(tokens, "not_applicable")
    elif origin == "unavailable":
        fields(tokens, {"origin", "reason", "unavailable_components"})
        nonempty(tokens["reason"])
        if not _count(tokens["unavailable_components"]):
            raise ValueError("invalid token availability")
    else:
        fields(
            tokens,
            {
                "origin",
                "value",
                "unit",
                "by_origin",
                "completeness",
                "unavailable_components",
            },
            {"method", "source"},
        )
        counts = as_object(tokens["by_origin"])
        allowed = {"estimated"} if fixture else {"provider_reported", "estimated"}
        missing_count = _count(tokens["unavailable_components"])
        if (
            not counts
            or counts.keys() - allowed
            or tokens["unit"] != "tokens"
            or _count(tokens["value"]) != sum(_count(v) for v in counts.values())
            or origin != (next(iter(counts)) if len(counts) == 1 else "mixed")
            or tokens["completeness"] != ("partial" if missing_count else "complete")
            or tokens.get("method") != (ESTIMATOR if "estimated" in counts else None)
            or tokens.get("source") != ("endpoint" if "provider_reported" in counts else None)
        ):
            raise ValueError("invalid embedding token measurement")
    if obj["cost"] != embedding_cost(tokens, prices, fixture):
        raise ValueError("invalid supplied-price embedding cost")


def _validate_dense_trace(
    row: dict[str, Json], embedding: dict[str, Json], query: dict[str, Json], corpus_items: int
) -> None:
    trace = as_object(row["trace"])
    if "ranked" not in trace:
        _missing_value(trace, "unavailable")
        if row["status"] in {"completed", "incompatible"} or row["request_attempted"] is True:
            raise ValueError("generation context requires a ranking")
        return
    fields(
        trace,
        {
            "strategy",
            "top_k",
            "segmentation",
            "scoring",
            "document_prefix",
            "query_prefix",
            "ranked",
            "selected",
            "candidate_count",
            "query_vector_sha256",
        },
    )
    for key in ("strategy", "top_k", "segmentation", "scoring", "document_prefix", "query_prefix"):
        if trace[key] != embedding[key]:
            raise ValueError("inconsistent Dense trace settings")
    ranks = [as_object(value) for value in as_array(trace["ranked"])]
    chosen = [nonempty(val) for val in as_array(trace["selected"])]
    ids: list[str] = []
    previous = 1.0
    for rank, entry in enumerate(ranks, 1):
        fields(entry, {"passage_id", "score", "rank"})
        ids.append(nonempty(entry["passage_id"]))
        score = as_number(entry["score"])
        if not -1 <= score <= previous or _count(entry["rank"]) != rank:
            raise ValueError("invalid dense ranking")
        previous = score
    refs = as_array(as_object(row["delivered_context"])["segments"])
    if (
        query["completed"] is not True
        or not corpus_items
        or len(ranks) != corpus_items
        or _count(trace["candidate_count"]) != corpus_items
        or len(set(ids)) != len(ids)
        or chosen != ids[: _count(embedding["top_k"])]
        or chosen != [as_object(ref)["passage_id"] for ref in refs]
        or trace["query_vector_sha256"] != query["query_vector_sha256"]
    ):
        raise ValueError("inconsistent dense ranking or delivered references")


def _validate_v2_embedding(
    data: dict[str, Json], rows: list[dict[str, Json]], config: dict[str, Json]
) -> None:
    dense = [row for row in rows if row["strategy_id"] == "dense_rag"]
    for row in rows:
        if row["strategy_id"] != "dense_rag":
            _missing_value(row["embedding"], "not_applicable")
    if not dense:
        for name in ("embedding", "embedding_preparation", "embedding_preparation_timings"):
            _missing_value(data[name], "not_applicable")
        return
    identity = as_object(data["embedding"])
    fields(
        identity,
        {
            "kind",
            "name",
            "requested_model",
            "settings",
            "endpoint",
            "fixture",
            "strategy",
            "top_k",
            "segmentation",
            "scoring",
            "document_prefix",
            "query_prefix",
            "resolved_model",
            "digest",
            "version",
            "dimension",
        },
        {"tokenizer"},
    )
    effective = as_object(config["embedding"])
    kind = nonempty(identity["kind"])
    if kind not in ("ollama", "offline") or effective["kind"] != kind:
        raise ValueError("invalid embedding provider kind")
    options = as_object(effective[kind])
    expected_settings = {k: v for k, v in effective.items() if k not in ("kind", kind)} | options
    fixture = kind == "offline"
    if (
        identity["name"] != kind
        or identity["fixture"] is not fixture
        or identity["settings"] != expected_settings
        or identity["endpoint"] != options.get("base_url")
        or nonempty(identity["requested_model"]) != options["model"]
        or identity["strategy"] != "dense_rag"
        or identity["segmentation"] != "paragraph-v1"
        or identity["scoring"] != "cosine-f64-v1"
        or identity["top_k"] != as_object(config["rag"])["top_k"]
        or _count(identity["top_k"]) < 1
        or any(
            identity[prefix] != as_string(effective[prefix])
            for prefix in ("document_prefix", "query_prefix")
        )
    ):
        raise ValueError("inconsistent embedding provenance")

    resolved: dict[str, str | None] = {}
    for key in ("resolved_model", "digest", "version", "tokenizer"):
        if key == "tokenizer" and key not in identity:
            # Result/2 snapshots written before tokenizer provenance remain readable.
            resolved[key] = None
            continue
        value = identity[key]
        if isinstance(value, dict):
            _missing_value(value, "unavailable")
            resolved[key] = None
        else:
            resolved[key] = as_string(value)
    model = resolved["resolved_model"]
    if model is None:
        _missing_value(identity["dimension"], "unavailable")
        if any(resolved[key] is not None for key in ("digest", "version", "tokenizer")):
            raise ValueError("inconsistent unavailable model metadata")
    else:
        ResolvedIdentity(model, resolved["digest"], resolved["version"], resolved["tokenizer"])
        if not _count(identity["dimension"]):
            raise ValueError("invalid embedding dimension")

    raw_prices = config.get("embedding_pricing")
    prices = as_object(raw_prices) if raw_prices is not None else None
    prep = as_object(data["embedding_preparation"])
    fields(
        prep,
        {
            "status",
            "attempted",
            "batches_attempted",
            "batches_completed",
            "items_attempted",
            "items_completed",
            "tokens",
            "cost",
            "corpus_vector_sha256",
        },
        {"failure_category", "reason"},
    )
    times = as_object(data["embedding_preparation_timings"])
    fields(times, {"segmentation_ms", "corpus_embedding_ms"})
    for value in times.values():
        _stage_time(value)
    attempted = _count(prep["batches_attempted"])
    complete = _count(prep["batches_completed"])
    items = _count(prep["items_attempted"])
    corpus_items = _count(prep["items_completed"])
    if (
        prep["attempted"] is not bool(attempted)
        or complete > attempted
        or corpus_items > items
        or complete > corpus_items
        or attempted > items
        or (corpus_items > 0) != (model is not None)
    ):
        raise ValueError("inconsistent corpus embedding counts")
    if prep["status"] == "completed":
        _vector_hash(prep["corpus_vector_sha256"])
        if not corpus_items or items != corpus_items or complete != attempted:
            raise ValueError("incomplete corpus index")
    else:
        _missing_value(prep["corpus_vector_sha256"], "unavailable")
        nonempty(prep["reason"])
        status = prep["status"]
        if status not in ("failed", "skipped", "interrupted") or (
            status == "failed" and as_string(prep["failure_category"]) not in EMBEDDING_CATEGORIES
        ):
            raise ValueError("invalid corpus stage status")
    _validate_embedding_usage(prep, bool(attempted), prices, fixture)
    for row in dense:
        query = as_object(row["embedding"])
        fields(
            query,
            {"attempted", "completed", "tokens", "cost", "identity_ref", "query_vector_sha256"},
        )
        if (
            type(query["attempted"]) is not bool
            or type(query["completed"]) is not bool
            or (query["completed"] and not query["attempted"])
            or (query["attempted"] and prep["status"] != "completed")
            or query["identity_ref"] != "embedding"
        ):
            raise ValueError("invalid query state")
        if query["completed"]:
            _vector_hash(query["query_vector_sha256"])
        else:
            _missing_value(query["query_vector_sha256"], "unavailable")
        for name in ("query_embedding_ms", "similarity_search_ms"):
            _stage_time(_timing(row, name))
        stage = row.get("failure_stage")
        if stage in ("corpus_embedding", "query_embedding") and (
            row["status"] != "failed"
            or row["request_attempted"] is not False
            or as_string(row["failure_category"]) not in EMBEDDING_CATEGORIES
        ):
            raise ValueError("invalid embedding failure")
        _validate_embedding_usage(query, bool(query["attempted"]), prices, fixture)
        _validate_dense_trace(row, identity, query, corpus_items)


_Interval = tuple[int, int]
_DocumentReferences = dict[str, list[tuple[int, int, str | None]]]
_PassageIntervals = dict[str, dict[str, _Interval]]


def _passage_id(value: Json, doc: str) -> str:
    identifier = nonempty(value)
    position = identifier.removeprefix(doc + "#")
    if position == identifier or not re.fullmatch(r"[1-9][0-9]*", position):
        raise ValueError("passage ID does not belong to its document")
    return identifier


def _coverage_references(
    rows: list[dict[str, Json]],
) -> tuple[dict[tuple[str, str], _DocumentReferences], _PassageIntervals]:
    by_pair: dict[tuple[str, str], _DocumentReferences] = {}
    passage_intervals: _PassageIntervals = {}
    for row in rows:
        by_doc: _DocumentReferences = {}
        for raw in as_array(as_object(row["delivered_context"])["segments"]):
            ref = as_object(raw)
            doc = nonempty(ref["document_id"])
            start, end = _count(ref["char_start"]), _count(ref["char_end"])
            passage = _passage_id(ref["passage_id"], doc) if "passage_id" in ref else None
            if end < start or (passage is not None and end == start):
                raise ValueError("invalid delivered interval")
            by_doc.setdefault(doc, []).append((start, end, passage))
            if passage is not None:
                previous = passage_intervals.setdefault(doc, {}).setdefault(passage, (start, end))
                if previous != (start, end):
                    raise ValueError("inconsistent retained passage interval")
        by_pair[_pair(row)] = by_doc
    return by_pair, passage_intervals


def _coverage_count_bounds(
    row: dict[str, Json],
    gold: dict[str, set[str]],
    references: _DocumentReferences,
    intervals: _PassageIntervals,
) -> dict[str, tuple[int, int, int]]:
    """Return the gold count and lower/upper delivered counts supported by saved references."""
    trace = as_object(row["trace"])
    # The standard Full Context trace declares that its zero-based references
    # describe whole documents. Other unnamed references are only intervals.
    whole_context = (
        row["strategy_id"] == "full_context"
        and trace.get("document_order") == list(references)
        and trace.get("documents_delivered") == trace.get("documents_in_corpus") == len(references)
        and all(
            len(refs) == 1 and refs[0][0] == 0 and refs[0][2] is None
            for refs in references.values()
        )
    )
    docs_min = docs_max = passages_min = passages_max = 0
    for doc, gold_passages in gold.items():
        refs = references.get(doc, [])
        known = intervals.get(doc, {})
        covered = {
            passage
            for passage, (left, right) in known.items()
            if any(start <= left <= right <= end for start, end, _ in refs)
        }
        unknown = gold_passages - known.keys()
        whole = whole_context and any(end > start for start, end, _ in refs)
        if whole and covered != known.keys():
            raise ValueError("whole-document reference excludes a retained passage")
        # An unnamed partial slice may contain paragraphs whose offsets are absent.
        ambiguous = not whole and any(
            start < end and passage is None for start, end, passage in refs
        )
        doc_covered = whole or bool(covered)
        passages = len(gold_passages & covered)
        docs_min += doc_covered
        docs_max += doc_covered or ambiguous
        passages_min += passages + (len(unknown) if whole else 0)
        passages_max += passages + (len(unknown) if whole or ambiguous else 0)
    return {
        "document_coverage": (len(gold), docs_min, docs_max),
        "passage_coverage": (sum(map(len, gold.values())), passages_min, passages_max),
    }


def _validate_passage_coverage(
    evaluation: dict[str, Json],
    row: dict[str, Json],
    passage_evidence: bool,
    references: _DocumentReferences,
    intervals: _PassageIntervals,
) -> None:
    reference = as_object(evaluation["reference"])
    if not passage_evidence:
        if {"category"} & reference.keys() or {
            "document_coverage",
            "passage_coverage",
        } & evaluation.keys():
            raise ValueError("unexpected passage coverage")
        return
    nonempty(reference["category"])
    evidence = [as_object(v) for v in as_array(reference["gold_quotes"])]
    applicable = (
        bool(evidence)
        and row["request_attempted"] is True
        and row["status"]
        in (
            "completed",
            "failed",
        )
    )
    gold: dict[str, set[str]] = {}
    for item in evidence:
        doc = nonempty(item["document_id"])
        gold.setdefault(doc, set()).add(_passage_id(item["passage_id"], doc))
    bounds = _coverage_count_bounds(row, gold, references, intervals) if applicable else {}
    for scope in ("document_coverage", "passage_coverage"):
        value = as_object(evaluation[scope])
        if not applicable:
            _missing_value(value, "not_applicable")
            continue
        count, minimum, maximum = bounds[scope]
        fields(value, {"origin", "gold_count", "delivered_count", "value"})
        delivered = _count(value["delivered_count"])
        if (
            value["origin"] != "calculated"
            or _count(value["gold_count"]) != count
            or not minimum <= delivered <= maximum
            or as_number(value["value"]) != delivered / count
        ):
            raise ValueError("invalid coverage measurement")


def _sequential_sum(values: Iterable[float]) -> float:
    total = 0.0
    for value in values:
        total += value
    return total


def _neumaier_sum(values: Iterable[float]) -> float:
    """Replay CPython 3.12's sum for the float inputs used by the old writer."""
    total = correction = 0.0
    for value in values:
        updated = total + value
        if abs(total) >= abs(value):
            correction += (total - updated) + value
        else:
            correction += (value - updated) + total
        total = updated
    return total + correction if correction and math.isfinite(correction) else total


def _validate_aggregates(
    data: dict[str, Json],
    rows: list[dict[str, Json]],
    evaluations: list[dict[str, Json]],
    config: dict[str, Json],
    v2: bool,
) -> None:
    stored = canonical(data["aggregates"])
    raw_prices = config.get("embedding_pricing")
    # Allow only exact outcomes of the current and historical reductions on the
    # retained inputs, in their original order. Replay changes only attempted
    # duration sums, generation cost sums and legacy float token totals above 2**53.
    # Means, coverage, counts and all metadata still have one exact expectation.
    historical_sums: tuple[_FloatSum | None, ...] = (None, _sequential_sum, _neumaier_sum)
    for legacy_sum in historical_sums:
        try:
            summary = (
                aggregate_v2(
                    rows,
                    evaluations,
                    as_object(data["embedding_preparation"]),
                    as_object(raw_prices) if raw_prices is not None else None,
                    as_object(data["embedding"]).get("fixture") is True,
                    _legacy_sum=legacy_sum,
                )
                if v2
                else aggregate(rows, evaluations, _legacy_sum=legacy_sum)
            )
        except OverflowError:
            continue
        if canonical(summary) == stored:
            return
    raise ValueError("aggregate mismatch")


def load_result(path: str | Path) -> ExperimentResult:
    try:
        data = as_object(loads(Path(path).read_text(encoding="utf-8")))
        required = {
            "schema",
            "run",
            "experiment",
            "dataset",
            "provider",
            "retention",
            "strategy_preparation_ms",
            "observations",
            "evaluation",
            "aggregates",
            "limitations",
            "deterministic_content_sha256",
        }
        schema = data.get("schema")
        if schema not in ("contextra.result/1", "contextra.result/2"):
            raise ResultError("unsupported result schema: expected contextra.result/1 or /2")
        v2 = schema == "contextra.result/2"
        if v2:
            required |= {"embedding", "embedding_preparation", "embedding_preparation_timings"}
        if not required <= data.keys():
            raise ValueError("missing result sections")
        for section in (
            "run",
            "experiment",
            "dataset",
            "provider",
            "retention",
            "strategy_preparation_ms",
            "aggregates",
        ):
            as_object(data[section])
        for limitation in as_array(data["limitations"]):
            as_string(limitation)
        run = as_object(data["run"])
        for key in (
            "run_id",
            "status",
            "started_at",
            "finished_at",
            "contextra_version",
            "python_version",
            "platform",
        ):
            as_string(run[key])
        UUID(as_string(run["run_id"]))
        experiment = as_object(data["experiment"])
        config = as_object(experiment["effective_config"])
        config_hash = fingerprint(config)
        if config_hash != experiment["config_fingerprint"]:
            raise ValueError("configuration identity mismatch")
        dataset = as_object(data["dataset"])
        for key in ("dataset_id", "version", "fingerprint", "license", "language"):
            as_string(dataset[key])
        identity_payload: dict[str, Json] = {
            "dataset_fingerprint": dataset["fingerprint"],
            "config_fingerprint": config_hash,
            "contextra_version": run["contextra_version"],
            "methods": as_object(experiment["methods"]),
            "provider": data["provider"],
        }
        if v2 and as_object(data["embedding"]).get("kind") is not None:
            identity_payload["embedding"] = data["embedding"]
        if experiment["experiment_fingerprint"] != fingerprint(identity_payload):
            raise ValueError("experiment identity mismatch")
        for difference in as_array(experiment["strategy_differences"]):
            as_string(difference)
        provider = as_object(data["provider"])
        for key in ("kind", "name", "model", "label"):
            as_string(provider[key])
        as_object(provider["settings"])
        retention = as_object(data["retention"])
        if retention["credentials"] is not False or retention["delivered_context"] not in (
            "references_only",
            "full_text",
        ):
            raise ValueError("invalid retention policy")
        rows = [as_object(v) for v in as_array(data["observations"])]
        evaluations = [as_object(v) for v in as_array(data["evaluation"])]
        if (
            not rows
            or len({_pair(o) for o in rows}) != len(rows)
            or {_pair(o) for o in rows} != {_pair(e) for e in evaluations}
            or len(evaluations) != len(rows)
        ):
            raise ValueError("invalid observation/evaluation identities")
        if v2:
            question_ids = [as_string(q) for q in as_array(dataset["question_ids"])]
            strategy_ids = [
                as_string(v) for v in as_array(as_object(config["strategies"])["enabled"])
            ]
            if (
                not question_ids
                or any(not q.strip() for q in question_ids)
                or len(set(question_ids)) != len(question_ids)
                or not strategy_ids
                or len(set(strategy_ids)) != len(strategy_ids)
                or {_pair(o) for o in rows}
                != {(q, name) for q in question_ids for name in strategy_ids}
                or retention["embedding_vectors"] is not False
            ):
                raise ValueError("invalid v2 workload or retention")
        for row in rows:
            if (
                row["status"] not in STATUSES
                or (row["status"] != "completed" and not row.get("reason"))
                or type(row["request_attempted"]) is not bool
            ):
                raise ValueError("invalid observation status/reason")
            if "answer" in row:
                as_string(row["answer"])
            if row["status"] == "failed":
                as_string(row["failure_category"])
            for component in ("end_to_end_ms", "retrieval_ms", "generation_ms"):
                timing = _timing(row, component)
                if "value" in timing and as_number(timing["value"]) < 0:
                    raise ValueError("negative duration")
            for component in ("prompt", "completion", "context"):
                token = as_object(as_object(row["tokens"])[component])
                if "value" in token and (
                    type(token["value"]) is not int or as_number(token["value"]) < 0
                ):
                    raise ValueError("invalid token count")
        passage_evidence = (
            as_object(experiment["methods"]).get("evidence_coverage") == "doc-passage-v1"
        )
        references, intervals = _coverage_references(rows) if v2 and passage_evidence else ({}, {})
        rows_by_pair = {_pair(row): row for row in rows}
        for evaluation in evaluations:
            row = rows_by_pair[_pair(evaluation)]
            if (row["status"] == "completed" and evaluation["outcome"] not in OUTCOMES) or (
                row["status"] != "completed" and evaluation["outcome"] != "not_evaluated"
            ):
                raise ValueError("evaluation/status mismatch")
            if v2:
                _validate_passage_coverage(
                    evaluation,
                    row,
                    passage_evidence,
                    references.get(_pair(row), {}),
                    intervals,
                )
            evidence = as_object(evaluation["evidence"])
            if "coverage" in evidence and not 0 <= as_number(evidence["coverage"]) <= 1:
                raise ValueError("evidence coverage outside [0,1]")
        statuses = {as_string(o["status"]) for o in rows}
        expected = (
            "interrupted"
            if "interrupted" in statuses
            else "complete"
            if statuses == {"completed"}
            else "partial"
        )
        if v2:
            _validate_v2_embedding(data, rows, config)
        if run["status"] != expected:
            raise ValueError("run status mismatch")
        if deterministic_fingerprint(data) != data["deterministic_content_sha256"]:
            raise ValueError("deterministic fingerprint mismatch")
        _validate_aggregates(data, rows, evaluations, config, v2)
        return ExperimentResult(canonical(data))
    except ResultError:
        raise
    except (OSError, UnicodeError, ValueError, KeyError, TypeError, IndexError, OverflowError):
        raise ResultError(
            "invalid result: schema, structure, measurements, counts or fingerprint"
        ) from None
