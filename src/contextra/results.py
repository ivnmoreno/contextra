"""Immutable result snapshots, simple aggregates, strict persistence and fingerprints."""

import math
import os
import re
import stat
import statistics
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import TextIO
from uuid import UUID

from .accounting import (
    ESTIMATOR,
    cost,
    embedding_cost,
    estimate,
    missing,
    sum_embedding_measurements,
)
from .cache import (
    CACHE_METHOD,
    CACHE_SCHEMA,
    CacheUsage,
    PrefixSimulator,
    prefix_sha256,
    summarize_cache,
)
from .config import (
    LEGACY_STRATEGY_IDS,
    STRATEGY_IDS,
    ExperimentConfig,
    hybrid_settings,
    validate_embedding_config,
)
from .dataset import normalize
from .embeddings import EMBEDDING_CATEGORIES, EmbeddingCapability, ResolvedIdentity, capability_for
from .evaluation import answer_evaluation
from .jsonio import (
    MAX_REPORTING_DEPTH,
    MAX_SOURCE_BYTES,
    ContextraError,
    Json,
    _open_directory,
    _read_bounded_bytes,
    _validate_strict_tree,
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
from .providers import CATEGORIES as PROVIDER_CATEGORIES
from .remote_embeddings import (
    OPENROUTER_EMBEDDINGS_URL,
    PERPLEXITY_EMBEDDINGS_URL,
    validate_openrouter_routing,
)
from .retrieval_treatments import (
    MAX_V5_ARTIFACT_BYTES,
    MAX_V5_CANDIDATES,
    MAX_V5_CHUNKS,
    MAX_V5_DOCUMENTS,
    MAX_V5_FUSION_UNION,
    MAX_V5_QUESTIONS,
    MAX_V5_SELECTED,
    RESULT_V5_SCHEMA,
    RRF_K,
    TREATMENT_ASSEMBLY_METHOD,
    RetrievalTreatment,
)
from .strategies import HYBRID_POLICY, CacheAugmentedGeneration, FullContext, HybridRAG, LexicalRAG

STATUSES = ("completed", "failed", "incompatible", "skipped", "interrupted")
HYBRID_SCHEMA = "contextra.result/3"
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


def result_schema(
    strategies: Iterable[str], provider_kind: str | None = None, *, schema_version: int = 1
) -> str:
    if schema_version == 2:
        return RESULT_V5_SCHEMA
    enabled = set(strategies)
    if "cag" in enabled or provider_kind == "anthropic":
        return CACHE_SCHEMA
    return HYBRID_SCHEMA if "hybrid" in enabled else "contextra.result/2"


def deterministic_fingerprint(result: dict[str, Json]) -> str:
    projected = as_object(loads(canonical(result)))
    for name in ("deterministic_content_sha256", "artifacts", "strategy_preparation_ms"):
        projected.pop(name, None)
    if projected["schema"] in (
        "contextra.result/2",
        HYBRID_SCHEMA,
        CACHE_SCHEMA,
        RESULT_V5_SCHEMA,
    ):
        projected.pop("embedding_preparation_timings", None)
    if projected["schema"] == RESULT_V5_SCHEMA:
        prep = as_object(projected.get("retrieval_preparation", {}))
        for tname in ("segmentation_ms", "lexical_setup_ms", "corpus_embedding_ms"):
            prep.pop(tname, None)
    run = as_object(projected["run"])
    for name in ("run_id", "started_at", "finished_at", "python_version", "platform"):
        run.pop(name, None)
    for value in as_array(projected["observations"]):
        obs = as_object(value)
        obs.pop("timings", None)
        obs_trace = obs.get("trace")
        if projected["schema"] == RESULT_V5_SCHEMA and isinstance(obs_trace, dict):
            stages = obs_trace.get("stages")
            if isinstance(stages, dict):
                for stage_obj in stages.values():
                    if isinstance(stage_obj, dict):
                        stage_obj.pop("elapsed_ms", None)
    for value in as_object(projected["aggregates"]).values():
        strategy = as_object(value)
        strategy.pop("latency_ms", None)
        strategy.pop("attempted_execution_ms", None)
        if projected["schema"] in (
            "contextra.result/2",
            HYBRID_SCHEMA,
            CACHE_SCHEMA,
            RESULT_V5_SCHEMA,
        ):
            strategy.pop("embedding_timings", None)
        if projected["schema"] in (HYBRID_SCHEMA, CACHE_SCHEMA):
            strategy.pop("routing_timings", None)
        if projected["schema"] == CACHE_SCHEMA:
            cache = as_object(strategy["cache"])
            cache.pop("latency", None)
            cache.pop("observed_latency_prefix", None)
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
    by_pair = {_pair(e): e for e in evaluations}
    groups: dict[str, list[dict[str, Json]]] = {}
    for row in observations:
        groups.setdefault(as_string(row["strategy_id"]), []).append(row)
    return {
        strategy_id: _aggregate_group(
            rows,
            by_pair,
            as_object(rows[0]["cost"])["labeling"],
            retrieval_applicable=strategy_id not in ("full_context", "cag"),
            legacy_sum=_legacy_sum,
        )
        for strategy_id, rows in groups.items()
    }


def _aggregate_group(
    rows: list[dict[str, Json]],
    by_pair: dict[tuple[str, str], dict[str, Json]],
    cost_label: Json,
    *,
    retrieval_applicable: bool,
    legacy_sum: _FloatSum | None = None,
) -> dict[str, Json]:
    sum_measurements = math.fsum if legacy_sum is None else legacy_sum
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
        "outcome_counts": _metadata(rows, completed, "count completed by outcome", "observations")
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
        [as_number(as_object(by_pair[_pair(o)]["evidence"])["coverage"]) for o in evidence_rows],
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
                    if component == "retrieval_ms" and not retrieval_applicable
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
                if component == "retrieval_ms" and not retrieval_applicable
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
                _generation_token_total(amounts, legacy_sum)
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
                c
                for c in ("input", "cache_write", "cache_read", "output")
                if c in row_cost and "value" not in as_object(row_cost[c])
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
            "labeling": cost_label,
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
    return group


def add_cache_aggregates(aggregate: dict[str, Json], rows: list[dict[str, Json]]) -> None:
    for strategy_id, group in aggregate.items():
        as_object(group)["cache"] = summarize_cache(
            [row for row in rows if row["strategy_id"] == strategy_id]
        )


def _ensure_safe_output_dir(output_dir: Path) -> int:
    if not str(output_dir).strip() or ".." in output_dir.parts:
        raise OutputError("output destination is unsafe or invalid")
    anchor = output_dir.anchor
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(anchor or ".", flags)
    except OSError:
        raise OutputError("output destination cannot be safely opened") from None
    try:
        for part in output_dir.parts[bool(anchor) :]:
            if part in ("", "."):
                continue
            try:
                child = os.open(part, flags, dir_fd=fd)
            except FileNotFoundError:
                try:
                    os.mkdir(part, 0o755, dir_fd=fd)
                    child = os.open(part, flags, dir_fd=fd)
                except OSError:
                    raise OutputError("output destination cannot be exclusively reserved") from None
            except OSError:
                raise OutputError("output destination cannot be safely opened") from None
            os.close(fd)
            fd = child
        return fd
    except BaseException:
        os.close(fd)
        raise


def reserve_output(
    output_dir: Path, run_id: str, *, reject_symlinks: bool = False
) -> tuple[Path, TextIO, TextIO]:
    paths: tuple[Path, ...] = ()
    first: TextIO | None = None
    out_fd: int | None = None
    dest_fd: int | None = None
    try:
        if str(UUID(run_id)) != run_id:
            raise ValueError("noncanonical run id")
        if reject_symlinks:
            out_fd = _ensure_safe_output_dir(output_dir)
            destination = output_dir / run_id
            os.mkdir(run_id, 0o755, dir_fd=out_fd)
            dest_fd = os.open(
                run_id,
                os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0),
                dir_fd=out_fd,
            )
            paths = (destination / "result.json", destination / "report.md")
            open_flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
            fd_json = os.open("result.json", open_flags, 0o600, dir_fd=dest_fd)
            first = os.fdopen(fd_json, "w", encoding="utf-8")
            fd_rep = os.open("report.md", open_flags, 0o600, dir_fd=dest_fd)
            second = os.fdopen(fd_rep, "w", encoding="utf-8")
            return destination, first, second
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
    finally:
        if dest_fd is not None:
            os.close(dest_fd)
        if out_fd is not None:
            os.close(out_fd)


def _serialize_result_bundle(result: ExperimentResult) -> tuple[dict[str, Json], str, str]:
    from .report import render_report

    doc = result.to_dict()
    serialized = canonical(doc) + "\n"
    rendered = render_report(result)
    return doc, serialized, rendered


def result_serialized_bytes(result: ExperimentResult) -> int:
    """Return the exact UTF-8 byte length of ``result.json`` plus ``report.md``."""
    _, serialized, rendered = _serialize_result_bundle(result)
    return len(serialized.encode("utf-8")) + len(rendered.encode("utf-8"))


def save_reserved(result: ExperimentResult, reserved: tuple[Path, TextIO, TextIO]) -> Path:
    destination, json_file, report_file = reserved
    try:
        doc, serialized, rendered = _serialize_result_bundle(result)
        if doc.get("schema") == RESULT_V5_SCHEMA:
            _validate_strict_tree(
                doc,
                "output",
                max_depth=MAX_REPORTING_DEPTH,
                max_array_len=None,
                error_cls=OutputError,
            )
            if (
                len(serialized.encode("utf-8")) > MAX_V5_ARTIFACT_BYTES
                or len(rendered.encode("utf-8")) > MAX_V5_ARTIFACT_BYTES
            ):
                raise ValueError("result/5 publication exceeds MAX_V5_ARTIFACT_BYTES")
        json_file.write(serialized)
        report_file.write(rendered)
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
    is_v5 = result.to_dict().get("schema") == RESULT_V5_SCHEMA
    return save_reserved(
        result,
        reserve_output(Path(output_dir), as_string(result.run["run_id"]), reject_symlinks=is_v5),
    )


def aggregate_v2(
    rows: list[dict[str, Json]],
    evaluations: list[dict[str, Json]],
    preparation: dict[str, Json],
    prices: dict[str, Json] | None,
    fixture: bool,
    *,
    illustrative_cost: bool | None = None,
    dense_strategies: tuple[str, ...] = ("dense_rag",),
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
            if any(name in by_pair[_pair(row)] for row in selected):
                group[name] = _coverage_mean(selected, by_pair, name)
        if strategy not in dense_strategies:
            continue
        corpus_tokens = as_object(preparation["tokens"])
        query_tokens = sum_embedding_measurements(
            [as_object(as_object(row["embedding"])["tokens"]) for row in selected]
        )
        combined = sum_embedding_measurements([corpus_tokens, query_tokens])
        scopes = {"corpus": corpus_tokens, "query": query_tokens, "total": combined}
        illustrative = fixture if illustrative_cost is None else illustrative_cost
        group["embedding"] = {
            "tokens": dict[str, Json](scopes),
            "cost": {
                name: embedding_cost(tokens, prices, illustrative)
                for name, tokens in scopes.items()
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


def _coverage_mean(
    rows: list[dict[str, Json]],
    by_pair: dict[tuple[str, str], dict[str, Json]],
    name: str,
) -> dict[str, Json]:
    applicable = [row for row in rows if "value" in as_object(by_pair[_pair(row)][name])]
    return _mean(
        rows,
        applicable,
        [as_number(as_object(by_pair[_pair(row)][name])["value"]) for row in applicable],
        f"mean of applicable per-observation {name} ratios",
    )


def _routing_elapsed(rows: list[dict[str, Json]]) -> dict[str, Json]:
    measured_rows = [row for row in rows if "value" in _timing(row, "routing_ms")]
    meta = _metadata(rows, measured_rows, "sum(all measured routing_ms)", "ms")
    if not measured_rows:
        return meta | missing("unavailable", "no measured routing work")
    return meta | {
        "value": math.fsum(as_number(_timing(o, "routing_ms")["value"]) for o in measured_rows),
        "origin": "measured",
    }


def aggregate_v3(
    rows: list[dict[str, Json]],
    evaluations: list[dict[str, Json]],
    preparation: dict[str, Json],
    prices: dict[str, Json] | None,
    fixture: bool,
    *,
    illustrative_cost: bool | None = None,
) -> dict[str, Json]:
    result = aggregate_v2(
        rows,
        evaluations,
        preparation,
        prices,
        fixture,
        illustrative_cost=illustrative_cost,
    )
    hybrid = as_object(result["hybrid"])
    by_pair = {_pair(e): e for e in evaluations}
    populations: dict[str, list[dict[str, Json]]] = {
        "full_context": [],
        "lexical_rag": [],
        "no_decision": [],
    }
    hybrid_rows = [row for row in rows if row["strategy_id"] == "hybrid"]
    reasons: Counter[str] = Counter()
    lexical_starts = 0
    for row in hybrid_rows:
        routing = as_object(row["routing"])
        populations[as_string(routing.get("route", "no_decision"))].append(row)
        reasons[as_string(routing["reason"])] += 1
        lexical_starts += routing["lexical_retrieval_started"] is True

    by_route: dict[str, Json] = {}
    timings_by_route: dict[str, Json] = {}
    for route, subset in populations.items():
        group = _aggregate_group(
            subset,
            by_pair,
            as_object(hybrid["cost"])["labeling"],
            retrieval_applicable=route != "full_context",
        )
        timings_by_route[route] = {
            "latency_ms": group.pop("latency_ms"),
            "attempted_execution_ms": group.pop("attempted_execution_ms"),
            "routing_ms": _routing_elapsed(subset),
        }
        for name in ("document_coverage", "passage_coverage"):
            if name in hybrid:
                group[name] = _coverage_mean(subset, by_pair, name)
        by_route[route] = group
    if not populations["lexical_rag"] and not populations["no_decision"]:
        for container in ("latency_ms", "attempted_execution_ms"):
            as_object(as_object(hybrid[container])["retrieval_ms"])["origin"] = "not_applicable"
    hybrid["routing"] = {
        "route_counts": {key: len(subset) for key, subset in populations.items()},
        "reason_counts": dict[str, Json](reasons),
        "lexical_retrieval_started": lexical_starts,
        "extra_generation_attempts": 0,
        "by_route": by_route,
    }
    hybrid["routing_timings"] = {
        "routing_ms": _routing_elapsed(hybrid_rows),
        "by_route": timings_by_route,
    }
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
    obj: dict[str, Json],
    attempted: bool,
    prices: dict[str, Json] | None,
    fixture: bool,
    *,
    expected_source: str = "endpoint",
    illustrative: bool | None = None,
) -> None:
    tokens = as_object(obj["tokens"])
    origin = tokens["origin"]
    cost_fixture = fixture if illustrative is None else illustrative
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
        expected = expected_source if "provider_reported" in counts else None
        if (
            not counts
            or counts.keys() - allowed
            or tokens["unit"] != "tokens"
            or _count(tokens["value"]) != sum(_count(v) for v in counts.values())
            or origin != (next(iter(counts)) if len(counts) == 1 else "mixed")
            or tokens["completeness"] != ("partial" if missing_count else "complete")
            or tokens.get("method") != (ESTIMATOR if "estimated" in counts else None)
            or tokens.get("source") != expected
        ):
            raise ValueError("invalid embedding token measurement")
    if obj["cost"] != embedding_cost(tokens, prices, cost_fixture):
        raise ValueError("invalid supplied-price embedding cost")


def _validate_provider_reported_cost(value: Json, kind: str, attempted_requests: int) -> None:
    cost_obj = as_object(value)
    if kind != "perplexity" or attempted_requests == 0:
        _missing_value(cost_obj, "not_applicable")
        return
    if cost_obj.get("origin") == "unavailable":
        _missing_value(cost_obj, "unavailable")
        return
    fields(
        cost_obj,
        {
            "origin",
            "non_invoice",
            "currency",
            "total_cost",
            "completeness",
            "observed_requests",
            "attempted_requests",
        },
    )
    observed = _count(cost_obj["observed_requests"])
    reported_attempts = _count(cost_obj["attempted_requests"])
    total = as_number(cost_obj["total_cost"])
    if (
        cost_obj["origin"] != "provider_reported"
        or cost_obj["non_invoice"] is not True
        or cost_obj["currency"] != "USD"
        or total < 0
        or not 1 <= observed <= reported_attempts
        or reported_attempts != attempted_requests
        or cost_obj["completeness"] != ("complete" if observed == reported_attempts else "partial")
    ):
        raise ValueError("invalid provider-reported embedding cost")


def _validate_dense_trace(
    row: dict[str, Json], embedding: dict[str, Json], query: dict[str, Json], corpus_items: int
) -> None:
    trace = as_object(row["trace"])
    if "ranked" not in trace:
        _missing_value(trace, "unavailable")
        if row["status"] in {"completed", "incompatible"} or row["request_attempted"] is True:
            raise ValueError("generation context requires a ranking")
        return
    remote = embedding.get("kind") in ("openrouter", "perplexity")
    required_trace = {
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
    }
    if remote:
        required_trace.add("embedding_mode")
    fields(trace, required_trace)
    for key in ("strategy", "top_k", "segmentation", "scoring", "document_prefix", "query_prefix"):
        if trace[key] != embedding[key]:
            raise ValueError("inconsistent Dense trace settings")
    if remote and trace["embedding_mode"] != embedding["mode"]:
        raise ValueError("inconsistent Dense trace embedding mode")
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
    effective = as_object(config["embedding"])
    kind = nonempty(identity["kind"])
    if kind not in ("offline", "ollama", "openrouter", "perplexity") or effective["kind"] != kind:
        raise ValueError("invalid embedding provider kind")
    remote = kind in ("openrouter", "perplexity")
    required_identity = {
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
    }
    optional_identity: set[str] = {"tokenizer"}
    if remote:
        required_identity |= {
            "tokenizer",
            "embedding_mode",
            "mode",
            "role_contract",
            "encoding_format",
            "batch_unit",
            "simulated",
            "execution_source",
            "upstream_provider",
            "requested_routing",
        }
        optional_identity = set()
        if canonical(validate_embedding_config(effective)) != canonical(effective):
            raise ValueError("invalid effective remote embedding config")
    fields(identity, required_identity, optional_identity)
    options = as_object(effective[kind])
    expected_settings = {k: v for k, v in effective.items() if k not in ("kind", kind)} | options
    fixture = kind == "offline"
    expected_endpoint = (
        PERPLEXITY_EMBEDDINGS_URL
        if kind == "perplexity"
        else (OPENROUTER_EMBEDDINGS_URL if kind == "openrouter" else options.get("base_url"))
    )
    if (
        identity["name"] != kind
        or identity["fixture"] is not fixture
        or identity["settings"] != expected_settings
        or identity["endpoint"] != expected_endpoint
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

    mode = "independent"
    simulated = False
    expected_source = "endpoint"
    illustrative = fixture
    cap: EmbeddingCapability | None = None
    if remote:
        mode = as_string(effective["mode"])
        cap = capability_for(kind, as_string(options["model"]))
        if mode not in cap.modes:
            raise ValueError("unsupported remote embedding mode for model")
        if type(identity["simulated"]) is not bool:
            raise ValueError("invalid simulated flag on remote embedding identity")
        simulated = bool(identity["simulated"])
        expected_source = "simulated_transport" if simulated else "endpoint"
        illustrative = simulated
        expected_batch_unit = "document_groups" if mode == "contextual" else "passages"
        if (
            identity["mode"] != mode
            or identity["embedding_mode"] != mode
            or identity["role_contract"] != cap.role_contract
            or identity["encoding_format"] != cap.encoding_format
            or identity["batch_unit"] != expected_batch_unit
            or identity["execution_source"] != expected_source
        ):
            raise ValueError("inconsistent remote embedding provenance")
        expected_routing = options.get("provider") if kind == "openrouter" else None
        if expected_routing is not None:
            validate_openrouter_routing(expected_routing)
        if identity["requested_routing"] != expected_routing:
            raise ValueError("inconsistent OpenRouter routing provenance")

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
        if remote:
            _missing_value(identity["upstream_provider"], "unavailable")
    else:
        dim = _count(identity["dimension"])
        if not dim:
            raise ValueError("invalid embedding dimension")
        upstream_val: str | None = None
        if remote:
            if model != as_string(options["model"]):
                raise ValueError("resolved remote embedding model mismatch")
            expected_dim = options.get("dimensions")
            if expected_dim is not None and dim != _count(expected_dim):
                raise ValueError("resolved remote embedding dimension does not match configuration")
            if cap is not None and cap.dimensions is not None and dim not in cap.dimensions:
                raise ValueError("resolved remote embedding dimension is incompatible with model")
            upstream = identity["upstream_provider"]
            if isinstance(upstream, dict):
                _missing_value(upstream, "unavailable")
            else:
                upstream_val = as_string(upstream)
        ResolvedIdentity(
            model,
            resolved["digest"],
            resolved["version"],
            resolved["tokenizer"],
            upstream_val,
        )

    raw_prices = config.get("embedding_pricing")
    prices = as_object(raw_prices) if raw_prices is not None else None
    prep = as_object(data["embedding_preparation"])
    required_prep = {
        "status",
        "attempted",
        "batches_attempted",
        "batches_completed",
        "items_attempted",
        "items_completed",
        "tokens",
        "cost",
        "corpus_vector_sha256",
    }
    if remote:
        required_prep.add("provider_reported_cost")
        if mode == "contextual":
            required_prep |= {"groups_attempted", "groups_completed"}
    fields(
        prep,
        required_prep,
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
    if remote and mode == "contextual":
        g_att = _count(prep["groups_attempted"])
        g_comp = _count(prep["groups_completed"])
        if (
            g_comp > g_att
            or g_att > items
            or g_comp > corpus_items
            or (g_att == 0) != (attempted == 0)
            or (g_comp == 0) != (complete == 0)
            or g_att < attempted
            or g_comp < complete
            or (prep["status"] == "completed" and (not g_att or g_comp != g_att))
        ):
            raise ValueError("inconsistent contextual group counts")
    _validate_embedding_usage(
        prep,
        bool(attempted),
        prices,
        fixture,
        expected_source=expected_source,
        illustrative=illustrative,
    )
    if remote:
        _validate_provider_reported_cost(prep["provider_reported_cost"], kind, attempted)
    required_query = {
        "attempted",
        "completed",
        "tokens",
        "cost",
        "identity_ref",
        "query_vector_sha256",
    }
    if remote:
        required_query.add("provider_reported_cost")
    for row in dense:
        query = as_object(row["embedding"])
        fields(query, required_query)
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
        _validate_embedding_usage(
            query,
            bool(query["attempted"]),
            prices,
            fixture,
            expected_source=expected_source,
            illustrative=illustrative,
        )
        if remote:
            _validate_provider_reported_cost(
                query["provider_reported_cost"], kind, 1 if query["attempted"] else 0
            )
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
    effective_route: str | None = None,
) -> dict[str, tuple[int, int, int]]:
    """Return the gold count and lower/upper delivered counts supported by saved references."""
    trace = as_object(row["trace"])
    # The standard Full Context trace declares that its zero-based references
    # describe whole documents. Other unnamed references are only intervals.
    whole_context = (
        (effective_route or row["strategy_id"]) in ("full_context", "cag")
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
    effective_route: str | None = None,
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
    bounds = (
        _coverage_count_bounds(row, gold, references, intervals, effective_route)
        if applicable
        else {}
    )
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


def _v3_duration(value: Json) -> None:
    if as_object(value).get("origin") == "not_applicable":
        _missing_value(value, "not_applicable")
    else:
        _stage_time(value)


def _v3_budget(row: dict[str, Json], window: int, output: int) -> dict[str, Json]:
    budget = as_object(row["budget_check"])
    attempted = row["request_attempted"] is True
    status = row["status"]
    if "estimated_prompt_tokens" not in budget:
        _missing_value(budget, "not_applicable")
        if attempted or status in {"completed", "incompatible"}:
            raise ValueError("completed budget required")
        return budget
    fields(
        budget,
        {
            "origin",
            "method",
            "estimated_prompt_tokens",
            "context_window_tokens",
            "max_output_tokens",
            "compatible",
        },
    )
    fits = _count(budget["estimated_prompt_tokens"]) + output <= window
    if (
        budget["origin"] != "estimated"
        or budget["method"] != ESTIMATOR
        or _count(budget["context_window_tokens"]) != window
        or _count(budget["max_output_tokens"]) != output
        or budget["compatible"] is not fits
        or (attempted and not fits)
        or (status == "incompatible" and fits)
        or (status == "completed" and not attempted)
    ):
        raise ValueError("invalid chosen prompt budget or attempt")
    return budget


def _v3_routing(
    row: dict[str, Json],
    static: dict[str, Json],
    budget: dict[str, Json],
    prepared: bool,
    built: bool,
) -> str | None:
    routing = as_object(row["routing"])
    fixed = {"state", "reason", "lexical_retrieval_started", *static}
    state = routing["state"]
    started = routing["lexical_retrieval_started"]
    timing = _timing(row, "routing_ms")
    retrieval = _timing(row, "retrieval_ms")
    _stage_time(timing)
    if type(started) is not bool or canonical({key: routing[key] for key in static}) != canonical(
        static
    ):
        raise ValueError("inconsistent routing settings")
    if state != "selected":
        fields(routing, fixed)
        status = row["status"]
        if state == "not_reached" and (
            status == "interrupted" or (status == "skipped" and prepared)
        ):
            reason = (
                "skipped_after_generation_failure"
                if status == "skipped"
                else "interrupted_before_routing"
            )
            _missing_value(timing, "unavailable")
        elif state == "interrupted" and status == "interrupted" and prepared:
            reason = "interrupted_during_routing"
        else:
            raise ValueError("invalid absent routing state")
        if (
            routing["reason"] != reason
            or started
            or built
            or row["request_attempted"] is not False
            or "compatible" in budget
            or "value" in retrieval
        ):
            raise ValueError("invalid absent routing stages")
        return None

    fields(
        routing,
        fixed
        | {
            "route",
            "full_context_prompt_tokens",
            "full_context_total_tokens",
            "full_context_eligible",
        },
    )
    prompt = _count(routing["full_context_prompt_tokens"])
    total = prompt + _count(static["max_output_tokens"])
    full = total <= _count(static["full_context_max_tokens"])
    route = "full_context" if full else "lexical_rag"
    if (
        not prepared
        or row["status"] == "skipped"
        or (row["status"] != "interrupted" and ("value" not in timing or not built))
        or (row["status"] == "failed" and row["request_attempted"] is not True)
        or _count(routing["full_context_total_tokens"]) != total
        or routing["full_context_eligible"] is not full
        or routing["route"] != route
        or routing["reason"] != ("within_full_context_cap" if full else "above_full_context_cap")
    ):
        raise ValueError("contradictory routing decision")
    if full:
        _missing_value(retrieval, "not_applicable")
        if started or budget.get("estimated_prompt_tokens", prompt) != prompt:
            raise ValueError("invalid Full Context route")
    elif (
        (built and not started)
        or (not started and ("value" in retrieval or row["status"] != "interrupted"))
        or (built != ("value" in retrieval))
    ):
        raise ValueError("invalid lexical delegate stages")
    return route


def _v3_references(delivered: dict[str, Json], *, strict: bool) -> list[dict[str, Json]]:
    refs = [as_object(x) for x in as_array(delivered["segments"])]
    for ref in refs:
        fields(ref, {"document_id", "char_start", "char_end", "sha256"}, {"passage_id"})
        doc = nonempty(ref["document_id"])
        left, right = _count(ref["char_start"]), _count(ref["char_end"])
        if right < left or (strict and left == right):
            raise ValueError("invalid delivered segment")
        nonempty(ref["sha256"])
        if strict:
            _vector_hash(ref["sha256"])
        if "passage_id" in ref:
            _passage_id(ref["passage_id"], doc)
            if left == right:
                raise ValueError("empty passage reference")
    return refs


def _v3_full_trace(
    trace: dict[str, Json], refs: list[dict[str, Json]], dataset: dict[str, Json]
) -> None:
    fields(trace, {"strategy", "document_order", "documents_delivered", "documents_in_corpus"})
    order = [ref["document_id"] for ref in refs]
    if (
        trace["strategy"] != "full_context"
        or trace["document_order"] != order
        or len(set(map(as_string, order))) != len(order)
        or _count(trace["documents_delivered"]) != len(order)
        or _count(trace["documents_in_corpus"]) != len(order)
        or _count(dataset["document_count"]) != len(order)
        or fingerprint(order) != dataset["document_order_sha256"]
        or any(ref["char_start"] != 0 or "passage_id" in ref for ref in refs)
    ):
        raise ValueError("Full Context trace disagrees with committed corpus")


def _v3_lexical_trace(
    trace: dict[str, Json],
    refs: list[dict[str, Json]],
    settings: dict[str, Json],
    document_order: dict[str, int] | None,
) -> None:
    fields(trace, {*settings, "query_tokens", "ranked", "selected", "qualifying_count"})
    if canonical({k: trace[k] for k in settings}) != canonical(settings):
        raise ValueError("invalid lexical trace settings")
    for token in as_array(trace["query_tokens"]):
        nonempty(token)
    ranked = [as_object(x) for x in as_array(trace["ranked"])]
    identifiers: list[str] = []
    last_by_doc: dict[str, int] = {}
    score = math.inf
    last_doc_position = -1
    for rank, item in enumerate(ranked, 1):
        fields(item, {"rank", "passage_id", "score"})
        identifier = nonempty(item["passage_id"])
        doc, _, position_text = identifier.rpartition("#")
        _passage_id(identifier, nonempty(doc))
        position = int(position_text)
        current = as_number(item["score"])
        doc_position = document_order[doc] if document_order is not None else -1
        if _count(item["rank"]) != rank or not 0 <= current <= score:
            raise ValueError("invalid lexical ranking")
        if current != score:
            last_by_doc.clear()
            last_doc_position = -1
        if last_by_doc.get(doc, 0) >= position or last_doc_position > doc_position:
            raise ValueError("invalid lexical tie order")
        last_by_doc[doc] = position
        score, last_doc_position = current, doc_position
        identifiers.append(identifier)
    if (
        len(set(identifiers)) != len(identifiers)
        or _count(trace["qualifying_count"]) != len(identifiers)
        or trace["selected"] != identifiers[: _count(settings["top_k"])]
        or trace["selected"] != [ref["passage_id"] for ref in refs]
    ):
        raise ValueError("inconsistent lexical selection or context")


def _v3_saved_segments(
    route: str, context: str, refs: list[dict[str, Json]]
) -> tuple[tuple[str, str], ...]:
    """Decode the built-in framing using retained character lengths, not delimiters in prose."""
    offset = 0
    segments = []
    for i, ref in enumerate(refs):
        doc = as_string(ref["document_id"])
        if route == "full_context":
            prefix, suffix = f"[DOCUMENT id={doc}]\n", "\n[/DOCUMENT]"
        else:
            position = as_string(ref["passage_id"]).rsplit("#", 1)[1]
            prefix = f"[PASSAGE document={doc} position={position}]\n"
            suffix = "\n[/PASSAGE]"
        if i:
            prefix = "\n\n" + prefix
        start = offset + len(prefix)
        end = start + _count(ref["char_end"]) - _count(ref["char_start"])
        segment = context[start:end]
        if (
            not context.startswith(prefix, offset)
            or not context.startswith(suffix, end)
            or sha256(segment.encode("utf-8")).hexdigest() != ref["sha256"]
        ):
            raise ValueError("retained context disagrees with segment references")
        segments.append((doc, segment))
        offset = end + len(suffix)
    if offset != len(context):
        raise ValueError("unexpected retained context text")
    return tuple(segments)


def _v3_usage(
    row: dict[str, Json],
    budget: dict[str, Json],
    context: str | None,
    built: bool,
    prices: dict[str, Json] | None,
    offline: bool,
    *,
    uses_dense: bool | None = None,
    token_source_override: str | None = None,
    illustrative_cost_override: bool | None = None,
) -> None:
    attempted = row["request_attempted"] is True
    cache = as_object(row["cache"]) if "cache" in row else None
    token_source = (
        token_source_override
        if token_source_override is not None
        else ("offline_fixture" if offline else cache["source"] if cache else "endpoint")
    )
    tokens = as_object(row["tokens"])
    fields(tokens, {"context", "prompt", "completion"})
    if not attempted and ("answer" in row or "value" in as_object(tokens["completion"])):
        raise ValueError("answer or completion tokens without a generation attempt")
    for name in ("context", "prompt", "completion"):
        value = as_object(tokens[name])
        if "value" not in value:
            origin = "unavailable" if name == "context" or attempted else "not_applicable"
            _missing_value(value, origin)
            if name == "prompt" and "compatible" in budget:
                raise ValueError("prompt estimate missing after budget check")
            if name == "context" and built:
                raise ValueError("built context lacks token estimate")
            if name == "completion" and "answer" in row:
                raise ValueError("usable response lacks token measurement")
            continue
        actual = _count(value["value"])
        if name == "prompt" and "compatible" not in budget:
            raise ValueError("prompt estimate without finalized budget")
        if name == "context" and not built:
            raise ValueError("context estimate without built context")
        scope = (
            "context_size"
            if name == "context"
            else ("attempted_request" if attempted else "not_submitted")
        )
        if value["origin"] == "provider_reported":
            fields(value, {"value", "scope", "origin", "source"})
            if not attempted or name == "context" or value["source"] != token_source:
                raise ValueError("invalid provider usage or source")
        elif value["origin"] == "estimated":
            fields(value, {"value", "scope", "origin", "method"})
            if value["method"] != ESTIMATOR:
                raise ValueError("invalid usage estimator")
            if name == "prompt" and "compatible" in budget:
                expected = _count(budget["estimated_prompt_tokens"])
            elif name == "context" and context is not None:
                expected = estimate(context)
            elif name == "completion":
                expected = estimate(as_string(row["answer"]))
            else:
                expected = actual  # Exact source text is unavailable for this estimate.
            if actual != expected:
                raise ValueError("estimated usage disagrees with retained inputs")
        else:
            raise ValueError("invalid usage origin")
        if value["scope"] != scope:
            raise ValueError("invalid usage scope")
    partition = CacheUsage.from_dict(cache["usage"]) if cache is not None else None
    if partition is not None:
        for component, count in (
            ("prompt", partition.logical_input),
            ("completion", partition.output),
        ):
            measurement = as_object(tokens[component])
            if count is None:
                if measurement["origin"] == "provider_reported":
                    raise ValueError("reported totals without a complete cache partition")
            elif measurement["origin"] != "provider_reported" or measurement["value"] != count:
                raise ValueError("reported totals disagree with cache partition")
    expected_cost = cost(
        tokens,
        prices,
        attempted,
        illustrative_cost_override
        if illustrative_cost_override is not None
        else (offline or bool(cache and cache["source"] == "simulated_transport")),
        cache_usage=partition,
        cache_source=cache["source"] if cache else None,
    )
    if uses_dense if uses_dense is not None else row["strategy_id"] == "dense_rag":
        as_object(expected_cost["excluded"])["embeddings"] = "reported separately from generation"
    if canonical(expected_cost) != canonical(row["cost"]):
        raise ValueError("generation cost disagrees with retained usage and pricing")


def _v3_evaluation(
    row: dict[str, Json],
    evaluation: dict[str, Json],
    refs: list[dict[str, Json]],
    spans: tuple[tuple[str, str], ...] | None,
) -> None:
    reference = as_object(evaluation["reference"])
    answerable = reference["answerable"]
    variants = tuple(nonempty(v) for v in as_array(reference["expected_answers"]))
    gold = [as_object(item) for item in as_array(reference["gold_quotes"])]
    if (
        type(answerable) is not bool
        or bool(variants) != answerable
        or bool(gold) != answerable
        or any(not normalize(value) for value in variants)
    ):
        raise ValueError("invalid evaluation reference")
    if row["status"] == "completed":
        answer = as_string(row["answer"])
        expected = answer_evaluation(answer, answerable, variants)
        if "reason" in evaluation or canonical({k: evaluation[k] for k in expected}) != canonical(
            expected
        ):
            raise ValueError("saved answer outcome or score mismatch")
    elif (
        "abstained" in evaluation
        or "answer_score" in evaluation
        or evaluation.get("reason") != f"execution {row['status']}"
    ):
        raise ValueError("unevaluated observation includes an evaluation")
    evidence = as_object(evaluation["evidence"])
    if (
        row["request_attempted"] is not True
        or row["status"] not in {"completed", "failed"}
        or not gold
    ):
        _missing_value(evidence, "not_applicable")
        return
    fields(evidence, {"origin", "granularity", "gold_count", "delivered_count", "coverage"})
    delivered = _count(evidence["delivered_count"])
    doc_ids = {as_string(ref["document_id"]) for ref in refs}
    if (
        evidence["origin"] != "calculated"
        or evidence["granularity"] != "span"
        or _count(evidence["gold_count"]) != len(gold)
        or delivered > sum(as_string(item["document_id"]) in doc_ids for item in gold)
        or as_number(evidence["coverage"]) != delivered / len(gold)
    ):
        raise ValueError("invalid saved span coverage")
    if spans is not None and delivered != sum(
        any(
            doc == item["document_id"]
            and " ".join(as_string(item["quote"]).split()) in " ".join(text.split())
            for doc, text in spans
        )
        for item in gold
    ):
        raise ValueError("span coverage disagrees with retained text")


def _v3_execution_order(rows: list[dict[str, Json]]) -> None:
    """Check question-major stop precedence, including Dense-only fatal failures."""
    global_stop: str | None = None
    dense_stopped = False
    for row in rows:
        status = row["status"]
        dense = row["strategy_id"] == "dense_rag"
        pending = global_stop or ("skipped" if dense and dense_stopped else None)
        if pending is not None and status != pending:
            raise ValueError("execution continued after a terminal failure or interruption")
        if status == "skipped" and pending is None:
            raise ValueError("skipped observation without preceding fatal failure")
        if pending is not None:
            delivered = as_object(row["delivered_context"])
            trace = as_object(row["trace"])
            if (
                row["request_attempted"] is not False
                or "compatible" in as_object(row["budget_check"])
                or delivered["segments"] != []
                or "text" in delivered
                or set(trace) != {"origin", "reason"}
                or any("value" in as_object(v) for v in as_object(row["timings"]).values())
                or (dense and as_object(row["embedding"])["attempted"] is not False)
            ):
                raise ValueError("pending observation contains execution work")
            continue
        if status == "interrupted":
            global_stop = "interrupted"
        elif status == "failed" and row.get("failure_category") in (
            "authentication",
            "access_denied",
        ):
            if dense and row.get("failure_stage") in ("corpus_embedding", "query_embedding"):
                dense_stopped = True
            else:
                global_stop = "skipped"


def _validate_cache_row(
    row: dict[str, Json],
    config: dict[str, Json],
    dataset: dict[str, Json],
    provider_kind: str,
    expected_source: Json,
    model: str,
    refs: list[dict[str, Json]],
    built: bool,
    attempts: dict[str, int],
) -> None:
    fields(
        row,
        {
            "question_id",
            "strategy_id",
            "status",
            "request_attempted",
            "delivered_context",
            "trace",
            "timings",
            "budget_check",
            "tokens",
            "cost",
            "cache",
            "embedding",
        },
        {"answer", "reason", "failure_category", "failure_stage", "routing"},
    )
    cache = as_object(row["cache"])
    fields(
        cache,
        {
            "policy",
            "source",
            "prefix_sha256",
            "attempt",
            "activity",
            "usage",
            "resolved_model",
            "simulated_prefix_words",
        },
    )
    usage = CacheUsage.from_dict(cache["usage"])
    attempted = row["request_attempted"] is True
    requested = row["strategy_id"] == "cag"
    native = provider_kind == "anthropic"
    prefix = (
        prefix_sha256(
            dataset=dataset,
            ordered_segments=list[Json](refs),
            system=as_string(as_object(config["prompt"])["instructions"]),
            native=native,
            model=model,
            generation=as_object(config["generation"]),
        )
        if built and requested
        else None
    )
    ordinal = None
    if attempted and prefix is not None:
        ordinal = attempts.get(prefix, 0) + 1
        attempts[prefix] = ordinal
    words = cache["simulated_prefix_words"]
    if not native and prefix is not None:
        if _count(words) == 0:
            raise ValueError("simulated prefix requires a positive word count")
    elif words is not None:
        raise ValueError("unexpected simulated prefix size")
    if (
        cache["policy"] != ("explicit_prefix" if requested else "not_requested")
        or cache["source"] != expected_source
        or cache["prefix_sha256"] != prefix
        or (cache["attempt"] is not None and type(cache["attempt"]) is not int)
        or cache["attempt"] != ordinal
        or cache["activity"] != (usage.activity if attempted else "not_applicable")
        or (not attempted and usage != CacheUsage())
        or (
            cache["resolved_model"] is not None
            and (not attempted or not native or cache["resolved_model"] != model)
        )
        or (native and row["status"] == "completed" and cache["resolved_model"] != model)
        or (
            not native
            and (
                usage.activity == "mixed"
                or (not requested and (usage.read or usage.write))
                or (ordinal == 1 and usage.read)
            )
        )
    ):
        raise ValueError("invalid generation cache evidence")


def _validate_v3(
    data: dict[str, Json],
    config: dict[str, Json],
    rows: list[dict[str, Json]],
    evaluations: list[dict[str, Json]],
    question_ids: list[str],
    strategy_ids: list[str],
) -> dict[tuple[str, str], str]:
    v4 = data["schema"] == CACHE_SCHEMA
    has_hybrid = "hybrid" in strategy_ids
    expected = [(question, strategy) for question in question_ids for strategy in strategy_ids]
    if (
        set(strategy_ids) - (STRATEGY_IDS if v4 else LEGACY_STRATEGY_IDS)
        or [_pair(row) for row in rows] != expected
        or [_pair(e) for e in evaluations] != expected
    ):
        raise ValueError("invalid result workload order")
    _v3_execution_order(rows)
    dataset = as_object(data["dataset"])
    if not _count(dataset["document_count"]):
        raise ValueError("empty corpus")
    _vector_hash(dataset["document_order_sha256"])
    preparation = as_object(data["strategy_preparation_ms"])
    fields(preparation, set(strategy_ids))
    for elapsed in preparation.values():
        _v3_duration(elapsed)
    window = _count(as_object(config["budget"])["context_window_tokens"])
    output = _count(as_object(config["generation"])["max_output_tokens"])
    top_k = _count(as_object(config["rag"])["top_k"])
    if not 1 <= output < window or top_k < 1:
        raise ValueError("invalid budget or retrieval settings")
    experiment = as_object(data["experiment"])
    methods = as_object(experiment["methods"])
    expected_methods = dict(METHODS)
    descriptions = as_array(experiment["strategy_descriptions"])
    if len(descriptions) != len(strategy_ids):
        raise ValueError("inconsistent strategy descriptions")
    prep_status: Json = None
    static: dict[str, Json] = {}
    if has_hybrid:
        prep = as_object(data["hybrid_preparation"])
        prep_status = prep["status"]
        time = as_object(preparation["hybrid"])
        if prep_status == "completed":
            fields(prep, {"status"})
        else:
            fields(prep, {"status", "reason"})
            nonempty(prep["reason"])
            if (
                prep_status not in ("skipped", "interrupted")
                or as_object(data["run"])["status"] != "interrupted"
            ):
                raise ValueError("invalid Hybrid preparation status")
        _stage_time(time)
        if ("value" in time) is (prep_status == "skipped"):
            raise ValueError("invalid Hybrid preparation timing")
        settings = hybrid_settings(config, window)
        if canonical(settings) != canonical(config["hybrid"]):
            raise ValueError("Hybrid requires resolved settings")
        static = {
            "policy": HYBRID_POLICY,
            "estimator": ESTIMATOR,
            "full_context_max_tokens": settings["full_context_max_tokens"],
            "context_window_tokens": window,
            "max_output_tokens": output,
        }
        expected_methods["hybrid_routing"] = HYBRID_POLICY
        strategy = HybridRAG(
            top_k,
            as_string(as_object(config["prompt"])["instructions"]),
            output,
            _count(settings["full_context_max_tokens"]),
            window,
        )
        if canonical(descriptions[strategy_ids.index("hybrid")]) != canonical(strategy.describe()):
            raise ValueError("invalid Hybrid strategy description")
    if v4:
        expected_methods["generation_cache"] = CACHE_METHOD
        if "cag" in strategy_ids and (
            descriptions[strategy_ids.index("cag")] != CacheAugmentedGeneration().describe()
        ):
            raise ValueError("invalid CAG strategy description")
        if "full_context" in strategy_ids and (
            descriptions[strategy_ids.index("full_context")] != FullContext().describe()
        ):
            raise ValueError("invalid cache-aware Full Context description")
    if "evidence_coverage" in methods:
        expected_methods["evidence_coverage"] = "doc-passage-v1"
    if methods != expected_methods:
        raise ValueError("invalid result methods")
    provider = ExperimentConfig(canonical(config)).provider_identity
    if canonical(provider.to_dict()) != canonical(data["provider"]):
        raise ValueError("inconsistent provider identity")
    retention = as_object(data["retention"])
    if (
        retention["generated_answers"] is not True
        or retention["evaluator_reference_data"] is not True
    ):
        raise ValueError("inconsistent v3 answer and evaluation retention")
    retain_text = retention["delivered_context"] == "full_text"
    raw_prices = config.get("pricing")
    prices = as_object(raw_prices) if raw_prices is not None else None

    routes: dict[tuple[str, str], str] = {}
    document_order: dict[str, int] | None = None
    full_references: list[dict[str, Json]] | None = None
    lexical_traces: list[tuple[dict[str, Json], list[dict[str, Json]]]] = []
    references_by_question: dict[str, str] = {}
    prefix_attempts: dict[str, int] = {}
    prior_dispatch = False
    simulated_time = 0
    simulator = PrefixSimulator() if v4 and provider.kind == "offline" else None
    for row, evaluation in zip(rows, evaluations, strict=True):
        reference = canonical(evaluation["reference"])
        if references_by_question.setdefault(as_string(row["question_id"]), reference) != reference:
            raise ValueError("inconsistent evaluation references for the same question")
        hybrid = row["strategy_id"] == "hybrid"
        trace = as_object(row["trace"])
        delivered = as_object(row["delivered_context"])
        fields(delivered, {"segments"}, {"text"} if retain_text else set())
        refs = _v3_references(delivered, strict=hybrid or v4)
        text = as_string(delivered["text"]) if "text" in delivered else None
        times = as_object(row["timings"])
        for component in ("end_to_end_ms", "retrieval_ms", "generation_ms"):
            _v3_duration(times[component])
        generation_time = _timing(row, "generation_ms")
        if row["request_attempted"] is True:
            if row["status"] not in ("completed", "failed", "interrupted"):
                raise ValueError("generation attempt outside executable status")
            if "value" not in generation_time:
                if row["status"] != "interrupted":
                    raise ValueError("generation timing disagrees with attempts")
                _missing_value(generation_time, "unavailable")
        else:
            _missing_value(generation_time, "not_applicable")
        if (
            row["status"] in ("completed", "incompatible")
            or (row["status"] == "failed" and row["request_attempted"] is True)
        ) and "value" not in _timing(row, "end_to_end_ms"):
            raise ValueError("executed observation lacks end-to-end timing")
        budget = _v3_budget(row, window, output)
        built = "compatible" in budget or set(trace) != {"origin", "reason"}
        spans = None
        if hybrid:
            if not built:
                _missing_value(trace, "not_applicable")
                if refs or text is not None or "estimated_prompt_tokens" in budget:
                    raise ValueError("retained context without completed assembly")
            elif retain_text and text is None:
                raise ValueError("missing retained Hybrid context")
            route = _v3_routing(row, static, budget, prep_status == "completed", built)
            if route is not None:
                routes[_pair(row)] = route
                if built and route == "full_context":
                    _v3_full_trace(trace, refs, dataset)
                    if full_references is None:
                        full_references = refs
                        document_order = {
                            as_string(ref["document_id"]): i for i, ref in enumerate(refs)
                        }
                    elif refs != full_references:
                        raise ValueError("inconsistent Full Context references")
                elif built:
                    lexical_traces.append((trace, refs))
                if text is not None:
                    spans = _v3_saved_segments(route, text, refs)
        elif "routing" in row or "routing_ms" in times:
            raise ValueError("routing metadata outside Hybrid")
        elif row["strategy_id"] == "full_context" and trace.get("strategy") == "full_context":
            # Enforce the standard trace's explicit whole-corpus claims, while leaving
            # injected strategies that use their own trace contract supported.
            full_fields = {"document_order", "documents_delivered", "documents_in_corpus"}
            if full_fields <= trace.keys():
                _v3_full_trace(
                    {key: trace[key] for key in full_fields | {"strategy"}}, refs, dataset
                )
        if v4:
            timing_fields = {"end_to_end_ms", "retrieval_ms", "generation_ms"}
            if row["strategy_id"] == "dense_rag":
                timing_fields.update(("query_embedding_ms", "similarity_search_ms"))
            if hybrid:
                timing_fields.add("routing_ms")
            fields(times, timing_fields, {"inter_request_ns"})
            _validate_cache_row(
                row,
                config,
                dataset,
                provider.kind,
                data["generation_execution_source"],
                provider.model,
                refs,
                built,
                prefix_attempts,
            )
            inter_request = times.get("inter_request_ns")
            attempted = row["request_attempted"] is True
            if prior_dispatch and attempted:
                _stage_time(inter_request)
                simulated_time += _count(as_object(inter_request)["value"])
            elif inter_request is not None:
                raise ValueError("inter-request interval without two dispatches")
            prior_dispatch |= attempted
            if simulator is not None and attempted:
                evidence = as_object(row["cache"])
                usage = CacheUsage.from_dict(evidence["usage"])
                if row["status"] == "completed":
                    expected_usage = simulator.observe(
                        simulated_time,
                        as_string(evidence["prefix_sha256"])
                        if row["strategy_id"] == "cag"
                        else None,
                        _count(evidence["simulated_prefix_words"] or 0),
                        usage.logical_input,
                        usage.output,
                    )
                else:
                    expected_usage = CacheUsage()
                if usage != expected_usage:
                    raise ValueError("cache evidence disagrees with simulated lifecycle")
            if row["strategy_id"] in ("cag", "full_context") and built:
                _v3_full_trace(trace | {"strategy": "full_context"}, refs, dataset)
                if trace["strategy"] != row["strategy_id"] or (retain_text and text is None):
                    raise ValueError("invalid cache-aware Full Context trace or retention")
                if full_references is None:
                    full_references = refs
                elif refs != full_references:
                    raise ValueError("inconsistent cache-aware Full Context references")
                if text is not None:
                    spans = _v3_saved_segments("full_context", text, refs)
                _missing_value(times["retrieval_ms"], "not_applicable")
        _v3_usage(row, budget, text, built, prices, provider.kind == "offline")
        _v3_evaluation(row, evaluation, refs, spans)
    if lexical_traces:
        lexical_settings = LexicalRAG(top_k).describe()
        for trace, refs in lexical_traces:
            _v3_lexical_trace(trace, refs, lexical_settings, document_order)
    return routes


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
    v4 = data["schema"] == CACHE_SCHEMA
    if data["schema"] == HYBRID_SCHEMA or v4:
        emb_identity = as_object(data["embedding"])
        emb_fixture = emb_identity.get("fixture") is True
        emb_illustrative = emb_fixture or emb_identity.get("simulated") is True
        aggregate_builder = aggregate_v3 if "hybrid_preparation" in data else aggregate_v2
        summary = aggregate_builder(
            rows,
            evaluations,
            as_object(data["embedding_preparation"]),
            as_object(raw_prices) if raw_prices is not None else None,
            emb_fixture,
            illustrative_cost=emb_illustrative,
        )
        if v4:
            add_cache_aggregates(summary, rows)
        if canonical(summary) != stored:
            raise ValueError("v3 aggregate mismatch")
        return
    emb_identity = as_object(data["embedding"]) if v2 else {}
    emb_fixture = emb_identity.get("fixture") is True
    emb_illustrative = emb_fixture or emb_identity.get("simulated") is True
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
                    emb_fixture,
                    illustrative_cost=emb_illustrative,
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


def _validate_v5_embedding(
    data: dict[str, Json],
    rows: list[dict[str, Json]],
    config: dict[str, Json],
    treatment: RetrievalTreatment,
    corpus_items: int,
) -> None:
    if not treatment.uses_dense:
        for row in rows:
            _missing_value(row["embedding"], "not_applicable")
        for name in ("embedding", "embedding_preparation", "embedding_preparation_timings"):
            _missing_value(data[name], "not_applicable")
        return
    identity = as_object(data["embedding"])
    effective = as_object(config["embedding"])
    kind = nonempty(identity["kind"])
    if kind not in ("offline", "ollama", "openrouter", "perplexity") or effective["kind"] != kind:
        raise ValueError("invalid embedding provider kind")
    if effective.get("mode", "independent") != "independent":
        raise ValueError("result/5 supports only mode='independent'")
    remote = kind in ("openrouter", "perplexity")
    required_identity = {
        "kind",
        "name",
        "requested_model",
        "settings",
        "endpoint",
        "fixture",
        "execution_source",
        "strategy",
        "top_k",
        "segmentation",
        "scoring",
        "document_prefix",
        "query_prefix",
        "resolved_model",
        "digest",
        "version",
        "tokenizer",
        "dimension",
    }
    if treatment.chunk_size is not None:
        required_identity |= {"chunk_size", "chunk_overlap"}
    if remote:
        required_identity |= {
            "embedding_mode",
            "mode",
            "role_contract",
            "encoding_format",
            "batch_unit",
            "simulated",
            "upstream_provider",
            "requested_routing",
        }
        if canonical(validate_embedding_config(effective)) != canonical(effective):
            raise ValueError("invalid effective remote embedding config")
    fields(identity, required_identity)
    options = as_object(effective[kind])
    expected_settings = {k: v for k, v in effective.items() if k not in ("kind", kind)} | options
    exec_source = as_string(identity["execution_source"])
    injected_authorized = effective.get("authorize_injected_provider") is True
    if kind == "offline":
        if exec_source not in ("offline_fixture", "injected_provider") or (
            exec_source == "injected_provider" and not injected_authorized
        ):
            raise ValueError("invalid offline embedding execution_source provenance")
        fixture = exec_source == "offline_fixture"
    elif kind == "ollama":
        if exec_source not in ("endpoint", "injected_provider") or (
            exec_source == "injected_provider" and not injected_authorized
        ):
            raise ValueError("invalid ollama embedding execution_source provenance")
        fixture = False
    else:
        if exec_source not in ("endpoint", "simulated_transport", "injected_provider") or (
            exec_source in ("simulated_transport", "injected_provider") and not injected_authorized
        ):
            raise ValueError("invalid remote embedding execution_source provenance")
        fixture = False

    expected_endpoint = (
        PERPLEXITY_EMBEDDINGS_URL
        if kind == "perplexity"
        else (OPENROUTER_EMBEDDINGS_URL if kind == "openrouter" else options.get("base_url"))
    )
    if (
        identity["name"] != kind
        or identity["fixture"] is not fixture
        or identity["settings"] != expected_settings
        or identity["endpoint"] != expected_endpoint
        or nonempty(identity["requested_model"]) != options["model"]
        or identity["strategy"] != treatment.strategy_id
        or identity["segmentation"] != treatment.segmentation
        or _count(identity["top_k"]) != treatment.top_k
        or (
            treatment.chunk_size is not None
            and _count(identity.get("chunk_size")) != treatment.chunk_size
        )
        or (
            treatment.chunk_overlap is not None
            and _count(identity.get("chunk_overlap")) != treatment.chunk_overlap
        )
        or identity["scoring"] != "cosine-f64-v1"
        or any(
            identity[prefix] != as_string(effective[prefix])
            for prefix in ("document_prefix", "query_prefix")
        )
    ):
        raise ValueError("inconsistent v5 embedding provenance")

    simulated = exec_source == "simulated_transport"
    illustrative = exec_source != "endpoint"
    expected_token_source = "endpoint" if exec_source == "offline_fixture" else exec_source
    cap: EmbeddingCapability | None = None
    if remote:
        cap = capability_for(kind, as_string(options["model"]))
        if type(identity["simulated"]) is not bool or identity["simulated"] is not simulated:
            raise ValueError("invalid simulated flag on remote embedding identity")
        if (
            identity["mode"] != "independent"
            or identity["embedding_mode"] != "independent"
            or identity["role_contract"] != cap.role_contract
            or identity["encoding_format"] != cap.encoding_format
            or identity["batch_unit"] != "passages"
        ):
            raise ValueError("inconsistent remote embedding provenance")
        expected_routing = options.get("provider") if kind == "openrouter" else None
        if expected_routing is not None:
            validate_openrouter_routing(expected_routing)
        if identity["requested_routing"] != expected_routing:
            raise ValueError("inconsistent OpenRouter routing provenance")

    resolved: dict[str, str | None] = {}
    for key in ("resolved_model", "digest", "version", "tokenizer"):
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
        if remote:
            _missing_value(identity["upstream_provider"], "unavailable")
    else:
        dim = _count(identity["dimension"])
        if not dim:
            raise ValueError("invalid embedding dimension")
        upstream_val: str | None = None
        if remote:
            if model != as_string(options["model"]):
                raise ValueError("resolved remote embedding model mismatch")
            expected_dim = options.get("dimensions")
            if expected_dim is not None and dim != _count(expected_dim):
                raise ValueError("resolved remote embedding dimension does not match configuration")
            if cap is not None and cap.dimensions is not None and dim not in cap.dimensions:
                raise ValueError("resolved remote embedding dimension is incompatible with model")
            upstream = identity["upstream_provider"]
            if isinstance(upstream, dict):
                _missing_value(upstream, "unavailable")
            else:
                upstream_val = as_string(upstream)
        ResolvedIdentity(
            model,
            resolved["digest"],
            resolved["version"],
            resolved["tokenizer"],
            upstream_val,
        )

    raw_prices = config.get("embedding_pricing")
    prices = as_object(raw_prices) if raw_prices is not None else None
    prep = as_object(data["embedding_preparation"])
    required_prep = {
        "status",
        "attempted",
        "batches_attempted",
        "batches_completed",
        "items_attempted",
        "items_completed",
        "tokens",
        "cost",
        "corpus_vector_sha256",
    }
    if remote:
        required_prep.add("provider_reported_cost")
    fields(prep, required_prep, {"failure_category", "reason"})
    times = as_object(data["embedding_preparation_timings"])
    fields(times, {"segmentation_ms", "corpus_embedding_ms"})
    for value in times.values():
        _stage_time(value)
    attempted = _count(prep["batches_attempted"])
    complete = _count(prep["batches_completed"])
    items = _count(prep["items_attempted"])
    prep_completed_items = _count(prep["items_completed"])
    if (
        prep["attempted"] is not bool(attempted)
        or complete > attempted
        or prep_completed_items > items
        or complete > prep_completed_items
        or attempted > items
        or (prep_completed_items > 0) != (model is not None)
    ):
        raise ValueError("inconsistent corpus embedding counts")
    if prep["status"] == "completed":
        _vector_hash(prep["corpus_vector_sha256"])
        if (
            not prep_completed_items
            or prep_completed_items != corpus_items
            or items != prep_completed_items
            or complete != attempted
        ):
            raise ValueError("incomplete corpus index")
    else:
        _missing_value(prep["corpus_vector_sha256"], "unavailable")
        nonempty(prep["reason"])
        status = prep["status"]
        if status not in ("failed", "skipped", "interrupted") or (
            status == "failed" and as_string(prep["failure_category"]) not in EMBEDDING_CATEGORIES
        ):
            raise ValueError("invalid corpus stage status")
    _validate_embedding_usage(
        prep,
        bool(attempted),
        prices,
        fixture,
        expected_source=expected_token_source,
        illustrative=illustrative,
    )
    if remote:
        _validate_provider_reported_cost(prep["provider_reported_cost"], kind, attempted)
    required_query = {
        "attempted",
        "completed",
        "tokens",
        "cost",
        "identity_ref",
        "query_vector_sha256",
    }
    if remote:
        required_query.add("provider_reported_cost")
    for row in rows:
        query = as_object(row["embedding"])
        fields(query, required_query)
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
        _validate_embedding_usage(
            query,
            bool(query["attempted"]),
            prices,
            fixture,
            expected_source=expected_token_source,
            illustrative=illustrative,
        )
        if remote:
            _validate_provider_reported_cost(
                query["provider_reported_cost"], kind, 1 if query["attempted"] else 0
            )


def _validate_v5_manifest(
    raw_manifest: Json, treatment: RetrievalTreatment
) -> tuple[dict[str, dict[str, Json]], list[str]]:
    entries = as_array(raw_manifest)
    if len(entries) > MAX_V5_CHUNKS:
        raise ValueError("retrieval_manifest exceeds MAX_V5_CHUNKS")
    by_id: dict[str, dict[str, Json]] = {}
    ordered_ids: list[str] = []
    total_bytes = 0
    is_window = treatment.segmentation == "whitespace-window-v1"
    required = {
        "chunk_id",
        "document_id",
        "position",
        "char_start",
        "char_end",
        "sha256",
        "char_length",
        "utf8_bytes",
    }
    if is_window:
        required.add("unit_count")
    for raw_entry in entries:
        entry = as_object(raw_entry)
        fields(entry, required)
        cid = nonempty(entry["chunk_id"])
        doc_id = nonempty(entry["document_id"])
        pos = _count(entry["position"])
        start = _count(entry["char_start"])
        end = _count(entry["char_end"])
        char_len = _count(entry["char_length"])
        utf8_len = _count(entry["utf8_bytes"])
        _vector_hash(entry["sha256"])
        if pos < 1 or end < start or char_len != end - start or cid in by_id:
            raise ValueError("invalid retrieval_manifest entry")
        if is_window:
            _count(entry["unit_count"])
            if not re.fullmatch(r"chunk-v1:[0-9a-f]{64}", cid):
                raise ValueError("invalid window chunk_id format")
        else:
            _passage_id(cid, doc_id)
            if pos != int(cid.rsplit("#", 1)[1]) or end == start:
                raise ValueError("invalid paragraph chunk_id or span")
        total_bytes += utf8_len
        if total_bytes > 2_097_152:
            raise ValueError("retrieval_manifest exceeds MAX_V5_CHUNK_BYTES")
        by_id[cid] = entry
        ordered_ids.append(cid)
    return by_id, ordered_ids


def _validate_v5_trace(
    row: dict[str, Json],
    treatment: RetrievalTreatment,
    expected_treatment_fp: str,
    manifest_by_id: dict[str, dict[str, Json]],
    manifest_order: dict[str, int],
    built: bool,
    *,
    prep_completed: bool,
) -> None:
    trace = as_object(row["trace"])
    if "stages" not in trace:
        if built or row["status"] in ("completed", "incompatible") or row["request_attempted"]:
            raise ValueError("executed or built v5 observation requires retrieval trace")
        origin = trace.get("origin")
        if origin not in ("unavailable", "not_applicable"):
            raise ValueError("invalid missing v5 trace")
        _missing_value(trace, as_string(origin))
        return
    if not prep_completed:
        raise ValueError("executed retrieval trace cannot follow failed or interrupted preparation")
    required = {
        "treatment_fingerprint",
        "strategy_id",
        "segmentation",
        "candidate_depth",
        "top_k",
        "reranker",
        "scoring",
        "stages",
    }
    optional = {
        "chunk_size",
        "chunk_overlap",
        "lexical_analyzer",
        "fusion_constant",
        "query_tokens",
        "lexical_qualifying_count",
        "lexical_candidates",
        "dense_candidate_count",
        "query_vector_sha256",
        "dense_candidates",
        "fusion_union",
        "candidate_pool",
        "reranked_pool",
        "selected",
        "context_redundancy",
    }
    fields(trace, required, optional)
    if (
        trace["treatment_fingerprint"] != expected_treatment_fp
        or trace["strategy_id"] != treatment.strategy_id
        or trace["segmentation"] != treatment.segmentation
        or _count(trace["candidate_depth"]) != treatment.candidate_depth
        or _count(trace["top_k"]) != treatment.top_k
        or trace["reranker"] != treatment.reranker
        or trace["scoring"] != treatment.scoring
        or (
            (trace.get("chunk_size") is not None or treatment.chunk_size is not None)
            and (
                trace.get("chunk_size") is None
                or _count(trace["chunk_size"]) != treatment.chunk_size
            )
        )
        or (
            (trace.get("chunk_overlap") is not None or treatment.chunk_overlap is not None)
            and (
                trace.get("chunk_overlap") is None
                or _count(trace["chunk_overlap"]) != treatment.chunk_overlap
            )
        )
        or trace.get("lexical_analyzer") != treatment.lexical_analyzer
        or (
            (trace.get("fusion_constant") is not None or treatment.fusion_constant is not None)
            and (
                trace.get("fusion_constant") is None
                or _count(trace["fusion_constant"]) != treatment.fusion_constant
            )
        )
    ):
        raise ValueError("inconsistent v5 trace treatment metadata")

    stages = as_object(trace["stages"])
    expected_applicable = {
        "lexical_search": treatment.uses_lexical,
        "dense_query_embedding": treatment.uses_dense,
        "dense_search": treatment.uses_dense,
        "fusion": treatment.strategy_id == "fusion_rag",
        "rerank": True,
        "assembly": True,
    }
    fields(stages, set(expected_applicable))
    for s_name, should_apply in expected_applicable.items():
        so = as_object(stages[s_name])
        fields(so, {"applicable", "attempted", "completed"}, {"elapsed_ms"})
        if (
            type(so["applicable"]) is not bool
            or so["applicable"] is not should_apply
            or type(so["attempted"]) is not bool
            or type(so["completed"]) is not bool
            or (so["completed"] and not so["attempted"])
            or (not so["applicable"] and so["attempted"])
        ):
            raise ValueError("invalid stage flags in v5 trace")
        if "elapsed_ms" in so:
            if not so["attempted"] or as_number(so["elapsed_ms"]) < 0:
                raise ValueError("invalid stage elapsed_ms in v5 trace")

    lex_done = as_object(stages["lexical_search"])["completed"] is True
    emb_att = as_object(stages["dense_query_embedding"])["attempted"] is True
    emb_done = as_object(stages["dense_query_embedding"])["completed"] is True
    dense_att = as_object(stages["dense_search"])["attempted"] is True
    dense_done = as_object(stages["dense_search"])["completed"] is True
    fus_att = as_object(stages["fusion"])["attempted"] is True
    fus_done = as_object(stages["fusion"])["completed"] is True
    rerank_att = as_object(stages["rerank"])["attempted"] is True
    rerank_done = as_object(stages["rerank"])["completed"] is True
    asm_att = as_object(stages["assembly"])["attempted"] is True
    asm_done = as_object(stages["assembly"])["completed"] is True

    # Enforce strict prerequisite stage transitions.
    if treatment.uses_dense:
        q_emb = as_object(row["embedding"])
        if emb_att != (q_emb["attempted"] is True) or emb_done != (q_emb["completed"] is True):
            raise ValueError("trace dense_query_embedding disagrees with observation embedding")
        if (dense_att or dense_done) and not emb_done:
            raise ValueError("dense_search cannot run without completed dense_query_embedding")
    if (fus_att or fus_done) and (not lex_done or not dense_done):
        raise ValueError("fusion requires completed lexical_search and dense_search")
    pool_ready = (
        fus_done
        if treatment.strategy_id == "fusion_rag"
        else (lex_done if treatment.strategy_id == "lexical_rag" else dense_done)
    )
    if (rerank_att or rerank_done) and not pool_ready:
        raise ValueError("rerank requires completed upstream candidate pool")
    if (asm_att or asm_done) and not rerank_done:
        raise ValueError("assembly requires completed rerank")
    if row["status"] in ("completed", "incompatible") or row["request_attempted"] is True:
        all_applicable_done = all(
            (not should_apply) or (as_object(stages[s_name])["completed"] is True)
            for s_name, should_apply in expected_applicable.items()
        )
        if not all_applicable_done or not built:
            raise ValueError(
                "completed/incompatible observation requires all retrieval stages done"
            )
    if built != asm_done:
        raise ValueError("built context state disagrees with assembly stage")
    if not asm_done:
        delivered = as_object(row["delivered_context"])
        if delivered["segments"] != [] or "text" in delivered:
            raise ValueError("unbuilt assembly cannot contain delivered context")
        for abs_key in ("selected", "context_redundancy"):
            if abs_key in trace:
                raise ValueError(f"incomplete assembly cannot report {abs_key}")
    for key_set, stage_done in (
        (("query_tokens", "lexical_qualifying_count", "lexical_candidates"), lex_done),
        (("dense_candidate_count", "dense_candidates"), dense_done),
        (("fusion_union",), fus_done),
        (("candidate_pool",), pool_ready),
        (("reranked_pool",), rerank_done),
    ):
        if stage_done:
            if not all(k in trace for k in key_set):
                raise ValueError("completed stage missing trace output fields")
        elif any(k in trace for k in key_set):
            raise ValueError("incomplete stage contains trace output fields")
    if not emb_done and "query_vector_sha256" in trace:
        raise ValueError("incomplete query embedding cannot carry query_vector_sha256")

    lex_ids: list[str] = []
    if lex_done:
        if not treatment.uses_lexical:
            raise ValueError("lexical stage completed for dense_rag")
        qual_count = _count(trace["lexical_qualifying_count"])
        for tok in as_array(trace["query_tokens"]):
            as_string(tok)
        lex_cands = [as_object(c) for c in as_array(trace["lexical_candidates"])]
        if (
            len(lex_cands) > min(treatment.candidate_depth, qual_count)
            or len(lex_cands) > MAX_V5_CANDIDATES
        ):
            raise ValueError("lexical_candidates exceeds candidate_depth")
        prev_score = float("inf")
        for idx, item in enumerate(lex_cands, 1):
            fields(item, {"chunk_id", "score", "rank"})
            cid = nonempty(item["chunk_id"])
            score = as_number(item["score"])
            if (
                cid not in manifest_by_id
                or _count(item["rank"]) != idx
                or not 0 < score <= prev_score
            ):
                raise ValueError("invalid lexical candidate entry")
            prev_score = score
            lex_ids.append(cid)
        if len(set(lex_ids)) != len(lex_ids):
            raise ValueError("duplicate chunk_id in lexical_candidates")
        if qual_count >= treatment.candidate_depth and len(lex_ids) != treatment.candidate_depth:
            raise ValueError("lexical_candidates shorter than candidate_depth")
        if qual_count < treatment.candidate_depth and len(lex_ids) != qual_count:
            raise ValueError("lexical_candidates length mismatch")

    dense_ids: list[str] = []
    if dense_done:
        if not treatment.uses_dense:
            raise ValueError("dense stage completed for lexical_rag")
        _vector_hash(trace["query_vector_sha256"])
        q_emb = as_object(row["embedding"])
        if (
            q_emb["completed"] is not True
            or q_emb["query_vector_sha256"] != trace["query_vector_sha256"]
        ):
            raise ValueError("query vector mismatch in v5 trace")
        cand_count = _count(trace["dense_candidate_count"])
        if cand_count != len(manifest_by_id):
            raise ValueError("dense_candidate_count does not match manifest length")
        dense_cands = [as_object(c) for c in as_array(trace["dense_candidates"])]
        if (
            len(dense_cands) != min(treatment.candidate_depth, cand_count)
            or len(dense_cands) > MAX_V5_CANDIDATES
        ):
            raise ValueError("dense_candidates length mismatch")
        prev_score = 1.0
        for idx, item in enumerate(dense_cands, 1):
            fields(item, {"chunk_id", "score", "rank"})
            cid = nonempty(item["chunk_id"])
            score = as_number(item["score"])
            if (
                cid not in manifest_by_id
                or _count(item["rank"]) != idx
                or not -1.0 <= score <= prev_score
            ):
                raise ValueError("invalid dense candidate entry")
            prev_score = score
            dense_ids.append(cid)
        if len(set(dense_ids)) != len(dense_ids):
            raise ValueError("duplicate chunk_id in dense_candidates")

    pool_ids: list[str] = []
    if fus_done:
        if treatment.strategy_id != "fusion_rag" or not lex_done or not dense_done:
            raise ValueError("fusion stage invalid")
        fusion_union = [as_object(u) for u in as_array(trace["fusion_union"])]
        if len(fusion_union) > MAX_V5_FUSION_UNION:
            raise ValueError("fusion_union exceeds MAX_V5_FUSION_UNION")
        lex_rank_map = {cid: idx for idx, cid in enumerate(lex_ids, 1)}
        dense_rank_map = {cid: idx for idx, cid in enumerate(dense_ids, 1)}
        expected_union_ids = set(lex_ids) | set(dense_ids)
        if len(fusion_union) != len(expected_union_ids):
            raise ValueError("fusion_union length mismatch")
        seen_union: list[str] = []
        prev_rrf: tuple[Fraction, int] | None = None
        for idx, item in enumerate(fusion_union, 1):
            fields(item, {"chunk_id", "rank", "score", "lexical_rank", "dense_rank"})
            cid = nonempty(item["chunk_id"])
            if cid not in expected_union_ids or _count(item["rank"]) != idx:
                raise ValueError("invalid fusion_union entry")
            lr = item["lexical_rank"]
            dr = item["dense_rank"]
            if lr is not None and type(lr) is not int:
                raise ValueError("fusion_union.lexical_rank must be int or None")
            if dr is not None and type(dr) is not int:
                raise ValueError("fusion_union.dense_rank must be int or None")
            if lr != lex_rank_map.get(cid) or dr != dense_rank_map.get(cid):
                raise ValueError("invalid fusion component ranks")
            score = as_number(item["score"])
            exact = (Fraction(1, RRF_K + lr) if type(lr) is int else Fraction(0)) + (
                Fraction(1, RRF_K + dr) if type(dr) is int else Fraction(0)
            )
            if score != float(exact):
                raise ValueError("fusion score mismatch")
            if prev_rrf is not None:
                prev_exact, prev_order = prev_rrf
                if (exact > prev_exact) or (
                    exact == prev_exact and manifest_order[cid] <= prev_order
                ):
                    raise ValueError("invalid fusion_union sort order")
            prev_rrf = (exact, manifest_order[cid])
            seen_union.append(cid)
        pool_entries = [as_object(p) for p in as_array(trace["candidate_pool"])]
        expected_pool = seen_union[: treatment.candidate_depth]
        if [as_string(p["chunk_id"]) for p in pool_entries] != expected_pool:
            raise ValueError("candidate_pool disagrees with fusion_union")
        for idx, pe in enumerate(pool_entries, 1):
            fields(pe, {"chunk_id", "rank"})
            if _count(pe["rank"]) != idx:
                raise ValueError("invalid candidate_pool rank")
        pool_ids = expected_pool
    elif "candidate_pool" in trace:
        pool_entries = [as_object(p) for p in as_array(trace["candidate_pool"])]
        expected_pool = lex_ids if treatment.strategy_id == "lexical_rag" else dense_ids
        if [as_string(p["chunk_id"]) for p in pool_entries] != expected_pool:
            raise ValueError("candidate_pool disagrees with single ranker")
        for idx, pe in enumerate(pool_entries, 1):
            fields(pe, {"chunk_id", "rank"})
            if _count(pe["rank"]) != idx:
                raise ValueError("invalid candidate_pool rank")
        pool_ids = expected_pool

    reranked_ids: list[str] = []
    if rerank_done:
        reranked = [as_object(r) for r in as_array(trace["reranked_pool"])]
        if len(reranked) != len(pool_ids):
            raise ValueError("reranked_pool length disagrees with candidate_pool")
        pool_pos = {cid: idx for idx, cid in enumerate(pool_ids, 1)}
        prev_key: tuple[int, int] | None = None
        for idx, item in enumerate(reranked, 1):
            req_r = {"chunk_id", "original_rank", "final_rank", "score"}
            opt_r = {"match_count", "query_token_count"} if treatment.reranker != "none" else set()
            fields(item, req_r, opt_r)
            cid = nonempty(item["chunk_id"])
            orig = _count(item["original_rank"])
            final = _count(item["final_rank"])
            score = as_number(item["score"])
            if cid not in pool_pos or orig != pool_pos[cid] or final != idx:
                raise ValueError("invalid reranked_pool entry")
            if treatment.reranker == "none":
                if orig != final or score != 0.0:
                    raise ValueError("reranker='none' altered rank or score")
            else:
                mc = _count(item["match_count"])
                qc = _count(item["query_token_count"])
                expected_score = mc / qc if qc > 0 else 0.0
                if score != expected_score:
                    raise ValueError("reranker score mismatch")
                if prev_key is not None and (-mc, orig) <= prev_key:
                    raise ValueError("invalid reranked_pool sort order")
                prev_key = (-mc, orig)
            reranked_ids.append(cid)
        if len(set(reranked_ids)) != len(reranked_ids):
            raise ValueError("duplicate chunk_id in reranked_pool")

    if asm_done:
        selected = [nonempty(s) for s in as_array(trace["selected"])]
        if len(selected) > MAX_V5_SELECTED or selected != reranked_ids[: treatment.top_k]:
            raise ValueError("selected chunks disagree with reranked_pool[:top_k]")
        redundancy = as_object(trace["context_redundancy"])
        fields(
            redundancy,
            {
                "selected_chars",
                "unique_selected_chars",
                "redundant_selected_chars",
                "selected_utf8_bytes",
                "unique_selected_utf8_bytes",
                "redundant_selected_utf8_bytes",
            },
        )
        sel_c = _count(redundancy["selected_chars"])
        uniq_c = _count(redundancy["unique_selected_chars"])
        red_c = _count(redundancy["redundant_selected_chars"])
        sel_b = _count(redundancy["selected_utf8_bytes"])
        uniq_b = _count(redundancy["unique_selected_utf8_bytes"])
        red_b = _count(redundancy["redundant_selected_utf8_bytes"])
        if sel_c < uniq_c or red_c != sel_c - uniq_c or sel_b < uniq_b or red_b != sel_b - uniq_b:
            raise ValueError("inconsistent context_redundancy counts")
        if sel_c != sum(_count(manifest_by_id[cid]["char_length"]) for cid in selected):
            raise ValueError("selected_chars disagrees with manifest")
        if sel_b != sum(_count(manifest_by_id[cid]["utf8_bytes"]) for cid in selected):
            raise ValueError("selected_utf8_bytes disagrees with manifest")
        refs = as_array(as_object(row["delivered_context"])["segments"])
        if len(refs) != len(selected):
            raise ValueError("delivered_context.segments count disagrees with selected")
        id_key = "passage_id" if treatment.is_canonical_paragraphs else "chunk_id"
        for cid, raw_ref in zip(selected, refs, strict=True):
            ref = as_object(raw_ref)
            fields(ref, {"document_id", "char_start", "char_end", "sha256", id_key})
            m = manifest_by_id[cid]
            if (
                ref[id_key] != cid
                or ref["document_id"] != m["document_id"]
                or _count(ref["char_start"]) != _count(m["char_start"])
                or _count(ref["char_end"]) != _count(m["char_end"])
                or ref["sha256"] != m["sha256"]
            ):
                raise ValueError("delivered segment disagrees with retrieval_manifest")


def _validate_v5(data: dict[str, Json]) -> None:
    _validate_strict_tree(
        data,
        "result",
        max_depth=MAX_REPORTING_DEPTH,
        max_array_len=None,
        error_cls=ResultError,
    )
    if len((canonical(data) + "\n").encode("utf-8")) > MAX_V5_ARTIFACT_BYTES:
        raise ValueError("result/5 exceeds MAX_V5_ARTIFACT_BYTES")
    required = {
        "schema",
        "run",
        "experiment",
        "dataset",
        "provider",
        "generation_execution_source",
        "retention",
        "strategy_preparation_ms",
        "embedding",
        "embedding_preparation",
        "embedding_preparation_timings",
        "retrieval_treatment",
        "retrieval_manifest",
        "retrieval_preparation",
        "observations",
        "evaluation",
        "aggregates",
        "limitations",
        "deterministic_content_sha256",
    }
    fields(data, required)
    for section in (
        "run",
        "experiment",
        "dataset",
        "provider",
        "retention",
        "strategy_preparation_ms",
        "retrieval_treatment",
        "retrieval_preparation",
        "aggregates",
    ):
        as_object(data[section])
    for limitation in as_array(data["limitations"]):
        as_string(limitation)

    run = as_object(data["run"])
    run_fields = (
        "run_id",
        "status",
        "started_at",
        "finished_at",
        "contextra_version",
        "python_version",
        "platform",
    )
    fields(run, set(run_fields))
    for key in run_fields:
        as_string(run[key])
    UUID(as_string(run["run_id"]))

    experiment = as_object(data["experiment"])
    fields(
        experiment,
        {
            "effective_config",
            "config_fingerprint",
            "experiment_fingerprint",
            "methods",
            "strategy_descriptions",
            "strategy_differences",
        },
    )
    config = as_object(experiment["effective_config"])
    dataset_source = as_object(config["dataset"])
    dataset_path = Path(".") if dataset_source == {"source": "external_directory"} else None
    normalized = ExperimentConfig(canonical(config), dataset_path).validated()
    if normalized.schema_version != 2 or normalized.effective_config() != config:
        raise ValueError("noncanonical schema-2 configuration in result/5")
    treatment = normalized.retrieval_treatment
    assert treatment is not None
    if fingerprint(config) != experiment["config_fingerprint"]:
        raise ValueError("configuration identity mismatch")

    dataset = as_object(data["dataset"])
    fields(
        dataset,
        {
            "dataset_id",
            "version",
            "fingerprint",
            "license",
            "language",
            "document_count",
            "document_order_sha256",
            "question_ids",
        },
    )
    for key in ("dataset_id", "version", "license", "language"):
        as_string(dataset[key])
    _vector_hash(dataset["fingerprint"])
    _vector_hash(dataset["document_order_sha256"])
    doc_count = _count(dataset["document_count"])
    if not 1 <= doc_count <= MAX_V5_DOCUMENTS:
        raise ValueError("dataset.document_count outside v5 bounds")
    question_ids = [as_string(q) for q in as_array(dataset["question_ids"])]
    if (
        not 1 <= len(question_ids) <= MAX_V5_QUESTIONS
        or any(not q.strip() for q in question_ids)
        or len(set(question_ids)) != len(question_ids)
    ):
        raise ValueError("invalid v5 question_ids")

    methods = as_object(experiment["methods"])
    expected_methods: dict[str, Json] = {
        "segmentation": treatment.segmentation,
        "retrieval": treatment.scoring,
        "reranker": treatment.reranker,
        "assembly": TREATMENT_ASSEMBLY_METHOD,
        "token_estimator": ESTIMATOR,
        "normalization": "norm-v1",
        "abstention": "sentinel-exact-v1",
        "evaluation": "eval-v1",
    }
    if treatment.lexical_analyzer is not None:
        expected_methods["tokenizer"] = treatment.lexical_analyzer
    if "evidence_coverage" in methods:
        expected_methods["evidence_coverage"] = "doc-passage-v1"
    if methods != expected_methods:
        raise ValueError("invalid result/5 methods")

    provider = ExperimentConfig(canonical(config)).provider_identity
    if canonical(provider.to_dict()) != canonical(data["provider"]):
        raise ValueError("inconsistent provider identity")
    gen_exec_source = as_string(data["generation_execution_source"])
    config_provider = as_object(config["provider"])
    provider_injected = config_provider.get("authorize_injected_provider") is True
    if provider.kind == "offline":
        if gen_exec_source not in ("offline_fixture", "injected_provider") or (
            gen_exec_source == "injected_provider" and not provider_injected
        ):
            raise ValueError("invalid generation_execution_source for offline provider")
    else:
        if gen_exec_source not in ("endpoint", "injected_provider", "simulated_transport") or (
            gen_exec_source in ("injected_provider", "simulated_transport")
            and not provider_injected
        ):
            raise ValueError("invalid generation_execution_source for endpoint provider")
    illustrative_generation = gen_exec_source != "endpoint"

    strat_prep = as_object(data["strategy_preparation_ms"])
    fields(strat_prep, {treatment.strategy_id})
    _v3_duration(strat_prep[treatment.strategy_id])

    rt = as_object(data["retrieval_treatment"])
    emb_id = normalized.embedding_identity.to_dict() if treatment.uses_dense else None
    expected_rt = treatment.to_payload(emb_id) | {
        "treatment_fingerprint": treatment.treatment_fingerprint(emb_id),
    }
    _vector_hash(rt.get("retrieval_index_sha256"))
    rt_without_idx = {k: v for k, v in rt.items() if k != "retrieval_index_sha256"}
    for int_key in ("candidate_depth", "top_k", "chunk_size", "chunk_overlap", "fusion_constant"):
        if int_key in rt_without_idx and rt_without_idx[int_key] is not None:
            _count(rt_without_idx[int_key])
    if canonical(rt_without_idx) != canonical(expected_rt):
        raise ValueError("inconsistent retrieval_treatment")
    expected_tfp = as_string(expected_rt["treatment_fingerprint"])

    identity_payload: dict[str, Json] = {
        "dataset_fingerprint": dataset["fingerprint"],
        "config_fingerprint": experiment["config_fingerprint"],
        "contextra_version": run["contextra_version"],
        "methods": methods,
        "provider": data["provider"],
        "retrieval_treatment": rt,
    }
    if treatment.uses_dense and as_object(data["embedding"]).get("kind") is not None:
        identity_payload["embedding"] = data["embedding"]
    if experiment["experiment_fingerprint"] != fingerprint(identity_payload):
        raise ValueError("experiment identity mismatch")
    for diff in as_array(experiment["strategy_differences"]):
        as_string(diff)

    retention = as_object(data["retention"])
    fields(
        retention,
        {
            "credentials",
            "delivered_context",
            "generated_answers",
            "evaluator_reference_data",
            "embedding_vectors",
        },
    )
    if (
        retention["credentials"] is not False
        or retention["embedding_vectors"] is not False
        or retention["generated_answers"] is not True
        or retention["evaluator_reference_data"] is not True
        or retention["delivered_context"] not in ("references_only", "full_text")
    ):
        raise ValueError("invalid v5 retention policy")
    retain_text = retention["delivered_context"] == "full_text"

    manifest_by_id, ordered_manifest_ids = _validate_v5_manifest(
        data["retrieval_manifest"], treatment
    )
    manifest_order = {cid: idx for idx, cid in enumerate(ordered_manifest_ids)}

    ret_prep = as_object(data["retrieval_preparation"])
    fields(
        ret_prep,
        {
            "status",
            "chunk_count",
            "total_chunk_chars",
            "unique_chunk_chars",
            "redundant_chunk_chars",
            "total_chunk_utf8_bytes",
            "unique_chunk_utf8_bytes",
            "redundant_chunk_utf8_bytes",
            "segmentation_ms",
            "lexical_setup_ms",
            "corpus_embedding_ms",
        },
        {"failure_category", "reason"},
    )
    if ret_prep["status"] not in ("completed", "failed", "interrupted"):
        raise ValueError("invalid retrieval_preparation status")
    if _count(ret_prep["chunk_count"]) != len(ordered_manifest_ids):
        raise ValueError("retrieval_preparation.chunk_count disagrees with retrieval_manifest")
    tc = _count(ret_prep["total_chunk_chars"])
    uc = _count(ret_prep["unique_chunk_chars"])
    rc = _count(ret_prep["redundant_chunk_chars"])
    tb = _count(ret_prep["total_chunk_utf8_bytes"])
    ub = _count(ret_prep["unique_chunk_utf8_bytes"])
    rb = _count(ret_prep["redundant_chunk_utf8_bytes"])
    if tc < uc or rc != tc - uc or tb < ub or rb != tb - ub:
        raise ValueError("inconsistent retrieval_preparation chunk byte/char counts")
    if ordered_manifest_ids:
        if tc != sum(_count(m["char_length"]) for m in manifest_by_id.values()):
            raise ValueError("total_chunk_chars disagrees with manifest")
        if tb != sum(_count(m["utf8_bytes"]) for m in manifest_by_id.values()):
            raise ValueError("total_chunk_utf8_bytes disagrees with manifest")
    _v3_duration(ret_prep["segmentation_ms"])
    _v3_duration(ret_prep["lexical_setup_ms"])
    _v3_duration(ret_prep["corpus_embedding_ms"])
    if not treatment.uses_lexical:
        _missing_value(ret_prep["lexical_setup_ms"], "not_applicable")
    if not treatment.uses_dense:
        _missing_value(ret_prep["corpus_embedding_ms"], "not_applicable")

    prep_completed = ret_prep["status"] == "completed"
    if prep_completed:
        if "failure_category" in ret_prep or "reason" in ret_prep:
            raise ValueError("completed retrieval_preparation cannot carry failure/reason fields")
        if not ordered_manifest_ids:
            raise ValueError("completed retrieval_preparation requires non-empty manifest")
        if as_object(ret_prep["segmentation_ms"]).get("origin") != "measured":
            raise ValueError("completed retrieval_preparation requires measured segmentation_ms")
        if treatment.uses_lexical and (
            as_object(ret_prep["lexical_setup_ms"]).get("origin") != "measured"
        ):
            raise ValueError("completed retrieval_preparation requires measured lexical_setup_ms")
        if treatment.uses_dense:
            emb_prep_obj = as_object(data["embedding_preparation"])
            if emb_prep_obj.get("status") != "completed":
                raise ValueError(
                    "completed retrieval_preparation requires completed embedding prep"
                )
            if canonical(ret_prep["corpus_embedding_ms"]) != canonical(
                as_object(data["embedding_preparation_timings"])["corpus_embedding_ms"]
            ):
                raise ValueError("corpus_embedding_ms disagrees with embedding_preparation_timings")
    elif ret_prep["status"] == "failed":
        nonempty(ret_prep["reason"])
        fc = as_string(ret_prep["failure_category"])
        if treatment.uses_dense:
            if fc not in EMBEDDING_CATEGORIES:
                raise ValueError("invalid retrieval_preparation failure_category")
            emb_prep_obj = as_object(data["embedding_preparation"])
            if emb_prep_obj.get("status") != "failed" or emb_prep_obj.get("failure_category") != fc:
                raise ValueError(
                    "failed retrieval_preparation disagrees with embedding_preparation"
                )
    else:
        if "failure_category" in ret_prep:
            raise ValueError("interrupted retrieval_preparation cannot set failure_category")
        nonempty(ret_prep["reason"])

    rows = [as_object(v) for v in as_array(data["observations"])]
    evaluations = [as_object(v) for v in as_array(data["evaluation"])]
    if (
        not rows
        or len({_pair(o) for o in rows}) != len(rows)
        or {_pair(o) for o in rows} != {_pair(e) for e in evaluations}
        or len(evaluations) != len(rows)
        or {_pair(o) for o in rows} != {(q, treatment.strategy_id) for q in question_ids}
    ):
        raise ValueError("invalid v5 observation/evaluation identities")

    window = _count(as_object(config["budget"])["context_window_tokens"])
    output = _count(as_object(config["generation"])["max_output_tokens"])
    raw_prices = config.get("pricing")
    prices = as_object(raw_prices) if raw_prices is not None else None
    passage_evidence = methods.get("evidence_coverage") == "doc-passage-v1"
    obs_required = {
        "question_id",
        "strategy_id",
        "status",
        "request_attempted",
        "delivered_context",
        "trace",
        "timings",
        "budget_check",
        "tokens",
        "cost",
        "embedding",
    }
    obs_optional = {"answer", "reason", "failure_category", "failure_stage", "resolved_model"}
    eval_required = {
        "question_id",
        "strategy_id",
        "outcome",
        "reference",
        "evidence",
    }
    eval_optional = {"abstained", "answer_score", "reason"}
    if passage_evidence:
        eval_required |= {"document_coverage", "passage_coverage"}

    for row, evaluation in zip(rows, evaluations, strict=True):
        fields(row, obs_required, obs_optional)
        fields(evaluation, eval_required, eval_optional)
        row_status = as_string(row["status"])
        if row_status not in STATUSES or type(row["request_attempted"]) is not bool:
            raise ValueError("invalid v5 observation status or attempt flag")
        if row_status == "completed":
            if "reason" in row or "failure_category" in row or "failure_stage" in row:
                raise ValueError("completed v5 observation cannot carry failure/reason fields")
            if "answer" not in row or row["request_attempted"] is not True or not prep_completed:
                raise ValueError("completed v5 observation missing answer or attempt")
        else:
            nonempty(row["reason"])
            if row_status == "failed":
                f_cat = as_string(row["failure_category"])
                f_stage = as_string(row["failure_stage"])
                if f_cat not in (
                    set(PROVIDER_CATEGORIES) | EMBEDDING_CATEGORIES
                ) or f_stage not in ("corpus_embedding", "query_embedding", "generation"):
                    raise ValueError("invalid v5 failure_category or failure_stage")
                if f_stage == "corpus_embedding" and (
                    prep_completed or row["request_attempted"] is not False
                ):
                    raise ValueError("invalid corpus_embedding failure observation")
                if f_stage == "query_embedding" and (
                    not treatment.uses_dense or row["request_attempted"] is not False
                ):
                    raise ValueError("invalid query_embedding failure observation")
                if f_stage == "generation" and (
                    row["request_attempted"] is not True or not prep_completed
                ):
                    raise ValueError("invalid generation failure observation")
            else:
                if "failure_category" in row or "failure_stage" in row:
                    raise ValueError("non-failed v5 observation cannot carry failure fields")
                if row_status == "incompatible":
                    if (
                        "answer" in row
                        or row["request_attempted"] is not False
                        or not prep_completed
                    ):
                        raise ValueError("invalid incompatible v5 observation")
                elif row_status == "skipped" and row["request_attempted"] is not False:
                    raise ValueError("skipped v5 observation cannot attempt generation")
        if "answer" in row:
            as_string(row["answer"])
        if "resolved_model" in row:
            if row["request_attempted"] is not True:
                raise ValueError("resolved_model requires attempted generation")
            nonempty(row["resolved_model"])
        times = as_object(row["timings"])
        for component in ("end_to_end_ms", "retrieval_ms", "generation_ms"):
            _v3_duration(times[component])
        if row["request_attempted"] is False and (
            as_object(times["generation_ms"]).get("origin") != "not_applicable"
        ):
            raise ValueError("unattempted generation cannot measure generation_ms")
        if treatment.uses_dense:
            fields(
                times,
                {
                    "end_to_end_ms",
                    "retrieval_ms",
                    "generation_ms",
                    "query_embedding_ms",
                    "similarity_search_ms",
                },
            )
        else:
            fields(times, {"end_to_end_ms", "retrieval_ms", "generation_ms"})
        budget = _v3_budget(row, window, output)
        delivered = as_object(row["delivered_context"])
        fields(delivered, {"segments"}, {"text"} if retain_text else set())
        refs = [as_object(s) for s in as_array(delivered["segments"])]
        text = as_string(delivered["text"]) if "text" in delivered else None
        trace = as_object(row["trace"])
        built = "compatible" in budget or (
            isinstance(trace.get("stages"), dict)
            and as_object(as_object(trace["stages"])["assembly"]).get("completed") is True
        )
        if row_status == "failed" and row.get("failure_stage") == "generation" and not built:
            raise ValueError("generation failure requires built context")
        _validate_v5_trace(
            row,
            treatment,
            expected_tfp,
            manifest_by_id,
            manifest_order,
            built,
            prep_completed=prep_completed,
        )
        if built and retain_text and text is None:
            raise ValueError("missing retained context text")
        _v3_usage(
            row,
            budget,
            text,
            built,
            prices,
            provider.kind == "offline",
            uses_dense=treatment.uses_dense,
            token_source_override=gen_exec_source,
            illustrative_cost_override=illustrative_generation,
        )
        _v3_evaluation(row, evaluation, refs, None)

    references, intervals = _coverage_references(rows) if passage_evidence else ({}, {})
    rows_by_pair = {_pair(row): row for row in rows}
    for evaluation in evaluations:
        row = rows_by_pair[_pair(evaluation)]
        _validate_passage_coverage(
            evaluation,
            row,
            passage_evidence,
            references.get(_pair(row), {}),
            intervals,
            None,
        )
    _validate_v5_embedding(data, rows, config, treatment, len(ordered_manifest_ids))
    statuses = {as_string(o["status"]) for o in rows}
    expected_status = (
        "interrupted"
        if "interrupted" in statuses
        else "complete"
        if statuses == {"completed"}
        else "partial"
    )
    if run["status"] != expected_status:
        raise ValueError("run status mismatch")
    if deterministic_fingerprint(data) != data["deterministic_content_sha256"]:
        raise ValueError("deterministic fingerprint mismatch")
    emb_identity = as_object(data["embedding"])
    emb_fixture = emb_identity.get("fixture") is True
    emb_illustrative = treatment.uses_dense and emb_identity.get("execution_source") != "endpoint"
    raw_emb_prices = config.get("embedding_pricing")
    summary = aggregate_v2(
        rows,
        evaluations,
        as_object(data["embedding_preparation"]),
        as_object(raw_emb_prices) if raw_emb_prices is not None else None,
        emb_fixture,
        illustrative_cost=emb_illustrative,
        dense_strategies=("dense_rag", "fusion_rag"),
    )
    if canonical(summary) != canonical(data["aggregates"]):
        raise ValueError("v5 aggregate mismatch")


_LEGACY_SCHEMA_MARKERS = (
    b'"contextra.result/1"',
    b'"contextra.result/2"',
    b'"contextra.result/3"',
    b'"contextra.result/4"',
)


def _safe_read_result_bytes(
    path: str | Path,
    stage: str,
    error_cls: type[ContextraError],
    *,
    missing_as_file_not_found: bool = False,
    use_path_read_bytes: bool = False,
) -> bytes:
    source = Path(path)
    if not source.name or source.name == ".." or ".." in source.parts:
        raise error_cls(f"{stage}: invalid or unsafe result path")
    with _open_directory(source.parent, stage, error_cls) as dir_fd:
        open_flags = os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(source.name, open_flags, dir_fd=dir_fd)
        except FileNotFoundError:
            if missing_as_file_not_found:
                raise
            raise error_cls(f"{stage}: cannot safely open result input") from None
        except OSError:
            raise error_cls(f"{stage}: cannot safely open result input") from None
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise error_cls(f"{stage}: result input is not a regular file")
            if info.st_size > MAX_SOURCE_BYTES:
                raise error_cls(f"{stage}: input exceeds byte limit")
            if info.st_size > MAX_V5_ARTIFACT_BYTES:
                chunks: list[bytes] = []
                total = 0
                while True:
                    chunk = os.read(fd, 1_048_576)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_SOURCE_BYTES:
                        raise error_cls(f"{stage}: input exceeds byte limit")
                    chunks.append(chunk)
                raw = b"".join(chunks)
                if b"contextra.result/5" in raw or not any(
                    marker in raw for marker in _LEGACY_SCHEMA_MARKERS
                ):
                    raise error_cls(f"{stage}: result/5 input exceeds MAX_V5_ARTIFACT_BYTES")
                return raw
            if use_path_read_bytes:
                try:
                    raw = source.read_bytes()
                except (OSError, ValueError):
                    raise error_cls(f"{stage}: cannot read input") from None
                if len(raw) > MAX_V5_ARTIFACT_BYTES:
                    raise error_cls(f"{stage}: result/5 input exceeds MAX_V5_ARTIFACT_BYTES")
                try:
                    verify_fd = os.open(source.name, open_flags, dir_fd=dir_fd)
                except OSError:
                    raise error_cls(f"{stage}: cannot safely open result input") from None
                try:
                    verify_info = os.fstat(verify_fd)
                    if (
                        not stat.S_ISREG(verify_info.st_mode)
                        or verify_info.st_dev != info.st_dev
                        or verify_info.st_ino != info.st_ino
                    ):
                        raise error_cls(f"{stage}: result input changed during read")
                finally:
                    os.close(verify_fd)
                return raw
            return _read_bounded_bytes(
                source.name,
                stage,
                MAX_V5_ARTIFACT_BYTES,
                error_cls,
                dir_fd=dir_fd,
            )
        finally:
            os.close(fd)


def _parse_result(text: str, *, raw_bytes_len: int | None = None) -> ExperimentResult:
    if raw_bytes_len is not None and raw_bytes_len > MAX_V5_ARTIFACT_BYTES:
        if "contextra.result/5" in text:
            raise ValueError("result/5 input exceeds MAX_V5_ARTIFACT_BYTES")
    data = as_object(loads(text))
    if data.get("schema") == RESULT_V5_SCHEMA and raw_bytes_len is not None:
        if raw_bytes_len > MAX_V5_ARTIFACT_BYTES:
            raise ValueError("result/5 input exceeds MAX_V5_ARTIFACT_BYTES")
    _validate_result(data)
    return ExperimentResult(canonical(data))


def _validate_result(data: dict[str, Json]) -> None:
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
    if schema not in (
        "contextra.result/1",
        "contextra.result/2",
        HYBRID_SCHEMA,
        CACHE_SCHEMA,
        RESULT_V5_SCHEMA,
    ):
        raise ResultError(
            "unsupported result schema: expected contextra.result/1, /2, /3, /4 or /5"
        )
    if schema == RESULT_V5_SCHEMA:
        _validate_v5(data)
        return
    v4 = schema == CACHE_SCHEMA
    v3 = schema == HYBRID_SCHEMA or (v4 and "hybrid_preparation" in data)
    v2 = schema != "contextra.result/1"
    if v2:
        required |= {"embedding", "embedding_preparation", "embedding_preparation_timings"}
    if v3:
        required.add("hybrid_preparation")
    if v4:
        required.add("generation_execution_source")
    if not required <= data.keys():
        raise ValueError("missing result sections")
    if v4:
        fields(data, required)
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
    run_fields = (
        "run_id",
        "status",
        "started_at",
        "finished_at",
        "contextra_version",
        "python_version",
        "platform",
    )
    if v4:
        fields(run, set(run_fields))
    for key in run_fields:
        as_string(run[key])
    UUID(as_string(run["run_id"]))
    experiment = as_object(data["experiment"])
    config = as_object(experiment["effective_config"])
    if v4:
        fields(
            experiment,
            {
                "effective_config",
                "config_fingerprint",
                "experiment_fingerprint",
                "methods",
                "strategy_descriptions",
                "strategy_differences",
            },
        )
        dataset_source = as_object(config["dataset"])
        dataset_path = Path(".") if dataset_source == {"source": "external_directory"} else None
        normalized = ExperimentConfig(canonical(config), dataset_path).validated()
        if normalized.effective_config() != config:
            raise ValueError("noncanonical cache-aware configuration")
    strategies = config.get("strategies")
    configured = strategies.get("enabled") if isinstance(strategies, dict) else None
    if (
        (isinstance(configured, list) and "hybrid" in configured) is not v3
        or ("hybrid" in config) is not v3
        or ("hybrid_preparation" in data) is not v3
    ):
        raise ValueError("result schema and configured strategy mismatch")
    config_hash = fingerprint(config)
    if config_hash != experiment["config_fingerprint"]:
        raise ValueError("configuration identity mismatch")
    dataset = as_object(data["dataset"])
    dataset_fields = ("dataset_id", "version", "fingerprint", "license", "language")
    if v4:
        fields(
            dataset,
            set(dataset_fields) | {"document_count", "document_order_sha256", "question_ids"},
        )
        _vector_hash(dataset["fingerprint"])
    for key in dataset_fields:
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
    has_cag = isinstance(configured, list) and "cag" in configured
    if v4 != (has_cag or provider["kind"] == "anthropic"):
        raise ValueError("cache treatment or provider requires result/4")
    if v4 and provider["kind"] not in ("offline", "anthropic"):
        raise ValueError("unsupported cache-aware provider")
    if v4:
        source = data["generation_execution_source"]
        provider_config = as_object(config["provider"])
        if provider["kind"] == "offline":
            if source != "simulated_prefix":
                raise ValueError("invalid simulated prefix provenance")
        else:
            identity = as_object(provider["settings"])
            if (
                source not in ("simulated_transport", "endpoint")
                or (
                    source == "simulated_transport"
                    and provider_config["authorize_injected_provider"] is not True
                )
                or identity["authorize_external_requests"] is not True
                or (has_cag and identity["authorize_prompt_caching"] is not True)
            ):
                raise ValueError("invalid native execution provenance or consent")
    retention = as_object(data["retention"])
    if v4:
        fields(
            retention,
            {
                "credentials",
                "delivered_context",
                "generated_answers",
                "evaluator_reference_data",
                "embedding_vectors",
            },
        )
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
    question_ids: list[str] = []
    strategy_ids: list[str] = []
    if v2:
        question_ids = [as_string(q) for q in as_array(dataset["question_ids"])]
        strategy_ids = [as_string(v) for v in as_array(as_object(config["strategies"])["enabled"])]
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
        if not v3 and ("routing" in row or row["strategy_id"] == "hybrid"):
            raise ValueError("Hybrid observation requires v3")
        if ("cache" in row) != v4 or (row["strategy_id"] == "cag" and not v4):
            raise ValueError("cache evidence requires result/4")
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
    passage_evidence = as_object(experiment["methods"]).get("evidence_coverage") == "doc-passage-v1"
    routes = (
        _validate_v3(data, config, rows, evaluations, question_ids, strategy_ids)
        if v3 or v4
        else {}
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
                routes.get(_pair(row)),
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


def load_result(path: str | Path) -> ExperimentResult:
    try:
        raw = _safe_read_result_bytes(path, "result", ResultError, missing_as_file_not_found=True)
        return _parse_result(raw.decode("utf-8"), raw_bytes_len=len(raw))
    except ResultError:
        raise
    except (
        OSError,
        UnicodeError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        OverflowError,
        RecursionError,
    ):
        raise ResultError(
            "invalid result: schema, structure, measurements, counts or fingerprint"
        ) from None
