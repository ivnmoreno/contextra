"""Immutable result snapshots, simple aggregates, strict persistence and fingerprints."""

import statistics
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TextIO
from uuid import UUID

from .accounting import missing
from .jsonio import (
    ContextraError,
    Json,
    as_array,
    as_number,
    as_object,
    as_string,
    canonical,
    fingerprint,
    loads,
)

STATUSES = ("completed", "failed", "incompatible", "skipped", "interrupted")
OUTCOMES = ("correct", "incorrect", "justified_abstention", "unjustified_abstention")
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
    run = as_object(projected["run"])
    for name in ("run_id", "started_at", "finished_at", "python_version", "platform"):
        run.pop(name, None)
    for value in as_array(projected["observations"]):
        as_object(value).pop("timings", None)
    for value in as_object(projected["aggregates"]).values():
        strategy = as_object(value)
        strategy.pop("latency_ms", None)
        strategy.pop("attempted_execution_ms", None)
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


def aggregate(
    observations: list[dict[str, Json]], evaluations: list[dict[str, Json]]
) -> dict[str, Json]:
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
                    "value": sum(as_number(_timing(o, component)["value"]) for o in all_measured),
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
            values_by_origin: dict[str, list[float]] = {"provider_reported": [], "estimated": []}
            for o in selected:
                token = as_object(as_object(o["tokens"])[component])
                values_by_origin[as_string(token["origin"])].append(as_number(token["value"]))
            for origin, amounts in values_by_origin.items():
                meta[origin] = (
                    sum(amounts)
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
                        sum(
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
        if not required <= data.keys() or data["schema"] != "contextra.result/1":
            raise ValueError("unsupported schema or missing result sections")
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
        config_hash = fingerprint(as_object(experiment["effective_config"]))
        if config_hash != experiment["config_fingerprint"]:
            raise ValueError("configuration identity mismatch")
        dataset = as_object(data["dataset"])
        for key in ("dataset_id", "version", "fingerprint", "license", "language"):
            as_string(dataset[key])
        if experiment["experiment_fingerprint"] != fingerprint(
            {
                "dataset_fingerprint": dataset["fingerprint"],
                "config_fingerprint": config_hash,
                "contextra_version": run["contextra_version"],
                "methods": as_object(experiment["methods"]),
                "provider": data["provider"],
            }
        ):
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
        for evaluation in evaluations:
            row = next(o for o in rows if _pair(o) == _pair(evaluation))
            if (row["status"] == "completed" and evaluation["outcome"] not in OUTCOMES) or (
                row["status"] != "completed" and evaluation["outcome"] != "not_evaluated"
            ):
                raise ValueError("evaluation/status mismatch")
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
        if run["status"] != expected or aggregate(rows, evaluations) != data["aggregates"]:
            raise ValueError("run status or aggregate mismatch")
        if deterministic_fingerprint(data) != data["deterministic_content_sha256"]:
            raise ValueError("deterministic fingerprint mismatch")
        return ExperimentResult(canonical(data))
    except (OSError, UnicodeError, ValueError, KeyError, TypeError, IndexError, OverflowError):
        raise ResultError(
            "invalid result: schema, structure, measurements, counts or fingerprint"
        ) from None
