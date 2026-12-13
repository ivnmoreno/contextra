"""Closed recursive schema admission for standalone ``contextra.catalogue-report/1`` files."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping

from .catalogue_workload import (
    CATALOGUE_ANSWER_FORMATS,
    MAX_CATALOGUE_QUESTIONS,
    MAX_CATALOGUE_SCHEDULED_SLOTS,
    compute_population_summary,
)
from .jsonio import Json, ReportingError

_SHA = re.compile(r"[0-9a-f]{64}")
_ID = re.compile(r"[A-Za-z0-9_.:-]{1,128}")
_STATUSES = ("completed", "failed", "incompatible", "interrupted", "skipped")
_OUTCOMES = (
    "exact_match",
    "exact_mismatch",
    "unjustified_abstention",
    "justified_abstention",
    "non_abstention_on_unanswerable",
    "not_evaluated",
)
_FORMAT_STATES = ("valid", "invalid_format", "empty", "sentinel", "not_evaluated")
_ROUTES = (None, "full_context", "lexical_rag")
_STRATEGIES = ("full_context", "lexical_rag", "dense_rag", "hybrid")
_CELL_STATES = ("measured", "unavailable", "not_applicable")
_REVIEW = ("provisional", "independently_reviewed")
_ALIGNMENT = ("canonical", "custom_or_unaligned")
MAX_TREE_NODES = 50_000
MAX_TREE_DEPTH = 14
MAX_TEXT = 4096

Check = Callable[[object, str], None]


def _fail(path: str, why: str) -> None:
    raise ReportingError(f"catalogue report schema: {path}: {why}")


def _is_int(value: object) -> bool:
    return type(value) is int


def t_int(minimum: int = 0, maximum: int = 10**12) -> Check:
    def check(value: object, path: str) -> None:
        if not _is_int(value):
            _fail(path, "expected integer")
        assert isinstance(value, int)
        if not minimum <= value <= maximum:
            _fail(path, f"integer outside [{minimum}, {maximum}]")

    return check


def t_bool(value: object, path: str) -> None:
    if type(value) is not bool:
        _fail(path, "expected boolean")


def t_str(value: object, path: str) -> None:
    if type(value) is not str or len(value) > MAX_TEXT:
        _fail(path, "expected bounded string")


def t_id(value: object, path: str) -> None:
    if type(value) is not str or _ID.fullmatch(value) is None:
        _fail(path, "expected bounded identifier")


def t_sha(value: object, path: str) -> None:
    if type(value) is not str or _SHA.fullmatch(value) is None:
        _fail(path, "expected lowercase SHA-256 hex digest")


def t_enum(*allowed: object) -> Check:
    def check(value: object, path: str) -> None:
        if value not in allowed or (value is not None and type(value) is not str):
            _fail(path, f"value outside vocabulary {allowed!r}")

    return check


def t_opt(inner: Check) -> Check:
    def check(value: object, path: str) -> None:
        if value is not None:
            inner(value, path)

    return check


def t_list(inner: Check, maximum: int) -> Check:
    def check(value: object, path: str) -> None:
        if not isinstance(value, list) or len(value) > maximum:
            _fail(path, f"expected array of at most {maximum} items")
        assert isinstance(value, list)
        for index, item in enumerate(value):
            inner(item, f"{path}[{index}]")

    return check


def t_obj(required: Mapping[str, Check], optional: Mapping[str, Check] | None = None) -> Check:
    optional = optional or {}

    def check(value: object, path: str) -> None:
        if not isinstance(value, dict):
            _fail(path, "expected object")
        assert isinstance(value, dict)
        keys = set(value)
        missing = set(required) - keys
        extra = keys - set(required) - set(optional)
        if missing or extra:
            _fail(
                path, f"closed object mismatch (missing={sorted(missing)}, extra={sorted(extra)})"
            )
        for key, inner in {**required, **optional}.items():
            if key in value:
                inner(value[key], f"{path}.{key}")

    return check


def t_tree(value: object, path: str) -> None:
    """Closed-type JSON tree: bounded depth/size, finite numbers, string keys, no bool counts."""
    budget = [MAX_TREE_NODES]

    def walk(node: object, where: str, depth: int, key: str | None) -> None:
        budget[0] -= 1
        if budget[0] < 0 or depth > MAX_TREE_DEPTH:
            _fail(path, "nested value exceeds node or depth limit")
        if isinstance(node, dict):
            for k, v in node.items():
                if type(k) is not str:
                    _fail(where, "object keys must be strings")
                walk(v, f"{where}.{k}", depth + 1, k)
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, f"{where}[{i}]", depth + 1, key)
        elif type(node) is bool:
            return
        elif type(node) is float:
            if not math.isfinite(node):
                _fail(where, "non-finite number")
        elif type(node) is int:
            return
        elif node is None or type(node) is str:
            if type(node) is str and len(node) > MAX_TEXT:
                _fail(where, "string exceeds limit")
        else:
            _fail(where, "unsupported value type")
        if key in _COUNT_KEYS and isinstance(node, (bool, float, str)):
            _fail(where, "counts must be integers")

    walk(value, path, 0, None)


_COUNT_KEYS = frozenset(
    {"numerator", "denominator", "population", "count", "eligible", "excluded", "items_attempted"}
)


def _rate_cell(value: object, path: str) -> None:
    t_obj(
        {
            "numerator": t_int(),
            "denominator": t_int(),
            "population": t_int(),
            "state": t_enum(*_CELL_STATES),
            "exclusions": t_tree,
        },
        {"value": lambda v, p: _t_unit_float(v, p), "reason": t_str},
    )(value, path)
    assert isinstance(value, dict)
    if value["state"] == "measured":
        if "value" not in value or value["denominator"] == 0:
            _fail(path, "measured rate requires value and positive denominator")
        if value["numerator"] > value["denominator"]:
            _fail(path, "numerator exceeds denominator")
    elif "value" in value:
        _fail(path, "non-measured rate must not carry a value")


def _t_unit_float(value: object, path: str) -> None:
    if type(value) not in (int, float) or not math.isfinite(float(value)):  # type: ignore[arg-type]
        _fail(path, "expected finite number")
    if not 0.0 <= float(value) <= 1.0:  # type: ignore[arg-type]
        _fail(path, "rate outside [0, 1]")


_RATE_NAMES = (
    "answerable_exact_rate",
    "completed_quality",
    "conditional_exact_given_insufficient",
    "conditional_exact_given_sufficient",
    "end_to_end_exact_success_scheduled",
    "justified_abstention_rate",
    "scheduled_answerable_exact_rate",
    "scheduled_justified_abstention_rate",
    "sufficient_delivery_rate",
    "unnecessary_abstention_rate",
    "unsupported_non_abstention_rate",
)
_rates = t_obj({name: _rate_cell for name in _RATE_NAMES})

_POPULATION_KEYS = (
    "S",
    "A",
    "C",
    "SA",
    "SU",
    "CA",
    "CU",
    "exact_matches",
    "exact_successes",
    "justified_abstentions",
    "unnecessary_abstentions",
    "unsupported_non_abstentions",
)
_population = t_obj(
    {
        **{key: t_int(0, MAX_CATALOGUE_SCHEDULED_SLOTS) for key in _POPULATION_KEYS},
        "outcome_counts": t_obj(
            {}, {name: t_int(0, MAX_CATALOGUE_SCHEDULED_SLOTS) for name in _OUTCOMES}
        ),
        "status_counts": t_obj({s: t_int(0, MAX_CATALOGUE_SCHEDULED_SLOTS) for s in _STATUSES}),
    }
)


def _t_nonneg_num(value: object, path: str) -> None:
    if type(value) not in (int, float) or not math.isfinite(float(value)):  # type: ignore[arg-type]
        _fail(path, "expected finite number")
    if float(value) < 0.0:  # type: ignore[arg-type]
        _fail(path, "number must be non-negative")


_exact_cost = t_obj(
    {"state": t_enum("measured", "unavailable"), "exact_successes": t_int(), "scope": t_str},
    {
        "reason": t_str,
        "currency": t_str,
        "total_cost": _t_nonneg_num,
        "cost_per_exact_success": _t_nonneg_num,
        "total_cost_decimal": t_str,
        "cost_per_exact_success_decimal": t_str,
        "unit": t_str,
    },
)

_two_hop_diagnostics = t_obj(
    {
        "completed_answerable": t_int(0, MAX_CATALOGUE_SCHEDULED_SLOTS),
        "valid_two_field_responses": t_int(0, MAX_CATALOGUE_SCHEDULED_SLOTS),
        "malformed_responses": t_int(0, MAX_CATALOGUE_SCHEDULED_SLOTS),
        "intermediate_match_rate": _rate_cell,
        "final_match_rate": _rate_cell,
    }
)

_cell_diagnostics = t_obj(
    {
        "scheduled_cell_rows": t_int(0, MAX_CATALOGUE_SCHEDULED_SLOTS),
        "completed_cell_rows": t_int(0, MAX_CATALOGUE_SCHEDULED_SLOTS),
        "cell_exact_rate": _rate_cell,
        "cell_support_coverage_rate": _rate_cell,
    }
)

_evidence_sufficiency = t_obj(
    {
        "eligible": t_int(0, MAX_CATALOGUE_SCHEDULED_SLOTS),
        "excluded": t_int(0, MAX_CATALOGUE_SCHEDULED_SLOTS),
        "exclusions": t_tree,
        "mean_best_route_group_coverage": t_obj(
            {"state": t_enum("measured", "unavailable"), "denominator": t_int()},
            {"value": _t_unit_float, "reason": t_str},
        ),
        "joint_counts": t_obj(
            {
                "exact_correct_sufficient": t_int(0, MAX_CATALOGUE_SCHEDULED_SLOTS),
                "exact_correct_insufficient": t_int(0, MAX_CATALOGUE_SCHEDULED_SLOTS),
                "exact_incorrect_sufficient": t_int(0, MAX_CATALOGUE_SCHEDULED_SLOTS),
                "exact_incorrect_insufficient": t_int(0, MAX_CATALOGUE_SCHEDULED_SLOTS),
            }
        ),
        "joint_denominator": t_int(0, MAX_CATALOGUE_SCHEDULED_SLOTS),
        "joint_exclusions": t_tree,
    }
)

_row = t_obj(
    {
        "answer_format": t_enum(*CATALOGUE_ANSWER_FORMATS),
        "answerable": t_bool,
        "catalogue_outcome": t_enum(*_OUTCOMES),
        "category": t_id,
        "effective_route": t_enum(*_ROUTES),
        "final_match": t_opt(t_bool),
        "format_state": t_enum(*_FORMAT_STATES),
        "has_cell_target": t_bool,
        "intermediate_match": t_opt(t_bool),
        "legacy_metrics": t_tree,
        "legacy_outcome": t_str,
        "question_alias": t_id,
        "question_match_digest": t_sha,
        "reason_code": t_opt(t_str),
        "request_attempted": t_bool,
        "resources": t_tree,
        "status": t_enum(*_STATUSES),
        "strategy_id": t_enum(*_STRATEGIES),
    }
)

_summary = t_obj(
    {
        "strategy_id": t_enum(*_STRATEGIES),
        "effective_route": t_enum(*_ROUTES),
        "category": t_opt(t_id),
        "population": _population,
        "rates": _rates,
        "evidence_sufficiency": _evidence_sufficiency,
        "legacy_eval_v2": t_tree,
        "resources": t_tree,
        "exact_success_cost": _exact_cost,
    },
    {
        "two_hop_diagnostics": _two_hop_diagnostics,
        "cell_diagnostics": _cell_diagnostics,
    },
)

_bindings = t_obj(
    {
        "result_sha256": t_sha,
        "result_schema": t_str,
        "deterministic_content_sha256": t_sha,
        "dataset_fingerprint": t_sha,
        "dataset_identity_sha256": t_sha,
        "config_fingerprint": t_sha,
        "experiment_fingerprint": t_sha,
        "reference_profile_schema": t_enum("contextra.reference-profile/2"),
        "reference_profile_revision": t_int(1, 10**6),
        "reference_profile_fingerprint": t_sha,
        "catalogue_profile_schema": t_enum("contextra.catalogue-profile/1"),
        "catalogue_profile_revision": t_int(1, 10**6),
        "catalogue_profile_fingerprint": t_sha,
        "layout_sha256": t_opt(t_sha),
        "evaluation_method": t_enum("eval-v2"),
        "evaluation_content_sha256": t_sha,
        "catalogue_evaluation_method": t_enum("catalogue-exact-v1"),
    }
)

_scope = t_obj(
    {
        "builtin_dataset": t_opt(t_id),
        "dataset_alias": t_id,
        "scenario_id": t_id,
        "scenario_revision": t_id,
        "context_window_tokens": t_int(1, 10**7),
        "review_status": t_enum(*_REVIEW),
        "prompt_alignment": t_enum(*_ALIGNMENT),
        "corpus_summary": t_obj(
            {
                "document_count": t_int(0, 10**4),
                "question_count": t_int(0, 10**4),
                "utf8_bytes": t_int(0, 10**9),
            }
        ),
    }
)

_hybrid_dist = t_obj(
    {
        "eligible": t_int(0, MAX_CATALOGUE_SCHEDULED_SLOTS),
        "full_context_count": t_int(0, MAX_CATALOGUE_SCHEDULED_SLOTS),
        "lexical_rag_count": t_int(0, MAX_CATALOGUE_SCHEDULED_SLOTS),
    }
)

_econ_note = t_obj(
    {
        "note": t_str,
        "economics_content_sha256": t_sha,
        "currency": t_str,
        "basis_kind": t_str,
        "excluded_categories": t_list(t_str, 8),
        "summaries": t_tree,
    }
)

REPORT_SCHEMA = t_obj(
    {
        "schema": t_enum("contextra.catalogue-report/1"),
        "method": t_enum("catalogue-exact-v1"),
        "source_verification": t_enum("verified_original_source_join"),
        "scope": _scope,
        "provenance": t_tree,
        "bindings": _bindings,
        "preparation": t_tree,
        "population": _population,
        "rates": _rates,
        "evidence_sufficiency": _evidence_sufficiency,
        "exact_success_cost": _exact_cost,
        "hybrid_route_distribution": _hybrid_dist,
        "strategies": t_list(t_enum(*_STRATEGIES), 4),
        "rows": t_list(_row, MAX_CATALOGUE_SCHEDULED_SLOTS),
        "strategy_summaries": t_list(_summary, 4),
        "hybrid_route_summaries": t_list(_summary, 2),
        "category_summaries": t_list(_summary, 4 * MAX_CATALOGUE_QUESTIONS),
        "limitations": t_list(t_str, 32),
        "content_sha256": t_sha,
    },
    {"legacy_eval_v2_economics": _econ_note},
)


def validate_report_schema(candidate: object) -> None:
    """Validate a standalone catalogue report and its internal population consistency."""
    REPORT_SCHEMA(candidate, "$")
    assert isinstance(candidate, dict)
    rows = candidate["rows"]
    assert isinstance(rows, list)
    if len({(r["question_alias"], r["strategy_id"]) for r in rows}) != len(rows):
        _fail("$.rows", "duplicate question/strategy observation")
    for row in rows:
        _check_row(row)
    strategies = candidate["strategies"]
    assert isinstance(strategies, list)
    if len(set(strategies)) != len(strategies) or any(
        r["strategy_id"] not in strategies for r in rows
    ):
        _fail("$.strategies", "strategy list is inconsistent with rows")
    try:
        summary = compute_population_summary(rows)
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        raise ReportingError(
            f"catalogue report schema: rows are not summarizable ({error})"
        ) from None
    if candidate["population"] != summary["counts"]:
        _fail("$.population", "population contradicts its rows")
    if candidate["rates"] != summary["rates"]:
        _fail("$.rates", "rates contradict their rows")
    if candidate["evidence_sufficiency"] != summary["evidence_sufficiency"]:
        _fail("$.evidence_sufficiency", "evidence sufficiency contradicts its rows")
    top_cost = candidate["exact_success_cost"]
    assert isinstance(top_cost, dict)
    pop = candidate["population"]
    assert isinstance(pop, dict)
    if top_cost["exact_successes"] != pop["exact_successes"]:
        _fail("$.exact_success_cost", "exact_successes contradicts population")
    if sum(pop["status_counts"].values()) != pop["S"] or pop["S"] != len(rows):
        _fail("$.population", "status counts do not sum to the scheduled population")
    row_strategies = {r["strategy_id"] for r in rows}
    if set(strategies) != row_strategies:
        _fail("$.strategies", "strategy list does not match observed row strategies")
    hybrid = [r for r in rows if r["strategy_id"] == "hybrid"]
    expected_hybrid = {
        "eligible": len(hybrid),
        "full_context_count": sum(1 for r in hybrid if r["effective_route"] == "full_context"),
        "lexical_rag_count": sum(1 for r in hybrid if r["effective_route"] == "lexical_rag"),
    }
    if candidate["hybrid_route_distribution"] != expected_hybrid:
        _fail("$.hybrid_route_distribution", "route distribution contradicts rows")

    strategy_items = candidate["strategy_summaries"]
    assert isinstance(strategy_items, list)
    seen_strategies: set[object] = set()
    for index, item in enumerate(strategy_items):
        path = f"$.strategy_summaries[{index}]"
        if item["effective_route"] is not None or item["category"] is not None:
            _fail(path, "strategy summary cannot specify effective_route or category")
        sid = item["strategy_id"]
        if sid in seen_strategies:
            _fail(path, "duplicate strategy summary")
        seen_strategies.add(sid)
        _check_summary(item, rows, path)
    if seen_strategies != set(strategies):
        _fail("$.strategy_summaries", "strategy summaries are incomplete for declared strategies")

    route_items = candidate["hybrid_route_summaries"]
    assert isinstance(route_items, list)
    seen_routes: set[object] = set()
    for index, item in enumerate(route_items):
        path = f"$.hybrid_route_summaries[{index}]"
        if (
            item["strategy_id"] != "hybrid"
            or item["effective_route"] is None
            or item["category"] is not None
        ):
            _fail(path, "hybrid route summary must target hybrid strategy and an effective route")
        route = item["effective_route"]
        if route in seen_routes:
            _fail(path, "duplicate hybrid route summary")
        seen_routes.add(route)
        _check_summary(item, rows, path)
    expected_routes = {r["effective_route"] for r in hybrid if r["effective_route"] is not None}
    if seen_routes != expected_routes:
        _fail(
            "$.hybrid_route_summaries",
            "hybrid route summaries are incomplete for observed hybrid routes",
        )

    category_items = candidate["category_summaries"]
    assert isinstance(category_items, list)
    seen_categories: set[tuple[object, object]] = set()
    for index, item in enumerate(category_items):
        path = f"$.category_summaries[{index}]"
        if item["effective_route"] is not None or item["category"] is None:
            _fail(path, "category summary must specify category without effective_route")
        key = (item["strategy_id"], item["category"])
        if key in seen_categories:
            _fail(path, "duplicate category summary")
        seen_categories.add(key)
        _check_summary(item, rows, path)
    expected_categories = {(r["strategy_id"], r["category"]) for r in rows}
    if seen_categories != expected_categories:
        _fail(
            "$.category_summaries",
            "category summaries are incomplete for observed strategy/category pairs",
        )


def _check_row(row: Mapping[str, object]) -> None:
    status = row["status"]
    path = f"$.rows[{row['question_alias']}/{row['strategy_id']}]"
    if status != "completed" and row["catalogue_outcome"] != "not_evaluated":
        _fail(path, "non-completed observation cannot carry an evaluated outcome")
    if status == "completed" and row["catalogue_outcome"] == "not_evaluated":
        _fail(path, "completed observation requires an evaluated outcome")
    if status == "incompatible" and row["request_attempted"] is not False:
        _fail(path, "incompatible observation cannot have attempted a request")
    if row["strategy_id"] != "hybrid" and row["effective_route"] is not None:
        _fail(path, "only hybrid observations carry an effective route")


def _check_summary(item: Mapping[str, object], rows: list[dict[str, Json]], path: str) -> None:
    group = [r for r in rows if r["strategy_id"] == item["strategy_id"]]
    if item["effective_route"] is not None:
        group = [r for r in group if r["effective_route"] == item["effective_route"]]
    if item["category"] is not None:
        group = [r for r in group if r["category"] == item["category"]]
    if not group:
        _fail(path, "summary describes an empty observation group")
    summary = compute_population_summary(group)
    if item["population"] != summary["counts"] or item["rates"] != summary["rates"]:
        _fail(path, "summary contradicts the rows of its group")
    if item["evidence_sufficiency"] != summary["evidence_sufficiency"]:
        _fail(path, "summary evidence sufficiency contradicts the rows of its group")
    exact_cost = item["exact_success_cost"]
    assert isinstance(exact_cost, dict)
    counts = summary["counts"]
    assert isinstance(counts, dict)
    if exact_cost["exact_successes"] != counts["exact_successes"]:
        _fail(path, "summary exact_successes contradicts the rows of its group")
