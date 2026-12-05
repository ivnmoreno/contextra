"""Pure deterministic exporters: spreadsheet-safe CSV, Markdown, and offline static HTML."""

from __future__ import annotations

import csv
import html
import io
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from typing import Final

from .jsonio import Json, ReportingError, _check_utf8_bytes_budget, as_array, as_object, as_string
from .reporting_model import (
    DEFAULT_LIMITS,
    ReportingLimits,
    _require_decimal_str,
    format_exact_decimal,
    format_float_exact_decimal,
)

_FORMULA_TRIGGERS: Final[frozenset[str]] = frozenset({"=", "+", "-", "@"})
_PROJECTION_CSV_HEADERS: Final[tuple[str, ...]] = (
    "record_kind",
    "run_alias",
    "evidence_tier",
    "strategy_id",
    "effective_route",
    "question_alias",
    "metric_family",
    "metric_name",
    "value_kind",
    "value",
    "state",
    "unit",
    "origin",
    "reason_code",
    "denominator",
)
_COMPARISON_CSV_HEADERS: Final[tuple[str, ...]] = (
    "record_kind",
    "comparison_classification",
    "baseline_run",
    "candidate_run",
    "baseline_strategy",
    "candidate_strategy",
    "metric_family",
    "metric_name",
    "baseline_value",
    "baseline_state",
    "candidate_value",
    "candidate_state",
    "delta_value",
    "delta_state",
    "delta_permitted",
    "unit",
    "suppression_reasons",
)
_MD_ESCAPE_CHARS: Final[dict[str, str]] = {
    "\\": "\\\\",
    "|": "\\|",
    "`": "\\`",
    "[": "\\[",
    "]": "\\]",
    "(": "\\(",
    ")": "\\)",
    "<": "&lt;",
    ">": "&gt;",
    "*": "\\*",
    "_": "\\_",
    "#": "\\#",
}
_HTML_STYLE: Final[str] = (
    "body{font-family:system-ui,-apple-system,sans-serif;max-width:1120px;"
    "margin:2rem auto;padding:0 1rem;line-height:1.5;color:#111;background:#fff}"
    "header,main,footer{margin-bottom:2rem}nav ul{display:flex;gap:1rem;"
    "list-style:none;padding:0}table{border-collapse:collapse;width:100%;"
    "margin:1rem 0;font-size:.92rem}th,td{border:1px solid #d0d7de;"
    "padding:.45rem .6rem;text-align:left;vertical-align:top}"
    "thead th{background:#f6f8fa}caption{font-weight:600;text-align:left;margin-bottom:.4rem}"
    ".num{font-variant-numeric:tabular-nums;text-align:right}"
    ".badge{display:inline-block;padding:.1rem .45rem;border:1px solid #8c959f;"
    "border-radius:4px;font-size:.82rem;background:#f6f8fa}"
    "figure{margin:1rem 0;padding:.75rem;border:1px solid #d0d7de;background:#fafbfc}"
    "figcaption{font-size:.88rem;color:#444;margin-bottom:.5rem}"
)


def _check_text_cell(text: str, stage: str, limits: ReportingLimits) -> str:
    if len(text) > limits.max_cell_text_chars:
        raise ReportingError(f"{stage}: cell exceeds character limit")
    try:
        text.encode()
    except UnicodeEncodeError:
        raise ReportingError(f"{stage}: invalid UTF-8 surrogate in cell") from None
    return text


def neutralize_csv_text(text: str, *, limits: ReportingLimits = DEFAULT_LIMITS) -> str:
    """Apply spreadsheet formula mitigation to untrusted text cells cleanly."""
    _check_text_cell(text, "csv", limits)
    if not text:
        return ""
    first = text[0]
    if ord(first) < 32 or first == "\x7f" or unicodedata.category(first) in {"Zl", "Zp"}:
        return "'" + text
    idx = 0
    while idx < len(text) and (text[idx].isspace() or ord(text[idx]) < 32 or ord(text[idx]) == 127):
        idx += 1
    lead = text[idx] if idx < len(text) else ""
    if lead in _FORMULA_TRIGGERS:
        return "'" + text
    return text


def _safe_csv_row(
    cells: Sequence[str],
    numeric_indices: frozenset[int],
    *,
    limits: ReportingLimits,
) -> list[str]:
    out: list[str] = []
    for idx, val in enumerate(cells):
        _check_text_cell(val, "csv", limits)
        if idx in numeric_indices:
            if val != "":
                _require_decimal_str(val, "csv.numeric")
            out.append(val)
        else:
            out.append(neutralize_csv_text(val, limits=limits))
    return out


def _opt_str(value: Json) -> str:
    return "" if value is None else str(value)


def escape_markdown_cell(text: str, *, limits: ReportingLimits = DEFAULT_LIMITS) -> str:
    """Context-escape a cell for single-line safe Markdown tables and headings."""
    _check_text_cell(text, "markdown", limits)
    parts: list[str] = []
    for ch in text:
        cat = unicodedata.category(ch)
        if ord(ch) < 32 or ch == "\x7f" or cat in {"Cc", "Cf", "Zl", "Zp"}:
            parts.append(f"\\u{ord(ch):04x}")
        else:
            parts.append(_MD_ESCAPE_CHARS.get(ch, ch))
    return "".join(parts)


def _html_escape(value: object, *, limits: ReportingLimits = DEFAULT_LIMITS) -> str:
    text = "" if value is None else str(value)
    _check_text_cell(text, "html", limits)
    return html.escape(text, quote=True)


def _write_csv_bytes(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    limits: ReportingLimits,
) -> str:
    if len(rows) > limits.max_rows:
        raise ReportingError("csv: row count exceeds limit")
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    writer.writerow([neutralize_csv_text(h, limits=limits) for h in headers])
    for row in rows:
        writer.writerow(row)
    text = buf.getvalue()
    _check_utf8_bytes_budget(text, "csv", max_bytes=limits.max_csv_bytes, error_cls=ReportingError)
    return text


def _cache_value(value: Json) -> str:
    return format_float_exact_decimal(value) if type(value) is float else _opt_str(value)


def _cache_summary_metrics(cache: dict[str, Json], sid: str, raw: Json) -> dict[str, Json]:
    totals = cache.get("observed_cost_prefix")
    return as_object(raw) | (
        {"observed_cost_prefix": as_object(totals)[sid]} if totals is not None else {}
    )


def _cache_cells(data: dict[str, Json], prefix: str = "") -> Iterable[tuple[str, Json]]:
    for name, value in data.items():
        key = f"{prefix}.{name}" if prefix else name
        if isinstance(value, dict):
            yield from _cache_cells(value, key)
        elif isinstance(value, list):
            for index, raw in enumerate(value, start=1):
                yield from _cache_cells(as_object(raw), f"{key}.{index}")
        else:
            yield key, value


def _cache_summary_lines(cache: Json, *, run: str = "") -> list[str]:
    if cache is None:
        return []
    data = as_object(cache)
    lines = []
    for sid, raw in as_object(data["summaries"]).items():
        summary = as_object(raw)
        hit = as_object(summary["hit_rate"])
        fraction = as_object(summary["cache_read_fraction"])
        activity = as_object(summary["activity"])
        subject = f"{run} {sid}" if run else sid
        lines.append(
            f"{subject} ({data['source']}) — "
            f"{summary['attempted']}/{summary['scheduled']} attempts, "
            f"{hit['hits']}/{hit['known']} observed reads ({hit['unknown']} unknown), "
            f"{activity['write']} write-only, {activity['mixed']} mixed, "
            f"{fraction['read_tokens']}/{fraction['logical_input_tokens']} read tokens "
            f"over {fraction['complete_attempts']} complete partitions."
        )
    if data["observed_cost_prefix"] is not None:
        for sid, raw in as_object(data["observed_cost_prefix"]).items():
            point = as_object(as_array(raw)[-1])
            lines.append(
                f"{run + ' ' if run else ''}{sid} scheduled observation costs through "
                f"N={point['scheduled']}: known {point['known_subtotal']}, "
                f"complete {point['complete_total']}, "
                f"incomplete observations {point['incomplete_observations']}."
            )
    return lines


def _projection_cache_details(proj: Mapping[str, Json]) -> list[str]:
    lines = _cache_summary_lines(proj.get("generation_cache"))
    if not lines:
        return lines
    for raw in as_array(proj["observations"]):
        row = as_object(raw)
        item = as_object(row["cache"])
        usage = as_object(item["usage"])
        counts = ", ".join(
            f"{key} {value if value is not None else 'unknown'}" for key, value in usage.items()
        )
        lines.append(
            f"{row['strategy_id']} {row['question_alias']} — {item['policy']}, "
            f"{item['activity']}, attempt {item['attempt'] or '—'}, {counts}."
        )
    return lines


def _comparison_cache_details(comp: Mapping[str, Json]) -> list[str]:
    lines = []
    for raw in as_array(comp.get("cache_pairs", [])):
        pair = as_object(raw)
        lines.append(
            f"{pair['baseline_run']} {pair['baseline_strategy']} / "
            f"{pair['candidate_run']} {pair['candidate_strategy']} — {pair['qualification']}; "
            f"control {pair['control_cache_status']}; "
            f"treatment telemetry complete {pair['treatment_telemetry_complete']}."
        )
    for raw in as_array(comp["runs"]):
        run = as_object(raw)
        lines.extend(
            _cache_summary_lines(run.get("generation_cache"), run=as_string(run["run_alias"]))
        )
    return lines


def render_projection_csv_payload(
    proj: Mapping[str, Json],
    *,
    limits: ReportingLimits = DEFAULT_LIMITS,
) -> str:
    """Render validated ``contextra.reporting_projection/1`` to formula-safe typed CSV."""
    aliases = as_object(proj["aliases"])
    run_alias = as_string(aliases["run"])
    tier = as_string(proj["evidence_tier"])
    rows_out: list[list[str]] = []

    def _add(
        kind: str,
        strat: str,
        route: str,
        q_alias: str,
        family: str,
        m_name: str,
        val_kind: str,
        val: str,
        state: str,
        unit: str,
        origin: str,
        reason: str,
        denom: str,
    ) -> None:
        raw_cells = [
            kind,
            run_alias,
            tier,
            strat,
            route,
            q_alias,
            family,
            m_name,
            val_kind,
            val,
            state,
            unit,
            origin,
            reason,
            denom,
        ]
        num_cols = frozenset({9, 14}) if val_kind == "numeric" else frozenset({14})
        rows_out.append(_safe_csv_row(raw_cells, num_cols, limits=limits))

    def _emit_m(
        kind: str,
        strat: str,
        route: str,
        q_alias: str,
        family: str,
        m_name: str,
        node: Mapping[str, Json],
        *,
        val_key: str = "value",
    ) -> None:
        val_raw = node.get(val_key)
        val_s = "" if val_raw is None else str(val_raw)
        denom = _opt_str(node.get("denominator"))
        _add(
            kind,
            strat,
            route,
            q_alias,
            family,
            m_name,
            "numeric" if val_s else "text",
            val_s,
            as_string(node["state"]),
            _opt_str(node.get("unit")),
            _opt_str(node.get("origin")),
            _opt_str(node.get("reason_code")),
            denom,
        )

    for raw_s in as_array(proj["strategies"]):
        so = as_object(raw_s)
        strat = as_string(so["strategy_id"])
        route = _opt_str(so["effective_route"])
        pop = as_object(so["population"])
        conf_str = str(pop["configured"])
        for cnt_k in (
            "configured",
            "completed",
            "failed",
            "incompatible",
            "skipped",
            "interrupted",
            "successful",
        ):
            _add(
                "strategy",
                strat,
                route,
                "",
                "execution_status",
                f"{cnt_k}_count",
                "numeric",
                str(pop[cnt_k]),
                "known",
                "observations",
                "calculated",
                "",
                conf_str,
            )
        qual = as_object(so["quality"])
        for q_name in (
            "configured_success_rate",
            "answerable_correct_rate",
            "strict_component_match_rate",
            "mean_component_coverage",
            "evidence_coverage_mean",
        ):
            _emit_m(
                "strategy",
                strat,
                route,
                "",
                "answer_evidence_quality",
                q_name,
                as_object(qual[q_name]),
            )
        ret = as_object(so["retrieval"])
        for r_name in ("document_coverage_mean", "passage_coverage_mean"):
            _emit_m(
                "strategy",
                strat,
                route,
                "",
                "retrieval_coverage_rank",
                r_name,
                as_object(ret[r_name]),
            )
        for cut in as_array(ret["ranking_by_cutoff"]):
            co = as_object(cut)
            kv = str(co["k"])
            for rm in ("mean_recall", "mean_precision_fixed_k", "mrr"):
                lbl = "mean_precision" if rm == "mean_precision_fixed_k" else rm
                _emit_m(
                    "strategy",
                    strat,
                    route,
                    "",
                    "retrieval_coverage_rank",
                    f"{lbl}@{kv}",
                    as_object(co[rm]),
                )
        for tk_name, tk_node in as_object(so["tokens"]).items():
            _emit_m("strategy", strat, route, "", "token_usage", tk_name, as_object(tk_node))
        for lat_name, lat_node in as_object(so["latency"]).items():
            _emit_m(
                "strategy",
                strat,
                route,
                "",
                "latency",
                f"{lat_name}_mean",
                as_object(lat_node),
                val_key="mean",
            )
        econ = as_object(so["economics"])
        for ek in ("complete_total", "known_subtotal"):
            _emit_m("strategy", strat, route, "", "complete_modeled_cost", ek, as_object(econ[ek]))
        cps_obj = as_object(econ["cps"])
        _emit_m(
            "strategy",
            strat,
            route,
            "",
            "cost_per_success",
            "cps",
            {**cps_obj, "denominator": cps_obj.get("denominator_successes")},
        )
        _emit_m(
            "strategy",
            strat,
            route,
            "",
            "complete_modeled_cost",
            "unallocated_shared_prep",
            as_object(econ["unallocated_shared_prep"]),
        )
        prep_node = as_object(so["preparation"])
        _emit_m(
            "strategy",
            strat,
            route,
            "",
            "latency",
            "preparation_ms",
            as_object(prep_node["preparation_ms"]),
        )
        _add(
            "strategy",
            strat,
            route,
            "",
            "execution_status",
            "preparation_status",
            "text",
            as_string(prep_node["status"]),
            "known",
            "",
            as_string(prep_node["effective_scope"]),
            _opt_str(prep_node["reason_code"]),
            "",
        )
        for cat_k, cat_raw in sorted(as_object(econ["by_category"]).items()):
            cat_o = as_object(cat_raw)
            cat_val = (
                cat_o["complete_total"] if cat_o["state"] == "known" else cat_o["known_subtotal"]
            )
            cat_val_s = "" if cat_val is None else str(cat_val)
            _add(
                "strategy",
                strat,
                route,
                "",
                "complete_modeled_cost",
                f"by_category_{cat_k}",
                "numeric" if cat_val_s else "text",
                cat_val_s,
                as_string(cat_o["state"]),
                _opt_str(cat_o["currency"]),
                _opt_str(cat_o["zero_origin"]) or "modeled_economics_v1",
                _opt_str(cat_o["reason_code"]),
                str(cat_o["entry_count"]),
            )
        lo_node = as_object(econ["ledger_ownership"])
        _add(
            "strategy",
            strat,
            route,
            "",
            "complete_modeled_cost",
            "ledger_ownership_entries",
            "numeric",
            str(lo_node["entry_count"]),
            "known",
            "observations",
            ",".join(as_string(s) for s in as_array(lo_node["scopes"])) or "none",
            "owns_fixed_and_prep" if lo_node["owns_fixed_and_prep"] else "route_view_variable_only",
            "",
        )

    prov_obj = as_object(proj["provenance"])
    ps_raw = prov_obj.get("pricing_scope")
    if isinstance(ps_raw, Mapping):
        ps_obj = as_object(ps_raw)
        for p_name, p_val in (
            ("basis_kind", as_string(ps_obj["basis_kind"])),
            (
                "excluded_triggers",
                ",".join(as_string(t) for t in as_array(ps_obj["excluded_triggers"])) or "none",
            ),
            (
                "unused_bindings",
                ",".join(as_string(u) for u in as_array(ps_obj["unused_bindings"])) or "none",
            ),
            (
                "modeled_assumptions",
                ",".join(as_string(a) for a in as_array(ps_obj["modeled_assumptions"])) or "none",
            ),
        ):
            _add(
                "pricing_scope",
                "",
                "",
                "",
                "complete_modeled_cost",
                p_name,
                "text",
                p_val,
                "known",
                "",
                "pricing-v1",
                "",
                "",
            )
        for r_cat, r_raw in sorted(as_object(ps_obj["token_rates"]).items()):
            ro = as_object(r_raw)
            r_val = "" if ro["rate"] is None else str(ro["rate"])
            _add(
                "pricing_scope",
                "",
                "",
                "",
                "complete_modeled_cost",
                f"token_rate_{r_cat}",
                "numeric" if r_val else "text",
                r_val,
                as_string(ro["state"]),
                as_string(ro["unit"]),
                as_string(ps_obj["basis_kind"]),
                _opt_str(ro["reason_code"]),
                "",
            )
    wl_prep = as_object(as_object(proj["workload"])["preparation_scope"])
    dp_prep = as_object(wl_prep["dense_embedding"])
    hp_prep = as_object(wl_prep["hybrid"])
    _add(
        "workload",
        "",
        "",
        "",
        "execution_status",
        "dense_embedding_preparation_status",
        "text",
        as_string(dp_prep["status"]),
        as_string(dp_prep["state"]),
        "",
        "recorded",
        _opt_str(dp_prep["reason_code"]),
        "",
    )
    _add(
        "workload",
        "",
        "",
        "",
        "execution_status",
        "hybrid_preparation_status",
        "text",
        as_string(hp_prep["status"]),
        as_string(hp_prep["state"]),
        "",
        "recorded",
        _opt_str(hp_prep["reason_code"]),
        "",
    )

    eval_method = as_string(as_object(proj["provenance"])["evaluation_method"])
    for raw_obs in as_array(proj["observations"]):
        obs = as_object(raw_obs)
        strat = as_string(obs["strategy_id"])
        route = _opt_str(obs["effective_route"])
        qa = as_string(obs["question_alias"])
        _add(
            "observation",
            strat,
            route,
            qa,
            "execution_status",
            "status",
            "text",
            as_string(obs["status"]),
            "known",
            "",
            "recorded",
            _opt_str(obs["reason_code"]),
            "",
        )
        _add(
            "observation",
            strat,
            route,
            qa,
            "answer_evidence_quality",
            "outcome",
            "text",
            as_string(obs["outcome"]),
            "known",
            "",
            eval_method,
            "",
            "",
        )
        _emit_m(
            "observation",
            strat,
            route,
            qa,
            "complete_modeled_cost",
            "observation_cost",
            as_object(obs["cost"]),
            val_key="amount",
        )

    if "generation_cache" in proj:
        cache = as_object(proj["generation_cache"])
        for sid, summary in as_object(cache["summaries"]).items():
            for name, value in _cache_cells(_cache_summary_metrics(cache, sid, summary)):
                _add(
                    "strategy",
                    sid,
                    "",
                    "",
                    "generation_cache",
                    name,
                    "numeric" if type(value) in (int, float) else "text",
                    _cache_value(value),
                    "unavailable" if value is None else "known",
                    "",
                    as_string(cache["source"]),
                    "",
                    "",
                )
        for raw in as_array(proj["observations"]):
            obs = as_object(raw)
            evidence = as_object(obs["cache"])
            for name, value in _cache_cells(evidence):
                _add(
                    "observation",
                    as_string(obs["strategy_id"]),
                    _opt_str(obs["effective_route"]),
                    as_string(obs["question_alias"]),
                    "generation_cache",
                    name,
                    "numeric" if type(value) in (int, float) else "text",
                    _cache_value(value),
                    "unavailable" if value is None else "known",
                    "",
                    as_string(evidence["source"]),
                    "",
                    "",
                )

    return _write_csv_bytes(_PROJECTION_CSV_HEADERS, rows_out, limits=limits)


def render_comparison_csv_payload(
    comp: Mapping[str, Json],
    *,
    limits: ReportingLimits = DEFAULT_LIMITS,
) -> str:
    """Render validated ``contextra.comparison/1`` to spreadsheet-safe typed CSV."""
    cls = as_string(comp["classification"])
    rows_out: list[list[str]] = []
    for raw in as_array(comp["metric_compatibility"]):
        co = as_object(raw)
        vals = [as_object(v) for v in as_array(co["values"])]
        bv, bs = _opt_str(vals[0].get("value")), as_string(vals[0]["state"])
        cv, cs = _opt_str(vals[1].get("value")), as_string(vals[1]["state"])
        delta = as_object(co["delta"])
        dv, ds = _opt_str(delta.get("value")), as_string(delta["state"])
        supp = ";".join(as_string(s) for s in as_array(co["suppression_reasons"]))
        cells = [
            "metric_comparison",
            cls,
            as_string(co["baseline_run"]),
            as_string(co["candidate_run"]),
            as_string(co["baseline_strategy"]),
            as_string(co["candidate_strategy"]),
            as_string(co["family"]),
            as_string(co["metric"]),
            bv,
            bs,
            cv,
            cs,
            dv,
            ds,
            "true" if co["delta_permitted"] is True else "false",
            _opt_str(delta.get("unit")),
            supp,
        ]
        num_cols = {idx for idx, txt in ((8, bv), (10, cv), (12, dv)) if txt}
        rows_out.append(_safe_csv_row(cells, frozenset(num_cols), limits=limits))
    for raw in as_array(comp.get("cache_pairs", [])):
        pair = as_object(raw)
        cells = [
            "generation_cache",
            cls,
            as_string(pair["baseline_run"]),
            as_string(pair["candidate_run"]),
            as_string(pair["baseline_strategy"]),
            as_string(pair["candidate_strategy"]),
            "generation_cache",
            "control_cache_status",
            as_string(pair["control_cache_status"]),
            as_string(pair["qualification"]),
            "",
            "",
            "",
            "",
            "false",
            "",
            "",
        ]
        rows_out.append(_safe_csv_row(cells, frozenset(), limits=limits))
    for raw in as_array(comp["runs"]):
        run = as_object(raw)
        if run.get("generation_cache") is None:
            continue
        cache = as_object(run["generation_cache"])
        for sid, summary in as_object(cache["summaries"]).items():
            for name, value in _cache_cells(_cache_summary_metrics(cache, sid, summary)):
                cells = [
                    "generation_cache",
                    cls,
                    as_string(run["run_alias"]),
                    "",
                    sid,
                    "",
                    "generation_cache",
                    name,
                    _cache_value(value),
                    "unavailable" if value is None else "known",
                    "",
                    "",
                    "",
                    "",
                    "false",
                    "",
                    as_string(cache["source"]),
                ]
                rows_out.append(
                    _safe_csv_row(
                        cells,
                        frozenset({8}) if type(value) in (int, float) else frozenset(),
                        limits=limits,
                    )
                )
    return _write_csv_bytes(_COMPARISON_CSV_HEADERS, rows_out, limits=limits)


def _fmt_measure_display(node: Mapping[str, Json], val_key: str = "value") -> str:
    st = as_string(node["state"])
    val = node.get(val_key)
    unit = f" {node['unit']}" if node.get("unit") else ""
    if st == "known" and val is not None:
        return f"{val}{unit}"
    reason = f" ({node['reason_code']})" if node.get("reason_code") else ""
    if st == "partial" and val is not None:
        return f"partial={val}{unit}{reason}"
    return f"{st}{reason}"


def render_projection_markdown_payload(
    proj: Mapping[str, Json],
    *,
    limits: ReportingLimits = DEFAULT_LIMITS,
) -> str:
    """Render validated ``contextra.reporting_projection/1`` to safe Markdown."""
    aliases = as_object(proj["aliases"])
    prov = as_object(proj["provenance"])
    wl = as_object(proj["workload"])
    src_b = as_object(as_object(proj["hashes"])["source_bytes"])

    def esc(val: object) -> str:
        return escape_markdown_cell(str(val), limits=limits)

    lines: list[str] = [
        f"# Contextra Reporting Projection ({esc(aliases['run'])})",
        "",
        "## Provenance and Evidence Tier",
        "",
        f"- **Schema**: `{esc(proj['schema'])}` (`{esc(proj['projection_method'])}`)",
        f"- **Content SHA-256**: `{esc(proj['content_sha256'])}`",
        f"- **Evidence tier**: `{esc(proj['evidence_tier'])}`",
        f"- **Result schema**: `{esc(prov['result_schema'])}`",
        f"- **Source SHA-256**: `{esc(src_b['result_sha256'])}`",
        f"- **Run alias**: `{esc(aliases['run'])}` | **Dataset**: `{esc(aliases['dataset'])}`",
        f"- **Dataset kind**: `{esc(prov['dataset_kind'])}`",
        f"- **Evaluator**: `{esc(prov['evaluation_method'])}` (`{esc(prov['evaluation_source'])}`)",
        f"- **Provider kind**: `{esc(prov['provider_kind'])}` (`{esc(prov['execution_mode'])}`)",
        *(
            [
                f"- **Embedding**: kind=`{esc(prov['embedding_kind'])}`, "
                f"mode=`{esc(prov['embedding_mode'])}`, "
                f"simulated=`{prov['embedding_simulated']}`"
            ]
            if "embedding_mode" in prov
            else []
        ),
        f"- **Model alias**: `{esc(aliases['generation_model'])}`",
        f"- **Run status**: `{esc(wl['run_status'])}`",
        f"- **Configured questions**: `{wl['configured_question_count']}`",
    ]
    ps_md_raw = prov.get("pricing_scope")
    if isinstance(ps_md_raw, Mapping):
        ps_md = as_object(ps_md_raw)
        excl_t = ", ".join(as_string(t) for t in as_array(ps_md["excluded_triggers"])) or "none"
        excl_c = ", ".join(as_string(c) for c in as_array(ps_md["excluded_categories"])) or "none"
        un_b = ", ".join(as_string(u) for u in as_array(ps_md["unused_bindings"])) or "none"
        assumps = ", ".join(as_string(a) for a in as_array(ps_md["modeled_assumptions"])) or "none"
        basis_disp = esc(ps_md["basis_kind"])
        curr_disp = esc(ps_md["currency"] or "none")
        lines += [
            f"- **Pricing basis**: `{basis_disp}` (`{curr_disp}`)",
            f"- **Excluded categories**: `{esc(excl_c)}` | **Excluded triggers**: `{esc(excl_t)}`",
            f"- **Unused pricing bindings**: `{esc(un_b)}`",
            f"- **Modeled assumptions**: `{esc(assumps)}`",
        ]
    wl_prep_md = as_object(wl["preparation_scope"])
    dp_md = as_object(wl_prep_md["dense_embedding"])
    hp_md = as_object(wl_prep_md["hybrid"])
    lines += [
        (
            f"- **Preparation scope**: `dense={esc(dp_md['status'])}`, "
            f"`hybrid={esc(hp_md['status'])}`, "
            f"`shared_prep_never_double_counted={wl_prep_md['shared_prep_never_double_counted']}`"
        ),
        "",
        "## Strategy Summary",
        "",
        (
            "| Strategy | Route | Completed / Configured | Successful | Success Rate | "
            "Strict Match | Retrieval MRR | Complete Total | CPS |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for raw_s in as_array(proj["strategies"]):
        so = as_object(raw_s)
        pop = as_object(so["population"])
        qual = as_object(so["quality"])
        ret = as_object(so["retrieval"])
        econ = as_object(so["economics"])
        mrr_str = str(ret["ranking_state"])
        if as_array(ret["ranking_by_cutoff"]):
            fc = as_object(as_array(ret["ranking_by_cutoff"])[0])
            mrr_str = f"@{fc['k']}: {_fmt_measure_display(as_object(fc['mrr']))}"
        elif ret.get("reason_code"):
            mrr_str = f"{ret['ranking_state']} ({ret['reason_code']})"
        row_cells = [
            esc(so["strategy_id"]),
            esc(so["effective_route"] or "whole"),
            f"{pop['completed']} / {pop['configured']}",
            str(pop["successful"]),
            esc(_fmt_measure_display(as_object(qual["configured_success_rate"]))),
            esc(_fmt_measure_display(as_object(qual["strict_component_match_rate"]))),
            esc(mrr_str),
            esc(_fmt_measure_display(as_object(econ["complete_total"]))),
            esc(_fmt_measure_display(as_object(econ["cps"]))),
        ]
        lines.append("| " + " | ".join(row_cells) + " |")

    lines += [
        "",
        "## Per-Observation Outcomes",
        "",
        "| Question | Strategy | Route | Status | Outcome | Span Coverage | Cost | Reason |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for raw_o in as_array(proj["observations"]):
        obs = as_object(raw_o)
        span = as_object(as_object(obs["retrieval"])["span_coverage"])
        cost_n = as_object(obs["cost"])
        cells = [
            esc(obs["question_alias"]),
            esc(obs["strategy_id"]),
            esc(obs["effective_route"] or "default"),
            esc(obs["status"]),
            esc(obs["outcome"]),
            esc(_fmt_measure_display(span)),
            esc(_fmt_measure_display(cost_n, "amount")),
            esc(obs.get("reason_code") or ""),
        ]
        lines.append("| " + " | ".join(cells) + " |")

    econ_cat_rows: list[str] = []
    for raw_s in as_array(proj["strategies"]):
        so = as_object(raw_s)
        econ = as_object(so["economics"])
        lo = as_object(econ["ledger_ownership"])
        by_cat = as_object(econ["by_category"])
        for cat_k, cat_raw in sorted(by_cat.items()):
            co = as_object(cat_raw)
            tot_disp = co["complete_total"] if co["state"] == "known" else co["known_subtotal"]
            econ_cat_rows.append(
                "| "
                + " | ".join(
                    [
                        esc(so["strategy_id"]),
                        esc(so["effective_route"] or "whole"),
                        esc(cat_k),
                        esc(co["state"]),
                        esc(tot_disp if tot_disp is not None else ""),
                        esc(co["zero_origin"] or co["reason_code"] or ""),
                        esc(", ".join(as_string(x) for x in as_array(lo["scopes"])) or "none"),
                        esc(
                            ", ".join(as_string(x) for x in as_array(lo["provenance_kinds"]))
                            or "none"
                        ),
                    ]
                )
                + " |"
            )
    if econ_cat_rows:
        lines += [
            "",
            "## Economics Category Breakdown and Ownership",
            "",
            (
                "| Strategy | Route | Category | State | Amount | Origin / Reason | "
                "Ledger Scopes | Provenance Kinds |"
            ),
            "|---|---|---|---|---|---|---|---|",
            *econ_cat_rows,
        ]

    cache_details = _projection_cache_details(proj)
    if cache_details:
        lines += [
            "",
            "## Generation prefix cache",
            "",
            *[f"- {esc(line)}" for line in cache_details],
        ]
    lines += ["", "## Limitations", ""]
    for lim in as_array(proj["limitations"]):
        lo = as_object(lim)
        lines.append(f"- `{esc(lo['code'])}`: {esc(lo['text'])}")

    text = "\n".join(lines) + "\n"
    _check_utf8_bytes_budget(
        text, "markdown", max_bytes=limits.max_markdown_bytes, error_cls=ReportingError
    )
    return text


def render_comparison_markdown_payload(
    comp: Mapping[str, Json],
    *,
    limits: ReportingLimits = DEFAULT_LIMITS,
) -> str:
    """Render validated ``contextra.comparison/1`` to safe self-contained Markdown."""

    def esc(val: object) -> str:
        return escape_markdown_cell(str(val), limits=limits)

    pop = as_object(comp["population_alignment"])
    diffs = ", ".join(esc(d) for d in as_array(comp["declared_treatment_differences"])) or "none"
    set_ok = pop["exact_question_set_match"]
    ord_ok = pop["exact_question_order_match"]
    lines: list[str] = [
        "# Contextra Comparison Report",
        "",
        "## Comparison Provenance and Eligibility",
        "",
        f"- **Schema**: `{esc(comp['schema'])}` (`{esc(comp['schema_method'])}`)",
        f"- **Content SHA-256**: `{esc(comp['content_sha256'])}`",
        f"- **Classification**: `{esc(comp['classification'])}`",
        f"- **Declared treatment differences**: {diffs}",
        (
            f"- **Paired questions**: `{pop['paired_question_count']}` "
            f"(exact set: `{set_ok}`, exact order: `{ord_ok}`)"
        ),
        "- **Statistical inference**: Not supported (`statistical_inference_supported: false`)",
        "",
        "## Compared Runs",
        "",
        "| Run Alias | Evidence Tier | Evaluator | Model | Execution Mode | Runtime Known |",
        "|---|---|---|---|---|---|",
    ]
    for r_raw in as_array(comp["runs"]):
        ro = as_object(r_raw)
        lines.append(
            "| "
            + " | ".join(
                [
                    esc(ro["run_alias"]),
                    esc(ro["evidence_tier"]),
                    esc(ro["evaluation_method"]),
                    esc(ro["generation_model_alias"]),
                    esc(ro["execution_mode"]),
                    str(ro["runtime_conditions_known"]).lower(),
                ]
            )
            + " |"
        )
    lines += [
        "",
        "## Metric-by-Metric Compatibility and Deltas",
        "",
        (
            "| Family | Metric | Pair | Class | Baseline | Candidate | "
            "Delta | Permitted | Suppressions |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for raw_c in as_array(comp["metric_compatibility"]):
        co = as_object(raw_c)
        vals = [as_object(v) for v in as_array(co["values"])]
        pair_lbl = (
            f"{co['baseline_run']}/{co['baseline_strategy']} vs "
            f"{co['candidate_run']}/{co['candidate_strategy']}"
        )
        supp = ", ".join(as_string(s) for s in as_array(co["suppression_reasons"])) or "none"
        cells = [
            esc(co["family"]),
            esc(co["metric"]),
            esc(pair_lbl),
            esc(co["classification"]),
            esc(_fmt_measure_display(vals[0])),
            esc(_fmt_measure_display(vals[1])),
            esc(_fmt_measure_display(as_object(co["delta"]))),
            "yes" if co["delta_permitted"] is True else "no",
            esc(supp),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    cache_details = _comparison_cache_details(comp)
    if cache_details:
        lines += [
            "",
            "## Generation prefix cache",
            "",
            *[f"- {esc(line)}" for line in cache_details],
        ]
    lines += ["", "## Limitations", ""]
    for lim in as_array(comp["limitations"]):
        lo = as_object(lim)
        lines.append(f"- `{esc(lo['code'])}`: {esc(lo['text'])}")
    text = "\n".join(lines) + "\n"
    _check_utf8_bytes_budget(
        text, "markdown", max_bytes=limits.max_markdown_bytes, error_cls=ReportingError
    )
    return text


def _svg_bar_chart(
    title: str,
    bars: Sequence[tuple[str, float]],
    *,
    limits: ReportingLimits,
) -> str:
    """Render static inline SVG bar chart marked aria-hidden (paired with table)."""
    h_step = 32
    height = max(60, 24 + h_step * len(bars))
    width = 560
    svg_rows = [
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        'role="presentation" aria-hidden="true">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#fafbfc"/>',
    ]
    for idx, (label, ratio) in enumerate(bars):
        clamped = max(0.0, min(1.0, ratio))
        bar_w = int(round(clamped * 300))
        y = 14 + idx * h_step
        safe_lbl = _html_escape(label, limits=limits)
        svg_rows.append(f'<text x="8" y="{y + 15}" font-size="12" fill="#111">{safe_lbl}</text>')
        svg_rows.append(
            f'<rect x="210" y="{y + 2}" width="{bar_w}" height="16" fill="#0969da" rx="2"/>'
        )
        pct = format_exact_decimal(str(round(clamped * 100, 2)))
        svg_rows.append(
            f'<text x="{216 + bar_w}" y="{y + 15}" font-size="11" fill="#333">{pct}%</text>'
        )
    svg_rows.append("</svg>")
    cap = _html_escape(title, limits=limits)
    return (
        "<figure>"
        f"<figcaption>{cap} (visual summary; exact values in tables below)</figcaption>"
        f"{''.join(svg_rows)}</figure>"
    )


def _html_document(title: str, body_html: str, *, limits: ReportingLimits) -> str:
    esc_title = _html_escape(title, limits=limits)
    doc = (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n'
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        '<meta http-equiv="Content-Security-Policy" '
        "content=\"default-src 'none'; style-src 'unsafe-inline';\">\n"
        f"<title>{esc_title}</title>\n"
        f"<style>{_HTML_STYLE}</style>\n"
        "</head>\n<body>\n"
        f"{body_html}\n"
        "</body>\n</html>\n"
    )
    _check_utf8_bytes_budget(doc, "html", max_bytes=limits.max_html_bytes, error_cls=ReportingError)
    return doc


def render_projection_html_payload(
    proj: Mapping[str, Json],
    *,
    limits: ReportingLimits = DEFAULT_LIMITS,
) -> str:
    """Render static offline accessible HTML5 report from validated projection."""

    def esc(val: object) -> str:
        return _html_escape(val, limits=limits)

    aliases = as_object(proj["aliases"])
    prov = as_object(proj["provenance"])
    wl = as_object(proj["workload"])
    src_b = as_object(as_object(proj["hashes"])["source_bytes"])

    bars: list[tuple[str, float]] = []
    strat_rows_html: list[str] = []
    for raw_s in as_array(proj["strategies"]):
        so = as_object(raw_s)
        pop = as_object(so["population"])
        qual = as_object(so["quality"])
        ret = as_object(so["retrieval"])
        econ = as_object(so["economics"])
        label = str(so["strategy_id"]) + (
            f" ({so['effective_route']})" if so["effective_route"] else ""
        )
        rate = as_object(qual["configured_success_rate"])
        if rate["state"] == "known" and isinstance(rate["value"], str):
            bars.append((label, float(rate["value"])))
        mrr_text = str(ret["ranking_state"])
        if as_array(ret["ranking_by_cutoff"]):
            fc = as_object(as_array(ret["ranking_by_cutoff"])[0])
            mrr_text = f"@{fc['k']}: {_fmt_measure_display(as_object(fc['mrr']))}"
        elif ret.get("reason_code"):
            mrr_text = f"{ret['ranking_state']} ({ret['reason_code']})"
        strict_disp = esc(_fmt_measure_display(as_object(qual["strict_component_match_rate"])))
        tot_disp = esc(_fmt_measure_display(as_object(econ["complete_total"])))
        cps_disp = esc(_fmt_measure_display(as_object(econ["cps"])))
        strat_rows_html.append(
            "<tr>"
            f'<th scope="row">{esc(label)}</th>'
            f'<td class="num">{pop["completed"]} / {pop["configured"]}</td>'
            f'<td class="num">{pop["successful"]}</td>'
            f'<td class="num">{esc(_fmt_measure_display(rate))}</td>'
            f'<td class="num">{strict_disp}</td>'
            f"<td>{esc(mrr_text)}</td>"
            f'<td class="num">{tot_disp}</td>'
            f'<td class="num">{cps_disp}</td>'
            "</tr>"
        )

    obs_rows_html: list[str] = []
    for raw_o in as_array(proj["observations"]):
        obs = as_object(raw_o)
        span = as_object(as_object(obs["retrieval"])["span_coverage"])
        cost_n = as_object(obs["cost"])
        obs_rows_html.append(
            "<tr>"
            f'<th scope="row">{esc(obs["question_alias"])}</th>'
            f"<td>{esc(obs['strategy_id'])}</td>"
            f"<td>{esc(obs['effective_route'] or 'default')}</td>"
            f"<td>{esc(obs['status'])}</td>"
            f"<td>{esc(obs['outcome'])}</td>"
            f'<td class="num">{esc(_fmt_measure_display(span))}</td>'
            f'<td class="num">{esc(_fmt_measure_display(cost_n, "amount"))}</td>'
            f"<td>{esc(obs.get('reason_code') or '')}</td>"
            "</tr>"
        )

    lim_items = "".join(
        f"<li><strong>{esc(lo['code'])}</strong>: {esc(lo['text'])}</li>"
        for lim in as_array(proj["limitations"])
        for lo in [as_object(lim)]
    )
    chart_html = (
        _svg_bar_chart("Configured Success Rate by Strategy", bars, limits=limits) if bars else ""
    )
    ds_txt = f"{esc(aliases['dataset'])} ({esc(prov['dataset_kind'])})"
    ev_txt = f"{esc(prov['evaluation_method'])} ({esc(prov['evaluation_source'])})"
    pm_txt = (
        f"{esc(prov['provider_kind'])} / {esc(aliases['generation_model'])} "
        f"({esc(prov['execution_mode'])})"
    )
    body = (
        f"<header><h1>Contextra Report: {esc(aliases['run'])}</h1>"
        f'<p><span class="badge">{esc(proj["evidence_tier"])}</span> '
        f"Schema: <code>{esc(proj['schema'])}</code> | "
        f"Content SHA-256: <code>{esc(proj['content_sha256'])}</code></p>"
        '<nav aria-label="Report sections"><ul>'
        '<li><a href="#summary">Summary</a></li>'
        '<li><a href="#strategies">Strategies</a></li>'
        '<li><a href="#observations">Observations</a></li>'
        '<li><a href="#limitations">Limitations</a></li>'
        "</ul></nav></header>"
        "<main>"
        '<section id="summary"><h2>Provenance</h2><table>'
        "<caption>Run and verification metadata (read-only portable export)</caption>"
        "<tbody>"
        f'<tr><th scope="row">Dataset Alias</th><td>{ds_txt}</td></tr>'
        f'<tr><th scope="row">Source Result SHA-256</th>'
        f"<td><code>{esc(src_b['result_sha256'])}</code></td></tr>"
        f'<tr><th scope="row">Evaluation Method</th><td>{ev_txt}</td></tr>'
        f'<tr><th scope="row">Provider / Model Alias</th><td>{pm_txt}</td></tr>'
        + (
            f'<tr><th scope="row">Embedding Mode</th>'
            f"<td><code>{esc(prov['embedding_kind'])}</code> / "
            f"<code>{esc(prov['embedding_mode'])}</code> "
            f"(simulated={prov['embedding_simulated']})</td></tr>"
            if "embedding_mode" in prov
            else ""
        )
        + f'<tr><th scope="row">Run Status / Questions</th>'
        f"<td>{esc(wl['run_status'])} / {wl['configured_question_count']} configured</td></tr>"
        + (
            (
                lambda ps_h: (
                    '<tr><th scope="row">Pricing Basis / Triggers</th>'
                    f"<td><code>{esc(ps_h['basis_kind'])}</code> / excluded triggers: <code>"
                    f"{esc(', '.join(map(str, as_array(ps_h['excluded_triggers']))) or 'none')}"
                    "</code> / unused bindings: <code>"
                    f"{esc(', '.join(map(str, as_array(ps_h['unused_bindings']))) or 'none')}"
                    "</code></td></tr>"
                )
            )(as_object(prov["pricing_scope"]))
            if isinstance(prov.get("pricing_scope"), Mapping)
            else ""
        )
        + "</tbody></table></section>"
        f'<section id="strategies"><h2>Strategy Metrics</h2>{chart_html}'
        "<table><caption>Per-strategy populations, quality, rank, and economics</caption>"
        '<thead><tr><th scope="col">Strategy / Route</th>'
        '<th scope="col">Completed / Configured</th>'
        '<th scope="col">Successful</th><th scope="col">Configured Success Rate</th>'
        '<th scope="col">Strict Match Rate</th><th scope="col">Retrieval MRR</th>'
        '<th scope="col">Complete Total</th><th scope="col">CPS</th></tr></thead>'
        f"<tbody>{''.join(strat_rows_html)}</tbody></table></section>"
        '<section id="observations"><h2>Observations</h2>'
        "<table><caption>All configured observations in canonical source order</caption>"
        '<thead><tr><th scope="col">Question</th><th scope="col">Strategy</th>'
        '<th scope="col">Route</th><th scope="col">Status</th><th scope="col">Outcome</th>'
        '<th scope="col">Span Coverage</th><th scope="col">Cost</th>'
        '<th scope="col">Reason</th></tr></thead>'
        f"<tbody>{''.join(obs_rows_html)}</tbody></table></section>"
        + (
            '<section id="economics"><h2>Economics Category Breakdown and Ownership</h2>'
            "<table><caption>Category breakdown, triggers, and ledger ownership</caption>"
            '<thead><tr><th scope="col">Strategy</th><th scope="col">Route</th>'
            '<th scope="col">Category</th><th scope="col">State</th>'
            '<th scope="col">Amount</th><th scope="col">Origin / Reason</th>'
            '<th scope="col">Ledger Scopes</th><th scope="col">Provenance</th></tr></thead>'
            "<tbody>"
            + "".join(
                (
                    f"<tr><td>{esc(so['strategy_id'])}</td>"
                    f"<td>{esc(so['effective_route'] or 'whole')}</td>"
                    f"<td>{esc(cat_k)}</td><td>{esc(co['state'])}</td>"
                    f'<td class="num">{esc(cat_amt)}</td>'
                    f"<td>{esc(co['zero_origin'] or co['reason_code'] or '')}</td>"
                    f"<td>{esc(lo_scopes)}</td>"
                    f"<td>{esc(lo_pks)}</td></tr>"
                )
                for raw_s in as_array(proj["strategies"])
                for so in [as_object(raw_s)]
                for econ in [as_object(so["economics"])]
                for lo in [as_object(econ["ledger_ownership"])]
                for lo_scopes in [", ".join(as_string(s) for s in as_array(lo["scopes"])) or "none"]
                for lo_pks in [
                    ", ".join(as_string(p) for p in as_array(lo["provenance_kinds"])) or "none"
                ]
                for cat_k, cat_raw in sorted(as_object(econ["by_category"]).items())
                for co in [as_object(cat_raw)]
                for cat_amt in [
                    (co["complete_total"] if co["state"] == "known" else co["known_subtotal"]) or ""
                ]
            )
            + "</tbody></table></section>"
            if any(
                as_object(as_object(raw_s)["economics"])["by_category"]
                for raw_s in as_array(proj["strategies"])
            )
            else ""
        )
        + f'<section id="limitations"><h2>Limitations and Disclosures</h2><ul>{lim_items}</ul>'
        "</section></main>"
        "<footer><p>Static offline Contextra portable export. "
        "Verify consistency with <code>contextra verify</code>.</p></footer>"
    )
    cache_details = _projection_cache_details(proj)
    if cache_details:
        items = "".join(f"<li>{esc(line)}</li>" for line in cache_details)
        body = body.replace(
            '<section id="limitations">',
            f"<section><h2>Generation prefix cache</h2><ul>{items}</ul></section>"
            '<section id="limitations">',
            1,
        )
    return _html_document(f"Contextra Report {aliases['run']}", body, limits=limits)


def render_comparison_html_payload(
    comp: Mapping[str, Json],
    *,
    limits: ReportingLimits = DEFAULT_LIMITS,
) -> str:
    """Render static offline accessible HTML5 comparison report."""

    def esc(val: object) -> str:
        return _html_escape(val, limits=limits)

    pop = as_object(comp["population_alignment"])
    diffs = ", ".join(esc(d) for d in as_array(comp["declared_treatment_differences"])) or "none"

    run_rows = []
    for r_raw in as_array(comp["runs"]):
        ro = as_object(r_raw)
        run_rows.append(
            "<tr>"
            f'<th scope="row">{esc(ro["run_alias"])}</th>'
            f"<td>{esc(ro['evidence_tier'])}</td>"
            f"<td>{esc(ro['evaluation_method'])}</td>"
            f"<td>{esc(ro['generation_model_alias'])}</td>"
            f"<td>{esc(ro['execution_mode'])}</td>"
            f"<td>{esc(str(ro['runtime_conditions_known']).lower())}</td>"
            "</tr>"
        )

    cmp_rows = []
    bars: list[tuple[str, float]] = []
    for c_raw in as_array(comp["metric_compatibility"]):
        co = as_object(c_raw)
        vals = [as_object(v) for v in as_array(co["values"])]
        if co["metric"] == "configured_success_rate":
            for v in vals:
                if v["state"] == "known" and isinstance(v["value"], str):
                    bars.append((f"{v['run_alias']}/{co['baseline_strategy']}", float(v["value"])))
        supp = ", ".join(as_string(s) for s in as_array(co["suppression_reasons"])) or "none"
        pair_txt = (
            f"{esc(co['baseline_run'])}/{esc(co['baseline_strategy'])} vs "
            f"{esc(co['candidate_run'])}/{esc(co['candidate_strategy'])}"
        )
        cmp_rows.append(
            "<tr>"
            f'<th scope="row">{esc(co["family"])}</th>'
            f"<td>{esc(co['metric'])}</td>"
            f"<td>{pair_txt}</td>"
            f"<td>{esc(co['classification'])}</td>"
            f'<td class="num">{esc(_fmt_measure_display(vals[0]))}</td>'
            f'<td class="num">{esc(_fmt_measure_display(vals[1]))}</td>'
            f'<td class="num">{esc(_fmt_measure_display(as_object(co["delta"])))}</td>'
            f"<td>{'yes' if co['delta_permitted'] is True else 'no'}</td>"
            f"<td>{esc(supp)}</td>"
            "</tr>"
        )

    lim_items = "".join(
        f"<li><strong>{esc(lo['code'])}</strong>: {esc(lo['text'])}</li>"
        for lim in as_array(comp["limitations"])
        for lo in [as_object(lim)]
    )
    chart_html = (
        _svg_bar_chart("Configured Success Rate Comparison", bars[:8], limits=limits)
        if bars
        else ""
    )
    set_ok, ord_ok = pop["exact_question_set_match"], pop["exact_question_order_match"]
    body = (
        "<header><h1>Contextra Comparison Report</h1>"
        f'<p><span class="badge">{esc(comp["classification"])}</span> '
        f"Schema: <code>{esc(comp['schema'])}</code> | "
        f"Content SHA-256: <code>{esc(comp['content_sha256'])}</code></p>"
        '<nav aria-label="Report sections"><ul>'
        '<li><a href="#summary">Runs</a></li>'
        '<li><a href="#metrics">Compatibility Matrix</a></li>'
        '<li><a href="#limitations">Limitations</a></li>'
        "</ul></nav></header>"
        "<main>"
        '<section id="summary"><h2>Run Alignment</h2>'
        f"<p>Declared treatment differences: <strong>{diffs}</strong> | "
        f"Paired questions: <strong>{pop['paired_question_count']}</strong> "
        f"(set match: {set_ok}, order match: {ord_ok})</p>"
        "<table><caption>Compared runs and verification tiers</caption>"
        '<thead><tr><th scope="col">Run</th><th scope="col">Evidence Tier</th>'
        '<th scope="col">Evaluator</th><th scope="col">Model Alias</th>'
        '<th scope="col">Execution Mode</th><th scope="col">Runtime Known</th></tr></thead>'
        f"<tbody>{''.join(run_rows)}</tbody></table></section>"
        f'<section id="metrics"><h2>Compatibility and Metric Deltas</h2>{chart_html}'
        "<table><caption>Per-metric compatibility, deltas, and suppressions</caption>"
        '<thead><tr><th scope="col">Family</th><th scope="col">Metric</th><th scope="col">Pair</th>'
        '<th scope="col">Class</th><th scope="col">Baseline</th><th scope="col">Candidate</th>'
        '<th scope="col">Delta</th><th scope="col">Permitted</th>'
        '<th scope="col">Suppressions</th></tr></thead>'
        f"<tbody>{''.join(cmp_rows)}</tbody></table></section>"
        f'<section id="limitations"><h2>Limitations and Disclosures</h2><ul>{lim_items}</ul>'
        "</section></main>"
        "<footer><p>Static offline Contextra portable comparison export.</p></footer>"
    )
    cache_details = _comparison_cache_details(comp)
    if cache_details:
        items = "".join(f"<li>{esc(line)}</li>" for line in cache_details)
        body = body.replace(
            '<section id="limitations">',
            f"<section><h2>Generation prefix cache</h2><ul>{items}</ul></section>"
            '<section id="limitations">',
            1,
        )
    return _html_document("Contextra Comparison Report", body, limits=limits)
