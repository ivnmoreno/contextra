"""Unit tests for CSV formula neutralization, Markdown escaping, and static offline HTML."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import pytest

from contextra.jsonio import ReportingError, as_array, as_object
from contextra.report_export import (
    escape_markdown_cell,
    neutralize_csv_text,
    render_comparison_csv_payload,
    render_comparison_html_payload,
    render_comparison_markdown_payload,
    render_projection_csv_payload,
    render_projection_html_payload,
    render_projection_markdown_payload,
)
from contextra.reporting_model import ReportingLimits, loads_bounded_reporting_json


def test_csv_formula_neutralization_and_preserves_signed_numeric_types() -> None:
    for payload in (
        "=CMD|'/C calc'!A0",
        "+SUM(1,2)",
        "-1+1",
        "@SUM(A1)",
        "\t=1+1",
        "\r=1+1",
        "\n=1+1",
        "   =2+2",
        "  \t +1",
        "\x00=evil",
    ):
        neutralized = neutralize_csv_text(payload)
        assert neutralized.startswith("'"), f"Expected prefix for {payload!r}, got {neutralized!r}"

    # Safe text values remain untouched
    assert neutralize_csv_text("normal_token") == "normal_token"
    assert neutralize_csv_text('quoted, "cell"\nline2') == 'quoted, "cell"\nline2'
    assert neutralize_csv_text("") == ""
    assert neutralize_csv_text("café € 東京") == "café € 東京"

    # Typed numeric comparison deltas preserve negative signs and zero without leading quote
    wire_cmp = Path(__file__).parents[1] / "fixtures/reporting/wire-example-comparison.json"
    cmp_doc = loads_bounded_reporting_json(wire_cmp.read_bytes(), stage="comparison")
    csv_text = render_comparison_csv_payload(cmp_doc)
    reader = csv.DictReader(io.StringIO(csv_text))
    rows = list(reader)
    assert reader.fieldnames is not None
    cps_rows = [r for r in rows if r["metric_name"] == "cps"]
    assert len(cps_rows) == 1
    assert cps_rows[0]["delta_value"] == "-0.000014"
    assert not cps_rows[0]["delta_value"].startswith("'")

    # Rank not_applicable row keeps empty delta_value with explicit state and suppression
    mrr_rows = [r for r in rows if r["metric_name"] == "mrr@3"]
    assert mrr_rows[0]["delta_value"] == ""
    assert mrr_rows[0]["delta_state"] == "not_applicable"
    assert "not_applicable_strategy_rank" in mrr_rows[0]["suppression_reasons"]


def test_projection_csv_agrees_with_json_values_and_enforces_byte_limit() -> None:
    wire_proj = Path(__file__).parents[1] / "fixtures/reporting/wire-example-projection.json"
    proj_doc = loads_bounded_reporting_json(wire_proj.read_bytes(), stage="projection")
    csv_text = render_projection_csv_payload(proj_doc)
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) > 0
    tot_rows = [
        r for r in rows if r["record_kind"] == "strategy" and r["metric_name"] == "complete_total"
    ]
    assert len(tot_rows) == 1
    assert tot_rows[0]["value_kind"] == "numeric"
    assert tot_rows[0]["value"] == "0.000268"
    assert tot_rows[0]["unit"] == "USD"
    assert tot_rows[0]["state"] == "known"

    obs_cnt = len(as_array(proj_doc["observations"]))
    obs_status_rows = [
        r for r in rows if r["record_kind"] == "observation" and r["metric_name"] == "status"
    ]
    assert len(obs_status_rows) == obs_cnt

    # Byte limit enforced at render time (including multibyte CSV output)
    tiny_limits = ReportingLimits(max_csv_bytes=len(csv_text.encode("utf-8")) - 1)
    with pytest.raises(ReportingError, match="byte limit"):
        render_projection_csv_payload(proj_doc, limits=tiny_limits)
    exact_limits = ReportingLimits(max_csv_bytes=len(csv_text.encode("utf-8")))
    assert render_projection_csv_payload(proj_doc, limits=exact_limits) == csv_text


def test_markdown_and_static_html_escape_hostile_markup_and_remain_offline() -> None:
    hostile = "<script>alert(1)</script>[click](https://evil.example)|pipe\nnewline"
    escaped_md = escape_markdown_cell(hostile)
    assert "<script>" not in escaped_md
    assert "\n" not in escaped_md
    assert "[click]" not in escaped_md

    wire_proj = Path(__file__).parents[1] / "fixtures/reporting/wire-example-projection.json"
    proj_doc = loads_bounded_reporting_json(wire_proj.read_bytes(), stage="projection")
    # Inject a hostile string inside an existing safe alias slot and rehash for render test
    from contextra.reporting_model import compute_content_sha256

    as_object(proj_doc["aliases"])["run"] = hostile
    proj_doc["content_sha256"] = compute_content_sha256(proj_doc)

    md_text = render_projection_markdown_payload(proj_doc)
    html_text = render_projection_html_payload(proj_doc)

    assert "<script>" not in md_text
    assert "<script>" not in html_text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_text
    assert "<a " not in html_text.replace('<a href="#', "<LOCAL ")
    assert 'src="' not in html_text.lower()
    assert "onmouseover=" not in html_text
    assert "default-src 'none'" in html_text
    assert '<th scope="col">' in html_text
    assert 'aria-hidden="true"' in html_text
    assert "0.000268" in md_text and "0.000268" in html_text

    # Comparison HTML & Markdown also render cleanly offline without script/external resources
    wire_cmp = Path(__file__).parents[1] / "fixtures/reporting/wire-example-comparison.json"
    cmp_doc = loads_bounded_reporting_json(wire_cmp.read_bytes(), stage="comparison")
    cmp_md = render_comparison_markdown_payload(cmp_doc)
    cmp_html = render_comparison_html_payload(cmp_doc)
    assert "-0.000014" in cmp_md and "-0.000014" in cmp_html
    assert "<script" not in cmp_html.lower()
    assert "http://" not in cmp_html and "https://" not in cmp_html

    # Tight Markdown & HTML byte bounds reject cleanly
    with pytest.raises(ReportingError, match="byte limit"):
        render_projection_markdown_payload(
            proj_doc, limits=ReportingLimits(max_markdown_bytes=len(md_text.encode("utf-8")) - 1)
        )
    with pytest.raises(ReportingError, match="byte limit"):
        render_projection_html_payload(
            proj_doc, limits=ReportingLimits(max_html_bytes=len(html_text.encode("utf-8")) - 1)
        )


def test_csv_comparison_and_projection_reject_formulas_in_numeric_slots() -> None:
    from contextra.reporting_model import compute_content_sha256

    wire_cmp = Path(__file__).parents[1] / "fixtures/reporting/wire-example-comparison.json"
    for bad in ("=1+1", "+cmd", "-bad", "@SUM(A1)", "\t=1"):
        cmp_doc = loads_bounded_reporting_json(wire_cmp.read_bytes(), stage="comparison")
        row0 = as_object(as_array(cmp_doc["metric_compatibility"])[0])
        as_object(row0["delta"])["value"] = bad
        cmp_doc["content_sha256"] = compute_content_sha256(cmp_doc)
        with pytest.raises(ReportingError, match="decimal"):
            render_comparison_csv_payload(cmp_doc)
