"""Public Feature 013 statistical analysis API, Markdown rendering, and atomic output.

Provides bounded, offline-only plan parsing, original-source verification, statistical
analysis derivation, integrity checking, Markdown presentation, and atomic artifact writing.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Callable
from pathlib import Path
from typing import Final

from .jsonio import (
    ContextraError,
    Json,
    StatisticsError,
    _check_canonical_reporting_budget,
    _loads_bounded_strict_json,
    _open_directory,
    _read_bounded_bytes,
    as_array,
    as_object,
    canonical,
    loads,
)
from .report_export import escape_markdown_cell
from .statistical_methods import (
    BOOTSTRAP_METHOD,
    HOLM_METHOD,
)
from .statistical_model import (
    ANALYSIS_PLAN_SCHEMA,
    MAX_PLAN_BYTES,
    MAX_STAT_JSON_DEPTH,
    MAX_STAT_OUTPUT_BYTES,
    STATISTICAL_ANALYSIS_SCHEMA,
    ParsedAnalysisPlan,
    build_statistical_analysis_payload,
    parse_analysis_plan,
    validate_statistical_analysis_payload,
)

__all__ = [
    "ANALYSIS_PLAN_SCHEMA",
    "STATISTICAL_ANALYSIS_SCHEMA",
    "AnalysisPlan",
    "StatisticalAnalysis",
    "StatisticsError",
    "derive_analysis",
    "load_analysis",
    "load_analysis_plan",
    "render_analysis_markdown",
    "verify_analysis",
    "write_analysis",
]

_CONSTRUCT_TOKEN: Final[object] = object()


def _read_regular_bounded_file(path: str | Path, *, max_bytes: int, stage: str) -> bytes:
    target = Path(path)
    if not target.name or target.name in (".", ".."):
        raise StatisticsError(f"{stage}: invalid file path")
    parent = target.parent if target.parent != Path("") else Path(".")
    try:
        with _open_directory(parent, stage, StatisticsError) as dir_fd:
            return _read_bounded_bytes(
                target.name, stage, max_bytes, StatisticsError, dir_fd=dir_fd
            )
    except StatisticsError:
        raise
    except (OSError, ValueError):
        raise StatisticsError(f"{stage}: cannot read regular file") from None


def _fmt_float(val: object, *, precision: int = 4) -> str:
    if val is None:
        return "-"
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return f"{float(val):.{precision}f}"
    return str(val)


def _md_cell(val: object) -> str:
    raw = "-" if val is None else str(val)
    if len(raw) > 256:
        raw = raw[:253] + "..."
    try:
        return escape_markdown_cell(raw)
    except ContextraError:
        raise StatisticsError("markdown cell unsafe") from None


class AnalysisPlan:
    """Immutable validated declarative statistical analysis plan."""

    __slots__ = ("_canonical_json", "_parsed", "_semantic_digest")

    def __init__(
        self,
        *,
        _token: object | None = None,
        parsed: ParsedAnalysisPlan,
        canonical_json: str,
    ) -> None:
        if _token is not _CONSTRUCT_TOKEN:
            raise TypeError("use load_analysis_plan() to construct AnalysisPlan")
        self._parsed = parsed
        self._canonical_json = canonical_json
        self._semantic_digest = parsed.semantic_digest

    @property
    def schema(self) -> str:
        """Return schema identifier (`contextra.analysis-plan/1`)."""
        return ANALYSIS_PLAN_SCHEMA

    @property
    def plan_semantic_digest(self) -> str:
        """Return canonical SHA-256 semantic digest of the normalized plan."""
        return self._semantic_digest

    @property
    def _internal(self) -> ParsedAnalysisPlan:
        return self._parsed

    def to_dict(self) -> dict[str, Json]:
        """Return a fresh mutable JSON-compatible dictionary copy of the plan."""
        return dict(as_object(loads(self._canonical_json)))


class StatisticalAnalysis:
    """Immutable validated statistical analysis artifact."""

    __slots__ = ("_canonical_json", "_content_sha256", "_source_binding_tier")

    def __init__(
        self,
        *,
        _token: object | None = None,
        canonical_json: str,
        content_sha256: str,
        source_binding_tier: str,
    ) -> None:
        if _token is not _CONSTRUCT_TOKEN:
            raise TypeError(
                "use derive_analysis(), load_analysis(), or verify_analysis() "
                "to construct StatisticalAnalysis"
            )
        self._canonical_json = canonical_json
        self._content_sha256 = content_sha256
        self._source_binding_tier = source_binding_tier

    @property
    def schema(self) -> str:
        """Return schema identifier (`contextra.statistical-analysis/1`)."""
        return STATISTICAL_ANALYSIS_SCHEMA

    @property
    def content_sha256(self) -> str:
        """Return canonical SHA-256 digest of the analysis payload."""
        return self._content_sha256

    @property
    def source_binding_tier(self) -> str:
        """Return ``verified_original_sources`` or ``schema_digest_only_unverified``."""
        return self._source_binding_tier

    def to_dict(self) -> dict[str, Json]:
        """Return a fresh mutable JSON-compatible dictionary copy of the analysis."""
        return dict(as_object(loads(self._canonical_json)))


def load_analysis_plan(path: str | Path) -> AnalysisPlan:
    """Load and strictly validate a declarative ``contextra.analysis-plan/1`` file."""
    raw_bytes = _read_regular_bounded_file(path, max_bytes=MAX_PLAN_BYTES, stage="plan")
    raw_json = _loads_bounded_strict_json(
        raw_bytes, max_depth=MAX_STAT_JSON_DEPTH, stage="plan", error_cls=StatisticsError
    )
    parsed = parse_analysis_plan(raw_json)
    norm_json = canonical(raw_json)
    return AnalysisPlan(_token=_CONSTRUCT_TOKEN, parsed=parsed, canonical_json=norm_json)


def derive_analysis(plan: AnalysisPlan, *, source_root: str | Path) -> StatisticalAnalysis:
    """Derive a reproducible statistical analysis directly from verified original sources."""
    if not isinstance(plan, AnalysisPlan):
        raise StatisticsError("derive_analysis requires an AnalysisPlan from load_analysis_plan()")
    parsed = plan._internal

    root = Path(source_root)
    if not str(source_root):
        raise StatisticsError("source_root must be a valid directory path")
    # Pin non-symlink directory descriptor upfront
    with _open_directory(root, "source_root", StatisticsError):
        pass

    payload = build_statistical_analysis_payload(parsed, source_root=root)
    validated = validate_statistical_analysis_payload(payload)
    _check_canonical_reporting_budget(
        validated,
        "analysis",
        max_bytes=MAX_STAT_OUTPUT_BYTES,
        max_depth=MAX_STAT_JSON_DEPTH,
        include_lf=True,
        error_cls=StatisticsError,
    )
    canon = canonical(validated)
    return StatisticalAnalysis(
        _token=_CONSTRUCT_TOKEN,
        canonical_json=canon,
        content_sha256=str(validated["content_sha256"]),
        source_binding_tier="verified_original_sources",
    )


def verify_analysis(
    path: str | Path,
    *,
    plan: AnalysisPlan,
    source_root: str | Path,
) -> StatisticalAnalysis:
    """Verify a persisted ``analysis.json`` against its plan and original sources."""
    if not isinstance(plan, AnalysisPlan):
        raise StatisticsError("verify_analysis requires an AnalysisPlan")
    raw_bytes = _read_regular_bounded_file(
        path, max_bytes=MAX_STAT_OUTPUT_BYTES, stage="verify_analysis"
    )
    saved_raw = _loads_bounded_strict_json(
        raw_bytes,
        max_depth=MAX_STAT_JSON_DEPTH,
        stage="verify_analysis",
        error_cls=StatisticsError,
    )
    saved_validated = validate_statistical_analysis_payload(saved_raw)
    if saved_validated["plan_semantic_digest"] != plan.plan_semantic_digest:
        raise StatisticsError(
            "verify_analysis: saved plan_semantic_digest does not match provided plan"
        )
    derived = derive_analysis(plan, source_root=source_root)
    if (
        canonical(saved_validated) != derived._canonical_json
        or saved_validated["content_sha256"] != derived.content_sha256
    ):
        raise StatisticsError(
            "verify_analysis: saved analysis does not match recomputed original-source analysis"
        )
    return derived


def load_analysis(
    path: str | Path,
    *,
    plan: AnalysisPlan | None = None,
    source_root: str | Path | None = None,
) -> StatisticalAnalysis:
    """Load a persisted statistical analysis artifact offline.

    When neither ``plan`` nor ``source_root`` is supplied, validates schema, invariants, and
    ``content_sha256`` only and reports ``source_binding_tier == 'schema_digest_only_unverified'``.
    When both ``plan`` and ``source_root`` are supplied, runs full ``verify_analysis`` replay.
    Supplying only one of ``plan`` or ``source_root`` raises ``StatisticsError``.
    """
    if (plan is None) != (source_root is None):
        raise StatisticsError(
            "load_analysis requires both plan and source_root for replay verification, or neither"
        )
    if plan is not None and source_root is not None:
        return verify_analysis(path, plan=plan, source_root=source_root)

    raw_bytes = _read_regular_bounded_file(
        path, max_bytes=MAX_STAT_OUTPUT_BYTES, stage="load_analysis"
    )
    saved_raw = _loads_bounded_strict_json(
        raw_bytes,
        max_depth=MAX_STAT_JSON_DEPTH,
        stage="load_analysis",
        error_cls=StatisticsError,
    )
    validated = validate_statistical_analysis_payload(saved_raw)
    _check_canonical_reporting_budget(
        validated,
        "load_analysis",
        max_bytes=MAX_STAT_OUTPUT_BYTES,
        max_depth=MAX_STAT_JSON_DEPTH,
        include_lf=True,
        error_cls=StatisticsError,
    )
    canon = canonical(validated)
    return StatisticalAnalysis(
        _token=_CONSTRUCT_TOKEN,
        canonical_json=canon,
        content_sha256=str(validated["content_sha256"]),
        source_binding_tier="schema_digest_only_unverified",
    )


def render_analysis_markdown(analysis: StatisticalAnalysis) -> str:
    """Render an offline Markdown report with context-escaped tables and explicit caveats."""
    if not isinstance(analysis, StatisticalAnalysis):
        raise StatisticsError("render_analysis_markdown requires StatisticalAnalysis")
    doc = analysis.to_dict()
    da = as_object(doc["design_assessment"])
    sb = as_object(doc["source_binding"])
    res = as_object(doc["resampling"])

    lines: list[str] = [
        "# Contextra Statistical Analysis Report",
        "",
        "## Overview",
        "",
        f"- **Schema**: `{_md_cell(doc['schema'])}`",
        f"- **Verification Tier**: `{_md_cell(analysis.source_binding_tier)}`",
        f"- **Content SHA-256**: `{_md_cell(analysis.content_sha256)}`",
        f"- **Plan Semantic Digest**: `{_md_cell(doc['plan_semantic_digest'])}`",
        f"- **Scientific Warrant**: `{_md_cell(da['scientific_warrant'])}`",
        f"- **Target Scope / Sampling / Missingness**: `{_md_cell(da['target_scope'])}` / "
        f"`{_md_cell(da['sampling_declaration'])}` / `{_md_cell(da['missingness_policy'])}`",
        f"- **Admitted Sources**: {sb['source_count']}",
        f"- **Resampling Config**: seed={res['seed']}, confidence={res['confidence']}, "
        f"iterations={res['iterations']}, total_work_units={res['total_work_units']}",
        "",
    ]

    warrant_reasons = as_array(da["warrant_reasons"])
    if warrant_reasons:
        joined = ", ".join(f"`{_md_cell(r)}`" for r in warrant_reasons)
        lines.append(f"- **Warrant Reasons**: {joined}")
        lines.append("")

    # Sources summary
    lines.extend(
        [
            "## Admitted Sources",
            "",
            (
                "| Source Alias | Run Alias | Dataset Kind | Result Schema | Execution Mode "
                "| Review Status | Questions | Content Collision |"
            ),
            "| --- | --- | --- | --- | --- | --- | ---: | --- |",
        ]
    )
    for src_raw in as_array(sb["sources"]):
        src = as_object(src_raw)
        lines.append(
            f"| {_md_cell(src['source_alias'])} | {_md_cell(src['run_alias'])} | "
            f"{_md_cell(src['dataset_kind'])} | {_md_cell(src['result_schema'])} | "
            f"{_md_cell(src['execution_mode'])} | {_md_cell(src['review_status'])} | "
            f"{src['question_count']} | {src['deterministic_content_collision']} |"
        )
    lines.append("")

    # Contrasts
    lines.extend(
        [
            "## Paired Contrasts",
            "",
            (
                "| Contrast | Metric | Population | Unit Policy | Raw Pairs | Clusters "
                "| Matched Mean A | Matched Mean B | Unit Delta (B-A) | Eligible "
                "| Blockers |"
            ),
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for c_raw in as_array(doc["contrasts"]):
        c = as_object(c_raw)
        us = as_object(c["unit_summary"])
        el = as_object(c["eligibility"])
        m_a = as_object(c["matched_arm_a"]).get("mean")
        m_b = as_object(c["matched_arm_b"]).get("mean")
        reasons = ", ".join(str(r) for r in as_array(el["reasons"])) or "-"
        lines.append(
            f"| {_md_cell(c['contrast_alias'])} | {_md_cell(c['metric'])} | "
            f"{_md_cell(c['population'])} | {_md_cell(c['unit_policy'])} | "
            f"{us['raw_pairs']} | {us['independent_units_n']} | "
            f"{_fmt_float(m_a)} | {_fmt_float(m_b)} | "
            f"{_fmt_float(us['unit_weighted_mean_delta'])} | "
            f"{el['overall_inference_eligible']} | {_md_cell(reasons)} |"
        )
    lines.append("")

    cps_rows = [
        as_object(cr)
        for cr in as_array(doc["contrasts"])
        if as_object(cr)["metric"] == "cost_per_success"
    ]
    if cps_rows:
        lines.extend(
            [
                "## Aggregate Cost per Successful Answer Ratios",
                "",
                (
                    "| Contrast | Arm | Status | Ratio | Numerator Cost | Successes "
                    "| Currency | Scope | Reason |"
                ),
                "| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |",
            ]
        )
        for c in cps_rows:
            c_al = _md_cell(c["contrast_alias"])
            for arm_lbl, key in (("Arm A", "marginal_arm_a"), ("Arm B", "marginal_arm_b")):
                ms = as_object(c[key])
                avail_st = "available" if ms.get("available") else "unavailable"
                lines.append(
                    f"| {c_al} | {arm_lbl} | {avail_st} | "
                    f"{_md_cell(ms.get('aggregate_ratio_decimal'))} | "
                    f"{_md_cell(ms.get('numerator_cost_decimal'))} | "
                    f"{ms.get('denominator_successes', 0)} | "
                    f"{_md_cell(ms.get('currency'))} | {_md_cell(ms.get('scope'))} | "
                    f"{_md_cell(ms.get('availability_reason'))} |"
                )
        lines.append("")

    # Detailed Inference Methods per Contrast
    lines.extend(
        [
            "## Inferential Details",
            "",
            (
                "| Contrast | Method | Status | Reason | Estimate / Stat | 95%/Conf CI "
                "| p-value | Exact Rational |"
            ),
            "| --- | --- | --- | --- | ---: | --- | ---: | --- |",
        ]
    )
    for c_raw in as_array(doc["contrasts"]):
        c = as_object(c_raw)
        c_alias = _md_cell(c["contrast_alias"])
        methods = as_object(c["methods"])
        for m_id, m_raw in methods.items():
            if m_id == "descriptive":
                continue
            m = as_object(m_raw)
            ci_str = "-"
            if m_id == BOOTSTRAP_METHOD and m.get("status") == "computed":
                ci_str = f"[{_fmt_float(m.get('ci_low'))}, {_fmt_float(m.get('ci_high'))}]"
            stat_val = (
                m["observed_mean"]
                if "observed_mean" in m
                else m.get("observed_mean_delta", m.get("risk_difference_b_minus_a"))
            )
            p_str = _fmt_float(m.get("p_value"), precision=6)
            rat = m.get("p_value_rational")
            rat_str = "-"
            if isinstance(rat, dict):
                rat_obj = as_object(rat)
                rat_str = f"{rat_obj.get('numerator')}/{rat_obj.get('denominator')}"
            lines.append(
                f"| {c_alias} | {_md_cell(m_id)} | {_md_cell(m.get('status'))} | "
                f"{_md_cell(m.get('reason'))} | {_fmt_float(stat_val)} | "
                f"{_md_cell(ci_str)} | {p_str} | {_md_cell(rat_str)} |"
            )
    lines.append("")

    # Multiplicity Families
    families = as_array(doc["families"])
    if families:
        lines.extend(
            [
                f"## Multiplicity Adjustment ({HOLM_METHOD})",
                "",
                (
                    "| Family | Claim Mode | Alpha | Planned m | Computed | Hypothesis "
                    "| Raw p | Holm Adjusted p | Significant | Status |"
                ),
                "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- | --- |",
            ]
        )
        for f_raw in families:
            f = as_object(f_raw)
            for h_raw in as_array(f["hypotheses"]):
                h = as_object(h_raw)
                lines.append(
                    f"| {_md_cell(f['family_alias'])} | {_md_cell(f['claim_mode'])} | "
                    f"{_fmt_float(f['alpha'], precision=3)} | {f['planned_m']} | "
                    f"{f['computed_m']} | {_md_cell(h['hypothesis_alias'])} | "
                    f"{_fmt_float(h.get('raw_p'), precision=6)} | "
                    f"{_fmt_float(h.get('adjusted_p'), precision=6)} | "
                    f"{h['significant_at_alpha']} | {_md_cell(h.get('status'))} |"
                )
        lines.append("")

    # Break-even
    be_list = as_array(doc["break_even"])
    if be_list:
        lines.extend(
            [
                "## Conditional Cost Break-Even",
                "",
                (
                    "| Pair | Status | Reason | Currency | Fixed A / Fixed B "
                    "| Q_A / Q_B | Relation | Crossing |"
                ),
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for b_raw in be_list:
            b = as_object(b_raw)
            fixed = f"{b.get('s_a_decimal', '-')} / {b.get('s_b_decimal', '-')}"
            per_q = f"{b.get('q_a_decimal', '-')} / {b.get('q_b_decimal', '-')}"
            lines.append(
                f"| {_md_cell(b['pair_alias'])} | {_md_cell(b.get('status'))} | "
                f"{_md_cell(b.get('reason'))} | {_md_cell(b.get('currency'))} | "
                f"{_md_cell(fixed)} | {_md_cell(per_q)} | "
                f"{_md_cell(b.get('relation'))} | {_md_cell(b.get('crossing_decimal'))} |"
            )
        lines.append("")

    # Pareto
    pareto_list = as_array(doc["pareto"])
    if pareto_list:
        lines.extend(
            [
                "## Conditional Point Pareto Frontiers",
                "",
                (
                    "| Pareto ID | Status | Common Support N | Nondominated Frontier "
                    "| Dominated | Excluded | Reason |"
                ),
                "| --- | --- | ---: | --- | --- | --- | --- |",
            ]
        )
        for p_raw in pareto_list:
            p = as_object(p_raw)
            nd = ", ".join(str(x) for x in as_array(p["nondominated_frontier"])) or "-"
            dom = ", ".join(str(x) for x in as_array(p["dominated_arms"])) or "-"
            exc = (
                ", ".join(
                    f"{as_object(e)['arm_alias']}({as_object(e)['reason']})"
                    for e in as_array(p["excluded_arms"])
                )
                or "-"
            )
            lines.append(
                f"| {_md_cell(p['pareto_alias'])} | {_md_cell(p['status'])} | "
                f"{p['common_support_n']} | {_md_cell(nd)} | "
                f"{_md_cell(dom)} | {_md_cell(exc)} | {_md_cell(p.get('reason'))} |"
            )
        lines.append("")

    # Mandatory limitations
    lines.extend(["## Limitations and Scientific Disclaimers", ""])
    for lim_raw in as_array(doc["limitations"]):
        lim = as_object(lim_raw)
        lines.append(f"- **{_md_cell(lim['code'])}**: {_md_cell(lim['text'])}")
    lines.append("")

    rendered = "\n".join(lines)
    if len(rendered.encode("utf-8")) > MAX_STAT_OUTPUT_BYTES:
        raise StatisticsError(f"rendered Markdown exceeds {MAX_STAT_OUTPUT_BYTES} byte limit")
    return rendered


class _AnalysisPublication:
    """Atomic directory publication transaction with ownership-checked pre-commit rollback."""

    def __init__(self, target: Path) -> None:
        self.target = target
        self.dir_fd: int | None = None
        self.dir_dev_ino: tuple[int, int] | None = None
        self.owned: list[tuple[str, int, int]] = []
        self.committed = False

    def __enter__(self) -> _AnalysisPublication:
        try:
            os.mkdir(self.target, 0o755)
        except FileExistsError:
            raise StatisticsError(f"output directory already exists: {self.target}") from None
        except OSError as err:
            raise StatisticsError(f"cannot create output directory: {err}") from None
        try:
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            fd = os.open(self.target, flags)
        except OSError as err:
            try:
                os.rmdir(self.target)
            except OSError:
                pass
            raise StatisticsError(f"unsafe output directory: {err}") from None
        info = os.fstat(fd)
        self.dir_fd = fd
        self.dir_dev_ino = (info.st_dev, info.st_ino)
        return self

    def write_file(self, filename: str, data: bytes) -> None:
        if self.dir_fd is None:
            raise StatisticsError("publication directory not open")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        fd = os.open(filename, flags, 0o644, dir_fd=self.dir_fd)
        try:
            view = memoryview(data)
            written = 0
            while written < len(view):
                written += os.write(fd, view[written:])
            os.fsync(fd)
            info = os.fstat(fd)
            self.owned.append((filename, info.st_dev, info.st_ino))
        finally:
            os.close(fd)

    def commit_link(self, tmp_name: str, final_name: str) -> None:
        if self.dir_fd is None:
            raise StatisticsError("publication directory not open")
        os.link(tmp_name, final_name, src_dir_fd=self.dir_fd, dst_dir_fd=self.dir_fd)
        self._safe_unlink_owned(tmp_name)
        os.fsync(self.dir_fd)
        self.committed = True

    def _safe_unlink_owned(self, name: str) -> None:
        if self.dir_fd is None:
            return
        expected = next(((d, i) for n, d, i in self.owned if n == name), None)
        if expected is None:
            return
        try:
            st = os.stat(name, dir_fd=self.dir_fd, follow_symlinks=False)
            if (st.st_dev, st.st_ino) == expected:
                os.unlink(name, dir_fd=self.dir_fd)
        except OSError:
            pass

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        try:
            if not self.committed and self.dir_fd is not None:
                for name, _, _ in reversed(self.owned):
                    self._safe_unlink_owned(name)
        finally:
            if self.dir_fd is not None:
                try:
                    os.close(self.dir_fd)
                except OSError:
                    pass
                self.dir_fd = None
        if not self.committed and self.dir_dev_ino is not None:
            try:
                st = os.lstat(self.target)
                if stat.S_ISDIR(st.st_mode) and (st.st_dev, st.st_ino) == self.dir_dev_ino:
                    os.rmdir(self.target)
            except OSError:
                pass


def write_analysis(
    analysis: StatisticalAnalysis,
    output_dir: str | Path,
    *,
    _stage_hook: Callable[[str], None] | None = None,
) -> Path:
    """Atomically publish ``analysis.json`` and ``analysis.md`` into a new directory."""
    if not isinstance(analysis, StatisticalAnalysis):
        raise StatisticsError("write_analysis requires a StatisticalAnalysis instance")
    target = Path(output_dir)
    if not str(output_dir):
        raise StatisticsError("output_dir cannot be empty")
    if ".." in target.parts:
        raise StatisticsError("output_dir cannot contain parent traversal ('..')")

    canon_bytes = _check_canonical_reporting_budget(
        analysis.to_dict(),
        "write_analysis",
        max_bytes=MAX_STAT_OUTPUT_BYTES,
        max_depth=MAX_STAT_JSON_DEPTH,
        include_lf=True,
        error_cls=StatisticsError,
    )
    md_bytes = render_analysis_markdown(analysis).encode("utf-8")
    if len(md_bytes) > MAX_STAT_OUTPUT_BYTES:
        raise StatisticsError(f"analysis Markdown exceeds {MAX_STAT_OUTPUT_BYTES} byte limit")

    tmp_name = ".analysis.json.tmp"
    with _AnalysisPublication(target) as pub:
        try:
            pub.write_file("analysis.md", md_bytes)
            if _stage_hook is not None:
                _stage_hook("after_markdown")
            pub.write_file(tmp_name, canon_bytes)
            if _stage_hook is not None:
                _stage_hook("after_temp_json")
            pub.commit_link(tmp_name, "analysis.json")
        except StatisticsError:
            raise
        except OSError as err:
            raise StatisticsError(f"analysis publication failed: {err}") from None

    return target / "analysis.json"
