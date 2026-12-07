"""Frozen M9 retrieval suite specification, study derivation, verification, and reporting."""

from __future__ import annotations

import hashlib
import os
import stat
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .accounting import ESTIMATOR, missing, sum_embedding_measurements
from .code_report import derive_code_report, load_builtin_code_profile, verify_code_report
from .code_workload import CODE_DATASETS, CODE_SYSTEM_PROMPT, REF007_SCENARIO
from .config import DEFAULT_INSTRUCTIONS, ExperimentConfig
from .dataset import (
    Dataset,
    _read_bounded_builtin_dataset,
    _read_bounded_dataset,
)
from .expanded_metrics import sufficiency_for_segments, summarize_sufficiency
from .generators import GeneratedWorkload, generate_scenario_dataset
from .jsonio import (
    ContextraError,
    Json,
    ReportingError,
    _check_canonical_reporting_budget,
    _loads_bounded_strict_json,
    _open_directory,
    _read_bounded_bytes,
    as_array,
    as_number,
    as_object,
    as_string,
    canonical,
    fingerprint,
    loads,
)
from .reference_profile import (
    ReferenceProfile,
    _bounded_reference_profile_bytes,
    load_builtin_reference_profile,
)
from .replay import _evaluate_replay
from .replay_source import _read_replay_with_data
from .report import terminal_label
from .reporting_model import DEFAULT_LIMITS
from .retrieval_treatments import (
    MAX_V5_ARTIFACT_BYTES,
    MAX_V5_STUDY_OBSERVATIONS,
    MAX_V5_STUDY_RUNS,
    RESULT_V5_SCHEMA,
)
from .scenarios import ScenarioDefinition, get_scenario, instantiate_scenario

RETRIEVAL_STUDY_SCHEMA = "contextra.retrieval-study/1"
RETRIEVAL_SUITE_ID = "retrieval"
RETRIEVAL_SUITE_VERSION = "1.0.0"

_STUDY_LIMITATIONS = (
    "Offline extractive-v1 and hash-bow-v1 fixtures verify software mechanics, determinism, "
    "and source-coordinate bounds; they do not measure semantic embedding quality or live LLM "
    "performance.",
    "REF-007 code snapshots and code profiles carry provisional review status pending qualified "
    "independent human scientific review; offline extractive-v1 usually emits invalid_format on "
    "JSON code prompts.",
    "Generated N1 and N2 splits share prose templates and are synthetic controlled populations, "
    "not independent external corpora; Python r1 and r2 are related revisions, not IID samples.",
    "Equal k does not imply equal context token budgets across different chunk sizes or overlaps.",
    "Candidate and selected-plan sufficiency measure pre-delivery retrieval/selection coverage and "
    "do not claim generation delivery or answer causality.",
    "No statistical significance tests, confidence intervals, or universal optimal retrieval "
    "claims are computed in M9 (deferred to M10).",
)


@dataclass(frozen=True, slots=True)
class WorkloadSpec:
    workload_id: str
    scenario_id: str
    source_kind: str
    source_spec: str
    seed: int | None
    split: str
    dimensions: Mapping[str, Json]
    instructions: str
    is_code: bool


@dataclass(frozen=True, slots=True)
class CellSpec:
    cell_id: str
    schema_version: int
    strategies: tuple[str, ...]
    segmentation: str | None
    chunk_size: int | None
    chunk_overlap: int | None
    lexical_analyzer: str | None
    candidate_depth: int | None
    top_k: int
    reranker: str | None
    embedding_kind: str | None
    contrast: str
    code_only: bool = False


WORKLOAD_SPECS: tuple[WorkloadSpec, ...] = (
    WorkloadSpec(
        workload_id="N1",
        scenario_id="ref-002-semantic-search",
        source_kind="generator",
        source_spec="ref-002-semantic-search",
        seed=12002,
        split="evaluation",
        dimensions={"document_count": 16, "unanswerable_count": 4, "corpus_size_band": "small"},
        instructions=DEFAULT_INSTRUCTIONS,
        is_code=False,
    ),
    WorkloadSpec(
        workload_id="N2",
        scenario_id="ref-005-multi-doc-evidence",
        source_kind="generator",
        source_spec="ref-005-multi-doc-evidence",
        seed=12003,
        split="evaluation",
        dimensions={
            "document_count": 8,
            "question_count": 6,
            "evidence_docs_per_question": 2,
            "include_alternative_route": True,
        },
        instructions=DEFAULT_INSTRUCTIONS,
        is_code=False,
    ),
    WorkloadSpec(
        workload_id="C1",
        scenario_id=REF007_SCENARIO,
        source_kind="builtin",
        source_spec="ref007-python-r1-v1",
        seed=None,
        split="evaluation",
        dimensions={},
        instructions=CODE_SYSTEM_PROMPT,
        is_code=True,
    ),
    WorkloadSpec(
        workload_id="C2",
        scenario_id=REF007_SCENARIO,
        source_kind="builtin",
        source_spec="ref007-python-r2-v1",
        seed=None,
        split="evaluation",
        dimensions={},
        instructions=CODE_SYSTEM_PROMPT,
        is_code=True,
    ),
    WorkloadSpec(
        workload_id="C3",
        scenario_id=REF007_SCENARIO,
        source_kind="builtin",
        source_spec="ref007-typescript-r1-v1",
        seed=None,
        split="evaluation",
        dimensions={},
        instructions=CODE_SYSTEM_PROMPT,
        is_code=True,
    ),
)

CELL_SPECS: tuple[CellSpec, ...] = (
    CellSpec(
        "FC",
        1,
        ("full_context",),
        None,
        None,
        None,
        None,
        None,
        3,
        None,
        None,
        "Complete authorized corpus control",
    ),
    CellSpec(
        "L3",
        2,
        ("lexical_rag",),
        "paragraph-v1",
        None,
        None,
        "lexical-v1",
        12,
        3,
        "none",
        None,
        "Baseline",
    ),
    CellSpec(
        "L1",
        2,
        ("lexical_rag",),
        "paragraph-v1",
        None,
        None,
        "lexical-v1",
        12,
        1,
        "none",
        None,
        "Top-k vs L3",
    ),
    CellSpec(
        "L6",
        2,
        ("lexical_rag",),
        "paragraph-v1",
        None,
        None,
        "lexical-v1",
        12,
        6,
        "none",
        None,
        "Top-k vs L3",
    ),
    CellSpec(
        "W32",
        2,
        ("lexical_rag",),
        "whitespace-window-v1",
        32,
        0,
        "lexical-v1",
        12,
        3,
        "none",
        None,
        "Segmentation vs L3",
    ),
    CellSpec(
        "W64",
        2,
        ("lexical_rag",),
        "whitespace-window-v1",
        64,
        0,
        "lexical-v1",
        12,
        3,
        "none",
        None,
        "Size vs W32",
    ),
    CellSpec(
        "WO8",
        2,
        ("lexical_rag",),
        "whitespace-window-v1",
        32,
        8,
        "lexical-v1",
        12,
        3,
        "none",
        None,
        "Overlap vs W32",
    ),
    CellSpec(
        "D3",
        2,
        ("dense_rag",),
        "paragraph-v1",
        None,
        None,
        None,
        12,
        3,
        "none",
        "offline",
        "Ranker vs L3",
    ),
    CellSpec(
        "DW32",
        2,
        ("dense_rag",),
        "whitespace-window-v1",
        32,
        0,
        None,
        12,
        3,
        "none",
        "offline",
        "Segmentation vs D3; ranker vs W32",
    ),
    CellSpec(
        "F3",
        2,
        ("fusion_rag",),
        "paragraph-v1",
        None,
        None,
        "lexical-v1",
        12,
        3,
        "none",
        "offline",
        "Fusion vs L3 and D3",
    ),
    CellSpec(
        "FR3",
        2,
        ("fusion_rag",),
        "paragraph-v1",
        None,
        None,
        "lexical-v1",
        12,
        3,
        "exact-token-coverage-v1",
        "offline",
        "Rerank vs F3 on same candidate definition",
    ),
    CellSpec(
        "I3",
        2,
        ("lexical_rag",),
        "paragraph-v1",
        None,
        None,
        "identifier-v1",
        12,
        3,
        "none",
        None,
        "Code-only analyzer vs L3",
        code_only=True,
    ),
)

WORKLOADS_BY_ID = {w.workload_id: w for w in WORKLOAD_SPECS}
CELLS_BY_ID = {c.cell_id: c for c in CELL_SPECS}


def expected_retrieval_matrix() -> tuple[tuple[str, WorkloadSpec, CellSpec], ...]:
    """Return the exact 58-run deterministic matrix order."""
    entries: list[tuple[str, WorkloadSpec, CellSpec]] = []
    for workload in WORKLOAD_SPECS:
        for cell in CELL_SPECS:
            if cell.code_only and not workload.is_code:
                continue
            entries.append((f"{workload.workload_id}-{cell.cell_id}", workload, cell))
    return tuple(entries)


@dataclass(frozen=True, slots=True, init=False)
class RetrievalStudySummary:
    """Immutable, source-verified M9 retrieval study summary (``contextra.retrieval-study/1``)."""

    _snapshot: str

    def __init__(self) -> None:
        raise TypeError("use derive_retrieval_study or load_retrieval_study")

    @property
    def schema(self) -> str:
        return as_string(self.to_dict()["schema"])

    @property
    def content_sha256(self) -> str:
        return as_string(self.to_dict()["content_sha256"])

    def to_dict(self) -> dict[str, Json]:
        return as_object(loads(self._snapshot))


def _read_suite_rel_file(
    suite_dir: Path, rel_path: str, stage: str, *, max_bytes: int = MAX_V5_ARTIFACT_BYTES
) -> bytes:
    rel = Path(rel_path)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise ReportingError(f"{stage}: unsafe relative path {rel_path!r}")
    parent_rel = rel.parent
    with _open_directory(suite_dir, stage, ReportingError) as root_fd:
        if parent_rel.parts:
            with _open_directory(parent_rel, stage, ReportingError, dir_fd=root_fd) as sub_fd:
                return _read_bounded_bytes(
                    rel.name, stage, max_bytes, ReportingError, dir_fd=sub_fd
                )
        return _read_bounded_bytes(rel.name, stage, max_bytes, ReportingError, dir_fd=root_fd)


def _lstat_suite_rel(suite_dir: Path, rel_path: str, stage: str) -> os.stat_result | None:
    rel = Path(rel_path)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise ReportingError(f"{stage}: unsafe relative path {rel_path!r}")
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    with _open_directory(suite_dir, stage, ReportingError) as root_fd:
        cur_fd = os.dup(root_fd)
        try:
            for part in rel.parts[:-1]:
                try:
                    info = os.stat(part, dir_fd=cur_fd, follow_symlinks=False)
                except FileNotFoundError:
                    return None
                except OSError:
                    raise ReportingError(f"{stage}: unsafe directory {rel_path!r}") from None
                if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
                    raise ReportingError(f"{stage}: unsafe or symlinked directory {rel_path!r}")
                try:
                    next_fd = os.open(part, dir_flags, dir_fd=cur_fd)
                except OSError:
                    raise ReportingError(f"{stage}: cannot open directory {rel_path!r}") from None
                os.close(cur_fd)
                cur_fd = next_fd
            try:
                leaf_info = os.stat(rel.name, dir_fd=cur_fd, follow_symlinks=False)
            except FileNotFoundError:
                return None
            except OSError:
                raise ReportingError(f"{stage}: unsafe artifact path {rel_path!r}") from None
            if stat.S_ISLNK(leaf_info.st_mode):
                raise ReportingError(f"{stage}: symlink not permitted at {rel_path!r}")
            return leaf_info
        finally:
            os.close(cur_fd)


def _inspect_entry_runs(suite_dir: Path, eid: str, stage: str) -> list[str]:
    if _lstat_suite_rel(suite_dir, eid, stage) is None:
        return []
    if _lstat_suite_rel(suite_dir, f"{eid}/result.json", stage) is not None:
        raise ReportingError(f"{stage}: unexpected root result.json in {eid!r}")
    runs_stat = _lstat_suite_rel(suite_dir, f"{eid}/runs", stage)
    if runs_stat is None:
        return []
    if not stat.S_ISDIR(runs_stat.st_mode):
        raise ReportingError(f"{stage}: expected directory at {eid}/runs")
    found: list[str] = []
    with _open_directory(suite_dir, stage, ReportingError) as root_fd:
        with _open_directory(Path(eid) / "runs", stage, ReportingError, dir_fd=root_fd) as runs_fd:
            for child in sorted(os.listdir(runs_fd)):
                if child in (".", ".."):
                    continue
                try:
                    c_info = os.stat(child, dir_fd=runs_fd, follow_symlinks=False)
                except OSError:
                    raise ReportingError(f"{stage}: unsafe entry under {eid}/runs") from None
                if stat.S_ISLNK(c_info.st_mode) or not stat.S_ISDIR(c_info.st_mode):
                    raise ReportingError(f"{stage}: unexpected entry {child!r} under {eid}/runs")
                if (
                    _lstat_suite_rel(suite_dir, f"{eid}/runs/{child}/result.json", stage)
                    is not None
                ):
                    found.append(child)
    return found


_CORE_GENERATED_DATASET_FILES = frozenset(
    {
        "manifest.json",
        "documents.jsonl",
        "questions.jsonl",
        "annotations.jsonl",
        "reference_profile.json",
        "scenario_instance.json",
    }
)
_ALL_GENERATED_DATASET_FILES = _CORE_GENERATED_DATASET_FILES | {"config.toml"}


def _expected_generated_file_bytes(gen_wl: GeneratedWorkload) -> dict[str, bytes]:
    ds = gen_wl.dataset
    return {
        "manifest.json": (canonical(ds.manifest.to_dict()) + "\n").encode("utf-8"),
        "documents.jsonl": ("\n".join(canonical(d.to_dict()) for d in ds.corpus) + "\n").encode(
            "utf-8"
        ),
        "questions.jsonl": (
            "\n".join(canonical({"id": q.id, "text": q.text}) for q in ds.questions) + "\n"
        ).encode("utf-8"),
        "annotations.jsonl": (
            "\n".join(canonical(a.to_dict()) for a in ds.annotations) + "\n"
        ).encode("utf-8"),
        "reference_profile.json": (gen_wl.reference_profile._snapshot + "\n").encode("utf-8"),
        "scenario_instance.json": (canonical(gen_wl.scenario_instance.to_dict()) + "\n").encode(
            "utf-8"
        ),
    }


def _verify_cell_generated_dataset(
    root: Path,
    eid: str,
    gen_wl: GeneratedWorkload,
    *,
    allow_missing: bool,
    allow_partial: bool,
) -> None:
    ds_stat = _lstat_suite_rel(root, f"{eid}/dataset", "retrieval study")
    if ds_stat is None:
        if not allow_missing:
            raise ReportingError(f"retrieval study: missing workload dataset directory for {eid!r}")
        return
    if not stat.S_ISDIR(ds_stat.st_mode):
        raise ReportingError(f"retrieval study: expected directory at {eid}/dataset")

    present_files: set[str] = set()
    with _open_directory(root, "retrieval study", ReportingError) as root_fd:
        with _open_directory(
            Path(eid) / "dataset", "retrieval study", ReportingError, dir_fd=root_fd
        ) as ds_fd:
            for name in sorted(os.listdir(ds_fd)):
                if name in (".", ".."):
                    continue
                if name not in _ALL_GENERATED_DATASET_FILES:
                    raise ReportingError(
                        f"retrieval study: unexpected dataset artifact {name!r} in {eid!r}"
                    )
                try:
                    info = os.stat(name, dir_fd=ds_fd, follow_symlinks=False)
                except OSError:
                    raise ReportingError(
                        f"retrieval study: unsafe dataset artifact {name!r} in {eid!r}"
                    ) from None
                if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
                    raise ReportingError(
                        f"retrieval study: symlink or non-regular artifact {name!r} in {eid!r}"
                    )
                present_files.add(name)

    core_complete = _CORE_GENERATED_DATASET_FILES.issubset(present_files)
    if allow_partial:
        # An interrupted write can leave every expected filename present while
        # the final file is truncated. Check content, not just file presence.
        expected_bytes = _expected_generated_file_bytes(gen_wl)
        for name in sorted(present_files & _CORE_GENERATED_DATASET_FILES):
            raw = _read_suite_rel_file(root, f"{eid}/dataset/{name}", "retrieval study")
            if not expected_bytes[name].startswith(raw):
                raise ReportingError(
                    f"retrieval study: partial dataset file {name!r} mismatches "
                    f"expected workload in {eid!r}"
                )
            core_complete = core_complete and raw == expected_bytes[name]
        if not core_complete:
            return
    elif not core_complete:
        raise ReportingError(f"retrieval study: incomplete workload dataset directory for {eid!r}")

    cell_ds_dir = root / eid / "dataset"
    try:
        prof_bytes = _read_suite_rel_file(
            root, f"{eid}/dataset/reference_profile.json", "retrieval study"
        )
        inst_bytes = _read_suite_rel_file(
            root, f"{eid}/dataset/scenario_instance.json", "retrieval study"
        )
        cell_ds = _read_bounded_dataset(cell_ds_dir, allow_directory_symlinks=False)
        cell_prof = _bounded_reference_profile_bytes(prof_bytes, dataset=cell_ds)
        cell_inst = as_object(
            _loads_bounded_strict_json(
                inst_bytes, "retrieval study", max_bytes=MAX_V5_ARTIFACT_BYTES
            )
        )
    except ReportingError:
        raise
    except (
        ContextraError,
        ValueError,
        TypeError,
        RecursionError,
        OverflowError,
    ) as err:
        raise ReportingError(
            f"retrieval study: invalid workload dataset/profile in {eid!r}: {err}"
        ) from None
    if (
        cell_ds.fingerprint != gen_wl.dataset.fingerprint
        or cell_prof.fingerprint != gen_wl.reference_profile.fingerprint
        or canonical(cell_inst) != canonical(gen_wl.scenario_instance.to_dict())
    ):
        raise ReportingError(
            f"retrieval study: workload dataset/profile/instance mismatch in {eid!r}"
        )


def _unavailable_eval_fields(
    *,
    is_v5: bool,
    is_code: bool,
    q_total: int,
    q_ans: int,
    reason_txt: str,
) -> dict[str, Json]:
    unavail_rate: dict[str, Json] = {
        "state": "unavailable",
        "reason": reason_txt,
        "population": q_total,
    }
    return {
        "answer_rates": {
            "state": "unavailable",
            "reason": reason_txt,
            "population": q_total,
        },
        "code_exact": (
            {"state": "unavailable", "reason": reason_txt, "population": q_total}
            if is_code
            else None
        ),
        "ranking": {
            "state": "unavailable",
            "reason": reason_txt,
            "population": q_ans,
        },
        "candidate_sufficiency": (
            {
                "sufficiency_rate": unavail_rate,
                "best_route_group_coverage_mean": unavail_rate,
            }
            if is_v5
            else {
                "sufficiency_rate": {"state": "not_applicable", "reason": "full_context"},
                "best_route_group_coverage_mean": {
                    "state": "not_applicable",
                    "reason": "full_context",
                },
            }
        ),
        "selected_plan_sufficiency": (
            {
                "sufficiency_rate": unavail_rate,
                "best_route_group_coverage_mean": unavail_rate,
            }
            if is_v5
            else {
                "sufficiency_rate": {"state": "not_applicable", "reason": "full_context"},
                "best_route_group_coverage_mean": {
                    "state": "not_applicable",
                    "reason": "full_context",
                },
            }
        ),
        "delivered_sufficiency": {
            "sufficiency_rate": unavail_rate,
            "best_route_group_coverage_mean": unavail_rate,
        },
    }


def _compact_suf_summary(rows: list[dict[str, Json]], key: str) -> dict[str, Json]:
    mapped = [
        {"status": row["status"], "outcome": row["outcome"], "sufficiency": row[key]}
        for row in rows
    ]
    summary = summarize_sufficiency(mapped)
    return {
        "sufficiency_rate": summary["sufficiency_rate"],
        "best_route_group_coverage_mean": summary["best_route_group_coverage_mean"],
    }


def _exact_int(value: object, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ReportingError(f"retrieval study: {label} must be non-negative int")
    return value


def _expected_cell_config(
    workload: WorkloadSpec, cell: CellSpec, *, dataset_source: str
) -> ExperimentConfig:
    raw: dict[str, Json] = {
        "schema_version": cell.schema_version,
        "dataset": (
            {"builtin": workload.source_spec}
            if workload.source_kind == "builtin"
            else {"path": dataset_source}
        ),
        "strategies": {"enabled": list[Json](cell.strategies)},
        "rag": {"top_k": cell.top_k},
        "prompt": {"instructions": workload.instructions},
        "generation": {"temperature": 0.0, "max_output_tokens": 256, "seed": 0},
        "budget": {"context_window_tokens": 8192},
        "provider": {"kind": "offline"},
    }
    if cell.schema_version == 2:
        retrieval_tbl: dict[str, Json] = {
            "segmentation": cell.segmentation,
            "candidate_depth": cell.candidate_depth,
            "reranker": cell.reranker,
        }
        if cell.chunk_size is not None:
            retrieval_tbl["chunk_size"] = cell.chunk_size
        if cell.chunk_overlap is not None:
            retrieval_tbl["chunk_overlap"] = cell.chunk_overlap
        if cell.lexical_analyzer is not None:
            retrieval_tbl["lexical_analyzer"] = cell.lexical_analyzer
        raw["retrieval"] = retrieval_tbl
    if cell.embedding_kind is not None:
        raw["embedding"] = {"kind": cell.embedding_kind}
    return ExperimentConfig.from_dict(raw)


def _expected_budget_view(config: ExperimentConfig) -> dict[str, Json]:
    eff = config.effective_config()
    budget_view: dict[str, Json] = {
        "context_window_tokens": as_object(eff["budget"])["context_window_tokens"],
        "max_output_tokens": as_object(eff["generation"])["max_output_tokens"],
        "top_k": as_object(eff["rag"])["top_k"],
    }
    if config.schema_version == 2:
        budget_view["schema_version"] = 2
        budget_view["retrieval"] = eff["retrieval"]
    return budget_view


def _completeness_tag(measured_n: int, population: int) -> str:
    if population > 0 and measured_n == population:
        return "complete"
    if measured_n > 0:
        return "partial"
    return "unavailable"


def _aggregate_int_resource(
    values: list[int],
    missing_origins: Counter[str],
    *,
    population: int,
    unit: str,
    origin: str = "calculated",
    extra: Mapping[str, Json] | None = None,
) -> dict[str, Json]:
    measured_n = len(values)
    missing_n = population - measured_n
    if not values:
        out: dict[str, Json] = missing("unavailable", "no measured observations")
        out.update(
            {
                "unit": unit,
                "n": 0,
                "population": population,
                "missing_count": missing_n,
                "missing_origins": dict[str, Json](missing_origins),
                "completeness": "unavailable",
            }
        )
        if extra:
            out.update(extra)
        return out
    out = {
        "origin": origin,
        "value": sum(values),
        "unit": unit,
        "n": measured_n,
        "population": population,
        "missing_count": missing_n,
        "missing_origins": dict[str, Json](missing_origins),
        "completeness": _completeness_tag(measured_n, population),
    }
    if extra:
        out.update(extra)
    return out


def _aggregate_float_resource(
    values: list[float],
    missing_origins: Counter[str],
    *,
    population: int,
    unit: str,
    origin: str = "measured",
) -> dict[str, Json]:
    measured_n = len(values)
    missing_n = population - measured_n
    if not values:
        return missing("unavailable", "no measured observations") | {
            "unit": unit,
            "n": 0,
            "population": population,
            "missing_count": missing_n,
            "missing_origins": dict[str, Json](missing_origins),
            "completeness": "unavailable",
        }
    return {
        "origin": origin,
        "value": sum(values),
        "unit": unit,
        "n": measured_n,
        "population": population,
        "missing_count": missing_n,
        "missing_origins": dict[str, Json](missing_origins),
        "completeness": _completeness_tag(measured_n, population),
    }


def _aggregate_token_entries(
    entries: list[dict[str, Json]],
    missing_origins: Counter[str],
    *,
    population: int,
    attempted_count: int,
) -> dict[str, Json]:
    by_origin: Counter[str] = Counter()
    sources: set[str] = set()
    methods: set[str] = set()
    measured_n = len(entries)
    for entry in entries:
        org = as_string(entry["origin"])
        val = int(as_number(entry["value"]))
        by_origin[org] += val
        if "source" in entry and isinstance(entry["source"], str):
            sources.add(entry["source"])
        if "method" in entry and isinstance(entry["method"], str):
            methods.add(entry["method"])
    missing_from_attempts = attempted_count - measured_n
    unattempted = population - attempted_count
    if not entries:
        return missing(
            "not_applicable" if attempted_count == 0 else "unavailable",
            "no attempted requests"
            if attempted_count == 0
            else "no token measurements recorded for attempted requests",
        ) | {
            "unit": "tokens",
            "n": 0,
            "attempted_requests": attempted_count,
            "population": population,
            "unattempted_count": unattempted,
            "missing_count": missing_from_attempts,
            "missing_origins": dict[str, Json](missing_origins),
            "completeness": "unavailable" if attempted_count > 0 else "not_applicable",
        }
    top_origin = next(iter(by_origin)) if len(by_origin) == 1 else "mixed"
    out: dict[str, Json] = {
        "origin": top_origin,
        "value": sum(by_origin.values()),
        "unit": "tokens",
        "by_origin": dict[str, Json](by_origin),
        "n": measured_n,
        "attempted_requests": attempted_count,
        "population": population,
        "unattempted_count": unattempted,
        "missing_count": missing_from_attempts,
        "missing_origins": dict[str, Json](missing_origins),
        "completeness": _completeness_tag(measured_n, population),
    }
    if sources:
        out["reported_sources"] = list[Json](sorted(sources))
    if methods:
        out["methods"] = list[Json](sorted(methods))
    return out


def _unavailable_cell_resources(
    *, population: int, is_v5: bool, uses_dense: bool, uses_lexical: bool, reason: str
) -> dict[str, Json]:
    unavail = missing("unavailable", reason)
    na_emb = missing("not_applicable", "strategy does not use embeddings")
    return {
        "manifest_chunks": (
            unavail
            if is_v5
            else missing("not_applicable", "full_context does not build chunk manifest")
        ),
        "selected_total_utf8_bytes": (
            unavail if is_v5 else missing("not_applicable", "full_context")
        ),
        "selected_unique_utf8_bytes": (
            unavail if is_v5 else missing("not_applicable", "full_context")
        ),
        "selected_redundant_utf8_bytes": (
            unavail if is_v5 else missing("not_applicable", "full_context")
        ),
        "planned_prompt_tokens": unavail
        | {"population": population, "completeness": "unavailable"},
        "submitted_prompt_tokens": unavail
        | {"population": population, "completeness": "unavailable"},
        "completion_tokens": unavail | {"population": population, "completeness": "unavailable"},
        "context_tokens": unavail | {"population": population, "completeness": "unavailable"},
        "embedding_corpus_tokens": unavail if uses_dense else na_emb,
        "embedding_query_tokens": (
            (unavail | {"population": population, "completeness": "unavailable"})
            if uses_dense
            else na_emb
        ),
        "segmentation_ms": unavail if is_v5 else missing("not_applicable", "full_context"),
        "lexical_setup_ms": (
            unavail
            if is_v5 and uses_lexical
            else missing("not_applicable", "strategy does not use lexical setup")
        ),
        "corpus_embedding_ms": unavail if is_v5 and uses_dense else na_emb,
        "retrieval_ms": (
            (unavail | {"population": population, "completeness": "unavailable"})
            if is_v5
            else missing("not_applicable", "full_context does not perform retrieval")
        ),
        "generation_ms": unavail | {"population": population, "completeness": "unavailable"},
        "generation_cost": unavail,
        "embedding_cost": unavail if uses_dense else na_emb,
    }


def _extract_cell_resources(
    raw_result: dict[str, Json], strategy_id: str, is_v5: bool, *, uses_dense: bool
) -> dict[str, Json]:
    rows = [as_object(r) for r in as_array(raw_result["observations"])]
    population = len(rows)
    planned_vals: list[int] = []
    planned_missing: Counter[str] = Counter()
    submitted_entries: list[dict[str, Json]] = []
    submitted_missing: Counter[str] = Counter()
    comp_entries: list[dict[str, Json]] = []
    comp_missing: Counter[str] = Counter()
    ctx_vals: list[int] = []
    ctx_missing: Counter[str] = Counter()
    ret_vals: list[float] = []
    ret_missing: Counter[str] = Counter()
    gen_vals: list[float] = []
    gen_missing: Counter[str] = Counter()
    sel_bytes: list[int] = []
    uniq_bytes: list[int] = []
    red_bytes: list[int] = []
    sel_missing: Counter[str] = Counter()
    query_emb_parts: list[dict[str, Json]] = []
    query_attempts = 0
    gen_attempts = 0

    for row in rows:
        attempted = row["request_attempted"] is True
        if attempted:
            gen_attempts += 1
        budget = as_object(row["budget_check"])
        if "estimated_prompt_tokens" in budget:
            planned_vals.append(_exact_int(budget["estimated_prompt_tokens"], "budget prompt"))
        else:
            planned_missing[as_string(budget.get("origin", "unavailable"))] += 1

        tokens = as_object(row["tokens"])
        p_tok = as_object(tokens["prompt"])
        if attempted:
            if "value" in p_tok:
                submitted_entries.append(p_tok)
            else:
                submitted_missing[as_string(p_tok["origin"])] += 1
        else:
            submitted_missing["not_attempted"] += 1

        c_tok = as_object(tokens["completion"])
        if attempted:
            if "value" in c_tok:
                comp_entries.append(c_tok)
            else:
                comp_missing[as_string(c_tok["origin"])] += 1
        else:
            comp_missing["not_attempted"] += 1

        ctx_tok = as_object(tokens["context"])
        if "value" in ctx_tok:
            ctx_vals.append(_exact_int(ctx_tok["value"], "context tokens"))
        else:
            ctx_missing[as_string(ctx_tok["origin"])] += 1

        timings = as_object(row["timings"])
        r_t = as_object(timings["retrieval_ms"])
        if "value" in r_t:
            ret_vals.append(as_number(r_t["value"]))
        else:
            ret_missing[as_string(r_t["origin"])] += 1

        g_t = as_object(timings["generation_ms"])
        if "value" in g_t:
            gen_vals.append(as_number(g_t["value"]))
        else:
            gen_missing[as_string(g_t["origin"])] += 1

        emb_row = as_object(row["embedding"])
        if uses_dense:
            if emb_row.get("attempted") is True:
                query_attempts += 1
            query_emb_parts.append(as_object(emb_row["tokens"]))

        if is_v5:
            trace = as_object(row["trace"])
            red = trace.get("context_redundancy")
            if isinstance(red, dict):
                sel_bytes.append(_exact_int(red["selected_utf8_bytes"], "selected_utf8_bytes"))
                uniq_bytes.append(
                    _exact_int(red["unique_selected_utf8_bytes"], "unique_selected_utf8_bytes")
                )
                red_bytes.append(
                    _exact_int(
                        red["redundant_selected_utf8_bytes"], "redundant_selected_utf8_bytes"
                    )
                )
            else:
                sel_missing[as_string(trace.get("origin", "incomplete_assembly"))] += 1

    emb_prep = as_object(raw_result["embedding_preparation"])
    emb_corpus_toks: dict[str, Json] = (
        as_object(emb_prep["tokens"])
        if uses_dense
        else missing("not_applicable", "strategy does not use embeddings")
    )
    if uses_dense:
        emb_q_agg = sum_embedding_measurements(query_emb_parts)
        q_measured = sum(1 for p in query_emb_parts if "value" in p)
        emb_q_measure: dict[str, Json] = emb_q_agg | {
            "n": q_measured,
            "query_attempts": query_attempts,
            "population": population,
            "missing_count": population - q_measured,
            "completeness": (
                emb_q_agg.get("completeness", "unavailable")
                if q_measured == population
                else _completeness_tag(q_measured, population)
            ),
        }
    else:
        emb_q_measure = missing("not_applicable", "strategy does not use embeddings")

    strat_agg = as_object(as_object(raw_result["aggregates"])[strategy_id])
    gen_cost = as_object(strat_agg["cost"])
    emb_cost = (
        as_object(as_object(strat_agg["embedding"])["cost"])
        if uses_dense
        else missing("not_applicable", "strategy does not use embeddings")
    )

    if is_v5:
        rp = as_object(raw_result["retrieval_preparation"])
        manifest_info: dict[str, Json] = {
            "origin": "measured" if rp["status"] == "completed" else "partial",
            "status": rp["status"],
            "completeness": "complete" if rp["status"] == "completed" else "partial",
            "chunk_count": _exact_int(rp["chunk_count"], "chunk_count"),
            "total_utf8_bytes": _exact_int(rp["total_chunk_utf8_bytes"], "total_chunk_utf8_bytes"),
            "unique_utf8_bytes": _exact_int(
                rp["unique_chunk_utf8_bytes"], "unique_chunk_utf8_bytes"
            ),
            "redundant_utf8_bytes": _exact_int(
                rp["redundant_chunk_utf8_bytes"], "redundant_chunk_utf8_bytes"
            ),
            "total_chars": _exact_int(rp["total_chunk_chars"], "total_chunk_chars"),
            "unique_chars": _exact_int(rp["unique_chunk_chars"], "unique_chunk_chars"),
            "redundant_chars": _exact_int(rp["redundant_chunk_chars"], "redundant_chunk_chars"),
        }
        seg_ms = as_object(rp["segmentation_ms"])
        lex_ms = as_object(rp["lexical_setup_ms"])
        corp_emb_ms = as_object(rp["corpus_embedding_ms"])
        na_msg = "full_context"
        sel_tot = _aggregate_int_resource(
            sel_bytes, sel_missing, population=population, unit="utf8_bytes"
        )
        sel_uniq = _aggregate_int_resource(
            uniq_bytes, sel_missing, population=population, unit="utf8_bytes"
        )
        sel_red = _aggregate_int_resource(
            red_bytes, sel_missing, population=population, unit="utf8_bytes"
        )
        ret_ms_agg = _aggregate_float_resource(
            ret_vals, ret_missing, population=population, unit="ms"
        )
    else:
        na_msg = "full_context does not build chunk manifest"
        manifest_info = missing("not_applicable", na_msg)
        seg_ms = missing("not_applicable", na_msg)
        lex_ms = missing("not_applicable", na_msg)
        corp_emb_ms = missing("not_applicable", "strategy does not use embeddings")
        sel_tot = missing("not_applicable", na_msg)
        sel_uniq = missing("not_applicable", na_msg)
        sel_red = missing("not_applicable", na_msg)
        ret_ms_agg = missing("not_applicable", "full_context does not perform retrieval")

    return {
        "manifest_chunks": manifest_info,
        "selected_total_utf8_bytes": sel_tot,
        "selected_unique_utf8_bytes": sel_uniq,
        "selected_redundant_utf8_bytes": sel_red,
        "planned_prompt_tokens": _aggregate_int_resource(
            planned_vals,
            planned_missing,
            population=population,
            unit="tokens",
            origin="estimated",
            extra={"method": ESTIMATOR},
        ),
        "submitted_prompt_tokens": _aggregate_token_entries(
            submitted_entries,
            submitted_missing,
            population=population,
            attempted_count=gen_attempts,
        ),
        "completion_tokens": _aggregate_token_entries(
            comp_entries,
            comp_missing,
            population=population,
            attempted_count=gen_attempts,
        ),
        "context_tokens": _aggregate_int_resource(
            ctx_vals,
            ctx_missing,
            population=population,
            unit="tokens",
            origin="estimated",
            extra={"method": ESTIMATOR},
        ),
        "embedding_corpus_tokens": emb_corpus_toks,
        "embedding_query_tokens": emb_q_measure,
        "segmentation_ms": seg_ms,
        "lexical_setup_ms": lex_ms,
        "corpus_embedding_ms": corp_emb_ms,
        "retrieval_ms": ret_ms_agg,
        "generation_ms": _aggregate_float_resource(
            gen_vals, gen_missing, population=population, unit="ms"
        ),
        "generation_cost": gen_cost,
        "embedding_cost": emb_cost,
    }


def _treatment_delta(cell: CellSpec) -> dict[str, Json]:
    return {
        "strategy_id": cell.strategies[0],
        "segmentation": cell.segmentation,
        "chunk_size": cell.chunk_size,
        "chunk_overlap": cell.chunk_overlap,
        "lexical_analyzer": cell.lexical_analyzer,
        "candidate_depth": cell.candidate_depth,
        "top_k": cell.top_k if cell.schema_version == 2 else None,
        "reranker": cell.reranker,
        "embedding_kind": cell.embedding_kind,
        "contrast": cell.contrast,
    }


def derive_retrieval_study(suite_dir: str | Path) -> RetrievalStudySummary:
    """Derive and source-verify ``contextra.retrieval-study/1`` from an executed ``retrieval`` suite."""  # noqa: E501
    root = Path(suite_dir)
    try:
        summary_bytes = _read_suite_rel_file(root, "suite_summary.json", "retrieval study")
        summary = as_object(
            _loads_bounded_strict_json(
                summary_bytes, "retrieval study", max_bytes=MAX_V5_ARTIFACT_BYTES
            )
        )
    except ReportingError:
        raise
    except (ContextraError, ValueError, TypeError, RecursionError, OverflowError):
        raise ReportingError("retrieval study: unreadable or invalid suite_summary.json") from None

    if (
        summary.get("schema") != "contextra.suite-summary/1"
        or summary.get("suite_id") != RETRIEVAL_SUITE_ID
        or summary.get("tier") != "core"
        or summary.get("suite_version") != RETRIEVAL_SUITE_VERSION
        or type(summary.get("evaluated")) is not bool
    ):
        raise ReportingError("retrieval study: suite_summary.json header or version mismatch")
    evaluated = bool(summary["evaluated"])
    expected_digest = fingerprint({k: v for k, v in summary.items() if k != "content_sha256"})
    if summary.get("content_sha256") != expected_digest:
        raise ReportingError("retrieval study: suite_summary.json content_sha256 mismatch")

    entries_raw = as_array(summary.get("entries"))
    expected_matrix = expected_retrieval_matrix()
    if (
        len(entries_raw) > MAX_V5_STUDY_RUNS
        or len(entries_raw) != len(expected_matrix)
        or summary.get("entry_count") != len(expected_matrix)
    ):
        raise ReportingError(
            f"retrieval study: expected {len(expected_matrix)} scheduled runs, "
            f"got {len(entries_raw)}"
        )

    entry_by_id: dict[str, dict[str, Json]] = {}
    for raw_entry in entries_raw:
        entry = as_object(raw_entry)
        eid = as_string(entry["entry_id"])
        if eid in entry_by_id:
            raise ReportingError(f"retrieval study: duplicate entry_id {eid!r}")
        entry_by_id[eid] = entry

    expected_ids = [eid for eid, _, _ in expected_matrix]
    if list(entry_by_id) != expected_ids:
        raise ReportingError("retrieval study: entries do not match frozen M9 retrieval matrix")

    scenario_defs: dict[str, ScenarioDefinition] = {}
    expected_generators: dict[str, GeneratedWorkload] = {}
    builtin_workloads: dict[str, tuple[Dataset, ReferenceProfile]] = {}

    workload_invariants: dict[str, str] = {}
    workload_records: dict[str, dict[str, Json]] = {}
    cell_records: list[dict[str, Json]] = []
    seen_run_ids: set[str] = set()
    seen_result_paths: set[str] = set()
    seen_eval_paths: set[str] = set()
    executed_cells = 0
    interrupted_cells = 0
    eval_interrupted_cells = 0
    unstarted_cells = 0
    interruption_seen = False
    total_obs = 0
    fc_obs = 0
    common_retrieval_obs = 0
    code_analyzer_obs = 0
    answerable_obs = 0
    unanswerable_obs = 0

    for eid, workload, cell in expected_matrix:
        entry = entry_by_id[eid]
        scenario_def = scenario_defs.setdefault(
            workload.scenario_id, get_scenario(workload.scenario_id)
        )
        if entry.get("scenario_id") != workload.scenario_id:
            raise ReportingError(f"retrieval study: entry {eid!r} scenario mismatch")
        if entry.get("definition_fingerprint") != scenario_def.fingerprint:
            raise ReportingError(f"retrieval study: entry {eid!r} definition_fingerprint mismatch")
        if entry.get("strategies") != list(cell.strategies):
            raise ReportingError(f"retrieval study: entry {eid!r} strategies mismatch")

        if workload.source_kind == "builtin":
            if workload.workload_id not in builtin_workloads:
                b_ds = _read_bounded_builtin_dataset(workload.source_spec)
                b_prof = load_builtin_reference_profile(workload.source_spec, dataset=b_ds)
                builtin_workloads[workload.workload_id] = (b_ds, b_prof)
            ds, prof = builtin_workloads[workload.workload_id]
            expected_inst = instantiate_scenario(
                scenario_def,
                ds,
                instance_id=eid,
                dimensions={},
                reference_profile=prof,
            )
            if entry.get("instance_fingerprint") != expected_inst.fingerprint:
                raise ReportingError(f"retrieval study: instance_fingerprint mismatch in {eid!r}")
            exp_cfg = _expected_cell_config(workload, cell, dataset_source=workload.source_spec)
        else:
            if workload.workload_id not in expected_generators:
                assert workload.seed is not None
                expected_generators[workload.workload_id] = generate_scenario_dataset(
                    workload.scenario_id,
                    seed=workload.seed,
                    split=workload.split,
                    dimensions=dict(workload.dimensions),
                )
            gen_wl = expected_generators[workload.workload_id]
            ds, prof = gen_wl.dataset, gen_wl.reference_profile
            if entry.get("instance_fingerprint") != gen_wl.scenario_instance.fingerprint:
                raise ReportingError(f"retrieval study: instance_fingerprint mismatch in {eid!r}")
            cell_ds_dir = root / eid / "dataset"
            has_result = entry.get("result_path") is not None
            cell_exec = entry.get("execution_status")
            _verify_cell_generated_dataset(
                root,
                eid,
                gen_wl,
                allow_missing=not has_result,
                allow_partial=(not has_result and cell_exec == "interrupted"),
            )
            exp_cfg = _expected_cell_config(workload, cell, dataset_source=str(cell_ds_dir))

        if canonical(entry.get("resource_budget")) != canonical(_expected_budget_view(exp_cfg)):
            raise ReportingError(f"retrieval study: resource_budget mismatch in {eid!r}")

        q_total = len(ds.questions)
        q_ans = sum(1 for a in ds.annotations if a.answerable)
        q_unans = q_total - q_ans
        if (
            _exact_int(entry.get("configured_observations"), f"{eid}.configured_observations")
            != q_total
        ):
            raise ReportingError(f"retrieval study: configured_observations mismatch in {eid!r}")

        total_obs += q_total
        if total_obs > MAX_V5_STUDY_OBSERVATIONS:
            raise ReportingError("retrieval study: scheduled observations exceed bound")
        if cell.cell_id == "FC":
            fc_obs += q_total
        elif cell.code_only:
            code_analyzer_obs += q_total
        else:
            common_retrieval_obs += q_total
        answerable_obs += q_ans
        unanswerable_obs += q_unans

        if workload.workload_id not in workload_records:
            workload_records[workload.workload_id] = {
                "workload_id": workload.workload_id,
                "scenario_id": workload.scenario_id,
                "source_kind": workload.source_kind,
                "source_spec": workload.source_spec,
                "seed": workload.seed,
                "split": workload.split,
                "dimensions": dict(workload.dimensions),
                "dataset_id": as_string(ds.manifest.to_dict()["dataset_id"]),
                "dataset_fingerprint": ds.fingerprint,
                "profile_fingerprint": prof.fingerprint,
                "instance_fingerprint": (
                    expected_generators[workload.workload_id].scenario_instance.fingerprint
                    if workload.source_kind == "generator"
                    else entry["instance_fingerprint"]
                ),
                "question_count": q_total,
                "answerable_count": q_ans,
                "unanswerable_count": q_unans,
                "review_status": "provisional" if workload.is_code else "synthetic_controlled",
            }

        is_v5 = cell.schema_version == 2
        uses_dense = cell.embedding_kind is not None
        uses_lexical = cell.lexical_analyzer is not None
        expected_schema = RESULT_V5_SCHEMA if is_v5 else "contextra.result/2"

        found_run_ids = _inspect_entry_runs(root, eid, "retrieval study")
        result_rel_raw = entry.get("result_path")
        if result_rel_raw is None:
            exec_status = entry.get("execution_status")
            if exec_status not in ("unstarted", "interrupted"):
                raise ReportingError(f"retrieval study: missing result_path for {eid!r}")
            if found_run_ids:
                raise ReportingError(
                    f"retrieval study: concealed result artifact on disk for {eid!r}"
                )
            if (
                _lstat_suite_rel(root, f"{eid}/evaluation/evaluation.json", "retrieval study")
                is not None
                or _lstat_suite_rel(root, f"{eid}/code/code-report.json", "retrieval study")
                is not None
            ):
                raise ReportingError(
                    f"retrieval study: concealed evaluation artifact on disk for {eid!r}"
                )
            if (
                entry.get("run_id") is not None
                or entry.get("report_path") is not None
                or entry.get("evaluation_path") is not None
                or entry.get("evaluation_report_path") is not None
                or entry.get("sufficiency_measured_rows") is not None
                or _exact_int(entry.get("completed_observations"), "completed") != 0
                or _exact_int(entry.get("incompatible_observations"), "incompatible") != 0
                or _exact_int(entry.get("failed_observations"), "failed") != 0
                or _exact_int(entry.get("skipped_observations"), "skipped") != 0
            ):
                raise ReportingError(
                    f"retrieval study: invalid fields or counts on {exec_status} cell {eid!r}"
                )
            interrupted_obs = _exact_int(entry.get("interrupted_observations"), "interrupted")
            entry_eval_status = entry.get("evaluation_status")
            if exec_status == "unstarted":
                if not interruption_seen:
                    raise ReportingError(
                        f"retrieval study: unstarted cell {eid!r} before interruption"
                    )
                if interrupted_obs != 0 or entry_eval_status != "omitted_unstarted":
                    raise ReportingError(
                        f"retrieval study: invalid unstarted state or counts for {eid!r}"
                    )
                if (
                    _lstat_suite_rel(root, f"{eid}/runs", "retrieval study") is not None
                    or _lstat_suite_rel(root, f"{eid}/evaluation", "retrieval study") is not None
                    or _lstat_suite_rel(root, f"{eid}/code", "retrieval study") is not None
                    or _lstat_suite_rel(root, f"{eid}/dataset", "retrieval study") is not None
                ):
                    raise ReportingError(
                        f"retrieval study: unexpected artifacts on unstarted cell {eid!r}"
                    )
                unstarted_cells += 1
                reason_txt = "cell unstarted after suite interruption"
                cell_eval_status = "omitted_unstarted"
            else:
                if interruption_seen:
                    raise ReportingError(
                        "retrieval study: multiple interrupted cells without "
                        f"unstarted tail ({eid!r})"
                    )
                if interrupted_obs != q_total or entry_eval_status != "interrupted":
                    raise ReportingError(
                        f"retrieval study: invalid interrupted state or counts for {eid!r}"
                    )
                interruption_seen = True
                interrupted_cells += 1
                reason_txt = "cell interrupted before result publication"
                cell_eval_status = "interrupted"
            cell_records.append(
                {
                    "entry_id": eid,
                    "workload_id": workload.workload_id,
                    "cell_id": cell.cell_id,
                    "execution_status": exec_status,
                    "evaluation_status": cell_eval_status,
                    "treatment": _treatment_delta(cell),
                    "result_schema": expected_schema,
                    "run_id": None,
                    "result_sha256": None,
                    "deterministic_content_sha256": None,
                    "evaluation_content_sha256": None,
                    "code_report_content_sha256": None,
                    "treatment_fingerprint": None,
                    "retrieval_index_sha256": None,
                    "dense_scores_verified": None,
                    "population": {
                        "configured": q_total,
                        "completed": 0,
                        "failed": 0,
                        "incompatible": 0,
                        "skipped": 0,
                        "interrupted": q_total if exec_status == "interrupted" else 0,
                        "unstarted": q_total if exec_status == "unstarted" else 0,
                        "answerable": q_ans,
                        "unanswerable": q_unans,
                    },
                    **_unavailable_eval_fields(
                        is_v5=is_v5,
                        is_code=workload.is_code,
                        q_total=q_total,
                        q_ans=q_ans,
                        reason_txt=reason_txt,
                    ),
                    "resources": _unavailable_cell_resources(
                        population=q_total,
                        is_v5=is_v5,
                        uses_dense=uses_dense,
                        uses_lexical=uses_lexical,
                        reason=reason_txt,
                    ),
                }
            )
            continue

        if interruption_seen:
            raise ReportingError(
                f"retrieval study: executed cell {eid!r} appears after an interrupted cell"
            )
        entry_exec_status = entry.get("execution_status")
        if entry_exec_status not in ("executed", "interrupted"):
            raise ReportingError(
                f"retrieval study: contradictory execution_status {entry_exec_status!r} for {eid!r}"
            )

        result_rel = as_string(result_rel_raw)
        if result_rel in seen_result_paths:
            raise ReportingError(f"retrieval study: duplicate result_path {result_rel!r}")
        seen_result_paths.add(result_rel)
        try:
            raw_res_bytes = _read_suite_rel_file(root, result_rel, "retrieval study")
            replay, raw_result = _read_replay_with_data(
                raw_res_bytes,
                ds,
                economics_mode=True,
                allow_v5=True,
                max_entries=DEFAULT_LIMITS.max_rows,
            )
            eval_artifact = _evaluate_replay(replay, ds, prof, "eval-v2")
        except ReportingError:
            raise
        except (ContextraError, ValueError, TypeError, RecursionError, OverflowError) as error:
            raise ReportingError(
                f"retrieval study: source verification failed for {eid}: {error}"
            ) from None

        run_id = replay.identity.run_id
        if run_id in seen_run_ids:
            raise ReportingError(f"retrieval study: duplicate run_id {run_id!r} across cells")
        seen_run_ids.add(run_id)
        if entry.get("run_id") != run_id or result_rel != f"{eid}/runs/{run_id}/result.json":
            raise ReportingError(f"retrieval study: run_id or result_path mismatch for {eid!r}")
        if found_run_ids != [run_id]:
            raise ReportingError(f"retrieval study: unexpected runs on disk for {eid!r}")
        if entry.get("report_path") != f"{eid}/runs/{run_id}/report.md":
            raise ReportingError(f"retrieval study: report_path mismatch for {eid!r}")
        _read_suite_rel_file(root, f"{eid}/runs/{run_id}/report.md", "retrieval study")

        if replay.identity.schema != expected_schema or replay.strategies != cell.strategies:
            raise ReportingError(f"retrieval study: unexpected schema/strategy in {eid}")

        experiment_obj = as_object(raw_result["experiment"])
        eff_cfg = as_object(experiment_obj["effective_config"])
        if canonical(eff_cfg) != canonical(exp_cfg.effective_config()) or (
            experiment_obj.get("config_fingerprint") != exp_cfg.fingerprint()
        ):
            raise ReportingError(
                f"retrieval study: effective_config deviates from frozen cell {eid!r}"
            )

        if is_v5:
            exp_t = exp_cfg.retrieval_treatment
            assert exp_t is not None
            emb_id_dict = exp_cfg.embedding_identity.to_dict() if uses_dense else None
            rt_obj = as_object(raw_result["retrieval_treatment"])
            if (
                rt_obj.get("treatment_fingerprint") != exp_t.treatment_fingerprint(emb_id_dict)
                or rt_obj.get("top_k") != cell.top_k
                or rt_obj.get("candidate_depth") != cell.candidate_depth
                or rt_obj.get("segmentation") != cell.segmentation
                or rt_obj.get("chunk_size") != cell.chunk_size
                or rt_obj.get("chunk_overlap") != cell.chunk_overlap
                or rt_obj.get("lexical_analyzer") != cell.lexical_analyzer
                or rt_obj.get("reranker") != cell.reranker
            ):
                raise ReportingError(f"retrieval study: retrieval_treatment mismatch in {eid!r}")

        nonintervention = canonical(
            {
                "dataset_fingerprint": ds.fingerprint,
                "question_ids": [q.id for q in ds.questions],
                "profile_fingerprint": prof.fingerprint,
                "provider": raw_result["provider"],
                "prompt": eff_cfg["prompt"],
                "generation": eff_cfg["generation"],
                "budget": eff_cfg["budget"],
                "retention": raw_result["retention"],
            }
        )
        prev_inv = workload_invariants.setdefault(workload.workload_id, nonintervention)
        if prev_inv != nonintervention:
            raise ReportingError(
                "retrieval study: non-intervention settings differ across cells "
                f"in {workload.workload_id}"
            )

        eval_dict = eval_artifact.to_dict()
        src_meta = as_object(eval_dict["source"])
        if (
            src_meta.get("sha256") != hashlib.sha256(raw_res_bytes).hexdigest()
            or src_meta.get("run_id") != run_id
        ):
            raise ReportingError(f"retrieval study: evaluation source digest mismatch in {eid!r}")

        eval_rows = [as_object(r) for r in as_array(eval_dict["rows"])]
        expected_suf_measured = sum(
            1 for r in eval_rows if as_object(r.get("sufficiency", {})).get("state") == "measured"
        )
        eval_rel = entry.get("evaluation_path")
        eval_rep_rel = entry.get("evaluation_report_path")
        suf_rows = entry.get("sufficiency_measured_rows")
        entry_eval_status = entry.get("evaluation_status")
        expected_eval_rel = f"{eid}/evaluation/evaluation.json"
        expected_eval_rep_rel = f"{eid}/evaluation/evaluation.md"
        if evaluated:
            if entry_eval_status == "evaluated_v2":
                if (
                    not isinstance(eval_rel, str)
                    or eval_rel != expected_eval_rel
                    or eval_rep_rel != expected_eval_rep_rel
                    or _exact_int(suf_rows, f"{eid}.sufficiency_measured_rows")
                    != expected_suf_measured
                ):
                    raise ReportingError(
                        f"retrieval study: invalid evaluation metadata or path for {eid!r}"
                    )
                if eval_rel in seen_eval_paths:
                    raise ReportingError(f"retrieval study: duplicate evaluation_path {eval_rel!r}")
                seen_eval_paths.add(eval_rel)
                saved_eval_bytes = _read_suite_rel_file(root, eval_rel, "retrieval study")
                if saved_eval_bytes != (eval_artifact._snapshot + "\n").encode("utf-8"):
                    raise ReportingError(
                        "retrieval study: saved evaluation artifact disagrees with "
                        f"source for {eid}"
                    )
                _read_suite_rel_file(root, expected_eval_rep_rel, "retrieval study")
                cell_eval_status = "evaluated_v2"
            elif entry_eval_status == "interrupted":
                if (
                    eval_rel is not None
                    or eval_rep_rel is not None
                    or suf_rows is not None
                    or _lstat_suite_rel(root, expected_eval_rel, "retrieval study") is not None
                ):
                    raise ReportingError(
                        f"retrieval study: invalid interrupted evaluation state for {eid!r}"
                    )
                eval_interrupted_cells += 1
                interruption_seen = True
                cell_eval_status = "interrupted"
            else:
                raise ReportingError(
                    f"retrieval study: invalid evaluation_status {entry_eval_status!r} for {eid!r}"
                )
        else:
            if (
                eval_rel is not None
                or eval_rep_rel is not None
                or suf_rows is not None
                or _lstat_suite_rel(root, expected_eval_rel, "retrieval study") is not None
                or entry_eval_status not in ("omitted_evaluation_not_requested", "skipped")
            ):
                raise ReportingError(f"retrieval study: unexpected evaluation state in {eid!r}")
            cell_eval_status = str(entry_eval_status)

        eval_summary = as_object(as_array(eval_dict["summaries"])[0])
        pop = as_object(eval_summary["population"])
        status_counts = as_object(pop["status_counts"])
        c_obs = _exact_int(entry.get("completed_observations"), "completed")
        i_obs = _exact_int(entry.get("incompatible_observations"), "incompatible")
        f_obs = _exact_int(entry.get("failed_observations"), "failed")
        s_obs = _exact_int(entry.get("skipped_observations"), "skipped")
        k_obs = _exact_int(entry.get("interrupted_observations"), "interrupted")
        if (
            c_obs != pop["completed"]
            or i_obs != status_counts["incompatible"]
            or f_obs != status_counts["failed"]
            or s_obs != status_counts["skipped"]
            or k_obs != status_counts["interrupted"]
            or (c_obs + i_obs + f_obs + s_obs + k_obs) != q_total
        ):
            raise ReportingError(
                f"retrieval study: suite_summary status counts disagree with source in {eid!r}"
            )

        run_status = as_string(as_object(raw_result["run"])["status"])
        cell_exec_status = "interrupted" if run_status == "interrupted" or k_obs > 0 else "executed"
        if entry_exec_status != cell_exec_status:
            raise ReportingError(
                f"retrieval study: execution_status {entry_exec_status!r} disagrees with "
                f"source status {cell_exec_status!r} in {eid!r}"
            )
        if cell_exec_status == "interrupted":
            interruption_seen = True
            interrupted_cells += 1
        else:
            executed_cells += 1

        routes_by_q = {q.question_id: q.sufficient_routes for q in prof.questions}
        cand_rows: list[dict[str, Json]] = []
        sel_rows: list[dict[str, Json]] = []
        if cell_eval_status != "interrupted":
            for obs, er in zip(replay.observations, eval_rows, strict=True):
                routes = routes_by_q.get(obs.key[0])
                cand_suf = sufficiency_for_segments(
                    obs.candidate_segments,
                    routes,
                    answerable=obs.annotation.answerable,
                    status=obs.status,
                    request_attempted=obs.request_attempted,
                    require_attempt=False,
                )
                sel_suf = sufficiency_for_segments(
                    obs.selected_plan_segments,
                    routes,
                    answerable=obs.annotation.answerable,
                    status=obs.status,
                    request_attempted=obs.request_attempted,
                    require_attempt=False,
                )
                cand_rows.append(
                    {
                        "status": er["status"],
                        "outcome": er["outcome"],
                        "cand_suf": cand_suf,
                    }
                )
                sel_rows.append(
                    {
                        "status": er["status"],
                        "outcome": er["outcome"],
                        "sel_suf": sel_suf,
                    }
                )

        code_summary: dict[str, Json] | None = None
        code_report_sha: str | None = None
        if workload.is_code and cell_eval_status != "interrupted":
            assert workload.source_spec in CODE_DATASETS
            code_profile = load_builtin_code_profile(
                workload.source_spec, dataset=ds, reference_profile=prof
            )
            code_path = root / eid / "code" / "code-report.json"
            if (
                _lstat_suite_rel(root, f"{eid}/code/code-report.json", "retrieval study")
                is not None
            ):
                _read_suite_rel_file(root, f"{eid}/code/code-report.json", "retrieval study")
                code_rep = verify_code_report(
                    code_path,
                    root / result_rel,
                    dataset=ds,
                    reference_profile=prof,
                    code_profile=code_profile,
                )
            else:
                code_rep = derive_code_report(
                    root / result_rel,
                    dataset=ds,
                    reference_profile=prof,
                    code_profile=code_profile,
                )
            code_dict = code_rep.to_dict()
            code_report_sha = code_rep.content_sha256
            strat_sum = as_object(as_array(code_dict["strategy_summaries"])[0])
            rates = as_object(strat_sum["rates"])
            code_summary = {
                "review_status": as_object(code_dict["scope"])["review_status"],
                "completed_answerable_exact_accuracy": rates["completed_answerable_exact_accuracy"],
                "scheduled_answerable_success": rates["scheduled_answerable_success"],
                "completed_unanswerable_abstention_rate": rates[
                    "completed_unanswerable_abstention_rate"
                ],
                "format_invalid_rate": rates["format_invalid_rate"],
                "joint_exact_sufficient_rate": rates["joint_exact_sufficient_rate"],
            }
        elif workload.is_code and cell_eval_status == "interrupted":
            if (
                _lstat_suite_rel(root, f"{eid}/code/code-report.json", "retrieval study")
                is not None
            ):
                code_profile = load_builtin_code_profile(
                    workload.source_spec, dataset=ds, reference_profile=prof
                )
                code_rep = verify_code_report(
                    root / eid / "code" / "code-report.json",
                    root / result_rel,
                    dataset=ds,
                    reference_profile=prof,
                    code_profile=code_profile,
                )
                code_report_sha = code_rep.content_sha256

        rt_cell_obj = as_object(raw_result["retrieval_treatment"]) if is_v5 else None
        deliv_suf = as_object(eval_summary["sufficiency"])
        if cell_eval_status == "interrupted":
            eval_metrics_block: dict[str, Json] = _unavailable_eval_fields(
                is_v5=is_v5,
                is_code=workload.is_code,
                q_total=q_total,
                q_ans=q_ans,
                reason_txt="cell evaluation interrupted before artifact publication",
            )
            eval_content_sha: Json = None
        else:
            eval_metrics_block = {
                "answer_rates": eval_summary["rates"],
                "code_exact": code_summary,
                "ranking": eval_summary["ranking"],
                "candidate_sufficiency": (
                    _compact_suf_summary(cand_rows, "cand_suf")
                    if is_v5
                    else {
                        "sufficiency_rate": {"state": "not_applicable", "reason": "full_context"},
                        "best_route_group_coverage_mean": {
                            "state": "not_applicable",
                            "reason": "full_context",
                        },
                    }
                ),
                "selected_plan_sufficiency": (
                    _compact_suf_summary(sel_rows, "sel_suf")
                    if is_v5
                    else {
                        "sufficiency_rate": {"state": "not_applicable", "reason": "full_context"},
                        "best_route_group_coverage_mean": {
                            "state": "not_applicable",
                            "reason": "full_context",
                        },
                    }
                ),
                "delivered_sufficiency": {
                    "sufficiency_rate": deliv_suf["sufficiency_rate"],
                    "best_route_group_coverage_mean": deliv_suf["best_route_group_coverage_mean"],
                },
            }
            eval_content_sha = eval_dict["content_sha256"]

        cell_records.append(
            {
                "entry_id": eid,
                "workload_id": workload.workload_id,
                "cell_id": cell.cell_id,
                "execution_status": cell_exec_status,
                "evaluation_status": cell_eval_status,
                "treatment": _treatment_delta(cell),
                "result_schema": replay.identity.schema,
                "run_id": replay.identity.run_id,
                "result_sha256": replay.identity.sha256,
                "deterministic_content_sha256": replay.identity.deterministic_content_sha256,
                "evaluation_content_sha256": eval_content_sha,
                "code_report_content_sha256": code_report_sha,
                "treatment_fingerprint": rt_cell_obj["treatment_fingerprint"]
                if rt_cell_obj
                else None,
                "retrieval_index_sha256": rt_cell_obj["retrieval_index_sha256"]
                if rt_cell_obj
                else None,
                "dense_scores_verified": replay.dense_scores_verified,
                "population": {
                    "configured": pop["configured"],
                    "completed": pop["completed"],
                    "failed": status_counts["failed"],
                    "incompatible": status_counts["incompatible"],
                    "skipped": status_counts["skipped"],
                    "interrupted": status_counts["interrupted"],
                    "unstarted": 0,
                    "answerable": q_ans,
                    "unanswerable": q_unans,
                },
                **eval_metrics_block,
                "resources": _extract_cell_resources(
                    raw_result, cell.strategies[0], is_v5, uses_dense=uses_dense
                ),
            }
        )

    payload: dict[str, Json] = {
        "schema": RETRIEVAL_STUDY_SCHEMA,
        "suite_id": RETRIEVAL_SUITE_ID,
        "suite_version": RETRIEVAL_SUITE_VERSION,
        "study_status": (
            "interrupted"
            if interrupted_cells > 0 or unstarted_cells > 0 or eval_interrupted_cells > 0
            else "complete"
        ),
        "execution_counts": {
            "executed_cells": executed_cells,
            "interrupted_cells": interrupted_cells,
            "unstarted_cells": unstarted_cells,
        },
        "source_verification": "verified_original_source_replay",
        "totals": {
            "scheduled_runs": len(cell_records),
            "scheduled_observations": total_obs,
            "full_context_observations": fc_obs,
            "common_retrieval_observations": common_retrieval_obs,
            "code_analyzer_observations": code_analyzer_obs,
            "answerable_observations": answerable_obs,
            "unanswerable_observations": unanswerable_obs,
        },
        "comparability": {
            "matched_per_workload": len(workload_invariants) == len(WORKLOAD_SPECS),
            "generation_seed": 0,
            "temperature": 0.0,
            "max_output_tokens": 256,
            "context_window_tokens": 8192,
            "candidate_depth": 12,
            "non_intervention_invariants_sha256": {
                wid: fingerprint(loads(inv)) for wid, inv in sorted(workload_invariants.items())
            },
        },
        "workloads": [workload_records[w.workload_id] for w in WORKLOAD_SPECS],
        "cells": list[Json](cell_records),
        "limitations": list[Json](_STUDY_LIMITATIONS),
    }
    payload["content_sha256"] = fingerprint(payload)
    encoded = _check_canonical_reporting_budget(
        payload, "retrieval study", max_bytes=MAX_V5_ARTIFACT_BYTES
    )
    inst = object.__new__(RetrievalStudySummary)
    object.__setattr__(inst, "_snapshot", encoded[:-1].decode("utf-8"))
    return inst


def verify_retrieval_study(
    summary: str | Path | RetrievalStudySummary,
    suite_dir: str | Path,
) -> RetrievalStudySummary:
    """Verify persisted ``contextra.retrieval-study/1`` against suite sources."""
    if isinstance(summary, RetrievalStudySummary):
        candidate_snap = summary._snapshot
        candidate = loads(candidate_snap)
    else:
        path = Path(summary)
        try:
            with _open_directory(path.parent, "retrieval study", ReportingError) as dir_fd:
                raw = _read_bounded_bytes(
                    path.name,
                    "retrieval study",
                    MAX_V5_ARTIFACT_BYTES,
                    ReportingError,
                    dir_fd=dir_fd,
                )
            candidate = _loads_bounded_strict_json(
                raw, "retrieval study", max_bytes=MAX_V5_ARTIFACT_BYTES
            )
            candidate_snap = canonical(candidate)
        except ReportingError:
            raise
        except (ValueError, TypeError, RecursionError, OverflowError):
            raise ReportingError("retrieval study: invalid artifact") from None

    if not isinstance(candidate, dict) or candidate.get("schema") != RETRIEVAL_STUDY_SCHEMA:
        raise ReportingError("retrieval study: invalid schema")
    expected_hash = fingerprint({k: v for k, v in candidate.items() if k != "content_sha256"})
    if candidate.get("content_sha256") != expected_hash:
        raise ReportingError("retrieval study: content_sha256 mismatch")

    expected = derive_retrieval_study(suite_dir)
    if candidate_snap != expected._snapshot:
        raise ReportingError(
            "retrieval study: artifact contradicts recomputed suite source verification"
        )
    return expected


def load_retrieval_study(path: str | Path, *, suite_dir: str | Path) -> RetrievalStudySummary:
    """Load and source-verify a ``retrieval_study.json`` artifact."""
    return verify_retrieval_study(path, suite_dir)


def _fmt_rate_short(cell: Mapping[str, Json]) -> str:
    val = cell.get("value")
    if isinstance(val, (int, float)):
        return f"{val:.3f} ({cell['denominator']}/{cell['population']})"
    if "denominator" in cell and "population" in cell:
        return f"{cell['state']} ({cell['denominator']}/{cell['population']})"
    return str(cell["state"])


def render_retrieval_study_markdown(summary: RetrievalStudySummary) -> str:
    """Render concise Markdown report for a verified ``contextra.retrieval-study/1`` summary."""
    doc = summary.to_dict()
    totals = as_object(doc["totals"])
    lines = [
        "# Contextra M9 Retrieval Configuration Study",
        "",
        f"- Schema: `{terminal_label(as_string(doc['schema']))}`",
        f"- Suite: `{terminal_label(as_string(doc['suite_id']))}` "
        f"(version `{terminal_label(as_string(doc['suite_version']))}`)",
        f"- Content SHA-256: `{doc['content_sha256']}`",
        f"- Scheduled runs: {totals['scheduled_runs']} | "
        f"observations: {totals['scheduled_observations']} "
        f"({totals['answerable_observations']} answerable, "
        f"{totals['unanswerable_observations']} unanswerable; "
        f"FC={totals['full_context_observations']}, "
        f"common_retrieval={totals['common_retrieval_observations']}, "
        f"code_analyzer={totals['code_analyzer_observations']})",
        "",
        "## Workloads",
        "",
        "| Workload | Scenario | Source | Questions (A/U) | Review Status |",
        "| --- | --- | --- | --- | --- |",
    ]
    for wl in map(as_object, as_array(doc["workloads"])):
        lines.append(
            f"| {terminal_label(as_string(wl['workload_id']))} | "
            f"{terminal_label(as_string(wl['scenario_id']))} | "
            f"{terminal_label(as_string(wl['source_spec']))} | "
            f"{wl['question_count']} ({wl['answerable_count']}/{wl['unanswerable_count']}) | "
            f"{terminal_label(as_string(wl['review_status']))} |"
        )

    lines.extend(
        [
            "",
            "## Study Cells",
            "",
            "| Entry | Strategy | Seg | C/k | Rerank | Completed/Cfg | "
            "Cand Suf | Sel Suf | Deliv Suf | Chunk Bytes (Tot/Red) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for cell in map(as_object, as_array(doc["cells"])):
        tr = as_object(cell["treatment"])
        pop = as_object(cell["population"])
        res = as_object(cell["resources"])
        seg = as_string(tr["segmentation"]) if tr["segmentation"] is not None else "full_corpus"
        if tr["chunk_size"] is not None:
            seg = f"{seg}({tr['chunk_size']}/{tr['chunk_overlap']})"
        if tr["lexical_analyzer"] is not None and tr["lexical_analyzer"] != "lexical-v1":
            seg = f"{seg}+{tr['lexical_analyzer']}"
        ck = (
            f"{tr['candidate_depth']}/{tr['top_k']}" if tr["candidate_depth"] is not None else "N/A"
        )
        rr = as_string(tr["reranker"]) if tr["reranker"] is not None else "N/A"
        cand_r = _fmt_rate_short(
            as_object(as_object(cell["candidate_sufficiency"])["sufficiency_rate"])
        )
        sel_r = _fmt_rate_short(
            as_object(as_object(cell["selected_plan_sufficiency"])["sufficiency_rate"])
        )
        deliv_r = _fmt_rate_short(
            as_object(as_object(cell["delivered_sufficiency"])["sufficiency_rate"])
        )
        manifest_res = as_object(res["manifest_chunks"])
        if "chunk_count" in manifest_res:
            suffix = " (partial)" if manifest_res.get("completeness") == "partial" else ""
            c_bytes = (
                f"{manifest_res['total_utf8_bytes']}/{manifest_res['redundant_utf8_bytes']}{suffix}"
            )
        elif manifest_res.get("origin") == "unavailable":
            c_bytes = "unavailable"
        else:
            c_bytes = "N/A"
        exec_st = terminal_label(as_string(cell.get("execution_status", "executed")))
        eval_st = cell.get("evaluation_status")
        if exec_st == "executed" and eval_st == "interrupted":
            exec_st = "executed/eval_interrupted"
        lines.append(
            f"| {terminal_label(as_string(cell['entry_id']))} | "
            f"{terminal_label(as_string(tr['strategy_id']))} | "
            f"{terminal_label(seg)} | {ck} | {terminal_label(rr)} | "
            f"{pop['completed']}/{pop['configured']} ({exec_st}) | "
            f"{cand_r} | {sel_r} | {deliv_r} | {c_bytes} |"
        )

    lines.extend(["", "## Limitations", ""])
    for lim in map(as_string, as_array(doc["limitations"])):
        lines.append(f"- {terminal_label(lim)}")
    lines.append("")
    return "\n".join(lines)


def write_retrieval_study(
    summary: RetrievalStudySummary, output_dir: str | Path
) -> tuple[Path, Path]:
    """Write ``retrieval_study.json`` and ``retrieval_study.md`` safely without overwriting."""
    if type(summary) is not RetrievalStudySummary:
        raise ReportingError("retrieval study: expected RetrievalStudySummary")
    dest = Path(output_dir)
    json_bytes = (summary._snapshot + "\n").encode("utf-8")
    md_bytes = render_retrieval_study_markdown(summary).encode("utf-8")
    if len(json_bytes) > MAX_V5_ARTIFACT_BYTES or len(md_bytes) > MAX_V5_ARTIFACT_BYTES:
        raise ReportingError("retrieval study: artifact exceeds MAX_V5_ARTIFACT_BYTES")
    with _open_directory(dest, "retrieval study", ReportingError) as dir_fd:
        try:
            for name, data in (
                ("retrieval_study.json", json_bytes),
                ("retrieval_study.md", md_bytes),
            ):
                fd = os.open(
                    name,
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0),
                    0o600,
                    dir_fd=dir_fd,
                )
                try:
                    view = memoryview(data)
                    written = 0
                    while written < len(view):
                        written += os.write(fd, view[written:])
                finally:
                    os.close(fd)
        except OSError as exc:
            raise ReportingError(f"retrieval study: failed writing artifacts ({exc})") from None
    return dest / "retrieval_study.json", dest / "retrieval_study.md"
