"""Offline benchmark suite orchestration (`smoke` and `core` tiers)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .code_report import derive_code_report, load_builtin_code_profile, write_code_report
from .code_workload import CODE_DATASETS, CODE_STRATEGIES, CODE_SYSTEM_PROMPT, REF007_SCENARIO
from .config import ConfigError, ExperimentConfig
from .dataset import Dataset, load_builtin_dataset
from .generators import GeneratedWorkload, generate_scenario_dataset, write_generated_dataset
from .generators import generate_scenario_dataset as _raw_generate_scenario_dataset
from .jsonio import (
    MAX_SUITE_BYTES,
    FrozenJson,
    Json,
    ScenarioError,
    as_array,
    as_object,
    as_string,
    canonical,
    fingerprint,
    freeze_json,
    nonempty,
    thaw_json,
)
from .language_report import LanguageReport, _derive, _write_suite_companion, write_language_report
from .multilingual import CONDITIONS, PRIMARY_STRATEGIES, REF004_SCENARIO, language_instruction
from .reference_profile import load_builtin_reference_profile
from .replay import evaluate_result, write_evaluation
from .report import render_report, terminal_label
from .retrieval_study import (
    RETRIEVAL_SUITE_ID,
    RETRIEVAL_SUITE_VERSION,
    derive_retrieval_study,
    expected_retrieval_matrix,
    write_retrieval_study,
)
from .runner import run_experiment
from .scenarios import ScenarioDefinition, ScenarioInstance, get_scenario, instantiate_scenario

SUITE_SUMMARY_SCHEMA = "contextra.suite-summary/1"
SUPPORTED_SUITE_TIERS = ("smoke", "core")


@dataclass(frozen=True, slots=True)
class SuiteEntry:
    """One reproducible workload inside a benchmark suite."""

    entry_id: str
    scenario_id: str
    source_kind: str
    source_spec: str
    seed: int | None
    split: str
    dimensions: Mapping[str, Json | FrozenJson]
    strategies: tuple[str, ...]
    config_overrides: Mapping[str, Json | FrozenJson]
    notes: str

    def __post_init__(self) -> None:
        try:
            eid = nonempty(self.entry_id)
            nonempty(self.source_spec)
        except ValueError:
            raise ScenarioError("suite: entry_id and source_spec must be non-empty text") from None
        if (
            eid in {".", ".."}
            or "/" in eid
            or "\\" in eid
            or not all(ch.isalnum() or ch in "-_." for ch in eid)
        ):
            raise ScenarioError(f"suite: entry_id {eid!r} must be a safe single path component")
        get_scenario(self.scenario_id)
        if self.source_kind not in {"builtin", "generator"}:
            raise ScenarioError(f"suite: invalid source_kind {self.source_kind!r}")
        if self.source_kind == "generator" and (type(self.seed) is not int or self.seed < 0):
            raise ScenarioError("suite: generator entries require non-negative int seed")
        if not self.strategies:
            raise ScenarioError("suite: entry requires at least one strategy")
        object.__setattr__(self, "dimensions", freeze_json(dict(self.dimensions)))
        object.__setattr__(self, "strategies", tuple(self.strategies))
        object.__setattr__(self, "config_overrides", freeze_json(dict(self.config_overrides)))

    def expected_observations(self) -> int:
        """Compute expected configured observations without executing generation providers."""
        if self.source_kind == "builtin":
            q_count = len(load_builtin_dataset(self.source_spec).questions)
        else:
            assert self.seed is not None
            workload = generate_scenario_dataset(
                self.scenario_id,
                seed=self.seed,
                split=self.split,
                dimensions=as_object(thaw_json(self.dimensions)),
            )
            q_count = len(workload.dataset.questions)
        return q_count * len(self.strategies)

    def to_dict(self) -> dict[str, Json]:
        return {
            "entry_id": self.entry_id,
            "scenario_id": self.scenario_id,
            "source_kind": self.source_kind,
            "source_spec": self.source_spec,
            "seed": self.seed,
            "split": self.split,
            "dimensions": thaw_json(self.dimensions),
            "strategies": list[Json](self.strategies),
            "config_overrides": thaw_json(self.config_overrides),
            "expected_observations": self.expected_observations(),
            "notes": self.notes,
        }


@dataclass(frozen=True, slots=True)
class BenchmarkSuite:
    """Versioned offline suite definition (`smoke` or `core`)."""

    suite_id: str
    tier: str
    version: str
    description: str
    entries: tuple[SuiteEntry, ...]
    limitations: tuple[str, ...]

    def __post_init__(self) -> None:
        try:
            nonempty(self.suite_id)
            nonempty(self.version)
            nonempty(self.description)
        except ValueError:
            raise ScenarioError("suite: suite_id, version, description must be non-empty") from None
        if self.tier not in SUPPORTED_SUITE_TIERS:
            raise ScenarioError(f"suite: unsupported tier {self.tier!r}")
        if not self.entries:
            raise ScenarioError("suite: suite must contain at least one entry")
        if len({e.entry_id for e in self.entries}) != len(self.entries):
            raise ScenarioError("suite: duplicate entry_id")

    def to_dict(self) -> dict[str, Json]:
        return {
            "suite_id": self.suite_id,
            "tier": self.tier,
            "version": self.version,
            "description": self.description,
            "entry_count": len(self.entries),
            "entries": [e.to_dict() for e in self.entries],
            "limitations": list[Json](self.limitations),
        }


@dataclass(frozen=True, slots=True)
class SuiteEntryExecution:
    """Observed artifacts and counts produced for one executed suite entry."""

    entry_id: str
    scenario_id: str
    definition_fingerprint: str
    instance_fingerprint: str
    run_id: str
    configured_observations: int
    completed_observations: int
    incompatible_observations: int
    failed_observations: int
    result_path: Path
    report_path: Path
    evaluation_path: Path | None
    evaluation_report_path: Path | None
    sufficiency_measured_rows: int | None
    evaluation_status: str
    strategies: tuple[str, ...]
    resource_budget: Mapping[str, Json | FrozenJson]
    execution_status: str = "executed"
    skipped_observations: int = 0
    interrupted_observations: int = 0
    has_result: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "strategies", tuple(self.strategies))
        object.__setattr__(self, "resource_budget", freeze_json(dict(self.resource_budget)))

    def to_summary_dict(self, base_dir: Path) -> dict[str, Json]:
        def _rel(p: Path | None) -> str | None:
            return p.relative_to(base_dir).as_posix() if p is not None else None

        return {
            "entry_id": self.entry_id,
            "scenario_id": self.scenario_id,
            "definition_fingerprint": self.definition_fingerprint,
            "instance_fingerprint": self.instance_fingerprint,
            "execution_status": self.execution_status,
            "run_id": self.run_id if self.has_result else None,
            "strategies": list[Json](self.strategies),
            "resource_budget": thaw_json(self.resource_budget),
            "configured_observations": self.configured_observations,
            "completed_observations": self.completed_observations,
            "incompatible_observations": self.incompatible_observations,
            "failed_observations": self.failed_observations,
            "skipped_observations": self.skipped_observations,
            "interrupted_observations": self.interrupted_observations,
            "result_path": _rel(self.result_path) if self.has_result else None,
            "report_path": _rel(self.report_path) if self.has_result else None,
            "evaluation_path": _rel(self.evaluation_path),
            "evaluation_report_path": _rel(self.evaluation_report_path),
            "sufficiency_measured_rows": self.sufficiency_measured_rows,
            "evaluation_status": self.evaluation_status,
        }


@dataclass(frozen=True, slots=True)
class SuiteRunResult:
    """Published offline execution summary of a BenchmarkSuite run."""

    schema: str
    suite_id: str
    tier: str
    evaluated: bool
    output_dir: Path
    summary_path: Path
    report_path: Path
    entries: tuple[SuiteEntryExecution, ...]
    limitations: tuple[str, ...]
    snapshot: str

    def to_dict(self) -> dict[str, Json]:
        from .jsonio import loads

        return as_object(loads(self.snapshot))


def _build_builtin_suites() -> tuple[BenchmarkSuite, ...]:
    smoke_entries = (
        SuiteEntry(
            entry_id="smoke-ref001-curated",
            scenario_id="ref-001-small-monolingual",
            source_kind="builtin",
            source_spec="reference-v1",
            seed=None,
            split="evaluation",
            dimensions={},
            strategies=("full_context", "lexical_rag", "hybrid"),
            config_overrides={
                "context_window_tokens": 8192,
                "full_context_max_tokens": 1630,
                "top_k": 3,
            },
            notes="Curated reference-v1 offline regression workload.",
        ),
        SuiteEntry(
            entry_id="smoke-ref005-multi-doc",
            scenario_id="ref-005-multi-doc-evidence",
            source_kind="generator",
            source_spec="ref-005-multi-doc-evidence",
            seed=101,
            split="evaluation",
            dimensions={
                "document_count": 4,
                "question_count": 2,
                "evidence_docs_per_question": 2,
                "include_alternative_route": True,
            },
            strategies=("full_context", "lexical_rag", "hybrid"),
            config_overrides={
                "context_window_tokens": 8192,
                "full_context_max_tokens": 1630,
                "top_k": 2,
            },
            notes="Multi-document aggregation with split and consolidated verification routes.",
        ),
        SuiteEntry(
            entry_id="smoke-ref011-abstention",
            scenario_id="ref-011-no-answer-abstention",
            source_kind="generator",
            source_spec="ref-011-no-answer-abstention",
            seed=102,
            split="evaluation",
            dimensions={
                "document_count": 4,
                "answerable_count": 1,
                "unanswerable_count": 2,
                "near_sufficient_traps": 1,
            },
            strategies=("full_context", "lexical_rag", "hybrid"),
            config_overrides={
                "context_window_tokens": 8192,
                "full_context_max_tokens": 1630,
                "top_k": 3,
            },
            notes="Abstention discipline and near-sufficient distractor traps.",
        ),
    )

    core_entries = (
        SuiteEntry(
            entry_id="core-ref001-curated",
            scenario_id="ref-001-small-monolingual",
            source_kind="builtin",
            source_spec="reference-v1",
            seed=None,
            split="evaluation",
            dimensions={},
            strategies=("full_context", "lexical_rag", "dense_rag", "hybrid"),
            config_overrides={
                "context_window_tokens": 8192,
                "full_context_max_tokens": 1630,
                "top_k": 3,
            },
            notes="Curated reference-v1 across Full Context, BM25, Offline Dense, and Hybrid.",
        ),
        SuiteEntry(
            entry_id="core-ref002-curated-semantic",
            scenario_id="ref-002-semantic-search",
            source_kind="builtin",
            source_spec="semantic-v1",
            seed=None,
            split="evaluation",
            dimensions={},
            strategies=("full_context", "lexical_rag", "dense_rag", "hybrid"),
            config_overrides={
                "context_window_tokens": 8192,
                "full_context_max_tokens": 1630,
                "top_k": 3,
            },
            notes="Curated semantic-v1 paraphrases with offline dense embedding retrieval.",
        ),
        SuiteEntry(
            entry_id="core-ref001-generated",
            scenario_id="ref-001-small-monolingual",
            source_kind="generator",
            source_spec="ref-001-small-monolingual",
            seed=201,
            split="evaluation",
            dimensions={"corpus_size_band": "tiny", "document_count": 8, "unanswerable_count": 2},
            strategies=("full_context", "lexical_rag", "dense_rag", "hybrid"),
            config_overrides={
                "context_window_tokens": 8192,
                "full_context_max_tokens": 1630,
                "top_k": 3,
            },
            notes="Seeded REF-001 workload with evaluation-split isolation and v2 sufficiency.",
        ),
        SuiteEntry(
            entry_id="core-ref002-generated",
            scenario_id="ref-002-semantic-search",
            source_kind="generator",
            source_spec="ref-002-semantic-search",
            seed=202,
            split="evaluation",
            dimensions={"corpus_size_band": "tiny", "document_count": 8, "unanswerable_count": 2},
            strategies=("full_context", "lexical_rag", "dense_rag", "hybrid"),
            config_overrides={
                "context_window_tokens": 8192,
                "full_context_max_tokens": 1630,
                "top_k": 3,
            },
            notes="Seeded REF-002 controlled monolingual paraphrase search.",
        ),
        SuiteEntry(
            entry_id="core-ref003-exact-identifier",
            scenario_id="ref-003-exact-identifier",
            source_kind="generator",
            source_spec="ref-003-exact-identifier",
            seed=203,
            split="evaluation",
            dimensions={"document_count": 8, "near_match_ratio": 0.5},
            strategies=("full_context", "lexical_rag", "hybrid"),
            config_overrides={
                "context_window_tokens": 8192,
                "full_context_max_tokens": 1630,
                "top_k": 3,
            },
            notes="Exact alphanumeric identifier lookup amidst near-match decoys.",
        ),
        SuiteEntry(
            entry_id="core-ref005-multi-doc",
            scenario_id="ref-005-multi-doc-evidence",
            source_kind="generator",
            source_spec="ref-005-multi-doc-evidence",
            seed=204,
            split="evaluation",
            dimensions={
                "document_count": 6,
                "question_count": 3,
                "evidence_docs_per_question": 2,
                "include_alternative_route": True,
            },
            strategies=("full_context", "lexical_rag", "hybrid"),
            config_overrides={
                "context_window_tokens": 8192,
                "full_context_max_tokens": 1630,
                "top_k": 2,
            },
            notes="Multi-document conjunctive evidence plus alternative consolidated route.",
        ),
        SuiteEntry(
            entry_id="core-ref008-needle-in-budget",
            scenario_id="ref-008-needle-in-haystack",
            source_kind="generator",
            source_spec="ref-008-needle-in-haystack",
            seed=205,
            split="evaluation",
            dimensions={"document_count": 3, "target_doc_chars": 600, "needle_depth": 0.5},
            strategies=("full_context", "lexical_rag", "hybrid"),
            config_overrides={
                "context_window_tokens": 4096,
                "full_context_max_tokens": 3000,
                "top_k": 2,
            },
            notes="Baseline mid-depth needle placement fitting within Full Context budget.",
        ),
        SuiteEntry(
            entry_id="core-ref008-needle-overflow",
            scenario_id="ref-008-needle-in-haystack",
            source_kind="generator",
            source_spec="ref-008-needle-in-haystack",
            seed=206,
            split="evaluation",
            dimensions={"document_count": 6, "target_doc_chars": 2400, "needle_depth": 0.75},
            strategies=("full_context", "lexical_rag", "hybrid"),
            config_overrides={
                "context_window_tokens": 2048,
                "full_context_max_tokens": 1630,
                "top_k": 2,
            },
            notes=(
                "Longer corpus overflowing 2048-token budget; Full Context records explicit "
                "incompatible observations without truncation."
            ),
        ),
        SuiteEntry(
            entry_id="core-ref009-distractor-heavy",
            scenario_id="ref-009-distractor-heavy",
            source_kind="generator",
            source_spec="ref-009-distractor-heavy",
            seed=207,
            split="evaluation",
            dimensions={
                "document_count": 8,
                "distractor_per_question": 2,
                "context_dependent_variants": True,
            },
            strategies=("full_context", "lexical_rag", "hybrid"),
            config_overrides={
                "context_window_tokens": 8192,
                "full_context_max_tokens": 1630,
                "top_k": 3,
            },
            notes="High distractor competition and cross-passage antecedent dependencies.",
        ),
        SuiteEntry(
            entry_id="core-ref011-abstention",
            scenario_id="ref-011-no-answer-abstention",
            source_kind="generator",
            source_spec="ref-011-no-answer-abstention",
            seed=208,
            split="evaluation",
            dimensions={
                "document_count": 6,
                "answerable_count": 2,
                "unanswerable_count": 3,
                "near_sufficient_traps": 2,
            },
            strategies=("full_context", "lexical_rag", "hybrid"),
            config_overrides={
                "context_window_tokens": 8192,
                "full_context_max_tokens": 1630,
                "top_k": 3,
            },
            notes="Abstention evaluation under near-sufficient distractor traps.",
        ),
    )

    shared_lims = (
        "offline_fixture_execution_only",
        "synthetic_workloads_verify_software_not_model_superiority",
        "budget_incompatibility_never_truncated",
    )
    return (
        BenchmarkSuite(
            suite_id="smoke",
            tier="smoke",
            version="1.0.0",
            description="Fast offline smoke suite spanning curated, multi-doc, and abstention.",
            entries=smoke_entries,
            limitations=shared_lims,
        ),
        BenchmarkSuite(
            suite_id="core",
            tier="core",
            version="1.0.0",
            description=(
                "Bounded core offline suite spanning curated and generated M6 scenarios "
                "(REF-001, 002, 003, 005, 008, 009, 011)."
            ),
            entries=core_entries,
            limitations=shared_lims,
        ),
        BenchmarkSuite(
            suite_id="cache",
            tier="smoke",
            version="1.0.0",
            description="Static REF-014 offline prefix reuse with paired Full Context.",
            entries=(
                SuiteEntry(
                    entry_id="cache-ref014-static",
                    scenario_id="ref-014-repeated-query-caching",
                    source_kind="generator",
                    source_spec="ref-014-repeated-query-caching",
                    seed=140,
                    split="evaluation",
                    dimensions={},
                    strategies=("full_context", "cag", "lexical_rag", "hybrid"),
                    config_overrides={},
                    notes="Four distinct questions over one synthetic unchanging corpus.",
                ),
            ),
            limitations=shared_lims + ("simulated_prefix_cache_only",),
        ),
        BenchmarkSuite(
            suite_id="multilingual",
            tier="core",
            version="1.0.0",
            description="Seven paired offline REF-004 language conditions.",
            entries=tuple(
                SuiteEntry(
                    entry_id=name,
                    scenario_id=REF004_SCENARIO,
                    source_kind="builtin",
                    source_spec=name,
                    seed=None,
                    split="evaluation",
                    dimensions={},
                    strategies=PRIMARY_STRATEGIES,
                    config_overrides={},
                    notes="Curated Tidal Workshop condition; linguistic review pending.",
                )
                for name in CONDITIONS
            ),
            limitations=shared_lims + ("lexical_fixture_only", "linguistic_review_pending"),
        ),
        BenchmarkSuite(
            suite_id="code",
            tier="core",
            version="1.0.0",
            description="Three packaged REF-007 Python and TypeScript repository snapshots.",
            entries=tuple(
                SuiteEntry(
                    entry_id=name,
                    scenario_id=REF007_SCENARIO,
                    source_kind="builtin",
                    source_spec=name,
                    seed=None,
                    split="evaluation",
                    dimensions={},
                    strategies=CODE_STRATEGIES,
                    config_overrides={
                        "context_window_tokens": 8192,
                        "full_context_max_tokens": 1630,
                        "top_k": 3,
                        "max_output_tokens": 256,
                    },
                    notes=(
                        "Packaged REF-007 repository snapshot; scientific review provisional; "
                        "code never executed."
                    ),
                )
                for name in CODE_DATASETS
            ),
            limitations=shared_lims
            + (
                "paragraph_v1_and_lexical_v1_only",
                "offline_extractive_json_format_limitation",
                "provisional_human_review_pending",
            ),
        ),
        BenchmarkSuite(
            suite_id=RETRIEVAL_SUITE_ID,
            tier="core",
            version=RETRIEVAL_SUITE_VERSION,
            description=(
                "Controlled 58-run M9 retrieval configuration ablation across N1, N2, C1, C2, C3 "
                "(774 scheduled observations)."
            ),
            entries=tuple(
                SuiteEntry(
                    entry_id=entry_id,
                    scenario_id=workload.scenario_id,
                    source_kind=workload.source_kind,
                    source_spec=workload.source_spec,
                    seed=workload.seed,
                    split=workload.split,
                    dimensions=workload.dimensions,
                    strategies=cell.strategies,
                    config_overrides={
                        "schema_version": cell.schema_version,
                        "context_window_tokens": 8192,
                        "max_output_tokens": 256,
                        "top_k": cell.top_k,
                        "generation_seed": 0,
                        **(
                            {
                                "segmentation": cell.segmentation,
                                "candidate_depth": cell.candidate_depth,
                                "reranker": cell.reranker,
                            }
                            if cell.schema_version == 2
                            else {}
                        ),
                        **(
                            {"chunk_size": cell.chunk_size, "chunk_overlap": cell.chunk_overlap}
                            if cell.chunk_size is not None and cell.chunk_overlap is not None
                            else {}
                        ),
                        **(
                            {"lexical_analyzer": cell.lexical_analyzer}
                            if cell.lexical_analyzer is not None
                            else {}
                        ),
                        **(
                            {"embedding_kind": cell.embedding_kind}
                            if cell.embedding_kind is not None
                            else {}
                        ),
                    },
                    notes=f"{workload.workload_id} {cell.cell_id}: {cell.contrast}",
                )
                for entry_id, workload, cell in expected_retrieval_matrix()
            ),
            limitations=shared_lims
            + (
                "offline_extractive_json_format_limitation",
                "provisional_human_review_pending",
                "no_m10_statistical_inference",
            ),
        ),
    )


BUILTIN_SUITES: tuple[BenchmarkSuite, ...] = _build_builtin_suites()
_SUITES_BY_ID = {s.suite_id: s for s in BUILTIN_SUITES}


def list_suites() -> tuple[BenchmarkSuite, ...]:
    """Return built-in reproducible offline benchmark suites (`smoke`, `core`)."""
    return BUILTIN_SUITES


def get_suite(suite_id: str) -> BenchmarkSuite:
    """Look up a built-in BenchmarkSuite by exact identifier."""
    found = _SUITES_BY_ID.get(suite_id)
    if found is None:
        raise ScenarioError(f"suite: unknown suite {suite_id!r}")
    return found


def _build_entry_config(
    entry: SuiteEntry,
    *,
    dataset_source: str,
    is_builtin: bool,
) -> ExperimentConfig:
    overrides = as_object(thaw_json(entry.config_overrides))
    schema_raw = overrides.get("schema_version", 1)
    window_raw = overrides.get("context_window_tokens", 8192)
    top_k_raw = overrides.get("top_k", 3)
    max_out_raw = overrides.get("max_output_tokens", 256)
    seed_raw = overrides.get("generation_seed", entry.seed or 0)
    if (
        type(schema_raw) is not int
        or type(window_raw) is not int
        or type(top_k_raw) is not int
        or type(max_out_raw) is not int
        or type(seed_raw) is not int
    ):
        raise ScenarioError("suite: resource budget overrides must be non-bool integers")
    raw: dict[str, Json] = {
        "schema_version": schema_raw,
        "dataset": {"builtin": dataset_source} if is_builtin else {"path": dataset_source},
        "strategies": {"enabled": list[Json](entry.strategies)},
        "rag": {"top_k": top_k_raw},
        "generation": {
            "temperature": 0.0,
            "max_output_tokens": max_out_raw,
            "seed": seed_raw,
        },
        "budget": {"context_window_tokens": window_raw},
        "provider": {"kind": "offline"},
    }
    if is_builtin and entry.scenario_id == REF004_SCENARIO and dataset_source in CONDITIONS:
        raw["prompt"] = {"instructions": language_instruction(CONDITIONS[dataset_source][2])}
    elif is_builtin and entry.scenario_id == REF007_SCENARIO and dataset_source in CODE_DATASETS:
        raw["prompt"] = {"instructions": CODE_SYSTEM_PROMPT}
    if schema_raw == 2:
        retrieval_tbl: dict[str, Json] = {
            "segmentation": overrides["segmentation"],
            "candidate_depth": overrides["candidate_depth"],
            "reranker": overrides["reranker"],
        }
        if "chunk_size" in overrides:
            retrieval_tbl["chunk_size"] = overrides["chunk_size"]
        if "chunk_overlap" in overrides:
            retrieval_tbl["chunk_overlap"] = overrides["chunk_overlap"]
        if "lexical_analyzer" in overrides:
            retrieval_tbl["lexical_analyzer"] = overrides["lexical_analyzer"]
        raw["retrieval"] = retrieval_tbl
    if "hybrid" in entry.strategies:
        raw_fc = overrides.get("full_context_max_tokens", min(1630, window_raw))
        if type(raw_fc) is not int:
            raise ScenarioError("suite: full_context_max_tokens override must be integer")
        raw["hybrid"] = {"full_context_max_tokens": raw_fc}
    if "dense_rag" in entry.strategies or "fusion_rag" in entry.strategies:
        raw["embedding"] = {"kind": overrides.get("embedding_kind", "offline")}
    try:
        return ExperimentConfig.from_dict(raw)
    except ConfigError as error:
        raise ScenarioError(f"suite: invalid entry configuration ({error})") from None


def _effective_budget_view(config: ExperimentConfig) -> dict[str, Json]:
    eff = config.effective_config()
    budget_view: dict[str, Json] = {
        "context_window_tokens": as_object(eff["budget"])["context_window_tokens"],
        "max_output_tokens": as_object(eff["generation"])["max_output_tokens"],
        "top_k": as_object(eff["rag"])["top_k"],
    }
    if "hybrid" in eff:
        budget_view["full_context_max_tokens"] = as_object(eff["hybrid"])["full_context_max_tokens"]
    if config.schema_version == 2:
        budget_view["schema_version"] = 2
        budget_view["retrieval"] = eff["retrieval"]
    return budget_view


def _write_new_suite_file(directory: int, name: str, data: bytes) -> None:
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(name, flags, 0o600, dir_fd=directory)
    try:
        view = memoryview(data)
        written = 0
        while written < len(view):
            written += os.write(fd, view[written:])
    finally:
        os.close(fd)


def _render_suite_markdown(
    suite: BenchmarkSuite,
    executed: tuple[SuiteEntryExecution, ...],
    evaluated: bool,
) -> str:
    lines = [
        f"# Contextra Offline Suite Report: `{terminal_label(suite.suite_id)}`",
        "",
        f"- Tier: `{terminal_label(suite.tier)}` (version {terminal_label(suite.version)})",
        f"- Description: {terminal_label(suite.description)}",
        f"- Evaluated (`eval-v2` / `evaluation/2`): `{str(evaluated).lower()}`",
        "",
        "## Executed Entries",
        "",
        "| Entry | Scenario | Configured | Completed | Incompatible | Failed | Eval Status |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in executed:
        lines.append(
            f"| {terminal_label(item.entry_id)} | {terminal_label(item.scenario_id)} | "
            f"{item.configured_observations} | {item.completed_observations} | "
            f"{item.incompatible_observations} | {item.failed_observations} | "
            f"{terminal_label(item.evaluation_status)} |"
        )
    lines.extend(["", "## Limitations", ""])
    for lim in suite.limitations:
        lines.append(f"- {terminal_label(lim)}")
    lines.append("")
    return "\n".join(lines)


def _ensure_new_suite_dir(dest: Path) -> None:
    if not str(dest).strip() or not dest.parts or ".." in dest.parts:
        raise ScenarioError("output: unsafe or invalid suite destination directory")
    anchor = dest.anchor
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    parts = [p for p in dest.parts[bool(anchor) :] if p not in ("", ".")]
    if not parts:
        raise ScenarioError(
            "output: suite destination directory already exists or cannot be created"
        )
    try:
        fd = os.open(anchor or ".", flags)
    except OSError:
        raise ScenarioError(
            "output: suite destination directory already exists or cannot be created"
        ) from None
    try:
        for part in parts[:-1]:
            try:
                child = os.open(part, flags, dir_fd=fd)
            except FileNotFoundError:
                os.mkdir(part, 0o755, dir_fd=fd)
                child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        os.mkdir(parts[-1], 0o755, dir_fd=fd)
    except OSError:
        raise ScenarioError(
            "output: suite destination directory already exists or cannot be created"
        ) from None
    finally:
        os.close(fd)


def _resolve_entry_metadata(
    entry: SuiteEntry,
    entry_dir: Path,
    definition: ScenarioDefinition,
    *,
    evaluate: bool,
) -> tuple[Dataset, ScenarioInstance, ExperimentConfig]:
    if entry.source_kind == "builtin":
        dataset = load_builtin_dataset(entry.source_spec)
        b_prof = (
            load_builtin_reference_profile(entry.source_spec, dataset=dataset)
            if evaluate and (entry.source_spec in CONDITIONS or entry.source_spec in CODE_DATASETS)
            else None
        )
        instance = instantiate_scenario(
            definition,
            dataset,
            instance_id=entry.entry_id,
            dimensions=as_object(thaw_json(entry.dimensions)),
            reference_profile=b_prof,
        )
        cfg = _build_entry_config(entry, dataset_source=entry.source_spec, is_builtin=True)
        return dataset, instance, cfg
    assert entry.seed is not None
    workload_meta = _raw_generate_scenario_dataset(
        entry.scenario_id,
        seed=entry.seed,
        split=entry.split,
        dimensions=as_object(thaw_json(entry.dimensions)),
    )
    cfg = _build_entry_config(entry, dataset_source=str(entry_dir / "dataset"), is_builtin=False)
    return workload_meta.dataset, workload_meta.scenario_instance, cfg


def run_suite(
    suite_or_id: BenchmarkSuite | str,
    output_dir: str | Path,
    *,
    evaluate: bool = False,
) -> SuiteRunResult:
    """Execute an offline BenchmarkSuite sequentially and write suite summary artifacts."""
    suite = get_suite(suite_or_id) if isinstance(suite_or_id, str) else suite_or_id
    if type(suite) is not BenchmarkSuite:
        raise ScenarioError("suite: expected BenchmarkSuite or suite_id string")
    if type(evaluate) is not bool:
        raise ScenarioError("suite: evaluate must be boolean")

    dest = Path(output_dir)
    if not str(output_dir).strip():
        raise ScenarioError("output: destination directory is empty")

    # Validate entry configurations BEFORE reserving or writing output_dir
    for entry in suite.entries:
        placeholder_source = entry.source_spec if entry.source_kind == "builtin" else str(dest)
        _build_entry_config(
            entry,
            dataset_source=placeholder_source,
            is_builtin=(entry.source_kind == "builtin"),
        )

    _ensure_new_suite_dir(dest)

    executed: list[SuiteEntryExecution] = []
    paired = suite == get_suite("multilingual") and evaluate
    language_reports: list[LanguageReport] = []
    interrupted_pending = False
    raised_interrupt: KeyboardInterrupt | None = None

    for entry in suite.entries:
        entry_dir = dest / entry.entry_id
        definition: ScenarioDefinition = get_scenario(entry.scenario_id)
        if interrupted_pending:
            dataset, instance, cfg = _resolve_entry_metadata(
                entry, entry_dir, definition, evaluate=evaluate
            )
            executed.append(
                SuiteEntryExecution(
                    entry_id=entry.entry_id,
                    scenario_id=entry.scenario_id,
                    definition_fingerprint=definition.fingerprint,
                    instance_fingerprint=instance.fingerprint,
                    run_id="",
                    configured_observations=len(dataset.questions) * len(entry.strategies),
                    completed_observations=0,
                    incompatible_observations=0,
                    failed_observations=0,
                    result_path=entry_dir,
                    report_path=entry_dir,
                    evaluation_path=None,
                    evaluation_report_path=None,
                    sufficiency_measured_rows=None,
                    evaluation_status="omitted_unstarted",
                    strategies=entry.strategies,
                    resource_budget=_effective_budget_view(cfg),
                    execution_status="unstarted",
                    skipped_observations=0,
                    interrupted_observations=0,
                    has_result=False,
                )
            )
            continue

        entry_dir.mkdir(parents=False, exist_ok=False)
        workload: GeneratedWorkload | None = None
        builtin_profile = None
        opt_dataset: Dataset | None = None
        opt_instance: ScenarioInstance | None = None
        opt_config: ExperimentConfig | None = None
        runs_root = entry_dir / "runs"
        try:
            if entry.source_kind == "builtin":
                opt_dataset = load_builtin_dataset(entry.source_spec)
                if evaluate and (
                    entry.source_spec in CONDITIONS or entry.source_spec in CODE_DATASETS
                ):
                    builtin_profile = load_builtin_reference_profile(
                        entry.source_spec, dataset=opt_dataset
                    )
                opt_instance = instantiate_scenario(
                    definition,
                    opt_dataset,
                    instance_id=entry.entry_id,
                    dimensions=as_object(thaw_json(entry.dimensions)),
                    reference_profile=builtin_profile,
                )
                opt_config = _build_entry_config(
                    entry, dataset_source=entry.source_spec, is_builtin=True
                )
            else:
                assert entry.seed is not None
                workload = generate_scenario_dataset(
                    entry.scenario_id,
                    seed=entry.seed,
                    split=entry.split,
                    dimensions=as_object(thaw_json(entry.dimensions)),
                )
                opt_dataset = workload.dataset
                opt_instance = workload.scenario_instance
                opt_config = _build_entry_config(
                    entry, dataset_source=str(entry_dir / "dataset"), is_builtin=False
                )
                eff_window = as_object(opt_config.effective_config()["budget"])[
                    "context_window_tokens"
                ]
                assert type(eff_window) is int
                ds_dir = write_generated_dataset(
                    workload,
                    entry_dir / "dataset",
                    context_window_tokens=eff_window,
                )
                opt_config = _build_entry_config(
                    entry, dataset_source=str(ds_dir), is_builtin=False
                )

            result = run_experiment(opt_config, output_dir=runs_root)
        except KeyboardInterrupt as exc:
            raised_interrupt = exc
            interrupted_pending = True
            if opt_dataset is None or opt_instance is None or opt_config is None:
                opt_dataset, opt_instance, opt_config = _resolve_entry_metadata(
                    entry, entry_dir, definition, evaluate=evaluate
                )
            configured_n = len(opt_dataset.questions) * len(entry.strategies)
            executed.append(
                SuiteEntryExecution(
                    entry_id=entry.entry_id,
                    scenario_id=entry.scenario_id,
                    definition_fingerprint=definition.fingerprint,
                    instance_fingerprint=opt_instance.fingerprint,
                    run_id="",
                    configured_observations=configured_n,
                    completed_observations=0,
                    incompatible_observations=0,
                    failed_observations=0,
                    result_path=entry_dir,
                    report_path=entry_dir,
                    evaluation_path=None,
                    evaluation_report_path=None,
                    sufficiency_measured_rows=None,
                    evaluation_status="interrupted",
                    strategies=entry.strategies,
                    resource_budget=_effective_budget_view(opt_config),
                    execution_status="interrupted",
                    skipped_observations=0,
                    interrupted_observations=configured_n,
                    has_result=False,
                )
            )
            continue

        run_id = as_string(result.run["run_id"])
        result_path = runs_root / run_id / "result.json"
        report_path = runs_root / run_id / "report.md"

        obs_list = [as_object(o) for o in as_array(result.to_dict()["observations"])]
        completed_n = sum(1 for o in obs_list if o["status"] == "completed")
        incompatible_n = sum(1 for o in obs_list if o["status"] == "incompatible")
        failed_n = sum(1 for o in obs_list if o["status"] == "failed")
        skipped_n = sum(1 for o in obs_list if o["status"] == "skipped")
        interrupted_n = sum(1 for o in obs_list if o["status"] == "interrupted")
        entry_interrupted = result.run.get("status") == "interrupted" or interrupted_n > 0
        if entry_interrupted:
            interrupted_pending = True

        eval_path: Path | None = None
        eval_md_path: Path | None = None
        suf_measured: int | None = None
        eval_status = (
            "omitted_evaluation_not_requested"
            if entry.scenario_id in (REF004_SCENARIO, REF007_SCENARIO)
            else "skipped"
        )
        try:
            # Confirm concise result report renders cleanly without throwing
            render_report(result)
            if evaluate:
                profile = workload.reference_profile if workload is not None else builtin_profile
                if profile is not None:
                    assert opt_dataset is not None
                    if builtin_profile is not None and entry.source_spec in CONDITIONS:
                        language_report, artifact = _derive(result_path, opt_dataset, profile)
                        write_language_report(language_report, entry_dir / "language")
                        if paired:
                            language_reports.append(language_report)
                    else:
                        artifact = evaluate_result(
                            result_path,
                            dataset=opt_dataset,
                            profile=profile,
                            evaluator="eval-v2",
                        )
                        if entry.source_spec in CODE_DATASETS:
                            code_profile = load_builtin_code_profile(
                                entry.source_spec,
                                dataset=opt_dataset,
                                reference_profile=profile,
                            )
                            code_report = derive_code_report(
                                result_path,
                                dataset=opt_dataset,
                                reference_profile=profile,
                                code_profile=code_profile,
                            )
                            write_code_report(code_report, entry_dir / "code")
                    eval_data = artifact.to_dict()
                    suf_measured = sum(
                        1
                        for r in as_array(eval_data["rows"])
                        if as_object(as_object(r).get("sufficiency", {})).get("state") == "measured"
                    )
                    eval_dir = entry_dir / "evaluation"
                    eval_path = write_evaluation(artifact, eval_dir)
                    eval_md_path = eval_dir / "evaluation.md"
                    eval_status = "evaluated_v2"
                else:
                    eval_status = "omitted_no_builtin_profile"
        except KeyboardInterrupt as exc:
            raised_interrupt = exc
            interrupted_pending = True
            eval_path = None
            eval_md_path = None
            suf_measured = None
            eval_status = "interrupted"

        budget_view = _effective_budget_view(opt_config)
        executed.append(
            SuiteEntryExecution(
                entry_id=entry.entry_id,
                scenario_id=entry.scenario_id,
                definition_fingerprint=definition.fingerprint,
                instance_fingerprint=opt_instance.fingerprint,
                run_id=run_id,
                configured_observations=len(obs_list),
                completed_observations=completed_n,
                incompatible_observations=incompatible_n,
                failed_observations=failed_n,
                result_path=result_path,
                report_path=report_path,
                evaluation_path=eval_path,
                evaluation_report_path=eval_md_path,
                sufficiency_measured_rows=suf_measured,
                evaluation_status=eval_status,
                strategies=entry.strategies,
                resource_budget=budget_view,
                execution_status="interrupted" if entry_interrupted else "executed",
                skipped_observations=skipped_n,
                interrupted_observations=interrupted_n,
            )
        )

    if paired:
        try:
            _write_suite_companion(language_reports, dest / "language")
        except KeyboardInterrupt as exc:
            if raised_interrupt is None:
                raised_interrupt = exc
    exec_tuple = tuple(executed)
    base_payload: dict[str, Json] = {
        "schema": SUITE_SUMMARY_SCHEMA,
        "suite_id": suite.suite_id,
        "tier": suite.tier,
        "suite_version": suite.version,
        "evaluated": evaluate,
        "entry_count": len(exec_tuple),
        "entries": [item.to_summary_dict(dest) for item in exec_tuple],
        "limitations": list[Json](suite.limitations),
    }
    base_payload["content_sha256"] = fingerprint(base_payload)
    snap = canonical(base_payload)
    summary_bytes = (snap + "\n").encode("utf-8")
    if len(summary_bytes) > MAX_SUITE_BYTES:
        raise ScenarioError("suite: summary output exceeds MAX_SUITE_BYTES")

    report_md = _render_suite_markdown(suite, exec_tuple, evaluate)
    report_bytes = report_md.encode("utf-8")

    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        dir_fd = os.open(dest, flags)
    except OSError:
        raise ScenarioError("output: cannot open suite output directory safely") from None
    try:
        _write_new_suite_file(dir_fd, "suite_summary.json", summary_bytes)
        _write_new_suite_file(dir_fd, "suite_report.md", report_bytes)
    except OSError as exc:
        raise ScenarioError(f"output: failed writing suite summary ({exc})") from None
    finally:
        os.close(dir_fd)

    if suite.suite_id == RETRIEVAL_SUITE_ID and evaluate:
        study = derive_retrieval_study(dest)
        write_retrieval_study(study, dest)

    if raised_interrupt is not None:
        raise raised_interrupt

    return SuiteRunResult(
        schema=SUITE_SUMMARY_SCHEMA,
        suite_id=suite.suite_id,
        tier=suite.tier,
        evaluated=evaluate,
        output_dir=dest,
        summary_path=dest / "suite_summary.json",
        report_path=dest / "suite_report.md",
        entries=exec_tuple,
        limitations=suite.limitations,
        snapshot=snap,
    )
