# Changelog

All notable changes to Contextra are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added — Feature 006 / M5: Reporting, Comparison and Portable Exports
- **Unified Single-Run Projection (`project_run`, `load_projection`, `contextra inspect`)**:
  - Added canonical `contextra.reporting_projection/1` schema separating explicit `"recorded_inspection"` tier (from saved `result/1|2|3` bytes alone) and `"verified_join"` tier (source-bound dataset with optional `eval-v2` and `contextra.economics/1` verification) without silent downgrade or duplicate computation.
  - Added `eval-v2` outcome and delivered coverage preservation (`document_coverage`, `passage_coverage`, including Full Context), exact profile fingerprint and Hybrid routing cap disclosure, full `pricing_scope` preservation (`basis_kind`, `excluded_triggers`, `unused_bindings`, safe `bindings_summary`, rates, fixed charges, `modeled_assumptions`), six-category `by_category` breakdowns, ledger/lifecycle ownership (`owns_fixed_and_prep`), workload/strategy preparation scope, `zero_origin` retention on `not_applicable`, mixed token origin preservation, isolated `Decimal` arithmetic (`prec=64`, `ROUND_HALF_EVEN`), closed allowlisted normalization, report-local aliases, and domain-separated `match_digests`.
- **Compatibility-Aware Multi-Run Comparison (`compare_runs`, `load_comparison`, `contextra compare`)**:
  - Added `contextra.comparison/1` comparing `2..16` runs/projections aligned by `question_match_digest` across 7 metric families (`answer_evidence_quality`, `retrieval_coverage_rank`, `execution_status`, `token_usage`, `latency`, `complete_modeled_cost`, `cost_per_success`) with explicit `controlled`, `recorded_identity`, and `exploratory` classifications, pricing-basis/category compatibility gating, strict contradictory-state rejection on suppressed rows, and closed `suppression_reasons`.
- **Safe Format Exporters & Atomic Portable Bundles (`render_*`, `write_export_bundle`, `verify_bundle`, `contextra export`, `contextra verify`)**:
  - Added formula-safe typed CSV (`render_projection_csv`, `render_comparison_csv`), context-escaped Markdown (`render_projection_markdown`, `render_comparison_markdown`), and strict static CSP accessible offline HTML5 (`render_projection_html`, `render_comparison_html`).
  - Added exclusive no-replace POSIX `O_NOFOLLOW`/`os.link` publication with mandatory post-publication `verify_bundle` verification for exact 5-file portable bundles (`report.json`, `report.csv`, `report.md`, `report.html`, `manifest.json` under `contextra.export_bundle/1`) and offline bundle verification reporting explicit `integrity_scope = "manifest_consistency_only_not_source_authenticity"`.
  - Enforced finite input/output/row/question/cell/depth bounds (`ReportingLimits` / `ReportingError`), strict recursive schema/provenance/comparison validation, immutable single-read source/artifact snapshots, UTF-8, duplicate-key, and non-finite JSON rejection.
- **Documentation & Examples**:
  - Added `docs/` user documentation suite (`getting-started.md`, `cli-reference.md`, `python-api.md`, `schemas-and-metrics.md`, `security-privacy-and-exports.md`, `troubleshooting.md`), `examples/reporting_offline_demo.py`, M3 historical edition banners in `assets/tutorials/`, and M5 CI offline checks.

### Previously Implemented Foundation & Benchmarking Increments (M0–M4)
- **M4 — Expanded Evaluation & Workload Economics**: `eval-v2` compositional component evaluation (`contextra.reference-profile/1`, `contextra.evaluation/1`, `evaluate`) and source-bound retrospective workload economics (`contextra.pricing/1`, `contextra.economics/1`, `economics`).
- **M3 — Hybrid Knowledge Delivery**: Deterministic routing between complete-context delivery and lexical retrieval (`contextra.result/3`), budget checks, and route-aware resource attribution.
- **M2 — Provider & Dense Retrieval Extensions**: Offline hash-BoW and opt-in Ollama embedding adapters, exact in-memory dense retrieval, `contextra.result/2`, and `semantic-v1` workload.
- **M0 + M1 — Foundation & First Comparison**: Clean Python 3.11+ zero-dependency `contextra` package, `reference-v1` dataset, Full Context vs BM25 lexical RAG runner, deterministic offline and opt-in OpenAI-compatible adapters, `validate-dataset`, `run`, and `report`.
