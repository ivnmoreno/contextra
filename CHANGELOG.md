# Changelog

All notable changes to Contextra are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - Statistical & Operational Research Preview

Covers accepted M0–M11, adding M10 statistical analysis and M11 operational benchmarking to the historical v0.1.0 baseline. M10 and M11 are integrated through PRs #18 and #20. M11 preserves 1,105 passing offline tests (85.08% reported branch-aware coverage), 39 applicable independent acceptance passes, and nine successful CI jobs. These are engineering results, not live-provider performance or scientific superiority claims. REF-013–REF-015 remain partial profiles; REF-004 A05 and REF-007 human certifications remain pending. The historical v0.1.0 tag and Research Academy PDF are unchanged.

### Added — Feature 014: Operational Benchmarks (M11)

- Added zero-dependency operational benchmarking module `contextra.operations` (`OPERATIONAL_PLAN_SCHEMA`, `OPERATIONAL_STUDY_SCHEMA`, `OperationalPlan`, `OperationalStudy`, `OperationalAuthorization`, `OperationsError`, `load_operational_plan`, `run_operational_study`, `load_operational_study`, `verify_operational_study`, `render_operational_study_markdown`, `write_operational_study`) backed by pure `operational_metrics.py`, `operational_model.py`, and `operational_transport.py`.
- Implemented curated two-epoch `REF-013` immutable snapshots (`ref013-epoch1-v1`, `ref013-epoch2-v1` with `reference-profile/2` profiles and `ref013-provenance.md`), deterministic `compute_snapshot_diff` (added/removed/changed/unchanged/order/metadata/annotations-only), `rebuild-v1` epoch barriers, fail-closed preparation error propagation without stale fallback, and honest `partial` operational status updates for `ref-013-frequent-updates`, `ref-014-repeated-query-caching`, and `ref-015-high-volume-concurrency`.
- Implemented bounded closed-loop isolated execution lanes (`<= 16` active lanes via `ThreadPoolExecutor`), condition-wide nanosecond `min-inter-start-ns-v1` pacing with cross-condition provider cooldowns, opt-in conservative `capped-exponential-backoff-v1` retries for `rate_limit` (`HTTP 429` with RFC 9110 delta-seconds and HTTP-date `Retry-After` normalization without raw header/body leakage), three-layer invocation-time external/loopback consent checks, atomic permit and fatal auth/access barriers, cooperative interruption/deadline drain, `REF-014` synthetic-clock cache regimes (exact `300s` TTL expiry and same-simulator invalidation vs session reset while preserving `result/4` `cache.attempt` semantics), half-open interval concurrency sweeps, Hyndman–Fan type-7 latency distributions, exact `10^-24` operational economics, atomic bundle publication/rollback, source replay verification, `contextra operate` CLI, `examples/operations_offline_demo.py`, and M11 documentation + canonical `assets/tutorials/tutorial.html` chapter (preserving `v0.1.0`, zero new runtime dependencies, `result/1`–`result/5`, M10 contracts, and pending REF-004 A05 / REF-007 human reviews).

### Added — Feature 013: Statistical Analysis and Inference (M10)

- Added zero-dependency declarative statistical analysis module `contextra.statistics` (`AnalysisPlan`, `StatisticalAnalysis`, `StatisticsError`, `load_analysis_plan`, `derive_analysis`, `load_analysis`, `verify_analysis`, `render_analysis_markdown`, `write_analysis`) and schemas `contextra.analysis-plan/1` and `contextra.statistical-analysis/1`.
- Added source-bound admission of `contextra.result/1`–`result/5`, `reference-profile/1|2`, `code-profile/1`, `evaluation/1|2`, `pricing/1|2` + `economics/1|2` (retaining fail-closed rejection of `result/5` in generic economics), and verified M9 `retrieval` suites (`allow_incomplete` partial/interrupted suite reconciliation), preserving scheduled populations, missingness, `scheduled_success` unknown-evaluator bounds, binary sensitivity bounds, and cluster/question/block unit reduction.
- Added fail-closed comparability and scientific eligibility gating distinguishing `descriptive_only` from eligible external `conditional_inference` (downgrading built-ins, synthetic generators, offline fixtures, provisional REF-004/REF-007 artifacts, CAG sequences, M9 ablation suites, incomplete populations, and ratio estimands).
- Added exact and deterministic resampling methods: Hyndman–Fan type 7 quantiles, `python-random-random53-rejection-v1` RNG, `paired-unit-percentile-v1` bootstrap (`n >= 20` guard, `< 50` warning, degeneracy suppression), `mcnemar-exact-conditional-v1`, exact binary64 rational `paired-sign-flip-mean-v1` (exact enumeration for `n <= 16`, plus-one MC for `n > 16`), `holm-step-down-v1`, exact rational `linear-scoped-cost-v1` break-even modeling, and `conditional-point-pareto-v1` frontiers.
- Added CLI `contextra analyze PLAN.json --source-root DIR (--output-dir NEW_DIR | --verify FILE) [--format summary|json]`, atomic publication/rollback, symlink/FIFO/traversal hardening, canary isolation, and `examples/statistics_offline_demo.py` (with zero new runtime dependencies; REF-004 A05 and REF-007 provisional human scientific reviews remain pending).

## [0.1.0] - Public Research Preview

First public release candidate covering accepted milestones M0–M9. Includes the
canonical standalone tutorial, package metadata and manually gated distribution
workflow. Publication is subject to release authorization and package-index verification.
REF-004 A05 and REF-007 human scientific certifications remain outstanding.

### Added — Feature 012: Retrieval Configuration Experiments (M9)

- Added opt-in configuration `schema_version = 2` and single-strategy result contract `contextra.result/5` supporting configurable segmentation (`paragraph-v1`, `whitespace-window-v1` with non-whitespace `chunk_size` and `chunk_overlap`), identifier-aware lexical analysis (`identifier-v1` emitting `folded:`, `exact:`, and `part:` channels over the existing BM25 kernel), independent-mode dense retrieval reuse (`cosine-f64-v1`), unweighted Reciprocal Rank Fusion (`fusion_rag` via `rrf-v1`, constant `60`), and deterministic candidate-only reranking (`exact-token-coverage-v1` vs `none`) with separate `candidate_depth` (`C`) and delivered `top_k` (`k`).
- Extended source-bound offline replay, `eval-v2` (preserving invariant `reference-profile/2` span-union sufficiency, separating candidate/selected/delivered sufficiency diagnostics, and marking `whitespace-window-v1` legacy paragraph ranking `not_applicable` with `noncanonical_segmentation`), native `contextra report`, and `contextra code-report` for `contextra.result/5` while enforcing fail-closed rejection of `contextra.result/5` in legacy generic `economics`, `inspect`, `compare`, `export`, and `language-report`.
- Added the frozen 58-run, 774-observation offline `retrieval` benchmark suite across `N1`, `N2`, `C1`, `C2`, and `C3`, source-verified native study summary `contextra.retrieval-study/1` (`derive_retrieval_study`, `verify_retrieval_study`, `write_retrieval_study`, `load_retrieval_study`), CLI subcommands `contextra suite show` and `contextra suite summary`, and `examples/retrieval/` + `examples/retrieval_offline_demo.py` (with zero new runtime dependencies; REF-004 A05 and REF-007 provisional human scientific reviews remain pending).

### Added — Feature 011: Code Workloads (M8, REF-007)

- Packaged three immutable schema-2 repository snapshots (`ref007-python-r1-v1`, `ref007-python-r2-v1`, and `ref007-typescript-r1-v1`) covering original Apache-2.0 Python (`harbor-routing`) and TypeScript (`orchard-routing`) fixtures (48 questions total; Python revisions share paths and 16 identical questions with 4 controlled answer changes), marked `provisional` pending independent human scientific review.
- Enabled `ref-007-code-understanding` (`Family C`, schema `contextra.scenario-definition/1`) with bounded intrinsic dimensions, `code` offline benchmark suite (`192` scheduled observations across `full_context`, `lexical_rag`, `dense_rag`, and `hybrid`), read-only `view_code_lines`, and source-verified `contextra.code-profile/1` and `contextra.code-report/1` companions using strict `code-exact-v1` scoring and `cross_file_reasoning` multi-file route necessity without executing repository source text or altering existing generic schemas/exports or REF-004 status.

### Added — Feature 010 Multilingual Workloads

- Packaged seven aligned REF-004 conditions in English, French and Brazilian Portuguese with 168 scheduled offline observations in the `multilingual` suite.
- Added dataset schema 3 for exact declared language, case and provenance identity. Existing result and generic export schemas remain compatible.
- Added source-verified language companions, sufficient-route language strata and controlled paired contrasts. Offline fixtures simulate lexical behavior. Independent linguistic review is pending.

### Added — Feature 009: Cache-Augmented Generation

- Added `cag` as a selectable Full Context treatment, a run-local cache simulator, and the opt-in Anthropic Messages adapter with a same-model unmarked control.
- Added result/4 cache evidence, disjoint token accounting, exact pricing/2 economics, cache-aware projections and portable comparisons.
- Added the static REF-014 generator and offline `cache` suite. Native behavior is verified with synthetic transport responses. Live cache hits, latency, quality and billing remain unverified.

### Added — Feature 008: Opt-In Remote & Contextual Embeddings
- **Opt-In Direct Perplexity v2 & OpenRouter Embedding Adapters (`remote_embeddings.py`, `config.py`)**:
  - Added fixed-endpoint HTTPS embedding providers `perplexity` (`POST https://api.perplexity.ai/v1/embeddings`, `base64_int8` decoding) and `openrouter` (`POST https://openrouter.ai/api/v1/embeddings`, `float` vectors, allowlisted `[embedding.openrouter.provider]` routing constraints) with TLS verification, no redirects, `ProxyHandler({})`, bounded reads, no retries, and independent `PERPLEXITY_API_KEY`/`OPENROUTER_API_KEY` authorization.
- **Explicit Capabilities, Role Contracts & Whole-Document Contextual Mode (`embeddings.py`, `strategies.py`)**:
  - Added `EmbeddingCapability`, `ProviderCostObservation`, `GroupedEmbeddingRequest`, `GroupedEmbeddingResponse`, and `GroupedEmbeddingProvider` supporting explicit `mode = "independent"` (default) vs `mode = "contextual"` whole-document grouping without splitting documents, strict pre-I/O size bounds, role mapping (`input_type="document"|"query"`), and strict OpenRouter `document_index` + global `index` validation gated to explicit `perplexity/pplx-embed-v2-context-*` IDs (empirically unverified against live remote endpoints offline).
- **Provenance, Simulated-vs-Live Accounting & Downstream Compatibility (`accounting.py`, `runner.py`, `results.py`, `economics*.py`, `reporting*.py`)**:
  - Extended `embedding_tokens` with `"simulated_transport"` vs `"endpoint"` provenance, propagated `mode`, `role_contract`, `encoding_format`, `batch_unit`, `simulated`, `execution_source`, `groups_attempted`/`groups_completed`, `requested_routing`/`upstream_provider`, and non-invoice `provider_reported_cost` (Perplexity `usage.cost`) across results, reports, economics, projections, comparisons (`runtime_config_sha256` controlled single-factor pairing), and portable exports while keeping historical `offline`/`ollama` and `m1`/`m2` schemas strict and unchanged.
- **Examples, Scenario Catalog & Verification**:
  - Added `examples/contextual_offline_demo.py`, non-executing templates `examples/remote-perplexity-contextual/config.toml` and `examples/remote-openrouter/config.toml`, reconciled `REF-002`/`REF-009` scenario catalog disclosures, and updated user documentation and CI checks.

### Added — Feature 007 / M6 (Complete; Accepted on `main` `46d7e04`, CI Run `47496201846`): Scenario Framework & Evidence Sufficiency
- **Reusable Scenario Definitions & Workload Instances (`ScenarioDefinition`, `ScenarioInstance`, `MeasuredWorkload`, `scenarios.py`)**:
  - Added canonical `contextra.scenario-definition/1` and `contextra.scenario-instance/1` contracts separating reusable intrinsic scenario contracts from bound workload instances and explicitly rejecting retrieval/model/budget treatment parameters inside scenario dimensions.
  - Registered built-in scenario definitions across `REF-001`, `REF-002` (`partial`), `REF-003`, `REF-005`, `REF-008` (`partial`), `REF-009`, and `REF-011`, plus explicit `unsupported` catalogue disclosures (`REF-004`, `REF-006`, `REF-007`, `REF-010`, `REF-012`–`REF-015`).
- **Deterministic Offline Generators & Split Isolation (`generate_scenario_dataset`, `write_generated_dataset`, `generators.py`)**:
  - Added seeded bounded generators (`REF-001`, `REF-002`, `REF-003`, `REF-005`, `REF-008`, `REF-009`, `REF-011`) with disjoint entity, code, and identifier pools across splits (`dev`, `tuning`, `validation`, `evaluation`) and disclosed shared-template limitations, `contextra.reference-profile/2` generation, exclusive `O_NOFOLLOW`/`O_EXCL` publication, and runnable relative `config.toml` materialization.
- **Disjunctive/Conjunctive Evidence Sufficiency Evaluation (`contextra.reference-profile/2`, `contextra.evaluation/2`)**:
  - Extended `eval-v2` to accept evaluator-only DNF `sufficient_routes` (OR routes -> AND groups -> OR character-span atoms), compute deduplicated contiguous interval unions, measure `best_route_group_coverage`, `sufficient`, `sufficiency_rate`, 4 joint sufficiency-vs-correctness counts (`correct_sufficient`, `correct_insufficient`, `incorrect_sufficient`, `incorrect_insufficient`), and conditional accuracy rates (`unavailable` on zero denominator) while leaving `reference-profile/1` and `evaluation/1` outputs unchanged.
- **Offline Suites & CLI (`run_suite`, `contextra scenarios`, `contextra suite`, `examples/scenario_framework_offline_demo.py`)**:
  - Added `smoke` and bounded `core` offline benchmark suites producing `contextra.suite-summary/1` and `suite_report.md` (including explicit `full_context` `incompatible` budget-overflow demonstrations without silent truncation), plus thin CLI commands `scenarios list|inspect|generate` and `suite list|run` and synchronized docs/CI checks.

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
