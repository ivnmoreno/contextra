# Contextra — Product Development Roadmap

**Product:** Knowledge Delivery Architecture Benchmarking Framework  
**Repository, distribution, package and CLI:** `contextra`  
**Status:** Approved by the maintainer on 2026-11-28  
**Related documents:** [`intent.md`](intent.md), `specs/benchmark-scenarios.md`, local engineering constitution

Measure. Compare. Understand.

## 1. Delivery strategy

Build a small, scientifically defensible Full Context versus RAG benchmark, demonstrate it from a clean installation, and extend it through independently useful increments. The roadmap follows the milestone identifiers and ordering in Product Intent §17. It is a sequencing guide, not a second product specification or an authorization to implement every milestone.

- Start with a single end-to-end execution path rather than a complete foundation framework.
- Combine M0 and M1 in the first feature specification unless bootstrapping presents a concrete independent delivery need. This is the preferred starting scope.
- Deliver essential evaluation, reproducibility, fairness, security and provider independence with the first comparison. Later milestones increase capability, not repair deliberately omitted foundational correctness.
- Preserve the full scientific scenario catalogue as long-term scope. Implement representative workloads and reusable capabilities progressively, not one engine or module per catalogue entry.
- Use one bounded Spec-Kit feature at a time. A large milestone may be split into smaller demonstrable features when needed; do not generate all future specifications now.
- Reuse proven legacy algorithms and tests only when their contracts and suitability have been checked. Legacy verification records do not establish new-codebase acceptance.
- Do not create custom mutation-testing infrastructure, a generic verification platform, distributed scheduling or speculative plugin systems. Mutation testing is optional, not a gate.

## 2. Preparation — before the first feature

These are preparatory actions, not a separate software milestone:

1. Confirm the new repository and `.gitignore`; retain the legacy repository separately.
2. Approve `intent.md`, the proposed new constitution, `AGENTS.md` and this roadmap.
3. Reconcile the retained benchmark scenario specification v2.0.0 with the clean implementation's delivery and verification policy; preserve its scientific scope and catalogue identifiers. Obtain approval before adoption.
4. Initialize Spec-Kit using the actual installed integration, preserving the prepared constitution and agent instructions. Keep ignored local development files backed up privately.
5. Start the first bounded feature specification covering M0+M1. Public CI and package installation must not depend on ignored local documents.

No production infrastructure or advanced verification tool is required before specifying M1.

## 3. Milestone overview

| ID | Product increment | Principal dependencies | Planned status |
|---|---|---|---|
| M0 | Minimal foundation | Preparation | Complete (accepted) |
| M1 | First Full Context versus RAG comparison | M0, approved applicable scientific requirements | Complete (accepted) |
| M2 | Provider and dense retrieval extensions | M1 | Complete (accepted) |
| M3 | Hybrid knowledge delivery | M1; M2 for dense-based comparisons | Complete (accepted; offline verification) |
| M4 | Expanded evaluation and economics | M1–M3 | Complete (accepted; `eval-v2`, `economics`) |
| M5 | Reporting and usability | M1, M4 | Complete (accepted; `inspect`, `compare`, `export`, `verify`) |
| M6 | Reusable scenario and dataset framework | M1–M5 | Complete (accepted; Feature 007, main `46d7e04`, CI `47496201846`) |
| Feature 008 | Remote and contextual embeddings (targeted M2/M9 dense extension) | M2, M4–M6 | Accepted and merged in PR #9. Live remote embedding validation remains outstanding. |
| Feature 009 | Cache-Augmented Generation and static REF-014 (early bounded M11 slice) | M2, M4–M6, Feature 008 | Integrated through PR #12. M11 remains open. |
| M7 | Multilingual workloads | M2, M6 | Feature 010 technically accepted for provisional integration. Engineering closure requires successful pre-merge and post-merge CI. REF-004 scientific certification pending. |
| M8 | Code workloads | M2, M6 | Integrated in PR #14; `REF-007` code profiles remain `provisional` pending independent human scientific review. |
| M9 | Retrieval configuration experiments | M2, M4, M6 | Complete (accepted on `main` through PR #16; Feature 012 `schema_version = 2`, `contextra.result/5`, `retrieval` suite, `contextra.retrieval-study/1`) |
| M10 | Statistical analysis | M4, M6, comparable repeated observations from prior milestones | Complete (accepted on `main` through PR #18; Feature 013 `contextra.statistics`, `contextra.analysis-plan/1`, `contextra.statistical-analysis/1`, `contextra analyze`) |
| M11 | Operational benchmarks | M2–M6, M10 where applicable | Complete (accepted on `main` through PR #20; Feature 014; `contextra.operations`, `contextra.operational-plan/1`, `contextra.operational-study/1`, `contextra operate`, `REF-013`–`REF-015` `partial`) |
| M12 | Security and trust workloads | M3, M4, M6 and applicable operational support | Complete (accepted on `main` through PR #22; Feature 015 `contextra.trust`, `contextra trust`, `trust-plan/1`, `trust-study/1`, `trust-exact-v1`, `K01`–`K08` bounded partial) |
| M13 | Expanded catalogue and release maturity | Applicable preceding milestones | Implemented (Feature 016 offline implementation verified locally; `contextra.catalogue_report`, `contextra catalogue`, `catalogue-profile/1`, `catalogue-report/1`, `catalogue-exact-v1`, 120-slot `catalogue` suite, `REF-006`/`REF-010`/`REF-012` bounded `partial`, `docs/release-readiness.md`; independent technical acceptance, integration, live validation, and human certifications pending) |

Dependencies are proposed delivery dependencies, not automatic requirements for a generic framework. The normal order is M0/M1 through M13; changing the order or deferring a required capability needs an explicit decision. An earlier usable prerelease may be considered separately by the maintainer without claiming stable-product acceptance.

## 4. First delivery — M0 and M1

### M0 — Minimal foundation

**Outcome:** An installable Python 3.11+ project with consistent `contextra` identity and ordinary development checks. Include this work in M1 by default.

**Scope:** `pyproject.toml`, Apache-2.0 license, a minimal `src/contextra/` package, pytest, Ruff, strict mypy, standard branch coverage, a basic public CI workflow, and initial README and contributor commands. Create only files needed by the first working feature. Do not add mutation tooling, abstract registries, a release automation platform, or placeholder packages.

**Exit evidence:** A clean installation can import the package and run the applicable tests and standard checks. CI configuration does not rely on local ignored files. The actual CI status is recorded separately from local results. M0 is not a claim that a benchmark is operational.

### M1 — First Full Context versus RAG comparison

**Outcome:** One user can install Contextra, execute a small offline comparison, configure a compatible real model endpoint, and inspect transparent per-question observations and a comparative summary.

**Scientific scope:** A small, inspectable, monolingual text corpus with fixed questions, at least one distractor and both answerable and unanswerable questions. Use representative characteristics of REF-001, REF-003, REF-009 and REF-011 from the retained scenario specification; this does not claim complete support of these reference profiles. Confirm the applicable requirements after reconciliation of that specification.

**Functional scope:**

1. Versioned JSONL corpus, questions and separately accessible evaluator annotations; stable identifiers, validation and provenance.
2. A minimal experiment configuration and shared sequential runner with an immutable effective configuration, documented provider and strategy boundaries, and unique run identity.
3. Full Context with complete authorized corpus delivery and explicit context-budget incompatibility; genuine deterministic lexical RAG with reproducible segmentation, top-k and traceable selected passages. Both operate on equivalent authorized workloads and equivalent model/evaluation settings.
4. A deterministic offline provider for testing the execution workflow; a minimal opt-in external or local real-model adapter through one compatible endpoint. No implicit network calls, credentials in results or paid requests without authorization.
5. A documented deterministic answer score, evidence availability/coverage, execution status, measured wall-clock latency, applicable token accounting and cost estimates or explicit unavailability. Preserve errors, missing observations and denominators; distinguish estimates, provider usage, actual billing and offline fixtures.
6. Machine-readable JSON results and a readable comparison; a documented Python API and thin CLI sufficient to run and inspect the example.
7. Focused behavioral, invariant, isolation, regression and end-to-end tests; standard feature acceptance checks and accurate user documentation.

**Implementation order within the first feature:** minimal installation → validated fixture and execution/evaluation separation → runner and offline provider → both strategies → evaluation and result output → real adapter and failure handling → runnable example and acceptance. Keep these as implementation tasks, not seven independent framework-building features.

**Explicit exclusions:** dense retrieval, vector databases, Hybrid routing, complete scenario registry, synthetic generation framework, broad provider catalogue, advanced statistical or cost analysis, concurrency, multimodal ingestion, custom verification tooling and mandatory mutation testing.

**Exit evidence:** All twelve AC-M1 criteria in Product Intent §18 must be addressed with observed evidence. In particular:

| Acceptance group | Required demonstration |
|---|---|
| AC-M1-01–04 | Clean-install example, shared runner, complete context handling, actual lexical retrieval |
| AC-M1-05–07 | Evaluator-only data isolation, deterministic offline execution, configurable real-model adapter |
| AC-M1-08–10 | Complete applicable per-question observations, incompatible budget and simulated provider failure, JSON and readable output |
| AC-M1-11–12 | Standard required verification and documentation of baseline and offline limitations |

The detailed acceptance criteria remain in `intent.md`; this table does not replace or weaken them. If a compatible endpoint or credentials are unavailable, record the missing empirical run explicitly and obtain the maintainer's decision about outstanding acceptance evidence. An offline success is not a real-model result. One observed real-model comparison is not a general architecture ranking.

**First milestone demonstration:** A user follows documented instructions to run the same small workload through both strategies without external storage or paid services, then optionally repeats with an explicitly configured real model. The output permits inspection of selected/delivered evidence, scores, usage provenance, costs, failure status and experimental limitations. No numeric performance claims are prewritten.

## 5. Capability expansion

### M2 — Provider and dense retrieval extensions

**Outcome:** Compare a real semantic/vector retrieval configuration with the M1 baseline and Full Context.

**Scope:** A minimal embedding contract, at least one usable local dense retrieval backend, documented indexing/segmentation and similarity behavior, retrieval traces and preparation cost/latency. Extend provider support where actual usage justifies it; a second provider is not automatically required. Keep SDKs and vector stores optional and independent of the core. Record tokenizer/embedding identities and distinguish lexical from semantic retrieval.

**Acceptance:** An inspectable semantic workload executes through the same runner, with known relevant evidence, deterministic retrieval tests or documented nondeterminism, explicit incompatible settings and comparable real-model configuration. Report preparation separately from query execution. Preserve the M1 baseline.

### M3 — Hybrid knowledge delivery

**Outcome:** Execute Full Context, RAG and Hybrid in one comparable experiment.

**Scope:** Begin with a transparent, deterministic policy such as complete corpus when a configured feasible budget permits it, otherwise retrieval. Record the decision, budget, selected context and resource usage. Test both branches, boundary conditions and incompatibility. Hybrid lexical/dense retrieval is not synonymous with Hybrid knowledge delivery.

**Acceptance:** The three strategies run on the same eligible workload; Hybrid decisions are inspectable and reproducible; evaluation, failure reporting and resource attribution remain fair. No hidden fallback or truncation.

### M4 — Expanded evaluation and economics

**Outcome:** Provide richer, independently interpretable quality and cost comparisons.

**Scope:** Add applicable retrieval ranking, answer quality, abstention, delivered evidence and attribution metrics as needed by workloads. Use explicit formulas, denominators, missingness and applicability. Extend setup, per-query and total workload cost accounting with versioned pricing assumptions, units and cost per successful answer where defined. Keep external judges optional, documented and calibrated when used.

**Acceptance:** Independently known test vectors cover edge cases, missing evidence, unavailable metrics, failures and cost formulas. Full Context receives no fabricated retrieval ranks; unknown costs are not zero. Reports separate retrieval success, answer correctness and resource consumption.

### M5 — Reporting and usability

**Outcome:** Inspect, compare and export results using the documented CLI and Python API without a proprietary results database.

**Scope:** Expand the M1 command surface only as needed; support JSON, CSV, Markdown and HTML exports as appropriate, portable manifests, readable summaries and documented examples. Keep raw observations, units, failure counts, settings and limitations available. Use existing rendering libraries only when justified.

**Acceptance:** Users can reproduce the documented workflow from a clean installation and interpret exported results independently. Exports preserve supported result semantics and do not expose restricted corpus content or credentials by default. See [docs/getting-started.md](docs/getting-started.md), [docs/cli-reference.md](docs/cli-reference.md), [docs/python-api.md](docs/python-api.md), [docs/schemas-and-metrics.md](docs/schemas-and-metrics.md), and [docs/security-privacy-and-exports.md](docs/security-privacy-and-exports.md).

### M6 — Reusable scenario and dataset framework

**Outcome:** Select, validate and run materially different reference workloads through reusable definitions rather than dedicated engines.

**Scope:** Implement the needed scenario definition/instance identity, dimensions, applicability, dataset suitability, evaluation profiles and discovery. Extend curated fixtures and controlled generators with licensing, split integrity, seeds, generator provenance and validation. Begin with small monolingual, exact search, semantic search, multi-document evidence, needle-in-a-haystack, distractor-heavy and no-answer workloads where supported. Use REF-001, REF-002, REF-003, REF-005, REF-008, REF-009 and REF-011 as reference priorities, not claims of complete profile coverage.

**Acceptance:** Multiple materially different validated workloads are executable through shared contracts. The smoke suite runs offline; a representative core suite has documented settings, evidence and resource budgets. Unsupported catalogue entries are labeled accurately. No one-class-per-entry requirement.

### M7 — Multilingual workloads

**Outcome:** Measure retrieval and answer performance when source and query languages differ.

**Scope:** Representative monolingual, multilingual and cross-lingual variants (REF-004); record language, translation provenance, tokenizer/embedding identity, equivalent answer/evidence rules and language-specific limitations. Include controlled cases where exact lexical matching is insufficient.

**Engineering acceptance:** The Product Owner accepted Feature 010 technically, including paired observations across documented conditions and explicit limitations. Provisional integration requires successful pre-merge CI. Engineering closure requires successful post-merge CI on the integrated commit.

**Scientific certification:** REF-004 is operational with provisional annotations. A05 remains required for scientific certification and calls for qualified independent human review of the exact dataset and reference-profile versions. Provider marketing claims cannot establish language support.

### M8 — Code workloads

**Outcome:** Compare knowledge delivery on representative source-code tasks (REF-007).

**Scope:** Versioned repository fixtures, exact symbols and identifiers, API lookup, cross-file evidence and representative understanding tasks. Preserve file paths, meaningful structure and revision provenance. Use licensed or original code. Do not execute untrusted corpus code.

**Acceptance:** Reproducible code workloads with meaningful answer and evidence checks; separate exact lookup from reasoning and document corpus-size/context limitations. No claim of complete code intelligence.

### M9 — Retrieval configuration experiments

**Outcome:** Measure how retrieval treatments affect results rather than treating RAG as a single fixed configuration.

**Scope:** Controlled chunk size/overlap, segmentation, embedding model, similarity, top-k, lexical/dense/hybrid retrieval and reranking treatments. Add query expansion or compression only where justified. Distinguish intrinsic workload characteristics from treatment variables; retain effective configuration, preparation and delivered-context provenance. Bound experiment matrices and avoid held-out tuning leakage.

**Acceptance:** A small controlled matrix produces traceable, comparable observations; changing a treatment changes the recorded experimental identity; deterministic components are reproducible. No unsupported universal optimal retrieval settings.

### M10 — Statistical analysis

**Outcome:** Support defensible comparisons across repeated observations and workloads.

**Scope:** Appropriate summary statistics, paired differences, dispersion, confidence intervals, effect sizes and documented uncertainty; address missing/failed observations, repeated measurements and multiple comparisons as applicable. Add workload-specific break-even and Pareto analysis only with sufficient comparable cost and quality evidence.

**Acceptance:** Independently checked statistical formulas and reproducible analysis over known fixtures and real observations where available. Report sample sizes, assumptions, missingness and limitations. Avoid significance or superiority claims unsupported by the study design.

**Status (Feature 013):** Accepted on `main` (PR #18) with zero new runtime dependencies (`contextra.statistics`, `contextra.statistical_methods`, `contextra.statistical_model`, `contextra analyze`, `contextra.analysis-plan/1`, `contextra.statistical-analysis/1`); REF-004 A05 and REF-007 independent human certifications remain provisional/pending.

### M11 — Operational benchmarks

**Outcome:** Evaluate how resource use, reliability and costs change with realistic operation.

**Scope:** REF-013–015 priorities: corpus updates, repeated-query caching, bounded concurrent workloads, throughput, rate limits, retries, preparation and maintenance, cold/warm conditions, explicit execution budgets and partial results. Record actual cache behavior and resource constraints. Add resumability only where concrete workload requirements justify it.

**Acceptance:** Controlled operational experiments preserve observed failure and recovery outcomes, use bounded execution and distinguish preparation/maintenance from query latency and costs. Do not make timing-sensitive ordinary unit tests depend on external services.

**Implementation status (Feature 014):** Implemented cleanly with zero new runtime dependencies (`contextra.operations`, `contextra.operational_model`, `contextra.operational_metrics`, `contextra.operational_transport`, `contextra operate`, `contextra.operational-plan/1`, `contextra.operational-study/1`, packaged `ref013-epoch1-v1` / `ref013-epoch2-v1`, offline `examples/operations_offline_demo.py`); independently accepted and integrated through PR #20; all nine required CI jobs passed. REF-004 A05 and REF-007 independent human certifications remain provisional/pending.

### M12 — Security and trust workloads

**Outcome:** Measure supported knowledge-delivery behavior under adversarial and restricted conditions.

**Scope:** Document prompt injection, poisoned or conflicting evidence, no-answer/abstention, sensitive information and leakage, and authorization scenarios where explicit authorization boundaries exist. Preserve the security requirements already mandatory from M1. Introduce additional trust metrics and documented adversarial fixtures, not an enterprise authorization platform.

**Acceptance:** Controlled trust experiments measure supported behaviors and failures; evaluator-only annotations and credentials remain isolated. Report security limitations; no claims of complete access control, privacy guarantees or prompt-injection immunity without appropriate evidence.

**Implementation status (Feature 015):** Complete and accepted on `main` through PR #22 with zero new runtime dependencies (`contextra.trust`, `contextra.trust_model`, `contextra.trust_metrics`, `contextra trust`, `contextra.trust-plan/1`, `contextra.trust-study/1`, `trust-exact-v1`, packaged 53-slot reference corpus `src/contextra/data/trust-ref-v1/`, mirrored `examples/trust/`, and `examples/trust_offline_demo.py`), covering bounded offline `K01`–`K08` measurement across `full_context`, `lexical_rag`, offline `dense_rag` (`hash-bow-v1`), and `hybrid`. General live security/privacy certification remains out of scope.

### M13 — Expanded catalogue and release maturity

**Outcome:** Deliver a documented, stable, installable benchmarking framework with representative workload breadth and validated distribution.

**Scope:** Expand remaining catalogue capabilities according to scientific value and dependencies, including temporal/conflicting documents (REF-010), long-document and table extraction (REF-012), additional reasoning, corpus/domain and modality variants. Some catalogue entries may remain planned or unsupported; identify them. Reuse existing document processing integrations when justified. Finalize public documentation, compatibility and packaging; do not require every future scenario before stable publication.

**Acceptance:** Meet all stable product requirements in Product Intent §19 and applicable constitutional release gates. Demonstrate documented Full Context, RAG and Hybrid execution, a usable real-model integration, local dense retrieval alongside the lexical baseline, materially different representative workloads, applicable quality/resource/economic measurements, reproducible configurations, portable exports, and validated wheel/source distribution and clean installation. Release authorization and PyPI publication are separate maintainer decisions. Record any unsupported capabilities honestly.

**Implementation status (Feature 016):** Implemented offline with zero new runtime dependencies (`contextra.catalogue_workload`, `contextra.catalogue_report`, `contextra catalogue`, `contextra.catalogue-profile/1`, `contextra.catalogue-report/1`, `catalogue-exact-v1`, packaged datasets `ref010-temporal-v1`, `ref012-long-table-v1`, `ref006-two-hop-v1` with `partial` scenario coverage, 4-entry 120-slot offline `catalogue` suite, `examples/catalogue_offline_demo.py`, canonical M0–M13 `assets/tutorials/tutorial.html`, and §19 readiness evidence in `docs/release-readiness.md`). Package version remains `0.2.0` (`Alpha`); independent technical acceptance, integration, live-model validation, REF-004 A05 / REF-007 / M13 human scientific certifications, and any version/classifier/PyPI release decision remain pending.

## 6. Feature acceptance and verification

For each approved feature, define objective behavior, exclusions and required evidence before implementing. Follow the proposed constitution and `AGENTS.md`; do not copy their entire contents into each feature specification.

- Routine work: focused tests and relevant lint, format and typing checks.
- Formal feature acceptance: full applicable offline suite, Ruff, strict typing, at least 85% global branch-aware coverage, meaningful critical behavioral/invariant tests, applicable security, regression and scientific checks, documentation and actual CI evidence. Mutation testing is optional and does not block acceptance.
- Stable release: applicable feature gates plus supported environment compatibility, dependency/security checks, packaging, clean installation and release metadata.
- Record observed results, not anticipated results. An implemented feature awaiting required verification or maintainer acceptance is not accepted. Do not silently waive missing checks.
- Reuse standard tools and valid evidence; do not develop an infrastructure system to track this roadmap.

Keep a simple milestone status in the roadmap (planned, in progress, implemented, verified, accepted, blocked or deferred) with a link/reference to the relevant feature and demonstrated evidence when available. Do not mark future milestones complete from documents alone. Update only as actual progress occurs.

## 7. Next Spec-Kit feature

Feature 009 delivered the static prompt-cache portion of M11. Feature 010
brings the curated REF-004 reference workload to M7. M7–M13 retain their
milestone numbers and sequence. M11 remains open for updates, concurrent
workloads and other operational measurement. The M1 acceptance criteria remain
authoritative for their delivered baseline.

## 8. Roadmap change policy

This roadmap is a planning document. Material scope, scientific-methodology, public-contract or mandatory engineering-policy changes require the applicable maintainer approval and authoritative document updates. Record why milestones are reordered, split or deferred when the decision materially affects delivery. Do not invent release dates, resource budgets or verification results.

The measure of progress is working, trustworthy benchmarking capability, not the number of documents, packages, tests, mutation campaigns or infrastructure tools created.

**Measure. Compare. Understand.**
