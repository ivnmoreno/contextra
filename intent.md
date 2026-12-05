# Contextra — Product Intent

| Attribute | Definition |
|---|---|
| Product | Contextra |
| Descriptor | Knowledge Delivery Architecture Benchmarking Framework |
| Tagline | Measure. Compare. Understand. |
| Repository | `contextra` |
| PyPI distribution | `contextra` |
| Python import package | `contextra` |
| CLI | `contextra` |
| License | Apache-2.0 |
| Python | 3.11+ |
| Product type | Open-source Python library and CLI |
| Status | Proposed product intent for the clean implementation |

## 1. Purpose

Contextra is a provider-independent benchmarking framework for comparing how Large Language Models (LLMs) receive and use external knowledge.

Its central research question is:

> Under which measurable workload conditions do Full Context, Retrieval-Augmented Generation (RAG), and Hybrid knowledge delivery provide the most appropriate trade-offs among answer quality, evidence quality, reliability, latency, resource consumption, and cost?

Contextra must not assume that RAG is obsolete, that long context is universally superior, or that a hybrid approach always provides the best results. It must enable controlled experiments that reveal the conditions under which each approach succeeds or fails.

The product measures knowledge-delivery systems. It is not a general-purpose LLM application development framework.

## 2. Why Contextra Exists

Large context windows make direct delivery of a complete knowledge collection increasingly feasible. Retrieval remains valuable when corpora are large, information is sparse, knowledge changes frequently, or the cost of supplying complete context is excessive.

Context capacity alone does not establish that a model can use all supplied information effectively. Retrieval precision alone does not establish that the model can answer correctly. The economics of either approach depend on preparation, maintenance, caching, repeated queries, and provider pricing.

Examples of hypotheses that Contextra should enable users to investigate include:

- Small code repositories may benefit from complete-context inference.
- Large multilingual corpora may benefit from cross-lingual retrieval.
- Exact identifiers may favor lexical retrieval or structured lookup.
- Multi-document questions may expose retrieval omissions or long-context reasoning limitations.
- Repeated queries may change the economic comparison when caching is available.
- Frequently updated knowledge may increase indexing and maintenance costs.
- Conflicting or superseded documents may challenge both retrieval and reasoning.
- Security-sensitive workloads may constrain which knowledge can be supplied to a model.

These are hypotheses, not conclusions or predetermined architecture rankings.

## 3. Product Objectives

Contextra should enable engineers and researchers to:

1. Compare knowledge-delivery architectures on equivalent workloads.
2. Isolate the effects of model choice, context construction, retrieval configuration, and evaluation methodology.
3. Measure answer quality, evidence quality, operational performance, and economics separately.
4. Reproduce experimental configurations and audit individual observations.
5. Identify architecture limitations, incompatibilities, and trade-offs.
6. Extend the framework with new providers, retrievers, strategies, evaluators, and workload definitions.
7. Produce machine-readable and human-readable results suitable for engineering decisions and research.
8. Run a small benchmark locally without paid API access.
9. Install and use the framework through a documented Python API and CLI.

## 4. Intended Users and Use Cases

Primary users include AI engineers, RAG developers, LLM application developers, researchers, enterprise AI architects, and technical decision-makers.

Representative uses include architecture selection, retrieval configuration experiments, context-window utilization studies, multilingual and code benchmarks, evidence-based model comparisons, workload-specific cost modeling, and regression testing of knowledge-delivery systems.

A researcher should be able to inspect and reproduce a comparison without depending on a proprietary experiment database or an undocumented development environment.

## 5. Product Scope and Delivery Commitments

Three knowledge-delivery architectures are in scope for the initial stable product: Full Context, RAG, and Hybrid. A working Full Context versus RAG comparison is the first functional milestone; Hybrid follows once the shared execution path is proven.

The comprehensive benchmark catalogue remains part of the long-term product scope. It is not a prerequisite for the first runnable comparison or a commitment to implement every catalogue entry in a single release.

Requirements in Sections 7–14 describe the target product. Their delivery timing is determined by the milestones in Section 17 and approved feature specifications. Requirements relevant to an implemented capability apply immediately. Unsupported capabilities must be reported accurately, not simulated by empty implementations or placeholder outputs.

## 6. Guiding Product Principles

### 6.1 Architecture neutrality

No strategy, model, provider, retrieval implementation, or scenario may receive hidden preferential treatment. Conclusions must remain conditional on the evaluated configurations and workloads.

### 6.2 Scientific validity from the first experiment

Dataset integrity, evaluator-only ground truth, equivalent experimental conditions, explicit context limits, honest measurement, failure preservation, and provenance are foundational requirements, not later enhancements.

### 6.3 Functionality first

Deliver a small complete experiment before developing elaborate generalized infrastructure. Each substantive milestone should provide a usable capability and demonstrate its value through an executable example.

### 6.4 Simplicity and extensibility

Introduce an abstraction when a concrete boundary, second implementation, testing requirement, or documented extension need justifies it. Provider and strategy boundaries are necessary from the first comparison; a plugin discovery framework, database, distributed execution system, or generic workflow engine is not.

### 6.5 Reproducibility without false guarantees

Deterministic components must reproduce their results for equivalent inputs. External model generation may remain nondeterministic even when settings and seeds match. Preserve the observations and configuration needed to understand and repeat an experiment.

### 6.6 Evidence over claims

A successful software test, an offline demonstration, an actual model experiment, and a scientifically supported architectural conclusion are different forms of evidence. Do not conflate them.

## 7. Knowledge-Delivery Strategies

### FR-01 — Full Context

Provide the complete authorized corpus, or a corpus subset fixed independently as part of the workload definition, to the model without query-dependent retrieval. Document boundaries, identifiers and ordering must be preserved sufficiently for attribution.

Account for system instructions, questions, provider overhead and reserved output capacity when checking context feasibility. If the complete context cannot fit, return an explicit incompatible or failed outcome. A truncation or compression experiment must be separately configured and labeled; it must never masquerade as unmodified Full Context.

Support configurable document ordering and provider caching when those capabilities become available. Record whether caching was requested and whether usage was observed. Cache-Augmented Generation (CAG) is a selectable Full Context treatment with an explicit generation-prefix policy. Its knowledge delivery, corpus scope and output reservation follow Full Context.

### FR-02 — Retrieval-Augmented Generation

Select context from the same authorized corpus using a documented retrieval method, then pass that context to the generation model. Preserve source references and retrieval traces.

The first milestone may use a simple deterministic local lexical retriever and reproducible segmentation with configurable top-k. It must genuinely retrieve query-relevant content; a fixture returning preselected correct passages is not a retrieval benchmark.

Later milestones add a provider-independent embedding interface, dense vector retrieval, at least one local vector backend, configurable chunk size and overlap, similarity methods, optional lexical-semantic hybrid retrieval, reranking, query expansion and other controlled retrieval treatments.

The lexical baseline must not be presented as representative of every RAG implementation. A vector database must not be a mandatory core dependency.

### FR-03 — Hybrid knowledge delivery

Combine complete-context and selective retrieval methods through transparent, deterministic routing or context-construction rules. Record decisions, applicable inputs, thresholds, selected context and resource consumption.

A simple initial routing policy may use Full Context when the entire authorized corpus fits a configured budget and RAG otherwise. More advanced query-dependent routing or multi-stage methods are later extensions.

Hybrid lexical-semantic retrieval is a retrieval method; it is not automatically a Hybrid knowledge-delivery architecture.

### FR-04 — Strategy contract

Strategies share a documented execution boundary that supports preparation where needed, question execution, capability information, delivered context or trace metadata, resource observations and explicit outcomes. Add lifecycle hooks such as cleanup only when required by the implementation.

Strategies must not receive evaluator-only labels, expected answers, gold evidence annotations, or answerability judgments. Legitimate answer-bearing source documents remain available under the same authorization policy.

## 8. Data and Workloads

### FR-05 — Dataset contract

Support versioned datasets containing a corpus, questions, and separately accessible evaluation annotations. Include stable document and question identifiers, source text, expected answers, evidence references and answerability indicators. Optional metadata can include language, timestamps, document versions, relationships, categories, difficulty and domain.

Use JSONL as the initial interchange format, with documented schema and encoding. A small JSON manifest may identify a dataset, its version and constituent files. The in-memory contract must not depend on a specific storage engine.

Validate malformed records, missing or duplicate identifiers, invalid references, invalid evidence, inconsistent versions and applicable answerability rules. Reject ambiguous or nonfinite JSON at relevant boundaries. Dataset versions used in published results must remain identifiable and immutable; content changes produce distinguishable versions or identities.

### FR-06 — Ground-truth isolation

Maintain separate execution-facing and evaluator-facing data. The strategy and provider request must not receive expected answers, gold evidence labels or evaluator-only metadata, including through serialization, traces, retrieval indexes or configuration.

Diagnostic oracle experiments may use gold evidence only through an explicitly isolated mode labeled as an upper-bound diagnostic, never as an ordinary architecture result.

### FR-07 — Document processing

Begin with normalized text. Preserve stable identifiers, meaningful source order, metadata needed for evaluation, and provenance. Support reproducible segmentation and content hashing. Add PDF, spreadsheets, HTML, code, images, scanned documents and other formats as optional adapters when the relevant workload is implemented.

Document parsing and optical character recognition are not separate product engines that Contextra must recreate. Integrate suitable existing tools where appropriate.

### FR-08 — Synthetic and external datasets

Provide small, inspectable, licensed or original reference fixtures first. Later provide controlled generators for enterprise-like policies, technical documentation, procedures, compliance material and similar workloads.

Synthetic datasets may contain known facts, distractors, exceptions, contradictions, superseded information, cross-document evidence and intentionally unanswerable questions. Record seeds, generator versions, generation templates, validation and provenance; preserve actual artifacts when generation is nondeterministic. Do not assume that a random seed reproduces an external model response.

Track licensing, source provenance, permissible use and dataset splits. Tuning data and held-out evaluation data must remain distinguishable.

### FR-09 — Scenario framework

The authoritative workload taxonomy and detailed methodology live in `specs/benchmark-scenarios.md`. Preserve its twelve scenario families, 126 initial catalogue entries, identifiers, and reference-suite ambitions, subject to explicit future amendments.

The scenario framework must progressively support reusable definitions, concrete instances, stable identities, dimensions, applicability, dataset suitability, discovery, provenance and scenario-level reporting. Keep intrinsic workload characteristics separate from experimental interventions and architecture configuration.

Catalogue entries describe different kinds of workload, characteristics and interventions. They are not all equivalent executable tests, and they do not each require a class, module, dataset generator or execution engine.

For the first milestone, represent only the metadata and validation needed for the chosen representative workload. Expand the scenario registry when a real second workload requires it. Report catalogue-defined, executable, partially supported, experimental and unsupported capabilities separately.

## 9. Providers, Retrieval and Configuration

### FR-10 — Model provider interface

Expose a minimal provider contract for a generation request and response, model identity, applicable capabilities, usage, latency and errors. Support a deterministic offline test provider and at least one explicitly configured external or local model adapter for real experiments. A real adapter may initially target one OpenAI-compatible endpoint; additional SDKs or providers are optional extensions.

The core must not depend on concrete provider SDKs. Provider-specific context limits, tokenization, caching, structured outputs, errors and usage semantics must be represented explicitly as applicable. An unsupported capability is not silently emulated or reported as measured.

### FR-11 — Retrieval interface

Support deterministic local retrieval and future independently installable retrieval and embedding implementations. Record the effective retrieval configuration, index or corpus identity, selected passages, rankings and applicable timings. Add preparation, index reuse, maintenance and lifecycle operations when needed.

### FR-12 — Experiment configuration

Define the dataset and version, questions, strategies, provider and model, answer instructions, generation parameters, output limits, retrieval configuration, evaluation rules, repetition count, random seeds where relevant, resource limits and explicit execution permissions.

Validate configuration before expensive execution where possible. Record effective defaults, not just user-supplied overrides. Treat experiment configuration as an immutable snapshot during execution. Do not embed credentials in persisted configurations.

Use a documented, simple configuration format supported by the project. Do not introduce multiple competing configuration systems.

## 10. Experiment Execution and Reproducibility

### FR-13 — Shared experiment runner

Execute each selected strategy against the same eligible question set and underlying authorized corpus. The runner coordinates preparation, generation, evaluation and result collection through documented boundaries. It must not duplicate strategy logic or expose evaluation annotations to strategies.

A failed, incompatible, skipped or interrupted execution must remain identifiable. Retain partial results. Record a reason when a result is not available. Preserve the distinction between execution success, evaluation success and scientific validity.

Support sequential execution first. Introduce bounded concurrency, retry policies, rate-limit handling and resumable execution when actual workload requirements justify them. Repeated runs have distinct execution identities even when the experiment configuration is identical.

### FR-14 — Manifests and provenance

Each experiment must record enough information to reconstruct the evaluated configuration and inspect its observations. Include applicable dataset and question identity, evaluator identity, model/provider identity, effective settings, strategy and retrieval configuration, seeds, repetition identifiers, relevant software versions, timestamps and execution status.

Use stable identifiers and documented deterministic serialization. Preserve meaningful order. Distinguish dataset, question set, gold annotation and experiment configuration identities from unique run identifiers. Include scenario definition and instance identities when those models are implemented. Do not include credentials in fingerprints or public manifests.

Record source versions and relevant environment information for empirical results. Preserve individual observations, delivered-context references and evaluation results subject to explicit data-retention and redaction policy. Do not reinterpret historical results when schemas or metric semantics change.

## 11. Evaluation and Scientific Methodology

### FR-15 — Evaluation layers

Measure independently, where applicable:

- Retrieval: relevance of retrieved evidence, ranking and recall.
- Delivered context: actual evidence availability after context assembly.
- Answer: correctness, completeness and appropriate abstention.
- Evidence: citation accuracy, evidence precision, recall and coverage.
- Faithfulness: supported or unsupported claims and contradictions, using appropriate evaluators.
- Operational performance: preparation, retrieval, generation and end-to-end latency; token consumption; storage and memory where measurable.
- Economics: applicable setup, per-query, infrastructure, maintenance and total workload costs.

The first benchmark must include at least a documented deterministic answer score and evidence availability or coverage measure, together with execution status, latency and token/cost provenance. Add normalized exact match, token F1, structured-field correctness, semantic similarity, evidence attribution and other metrics when the supported workload warrants them.

Document metric formulas, denominators, empty-input behavior, missing-data handling, units and limitations. Distinguish required, optional, inapplicable, unavailable and failed measurements. Never fabricate retrieval rankings for Full Context or represent missing measurements as zero. Avoid opaque universal scores by default.

### FR-16 — Evaluation independence

Deterministic reference checks must be independently testable. External or LLM-based judges are optional, versioned evaluators with documented prompts, scoring rules, limitations and applicable calibration. They are not ground truth by definition. Include their resource and cost contributions when relevant.

Ground truth must not be used to select ordinary strategy context or tune the held-out comparison. Oracle, random, closed-book, lexical and direct-lookup baselines must be identified by purpose and not confused with deployable architecture configurations.

### FR-17 — Fair comparisons

For a controlled baseline, hold the underlying corpus, question set, model and generation settings, answer instructions, output constraints and evaluation methodology constant wherever technically possible. Differences intrinsic to context construction remain measurable. Disclose unavoidable differences.

Distinguish equal-resource controlled comparisons from best-practical optimized comparisons. Report retrieval method, chunking, top-k, reranking, ordering, compression, truncation, prompt caching, tuning procedure and preparation costs where applicable.

Use cold and warm execution conditions explicitly when caching or persistent indexes are relevant. Report actual cache evidence; do not assume a cache hit. Use the same declared security boundary for the compared strategies.

### FR-18 — Statistical reporting

Retain per-question and per-repetition observations from the first milestone. Summaries must disclose sample size, denominators, failure counts and applicable measurement limitations. Later add means, medians, dispersion, percentiles, paired differences, confidence intervals, effect sizes and appropriate bootstrap or significance methods.

Use paired observations when the design permits and account for repeated observations. Report unsuccessful and missing observations rather than silently discarding them. One small benchmark is a demonstration, not proof of general architectural superiority.

## 12. Resource Accounting and Economics

### FR-19 — Token accounting

Distinguish corpus, retrieved-context, prompt/input, output, cached input and embedding tokens when applicable. Associate token measurements with a counting method and model/tokenizer identity. Distinguish exact reported provider usage from estimates and unavailable values. A deterministic offline fixture can verify accounting logic but must not be presented as actual provider billing.

### FR-20 — Latency and resources

Record wall-clock preparation and query execution times using an appropriate monotonic timer. Distinguish retrieval, generation and end-to-end timing when available. Add memory, storage, throughput and concurrency measurements when implemented. Record workload and environment details for performance claims.

### FR-21 — Cost modeling

Use explicit, versioned pricing assumptions, units and currency. Separate preparation, embedding, indexing, inference, retrieval infrastructure, evaluator, retry and maintenance costs as applicable. Distinguish measured billed costs, calculated estimates, unavailable costs and truly zero costs. The first benchmark may use an explicit simple pricing configuration; unknown pricing must remain unknown rather than silently zero.

Later support total workload cost, cost per successful answer, cache effects, update frequency, break-even query volumes and Pareto comparisons when sufficient comparable evidence exists. Explain the assumptions and cases where break-even is not meaningful.

Resource-intensive experiments must be explicit, bounded and configurable. Do not make paid requests implicitly. Support preflight compatibility checks and applicable request/cost limits.

## 13. User Experience and Reporting

### FR-22 — Python API and CLI

Principal capabilities must be accessible through a documented Python API and thin CLI. Begin with a small command surface sufficient to run and inspect the first example. The target command families include dataset validation and inspection, experiment execution and inspection, result comparison/export, report generation, configuration validation, and diagnostics.

The exact command names are implementation decisions to be established in the feature specification. Keep help, exit codes and errors consistent. Expected invalid input should produce actionable diagnostics rather than raw tracebacks. Avoid duplicated business logic in CLI commands.

### FR-23 — Reports and result persistence

The first benchmark must produce machine-readable JSON results and a readable comparative summary with individual observations, configurations, applicable metrics, costs, failures and limitations. Store outputs locally in a documented format; no database or hosted service is needed initially.

Add CSV, Markdown and HTML reporting progressively. Reports should be independently interpretable without access to an internal experiment database. Preserve raw measurement units, provenance and metric definitions. Distinguish actual model observations, synthetic datasets, deterministic mock results and illustrative documentation.

Never publish restricted corpus text, secrets or sensitive query content by default. Allow users to make informed decisions about output retention and publication.

## 14. Security, Privacy and Data Integrity

Treat documents, retrieved passages, datasets, configurations and provider responses as untrusted inputs. Prevent ordinary loading from executing arbitrary code. Validate data, handle paths safely, avoid unsafe deserialization, and protect credentials from logs, errors and reports.

Provider calls and transmission of corpus data must require explicit configuration and authorization by the user. Importing the package, validating a dataset or running offline tests must not implicitly contact a provider. Tests are offline by default.

Treat document-embedded instructions as data. Maintain the separation between application control instructions and retrieved content; do not claim prompt-injection immunity. Test attack resistance as a workload characteristic when applicable. A metadata filter is not a complete access-control system. Implement and test explicit authorization boundaries before making access-control claims.

Preserve evaluator-only data isolation, safe serialization, redaction and documented retention behavior from the first milestone. Additional security and trust experiments are introduced when their supporting capabilities exist.

## 15. Architecture and Engineering Direction

Use a Python `src/` layout, explicit types, clear module responsibilities, small pure functions for deterministic calculations, and simple validated data structures. Prefer composition, dependency inversion at actual external boundaries, and minimal runtime dependencies.

The logical components are dataset loading/validation, provider and retrieval adapters, knowledge-delivery strategies, experiment runner, evaluation, resource accounting, result models, and CLI/reporting. These are responsibilities, not a mandate to create one package per noun before implementation.

The runner must depend on strategy/provider contracts rather than concrete SDKs. Evaluation consumes normalized observations and evaluator-facing annotations, not strategy internals. Reporting consumes results; CLI delegates to application logic. Avoid circular imports, global mutable state, import-time side effects and hidden network calls.

Use the smallest representation that protects required invariants. Standard-library dataclasses and typing are appropriate for many internal objects; validated external schemas may use a suitable library when justified. Do not require an inheritance hierarchy, dependency injection framework, plugin discovery service or persistent store solely for future extensibility.

Design the supported public API intentionally. Version persistent formats when required, document compatibility changes, and preserve the interpretability of published experiments. Use semantic versioning and accurately declare supported Python versions.

## 16. Engineering Assurance and Public Distribution

### 16.1 Practical quality policy

Use Ruff, strict static typing for first-party Python, pytest, and standard coverage reporting. Add deterministic unit tests, integration tests and an end-to-end offline example as the corresponding functionality appears. Regression tests must address actual defects. Add property-based, metamorphic, fault-injection, contract, security and performance tests where relevant to implemented capabilities.

Proposed initial coverage policy: at least 85% global branch-aware coverage for first-party production code at feature acceptance; critical calculations, data integrity, evaluation and isolation boundaries must have meaningful invariant and boundary tests. Do not introduce universal per-module coverage gates without a demonstrated need and explicit approval. Coverage is not a measure of scientific validity.

Mutation testing is optional and diagnostic. It is not a mandatory development, pull-request or release gate for the clean implementation. Use targeted mutation testing only when justified by a concrete assurance need. Do not build custom mutation campaign orchestration, review registries, or evidence-management infrastructure by default. Do not optimize software solely to improve mutation scores.

During ordinary development, run focused checks; at feature acceptance, run applicable standard full-suite checks once on stable inputs. Report missing or failed verification honestly. Detailed operational requirements belong in the new constitution, AGENTS.md and testing documentation, not this Product Intent.

### 16.2 Packaging and CI

Use `pyproject.toml`, a lightweight core, and optional dependency extras for integrations when justified. Provide wheel and source distributions, clean-install checks, version and license metadata, a documented CLI and an intentionally supported Python API. Run standard CI early, expanding the supported Python/platform matrix and release validation as required by the actual product.

Before stable publication, validate package artifacts, supported environments, security and dependency checks, documentation, examples, compatibility and release metadata. Use PyPI Trusted Publishing and provenance where appropriate. Publication is an explicit maintainer decision.

### 16.3 Public repository

Keep GitHub focused on source, meaningful tests, curated fixtures, reproducible examples, CI, methodology, architecture documentation, license, changelog, contribution/security guidance, citation metadata and measured public results when available. Private AI-agent configuration, sessions, Spec-Kit working artifacts, local credentials, environments, caches and generated workspaces remain local or privately backed up according to `.gitignore`.

Public CI and package builds must work from a clean public checkout without relying on ignored local files. Do not claim features, coverage, security guarantees or empirical results not supported by evidence.

## 17. Functionality-First Delivery Sequence

Each milestone is a bounded product increment. These milestones guide the separate `roadmap.md` and feature specifications; they are not authorization to implement everything in one session.

| Milestone | Deliverable | Observable exit condition |
|---|---|---|
| M0 | Minimal foundation | Installable project skeleton, standard local checks and basic CI; no standalone generalized framework |
| M1 | First Full Context versus RAG comparison | Run one end-to-end local lexical-retrieval comparison through a shared runner; offline demo plus explicitly configured real model adapter |
| M2 | Provider and dense retrieval extensions | A real semantic/vector retrieval configuration and additional provider support where justified; comparable experiments |
| M3 | Hybrid knowledge delivery | Deterministic routing or combination with recorded decisions; compare three strategies |
| M4 | Expanded evaluation and economics | Additional applicable metrics and workload cost calculations with independently verified formulas |
| M5 | Reporting and usability | Documented CLI/API, portable JSON/CSV/Markdown/HTML reports as appropriate (`docs/cli-reference.md`, `docs/python-api.md`, `docs/schemas-and-metrics.md`, `docs/security-privacy-and-exports.md`) |
| M6 | Reusable scenario and dataset framework | Discover, validate and run representative scenario definitions; controlled generators and reference suite |
| M7 | Multilingual workloads | Controlled multilingual and cross-lingual comparisons |
| M8 | Code workloads | Representative code lookup, understanding and cross-file evidence comparisons |
| M9 | Retrieval configuration experiments | Controlled chunking, embeddings, top-k, lexical/dense/hybrid retrieval and reranking treatments |
| M10 | Statistical analysis | Paired comparisons, uncertainty, workload-specific break-even and decision support |
| M11 | Operational benchmarks | Caching, updates, concurrency, rate limits, reliability and scale |
| M12 | Security and trust workloads | Adversarial documents, abstention, authorization and leakage evaluations within supported boundaries |
| M13 | Expanded catalogue and release maturity | Broader representative support, compatibility, documentation and stable distribution |

M0 must be small and may be incorporated into M1 if that produces a clearer first feature. M1 includes the minimal data, evaluation, provider and reproducibility contracts required for a genuine comparison. Later milestones expand these capabilities, not postpone their essential correctness.

## 18. First Functional Milestone — Acceptance Criteria

The first working benchmark is the priority. It must demonstrate the following with a small, inspectable text corpus and a fixed question set containing answerable and unanswerable questions, including at least one distractor. Select a suitable subset of existing scenario definitions; do not create a complete registry first.

- AC-M1-01: A clean local installation can run a documented example through the CLI or Python API.
- AC-M1-02: Full Context and a genuine local lexical RAG strategy execute against the same corpus and questions using one runner and equivalent model settings.
- AC-M1-03: Full Context supplies all authorized corpus content or explicitly reports incompatibility; no silent omission is permitted.
- AC-M1-04: RAG selects passages through its documented algorithm and top-k configuration, not evaluator annotations or hardcoded correct evidence.
- AC-M1-05: Execution requests and traces demonstrate evaluator-only ground-truth isolation.
- AC-M1-06: An offline deterministic provider demonstrates the workflow and reproducible deterministic scoring without network calls or paid services.
- AC-M1-07: A minimal real model adapter can be configured explicitly. An opt-in real-model run can produce empirical observations when a compatible endpoint and credentials are available; lack of access is reported rather than fabricated.
- AC-M1-08: The result contains per-question outcomes, at least one deterministic answer score, an evidence availability/coverage measure, latency, applicable token usage or estimates, applicable cost or explicit unavailability, and sufficient configuration provenance.
- AC-M1-09: An incompatible context budget and a simulated provider failure are preserved as explicit outcomes; aggregate reports disclose their denominators.
- AC-M1-10: A machine-readable JSON result and a readable comparison are generated without external storage infrastructure.
- AC-M1-11: Focused regression and integration tests verify the above, and standard applicable lint, typing, test and coverage checks pass.
- AC-M1-12: Documentation identifies the lexical baseline and offline demonstration limitations. No conclusion about general RAG versus Full Context superiority follows from the fixture or a single small experiment.

Passing the offline example establishes software functionality, not empirical model performance. A separately recorded real-model run establishes observations for that configured workload, not a universal ranking.

Do not block M1 on dense retrieval, Hybrid routing, advanced scenario registries, extensive statistical analysis, performance infrastructure, multimodal ingestion or mutation testing.

## 19. Stable Product Acceptance

The initial stable product must provide documented Full Context, RAG and Hybrid execution; at least one usable real-model integration and deterministic offline examples; a local dense retrieval implementation alongside the simple baseline; representative materially different workloads; dataset validation and ground-truth isolation; applicable quality and resource measurements; cost analysis; reproducible configurations and transparent failures; a usable CLI/API; portable result exports and readable reports; and a validated PyPI distribution.

Representative workload support must extend beyond the first fixture. Prioritize exact and semantic retrieval, multi-document reasoning, distractors, needle-in-a-haystack, and no-answer/abstention examples as appropriate to the reference suite. The full catalogue remains an incremental development goal, not an assertion of coverage at stable publication.

Scientific acceptance requires defensible methodology, documented evaluator and metric definitions, reproducible experiment inputs, transparent uncertainty and limitations, and no hidden treatment differences. Engineering acceptance requires applicable standard quality checks, meaningful critical behavioral tests, validated packaging, documented public interfaces and no known unresolved blocking security or correctness defects.

## 20. Non-Goals

Contextra is not intended to become a general-purpose RAG or agent framework, document management system, vector database, model training framework, LLM inference engine, enterprise authorization platform, universal AI evaluation platform, hosted SaaS product or replacement for existing document processing libraries.

The initial implementation is not intended to create a distributed benchmark scheduler, generic workflow engine, custom test framework, mutation engine, bespoke CI orchestration system, custom dependency manager, or generalized evidence database.

Integration with existing products or future extension points is allowed when it serves the benchmarking objective. Avoid recreating their capabilities without a concrete requirement.

## 21. Specification and Change Governance

This Product Intent defines the target product and the order of delivery. The new `.specify/memory/constitution.md` defines essential non-negotiable engineering and scientific principles. `specs/benchmark-scenarios.md` defines the detailed scientific workload requirements. `roadmap.md` tracks milestone sequencing. `AGENTS.md` contains concise local operational guidance. `CONTRIBUTING.md` and testing documentation contain executable development procedures as needed.

The clean implementation is a new codebase. Legacy specifications, test reports, policies and mutation evidence do not automatically govern it or establish its verification status. Reuse proven algorithms or test cases only after inspecting their contracts and suitability.

The retained benchmark specification must be reconciled with this delivery order and the new engineering policy before it becomes the active specification. Preserve its scientific requirements and stable catalogue identities; explicitly amend any legacy mandatory mutation gate or foundation-first sequencing that conflicts with the approved clean implementation. Do not silently weaken scientific requirements or claim unapproved amendments are adopted.

Use Spec-Kit for one bounded functional feature at a time. Each approved feature specification must identify applicable requirements, measurable acceptance criteria, exclusions and dependencies. The entire Product Intent and benchmark catalogue are context, not the implementation backlog for a single feature.

Material changes to scope, scientific methodology, public contracts or mandatory engineering policy require explicit maintainer approval. Record significant decisions without creating unnecessary documentation or bureaucracy.

## 22. Final Product Definition

Contextra enables developers and researchers to measure, compare and understand knowledge-delivery architectures using controlled workloads, transparent strategy configurations, trustworthy evaluations, reproducible observations and documented economic assumptions.

It does not exist to prove that one architecture is universally superior. It exists to make the relevant trade-offs measurable.

Build the smallest working comparison. Verify it. Learn from it. Extend it deliberately.

**Measure. Compare. Understand.**
