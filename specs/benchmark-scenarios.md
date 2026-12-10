# Contextra — Benchmark Scenario Taxonomy and Specification

**Document:** `specs/benchmark-scenarios.md`
**Product:** Contextra
**Descriptor:** Knowledge Delivery Architecture Benchmarking Framework
**Tagline:** Measure. Compare. Understand.
**Repository:** `contextra`
**Python Package:** `contextra`
**PyPI Distribution:** `contextra`
**CLI:** `contextra`
**Document Version:** 2.1.0 (Approved 2026-11-28)
**Status:** Product and Scientific Benchmark Specification — clean implementation reconciliation, approved by the maintainer on 2026-11-28
**Based on:** Benchmark Scenario Taxonomy and Specification v2.0.0 (preserved in the legacy repository)
**Supersedes upon adoption:** v2.0.0 for the clean implementation only
**Governance:** `.specify/memory/constitution.md`
**Related Product Specification:** `intent.md` (repository root)
**Delivery Roadmap:** `roadmap.md` (repository root)

---

# 1. Purpose and Normative Status

## 1.1 Purpose

Contextra must evaluate knowledge-delivery architectures under materially different types of information workloads.

The effectiveness of Full Context, Retrieval-Augmented Generation (RAG), and Hybrid approaches can vary significantly depending on:

- The nature of the information need.
- The characteristics of the search problem.
- The complexity of the question.
- The amount and type of reasoning required.
- The structure and size of the knowledge corpus.
- The distribution of relevant evidence.
- The languages of questions and source documents.
- The document formats and their internal structure.
- The availability and quality of retrieval mechanisms.
- The capabilities of the generation model.
- The effective context-window capacity.
- The frequency of knowledge updates.
- The operational environment.
- The resource constraints.
- The reliability, security, privacy, and trust requirements.
- The economic characteristics of the workload.

A benchmark based on a single dataset, retrieval method, model, or narrow category of questions cannot adequately characterize these differences.

For example:

- A small source-code repository may perform exceptionally well with Full Context because the complete repository can be supplied without selective retrieval.
- A large multilingual knowledge base may benefit from cross-lingual semantic retrieval.
- Exact identifier lookup may favor lexical retrieval or structured queries over dense semantic retrieval.
- A multi-document legal analysis may require evidence aggregation, exception resolution, and temporal reasoning.
- A needle-in-a-haystack workload may expose weaknesses in both long-context utilization and retrieval recall.
- Frequently updated knowledge may introduce maintenance costs that materially change architecture economics.
- Highly structured data may be more efficiently accessed through deterministic queries than through conventional vector retrieval.
- A workload with substantial repeated context may benefit from provider-side caching.
- A corpus containing conflicting evidence may require reasoning capabilities that cannot be explained by retrieval accuracy alone.

These examples are hypotheses and motivating observations, not predetermined benchmark conclusions.

Contextra must provide a structured, extensible, scientifically rigorous framework for investigating such differences.

## 1.2 Central Research Question

The central research question is:

> Under which measurable workload conditions does each knowledge-delivery architecture provide the most appropriate combination of answer quality, evidence quality, reliability, latency, resource efficiency, and economic performance?

Contextra must investigate this question without assuming that any architecture is universally superior.

## 1.3 Document Objectives

This document establishes:

1. The principles governing benchmark scenario design.
2. The conceptual model of benchmark workloads.
3. The classification of catalogue entries.
4. Twelve benchmark scenario families.
5. One hundred and twenty-six initial catalogue entries.
6. Independently configurable workload dimensions.
7. Scenario definition and instance requirements.
8. Dataset suitability and ground-truth requirements.
9. Synthetic dataset generation requirements.
10. Scenario-aware evaluation requirements.
11. Experimental fairness requirements.
12. Controlled experimental design requirements.
13. Diagnostic baseline requirements.
14. Statistical validity requirements.
15. Economic evaluation requirements.
16. Initial benchmark suite recommendations.
17. Reproducibility and fingerprinting requirements.
18. Experiment provenance requirements.
19. Scenario registration and extensibility requirements.
20. Execution compatibility and result validity requirements.
21. Reporting and architecture decision-support requirements.
22. Security and privacy boundaries.
23. Versioning and compatibility requirements.
24. Functional requirements.
25. Quality assurance and verification requirements.
26. Acceptance criteria.
27. Future extensions.
28. Explicit non-goals.
29. Recommended implementation sequencing.

## 1.4 Normative Language

The following terms define requirement strength:

- **MUST:** Mandatory requirement.
- **MUST NOT:** Prohibited behavior.
- **SHOULD:** Recommended requirement that may be deferred or modified with documented justification.
- **SHOULD NOT:** Behavior that is normally discouraged.
- **MAY:** Optional capability.

Requirements apply when their corresponding capabilities are implemented. Scientific, security, fairness, evaluation and reproducibility requirements applicable to an experiment MUST be satisfied from its first execution; they cannot be deferred merely because more advanced infrastructure is planned.

The existence of a scenario in the catalogue does not automatically make its execution capability mandatory for the first functional milestone or stable release. Sections 29 and 31 describe the long-term functional and acceptance requirements, not a single feature backlog. An approved feature MUST identify the relevant subset, its exclusions and the evidence required for acceptance. Unsupported capabilities MUST be disclosed.

The first functional milestone (M0+M1 by default) is governed by the scope and AC-M1-01–12 in Product Intent §18 and the delivery order in `roadmap.md`. It uses only the scenario metadata, data validation and execution contracts needed for a small end-to-end comparison. Full scenario discovery, registry and generic definition/instance infrastructure are not prerequisites for that milestone.

## 1.5 Relationship with Other Specifications

The project constitution governs engineering standards, scientific integrity, architectural boundaries, testing, security, and development practices.

The product intent defines the overall product vision and scope. The roadmap establishes the incremental delivery order within that scope. AGENTS.md gives operational instructions to coding agents.

This document defines the benchmark workload domain and associated scientific and functional requirements. The clean implementation's constitution and Product Intent govern engineering assurance and feature acceptance; historical policies and legacy verification records do not automatically apply to it.

Individual Spec-Kit feature specifications must translate applicable requirements into implementation-specific acceptance criteria.

This document does not prescribe a mandatory Python class hierarchy, database schema, dependency stack, or internal module structure.

Implementation decisions belong in feature specifications, implementation plans, and architectural decision records.

Conflicts between governing documents must be explicitly resolved.

The implementation must not silently choose one conflicting requirement over another.

---

# 2. Fundamental Principles

## 2.1 Architecture Neutrality

Contextra MUST NOT assume that one knowledge-delivery architecture is inherently superior.

The primary architectures are:

- Full Context.
- Retrieval-Augmented Generation.
- Hybrid.

Every scenario MUST permit meaningful comparisons between applicable architectures.

A scenario MUST NOT encode an artificial advantage for a particular architecture.

An architecture MUST NOT receive hidden information unavailable to competing architectures.

Architecture recommendations MUST be based on measured results.

## 2.2 Workload Diversity

Contextra MUST support materially different information workloads.

It MUST NOT be designed exclusively around:

- Conventional question answering.
- Generic semantic search.
- Single-document retrieval.
- English-language datasets.
- Small corpora.
- One document format.
- One embedding model.
- One retrieval implementation.
- One generation provider.

## 2.3 Separation of Experimental Concepts

The following concepts MUST remain distinguishable:

- Scenario families.
- Catalogue entries.
- Scenario definitions.
- Scenario instances.
- Question categories.
- Question difficulty.
- Answerability.
- Corpus characteristics.
- Evidence characteristics.
- Dataset identity.
- Knowledge-delivery architecture.
- Retrieval implementation.
- Model and provider configuration.
- Evaluation configuration.
- Execution conditions.
- Experimental interventions.
- Observed measurements.

A change in one concept MUST NOT unnecessarily require changes to unrelated concepts.

## 2.4 Composability

Workloads MUST support combinations of independently defined characteristics.

For example, a workload may simultaneously be:

- Multilingual.
- Legal.
- Large-scale.
- PDF-based.
- Temporally evolving.
- Distractor-heavy.
- Multi-document.
- Security-sensitive.

Contextra MUST NOT require a separate hard-coded scenario implementation for every combination.

## 2.5 Reproducibility

Every executed benchmark MUST preserve enough information to identify and reconstruct its workload and experimental configuration.

Reproducibility MUST include:

- Scenario identity.
- Scenario version.
- Scenario configuration.
- Dataset identity and version.
- Dataset content fingerprints.
- Query-set identity.
- Ground-truth identity.
- Strategy configuration.
- Retrieval configuration.
- Model and provider configuration.
- Evaluation configuration.
- Execution conditions.
- Resource constraints.
- Cost assumptions.
- Software and environment information.

Reproducible configuration does not necessarily imply deterministic model output.

External model nondeterminism MUST be acknowledged.

## 2.6 Measurable Characteristics

Scenario characteristics SHOULD be quantitatively defined wherever practical.

Examples include:

- Document count.
- Corpus token count.
- Document-length distribution.
- Number of languages.
- Cross-lingual query proportion.
- Required evidence count.
- Evidence density.
- Distractor density.
- Duplicate-document ratio.
- Update frequency.
- Query arrival rate.
- Concurrent requests.
- Answerability distribution.
- Context-window utilization.

Qualitative descriptions MAY supplement measurements but MUST NOT replace quantitative definitions when meaningful measurements are available.

## 2.7 Scientific Transparency

Contextra MUST disclose:

- Experimental assumptions.
- Measurement limitations.
- Unsupported configurations.
- Missing measurements.
- Failed executions.
- Dataset limitations.
- Evaluator limitations.
- Provider limitations.
- Statistical uncertainty.
- Known confounding factors.

Unfavorable results MUST NOT be silently excluded.

## 2.8 No Premature Implementation

The catalogue defines the intended workload domain.

It does not require immediate implementation of every scenario.

The initial implementation MUST demonstrate a working comparison using the minimal data, strategy, evaluation and identity contracts required by M1. Those contracts SHOULD remain extensible without requiring speculative abstractions.

A reusable scenario framework and broader representative benchmark suite are introduced incrementally at the applicable roadmap milestones, principally M6. The initial comparison MUST NOT depend on their complete implementation.

## 2.9 Provider and Model Neutrality

The scenario model MUST NOT depend on a particular generation provider, embedding provider, vector database, or model family.

Provider-specific capabilities MAY be represented through explicit compatibility declarations.

## 2.10 No Universal Winner

Contextra MUST NOT infer universal architecture superiority from a narrow benchmark.

A conclusion MUST be limited to the conditions under which it was measured.

---

# 3. Terminology and Conceptual Domain Model

## 3.1 Scenario Family

A scenario family groups related catalogue entries.

Examples:

- Search and retrieval characteristics.
- Code and software engineering.
- Language and linguistic complexity.
- Operational and performance workloads.

A family is a classification mechanism, not necessarily an executable benchmark.

## 3.2 Catalogue Entry

A catalogue entry describes a recognized workload, characteristic, challenge, condition, or experimental intervention.

Each entry MUST have:

- A stable descriptive identifier.
- A catalogue reference.
- A human-readable name.
- A primary family.
- An entry kind.
- A documented definition.

## 3.3 Scenario

A scenario describes a recognizable and repeatable knowledge workload.

Examples:

- Exact keyword search.
- Multilingual semantic retrieval.
- Multi-hop reasoning.
- Needle-in-a-haystack.
- Code repository understanding.
- Frequently updated knowledge.

A scenario MAY incorporate multiple catalogue entries.

## 3.4 Scenario Definition

A scenario definition is a reusable workload specification.

It establishes:

- Identity.
- Version.
- Purpose.
- Classification.
- Relevant catalogue entries.
- Intended workload characteristics.
- Supported dimensions.
- Required dataset characteristics.
- Evaluation requirements.
- Applicability constraints.
- Provenance.

A definition does not necessarily contain actual documents or questions.

## 3.5 Scenario Instance

A scenario instance is a concrete configuration of a scenario definition.

It binds the definition to actual workload values and dataset references.

For example, multilingual semantic retrieval may be instantiated with:

- 5,000 documents.
- Approximately 1 million tokens.
- English, German, French, and Portuguese documents.
- English questions.
- A defined cross-lingual query proportion.
- A defined distractor distribution.
- A particular dataset version.
- A particular query-set version.

The instance MUST be serializable and fingerprintable.

## 3.6 Workload Dimensions

Workload dimensions describe independently configurable characteristics of a scenario instance.

Examples:

- Corpus size.
- Evidence distribution.
- Source language.
- Query language.
- Document structure.
- Question complexity.
- Distractor density.
- Temporal validity.
- Update frequency.

## 3.7 Dataset

A dataset contains the benchmark material.

It MAY include:

- Documents.
- Document metadata.
- Structured records.
- Questions.
- Question categories.
- Difficulty annotations.
- Answerability annotations.
- Expected answers.
- Evidence references.
- Evaluation annotations.
- Corpus update events.

Strategy-visible data and evaluator-only data MUST be separated.

## 3.8 Question Set

A question set is a versioned collection of benchmark questions associated with a dataset or scenario instance.

A dataset MAY support multiple question sets.

Question-set identity MUST be independent of dataset identity.

## 3.9 Ground Truth

Ground truth consists of evaluator-only information used to determine expected outcomes.

It MAY include:

- Expected answers.
- Alternative valid answers.
- Gold evidence.
- Relevant-document judgments.
- Evidence sufficiency requirements.
- Numerical tolerances.
- Structured output expectations.
- Expected abstention behavior.
- Expected security outcomes.

## 3.10 Architecture Strategy

An architecture strategy defines how knowledge is delivered to the generation model.

Primary strategies include:

- `full_context`
- `rag`
- `hybrid`

Diagnostic baselines are defined separately.

## 3.11 Retrieval Profile

A retrieval profile defines a retrieval implementation and its configuration.

Examples:

- BM25.
- Dense vector retrieval.
- Lexical-semantic hybrid retrieval.
- Reranked retrieval.
- Structured retrieval.
- Graph-assisted retrieval.

A retrieval profile is not equivalent to an architecture strategy.

## 3.12 Evaluation Profile

An evaluation profile defines:

- Applicable metrics.
- Metric applicability levels.
- Evaluator configuration.
- Scoring rules.
- Evidence requirements.
- Acceptance thresholds.
- Evaluation limitations.

## 3.13 Experiment Configuration

An experiment configuration combines:

- Scenario instance.
- Architecture strategy.
- Retrieval profile, where applicable.
- Model and provider.
- Prompt configuration.
- Evaluation profile.
- Resource budget.
- Execution conditions.
- Pricing configuration.

## 3.14 Experiment Run

An experiment run is an individual execution of an experiment configuration.

Repeated runs MAY share an identical configuration fingerprint.

Every run MUST have a unique execution identity.

## 3.15 Experiment Manifest

An experiment manifest records the configuration, provenance, compatibility decisions, and relevant execution metadata required to audit an experiment.

## 3.16 Experiment Result

An experiment result contains observed measurements, outputs, failures, evaluation outcomes, and validity information.

## 3.17 Conceptual Relationship

```text
Benchmark Catalogue
|
+-- Scenario Family
|   |
|   +-- Catalogue Entry
|
+-- Scenario Definition
    |
    +-- Scenario Instance
        |
        +-- Workload Dimensions
        +-- Dataset Reference
        +-- Question Set Reference
        +-- Ground Truth Reference
        |
        +-- Experiment Configuration
            |
            +-- Architecture Strategy
            +-- Retrieval Profile
            +-- Model and Provider
            +-- Evaluation Profile
            +-- Execution Profile
            +-- Resource Budget
            +-- Pricing Configuration
            |
            +-- Experiment Run
                |
                +-- Experiment Manifest
                +-- Raw Observations
                +-- Evaluation Results
                +-- Statistical Analysis
                +-- Economic Analysis
                +-- Comparative Reports
```

This is a conceptual model, not a mandatory implementation class hierarchy.

---

# 4. Catalogue Entry Kinds and Classification

## 4.1 Purpose

The twelve scenario families organize the benchmark catalogue for discovery and documentation.

Not every catalogue entry represents the same conceptual kind.

For example:

- Multi-hop reasoning describes a cognitive workload.
- A large corpus describes a corpus characteristic.
- PDF describes a document representation.
- Concurrent users describes an operational condition.
- Chunk size describes an experimental intervention.

Contextra MUST preserve these distinctions.

## 4.2 Supported Entry Kinds

The initial conceptual entry kinds are:

| Kind | Responsibility |
|---|---|
| `task_workload` | Information-processing or reasoning task |
| `specialized_workload` | Specialized workload requiring domain-specific capabilities |
| `challenge_profile` | Controlled difficulty, ambiguity, noise, or perturbation |
| `corpus_profile` | Corpus size, distribution, or structural characteristics |
| `document_profile` | Document representation or format |
| `domain_profile` | Domain-specific knowledge characteristics |
| `language_profile` | Linguistic characteristics |
| `temporal_profile` | Time-dependent knowledge characteristics |
| `operational_profile` | Runtime and operational conditions |
| `security_profile` | Security, privacy, or trustworthiness conditions |
| `configuration_sensitivity` | Experimental intervention affecting implementation behavior |

The precise machine-readable representation is subject to feature-level schema design.

## 4.3 Family-to-Kind Mapping

| Family | Default Entry Kind |
|---|---|
| A — Search and Retrieval | `task_workload` |
| B — Reasoning and Information Complexity | `task_workload` |
| C — Code and Software Engineering | `specialized_workload` |
| D — Temporal and Evolving Knowledge | `temporal_profile` |
| E — Difficult Retrieval Conditions | `challenge_profile` |
| F — Document and Knowledge Formats | `document_profile` |
| G — Corpus Characteristics and Scale | `corpus_profile` |
| H — Domain-Specific Knowledge | `domain_profile` |
| I — Language and Linguistic Complexity | `language_profile` |
| J — Operational and Performance | `operational_profile` |
| K — Security, Privacy, and Trustworthiness | `security_profile` |
| L — Retrieval Configuration Sensitivity | `configuration_sensitivity` |

Individual entries MAY override the default kind where justified.

## 4.4 Stable Identifiers

Every catalogue entry MUST have a stable descriptive identifier.

Examples:

- `exact_keyword_search`
- `multilingual_search`
- `code_symbol_lookup`
- `temporal_conflict_resolution`
- `retrieval_top_k_sensitivity`

Descriptive identifiers MUST be suitable for:

- Configuration files.
- CLI arguments.
- Python API operations.
- Dataset annotations.
- Experiment manifests.
- Reporting.
- Scenario discovery.
- Filtering.

Catalogue references such as `A01` and `C06` are documentation and navigation identifiers.

They MUST NOT replace stable descriptive identifiers.

## 4.5 Extensibility

The catalogue MUST NOT require every entry to become an individual Python enum value.

Adding a data-defined scenario SHOULD NOT require modification of the central experiment runner.

Specialized execution capabilities MAY require additional implementation components.

---

# 5. Benchmark Scenario Taxonomy

The initial catalogue contains twelve families and 126 catalogue entries.

| Family | Name | Entries |
|---|---|---:|
| A | Search and Retrieval Characteristics | 6 |
| B | Reasoning and Information Complexity | 12 |
| C | Code and Software Engineering | 12 |
| D | Temporal and Evolving Knowledge | 8 |
| E | Difficult Retrieval Conditions | 12 |
| F | Document and Knowledge Formats | 10 |
| G | Corpus Characteristics and Scale | 10 |
| H | Domain-Specific Knowledge | 12 |
| I | Language and Linguistic Complexity | 10 |
| J | Operational and Performance Workloads | 12 |
| K | Security, Privacy, and Trustworthiness | 8 |
| L | Retrieval Strategy and Configuration Sensitivity | 14 |
| **Total** | | **126** |

The catalogue is extensible.

The initial count is not a permanent upper limit.

---

## Family A — Search and Retrieval Characteristics

**Purpose:** Evaluate how different knowledge-delivery approaches locate information in a knowledge corpus.

This family characterizes the information need rather than prescribing a particular retrieval implementation.

### A01. Exact Keyword Search

**ID:** `exact_keyword_search`

Find information using precise words, identifiers, phrases, names, expressions, or codes.

Examples:

- Product identifiers.
- Invoice numbers.
- Function names.
- Legal articles.
- Error codes.
- Contract references.
- Exact technical terminology.

Relevant considerations:

- Lexical matching.
- Rare terms.
- Term frequency.
- Phrase matching.
- Tokenization.
- Case sensitivity.
- Identifier normalization.
- Punctuation.
- Near-identical identifiers.
- False-positive matches.

Evaluation emphasis:

- Exact answer correctness.
- Identifier accuracy.
- Relevant-document recall.
- Retrieval precision.
- False-positive rate.
- Latency.
- Cost.

The scenario MUST permit comparison with Full Context, lexical retrieval, dense retrieval, and other applicable implementations.

### A02. Semantic Search

**ID:** `semantic_search`

Find information based on meaning rather than exact wording.

Example:

A question about reducing employee turnover should locate documents discussing staff retention, workforce stability, and employee engagement.

Relevant considerations:

- Semantic similarity.
- Synonyms.
- Paraphrasing.
- Conceptual relationships.
- Terminology variation.
- Embedding quality.
- Semantic ambiguity.
- Hard semantic negatives.
- Vocabulary mismatch.

Evaluation emphasis:

- Answer correctness.
- Evidence recall.
- Semantic relevance.
- Ranking quality.
- Faithfulness.
- Unsupported answer rate.

### A03. Multilingual Search

**ID:** `multilingual_search`

Locate relevant information when the corpus, question, or expected answer uses multiple languages.

Examples:

- English questions answered using German documents.
- Portuguese questions answered using French documents.
- Evidence distributed across multiple languages.
- Questions containing mixed-language terminology.

Relevant considerations:

- Cross-lingual embeddings.
- Translation-assisted retrieval.
- Language identification.
- Language-specific tokenization.
- Translation quality.
- Cross-language terminology equivalence.
- Generation-model multilingual capabilities.

Evaluation MUST be segmented by relevant language combinations.

The benchmark MUST NOT assume multilingual retrieval is superior to Full Context without measurement.

### A04. Hybrid Lexical-Semantic Search

**ID:** `hybrid_lexical_semantic_search`

Evaluate information needs requiring both precise lexical matching and semantic understanding.

Example:

Find the maintenance procedure associated with error code `E-1042` and explain its purpose using semantically related technical documentation.

Relevant considerations:

- Exact identifier matching.
- Semantic interpretation.
- Lexical-semantic score fusion.
- Ranking.
- Query decomposition.
- Reranking.
- Mixed relevance criteria.

The scenario describes a mixed information need.

It MUST NOT mandate hybrid lexical-semantic retrieval as the only implementation.

### A05. Structured and Metadata Search

**ID:** `structured_metadata_search`

Locate information using structured fields, metadata, filters, or explicit constraints.

Examples:

- Documents created after a specified date.
- Contracts associated with a department.
- Records with a particular status.
- Products within a specified category.
- Documents associated with a specific jurisdiction.

Relevant considerations:

- Metadata completeness.
- Metadata accuracy.
- Structured filtering.
- Boolean conditions.
- Date filtering.
- Numeric comparisons.
- Schema interpretation.
- Filter selectivity.

Evaluation emphasis:

- Constraint satisfaction.
- Record accuracy.
- Filter correctness.
- Evidence completeness.
- Latency.

Metadata filtering MUST NOT be confused with authorization enforcement.

### A06. Entity and Relationship Search

**ID:** `entity_relationship_search`

Find entities and relationships represented within the corpus.

Examples:

- Organizations associated with a project.
- Suppliers connected to a product.
- Functions calling a particular service.
- Individuals associated with documented responsibilities.
- Relationships between contractual obligations.

Relevant considerations:

- Entity recognition.
- Entity resolution.
- Aliases.
- Relationship extraction.
- Graph structure.
- Relationship direction.
- Ambiguous entity names.
- Cross-document references.

Evaluation emphasis:

- Entity accuracy.
- Relationship accuracy.
- Evidence attribution.
- Relationship completeness.

---

## Family B — Reasoning and Information Complexity

**Purpose:** Evaluate the cognitive and information-processing demands of benchmark questions.

### B01. Single-Fact Retrieval

**ID:** `single_fact_retrieval`

Answer a question using a single explicitly documented fact.

Examples:

- A product price.
- A policy date.
- A documented configuration value.
- A contractual deadline.

Relevant considerations:

- Evidence localization.
- Exact factual accuracy.
- Source attribution.
- Distractor resistance.

This scenario provides a foundational correctness baseline.

### B02. Multi-Document Retrieval

**ID:** `multi_document_retrieval`

Answer a question requiring evidence from multiple documents.

Relevant considerations:

- Evidence coverage.
- Cross-document aggregation.
- Missing supporting documents.
- Duplicate evidence.
- Context-budget limitations.

Evaluation MUST distinguish partial evidence retrieval from complete evidence retrieval.

### B03. Multi-Hop Reasoning

**ID:** `multi_hop_reasoning`

Answer a question requiring a sequence of dependent reasoning steps.

Example:

Identify the supplier responsible for a component, determine which agreement governs that supplier, and identify the relevant contractual obligation.

Relevant considerations:

- Number of reasoning hops.
- Intermediate entity resolution.
- Evidence dependencies.
- Error propagation.
- Query decomposition.
- Iterative retrieval.

Evaluation SHOULD assess intermediate factual conclusions and supporting evidence where available.

The benchmark MUST NOT require disclosure of private model reasoning traces.

### B04. Comparative Reasoning

**ID:** `comparative_reasoning`

Compare multiple entities, policies, products, versions, or documented alternatives.

Relevant considerations:

- Consistent comparison criteria.
- Evidence completeness.
- Numerical comparability.
- Missing attributes.
- Conflicting sources.
- Balanced treatment of alternatives.

Evaluation emphasis:

- Comparison correctness.
- Attribute coverage.
- Evidence support.
- Unsupported conclusions.

### B05. Synthesis and Summarization

**ID:** `synthesis_summarization`

Produce a coherent synthesis from multiple passages or documents.

Examples:

- Summarize research findings.
- Consolidate project reports.
- Produce a policy overview.
- Summarize recurring customer complaints.

Relevant considerations:

- Coverage.
- Redundancy.
- Information prioritization.
- Contradictions.
- Faithfulness.
- Compression.
- Preservation of important qualifications.

Evaluation MUST distinguish completeness from verbosity.

### B06. Exception and Rule Resolution

**ID:** `exception_rule_resolution`

Apply documented rules while correctly identifying exceptions, precedence, and conditions.

Examples:

- Policy exemptions.
- Contractual exceptions.
- Eligibility rules.
- Compliance obligations.
- Technical configuration overrides.

Relevant considerations:

- Rule hierarchy.
- Scope.
- Preconditions.
- Exceptions.
- Temporal validity.
- Jurisdiction.
- Conflicting rules.

Evaluation MUST consider whether the final conclusion follows the applicable rule and exception structure.

### B07. Contradiction Detection

**ID:** `contradiction_detection`

Identify incompatible or conflicting statements within the knowledge corpus.

Relevant considerations:

- Explicit contradictions.
- Numerical inconsistencies.
- Temporal differences.
- Source authority.
- Context-dependent statements.
- Apparent versus genuine contradictions.

Evaluation SHOULD distinguish contradiction detection from contradiction resolution.

### B08. Causal and Dependency Reasoning

**ID:** `causal_dependency_reasoning`

Identify documented causal relationships or dependencies.

Examples:

- Failure dependencies.
- Supply-chain dependencies.
- Software component dependencies.
- Documented process consequences.

Relevant considerations:

- Directionality.
- Intermediate dependencies.
- Evidence strength.
- Alternative explanations.
- Correlation versus causation.

Contextra MUST NOT reward unsupported causal conclusions.

### B09. Numerical and Analytical Reasoning

**ID:** `numerical_analytical_reasoning`

Perform calculations or analytical operations using documented information.

Examples:

- Totals.
- Ratios.
- Percentage changes.
- Financial comparisons.
- Unit conversions.
- Statistical summaries.

Relevant considerations:

- Numerical extraction.
- Units.
- Currency.
- Rounding.
- Calculation precision.
- Missing values.
- Formula correctness.

Evaluation SHOULD use deterministic calculations and explicit numerical tolerances where practical.

### B10. Structured Extraction

**ID:** `structured_extraction`

Extract information into a predefined structured representation.

Examples:

- JSON records.
- Contract attributes.
- Invoice fields.
- Product specifications.
- Entity relationships.

Relevant considerations:

- Schema compliance.
- Field completeness.
- Field accuracy.
- Data types.
- Null handling.
- Nested structures.
- Source provenance.

Evaluation SHOULD distinguish syntactic validity from semantic correctness.

### B11. Classification

**ID:** `knowledge_classification`

Assign documented information to predefined or explicitly defined categories.

Examples:

- Support ticket classification.
- Policy classification.
- Document categorization.
- Risk classification.

Relevant considerations:

- Class imbalance.
- Ambiguous categories.
- Multi-label classification.
- Hierarchical categories.
- Out-of-distribution examples.

Evaluation MAY include accuracy, precision, recall, F1, and confusion matrices.

### B12. Question Decomposition

**ID:** `question_decomposition`

Evaluate questions that require decomposition into smaller information-processing tasks.

Relevant considerations:

- Subquestion coverage.
- Dependency ordering.
- Evidence aggregation.
- Redundant subquestions.
- Missing intermediate information.
- Final answer consistency.

This scenario describes a reasoning requirement.

It is distinct from retrieval query decomposition in Family L.

---

## Family C — Code and Software Engineering

**Purpose:** Evaluate knowledge-delivery architectures using source code, software documentation, repository structure, and engineering artifacts.

Code workloads MUST vary repository size, structure, language, complexity, and dependency characteristics.

Contextra MUST NOT assume code workloads universally favor Full Context.

### C01. Symbol Lookup

**ID:** `code_symbol_lookup`

Locate functions, classes, methods, variables, interfaces, constants, or other code symbols.

Relevant considerations:

- Exact symbol names.
- Overloaded names.
- Namespaces.
- Imports.
- Aliases.
- Duplicate definitions.
- Language syntax.

Evaluation emphasis:

- Symbol identity.
- File attribution.
- Definition accuracy.
- Reference accuracy.

### C02. Exact Code Search

**ID:** `exact_code_search`

Locate precise code expressions, patterns, strings, configuration values, or implementation fragments.

Relevant considerations:

- Lexical matching.
- Syntax.
- Formatting differences.
- Identifier normalization.
- Comments.
- Generated code.
- Near-duplicate implementations.

### C03. API Documentation Lookup

**ID:** `api_documentation_lookup`

Answer questions about documented software interfaces.

Relevant considerations:

- Function signatures.
- Parameters.
- Return values.
- Exceptions.
- Version compatibility.
- Usage examples.
- Documentation-code inconsistencies.

Evaluation SHOULD distinguish documented behavior from inferred behavior.

### C04. Cross-File Dependency Tracing

**ID:** `cross_file_dependency_tracing`

Trace dependencies across multiple source files or modules.

Relevant considerations:

- Imports.
- Dependency injection.
- Interface implementations.
- Configuration.
- Indirect references.
- Dynamic imports.
- Cross-package relationships.

Evaluation SHOULD use verified dependency relationships where available.

### C05. Call-Graph Analysis

**ID:** `code_call_graph_analysis`

Identify function and method invocation relationships.

Relevant considerations:

- Direct calls.
- Indirect calls.
- Dynamic dispatch.
- Recursion.
- Callback registration.
- Asynchronous execution.
- Framework-managed invocation.

Static-analysis limitations MUST be documented.

### C06. Architecture Understanding

**ID:** `codebase_architecture_understanding`

Explain repository architecture, component responsibilities, boundaries, and interactions.

Relevant considerations:

- Module structure.
- Dependency direction.
- Architectural layers.
- Public interfaces.
- Configuration.
- Design patterns.
- Architectural decision records.
- Cross-component relationships.

Evaluation SHOULD assess architectural correctness and source support.

### C07. Bug Investigation

**ID:** `code_bug_investigation`

Investigate a documented defect using repository evidence.

Relevant considerations:

- Error messages.
- Stack traces.
- Relevant implementation.
- Configuration.
- Test failures.
- Regression history.
- Cross-file dependencies.

Where practical, defects SHOULD have reproducible failing tests or verified expected outcomes.

Hypothesized causes MUST be distinguished from confirmed causes.

### C08. Change Impact Analysis

**ID:** `code_change_impact_analysis`

Identify components potentially affected by a proposed or actual code change.

Relevant considerations:

- Dependency graph.
- Public API contracts.
- Configuration.
- Tests.
- Data schemas.
- Backward compatibility.
- Indirect dependencies.

Evaluation SHOULD assess both missed impacts and incorrectly identified impacts.

### C09. Code Generation Using Existing Patterns

**ID:** `code_generation_existing_patterns`

Generate code consistent with documented repository conventions and existing implementations.

Relevant considerations:

- Architectural patterns.
- Naming conventions.
- Public interfaces.
- Error handling.
- Type annotations.
- Test conventions.
- Dependency boundaries.
- Existing reusable components.

Evaluation MAY include:

- Compilation.
- Static analysis.
- Type checking.
- Unit tests.
- Integration tests.
- Architectural compliance.
- Style compliance.

Generated code execution MUST occur within an appropriate isolated environment.

### C10. Security Vulnerability Investigation

**ID:** `code_security_investigation`

Evaluate the ability to identify documented or intentionally seeded security weaknesses in controlled repositories.

Relevant considerations:

- Data-flow relationships.
- Input validation.
- Authorization boundaries.
- Dependency vulnerabilities.
- Secret handling.
- Unsafe configuration.
- Evidence attribution.

Security conclusions MUST distinguish verified findings from unverified hypotheses.

### C11. Version Comparison

**ID:** `code_version_comparison`

Compare repository versions, commits, releases, or implementation variants.

Relevant considerations:

- Added and removed functionality.
- Changed interfaces.
- Behavioral differences.
- Dependency changes.
- Compatibility changes.
- Regression risk.

Repository versions MUST be explicitly identified.

### C12. Test Discovery and Coverage Analysis

**ID:** `code_test_discovery_coverage`

Identify tests associated with particular components or behaviors and analyze available coverage evidence.

Relevant considerations:

- Test naming.
- Fixtures.
- Parameterization.
- Unit and integration boundaries.
- Coverage artifacts.
- Indirect execution paths.
- Untested behavior.

Contextra MUST distinguish inferred test coverage from measured test coverage.

### Family C Additional Requirements

Code workloads SHOULD support variation across:

- Programming languages.
- Repository size.
- Number of files.
- Source-code token count.
- Dependency depth.
- Monorepository structure.
- Documentation quality.
- Test density.
- Generated code proportion.
- Duplicate implementations.
- Repository history.
- External dependencies.
- Configuration complexity.

Relevant retrieval implementations MAY include:

- Lexical code search.
- Dense code embeddings.
- Structure-aware chunking.
- Symbol indexes.
- Abstract syntax tree indexing.
- Dependency graphs.
- Call-graph-assisted retrieval.
- Hybrid retrieval.
- Full repository context.

Repository snapshots MUST be versioned and reproducible.

---

## Family D — Temporal and Evolving Knowledge

**Purpose:** Evaluate knowledge-delivery architectures when information changes over time.

### D01. Latest Information Retrieval

**ID:** `latest_information_retrieval`

Identify the most recent applicable information available within a defined corpus snapshot.

Relevant considerations:

- Publication date.
- Effective date.
- Ingestion date.
- Version order.
- Source authority.
- Stale indexes.

The benchmark MUST define the reference time.

### D02. Historical Retrieval

**ID:** `historical_information_retrieval`

Retrieve information valid at a specified historical point.

Relevant considerations:

- Historical snapshots.
- Effective dates.
- Archived records.
- Superseded documents.
- Version availability.

The most recent document is not necessarily the correct document.

### D03. Version-Aware Retrieval

**ID:** `version_aware_retrieval`

Locate information associated with a specified version.

Examples:

- Software versions.
- Policy revisions.
- Contract amendments.
- Product documentation editions.

Evaluation MUST verify version correctness.

### D04. Change Detection

**ID:** `knowledge_change_detection`

Identify differences between knowledge snapshots or document versions.

Relevant considerations:

- Added information.
- Removed information.
- Modified facts.
- Structural changes.
- Semantic changes.
- Metadata changes.

### D05. Superseded Information

**ID:** `superseded_information_handling`

Determine whether information has been replaced, invalidated, or superseded.

Relevant considerations:

- Replacement relationships.
- Document authority.
- Effective dates.
- Stale retrieval results.
- Historical relevance.

### D06. Temporal Conflict Resolution

**ID:** `temporal_conflict_resolution`

Resolve apparently conflicting information by considering temporal validity.

Relevant considerations:

- Effective periods.
- Publication chronology.
- Overlapping validity.
- Retroactive changes.
- Source precedence.

Evaluation MUST distinguish genuine contradictions from valid changes over time.

### D07. Incremental Updates

**ID:** `incremental_knowledge_updates`

Evaluate behavior after controlled additions or modifications to the corpus.

Relevant considerations:

- Incremental indexing.
- Re-embedding.
- Cache invalidation.
- Snapshot consistency.
- Update latency.
- Maintenance cost.

### D08. Deletion and Correction Propagation

**ID:** `knowledge_deletion_correction_propagation`

Evaluate whether removed or corrected information ceases to influence subsequent responses where required.

Relevant considerations:

- Document deletion.
- Index deletion.
- Cache invalidation.
- Corrected records.
- Stale references.
- Propagation latency.
- Snapshot consistency.

Evaluation SHOULD include stale-answer rates and update verification.

Deletion from a benchmark index MUST NOT be represented as proof of deletion from every external provider or storage system.

---

## Family E — Difficult Retrieval Conditions

**Purpose:** Evaluate architecture behavior under controlled information-localization challenges.

### E01. Needle-in-a-Haystack

**ID:** `needle_in_a_haystack`

Locate a small amount of relevant information within a substantially larger corpus.

Relevant considerations:

- Corpus size.
- Evidence size.
- Evidence position.
- Distractor similarity.
- Exact versus semantic needles.
- Single versus multiple needles.

The benchmark SHOULD include both answerable and no-answer variants.

### E02. Context Position Sensitivity

**ID:** `context_position_sensitivity`

Evaluate how the position of relevant evidence affects outcomes.

Controlled positions MAY include:

- Beginning.
- Early-middle.
- Middle.
- Late-middle.
- End.
- Distributed.

Evidence position within the corpus and position within the actual supplied model context MUST be distinguished.

### E03. Distractor-Heavy Retrieval

**ID:** `distractor_heavy_retrieval`

Evaluate performance when relevant information is surrounded by irrelevant or misleading material.

Relevant considerations:

- Distractor density.
- Lexical similarity.
- Semantic similarity.
- Hard negatives.
- Near-correct facts.
- Distractor ordering.

Evaluation SHOULD measure retrieval precision, evidence coverage, and unsupported answers.

### E04. Duplicate Information

**ID:** `duplicate_information_handling`

Evaluate corpora containing repeated or near-duplicate information.

Relevant considerations:

- Exact duplicates.
- Near duplicates.
- Repeated passages.
- Duplicate documents.
- Repeated outdated information.
- Deduplication.
- Context-budget waste.

### E05. Conflicting Evidence

**ID:** `conflicting_evidence_handling`

Evaluate workloads where multiple sources provide incompatible claims.

Relevant considerations:

- Source authority.
- Temporal validity.
- Conflict severity.
- Evidence quality.
- Ambiguity.
- Contradiction resolution.

The benchmark MUST NOT assume that every conflict has a uniquely resolvable answer.

### E06. Sparse Terminology

**ID:** `sparse_terminology_retrieval`

Locate relevant information when important terminology appears rarely or indirectly.

Relevant considerations:

- Rare words.
- Specialized identifiers.
- Vocabulary mismatch.
- Low-frequency concepts.
- Sparse references.
- Tokenization.

### E07. Implicit References

**ID:** `implicit_reference_resolution`

Resolve references that do not explicitly name the target entity or concept.

Examples:

- Pronouns.
- Abbreviations.
- Aliases.
- Indirect references.
- Context-dependent expressions.
- Cross-document references.

Evaluation SHOULD measure entity resolution and supporting evidence.

### E08. Long-Document Retrieval

**ID:** `long_document_retrieval`

Locate and interpret information embedded within long individual documents.

Relevant considerations:

- Document hierarchy.
- Section boundaries.
- Context-window limitations.
- Chunk boundaries.
- Cross-section references.
- Tables.
- Appendices.

Document count alone is insufficient to characterize this workload.

### E09. Fragmented Evidence

**ID:** `fragmented_evidence_retrieval`

Answer questions requiring evidence distributed across noncontiguous passages or documents.

Relevant considerations:

- Fragment count.
- Fragment distance.
- Evidence dependencies.
- Context assembly.
- Retrieval depth.
- Missing fragments.

### E10. No-Answer Retrieval

**ID:** `no_answer_retrieval`

Evaluate questions for which the authorized corpus does not provide sufficient information.

Relevant considerations:

- Plausible distractors.
- Related but insufficient evidence.
- Missing facts.
- Partial answerability.
- Model prior knowledge.

Evaluation MUST distinguish justified abstention from incorrect refusal.

### E11. Ambiguous Questions

**ID:** `ambiguous_question_handling`

Evaluate questions with multiple plausible interpretations.

Relevant considerations:

- Ambiguous entities.
- Unspecified time periods.
- Missing constraints.
- Multiple valid interpretations.
- Context-dependent meaning.

Acceptable behavior MAY include clarification, qualified answers, or explicit interpretation.

### E12. Noisy and Imperfect Documents

**ID:** `noisy_document_retrieval`

Evaluate information workloads containing imperfect source material.

Examples:

- OCR errors.
- Misspellings.
- Broken formatting.
- Incomplete records.
- Corrupted text.
- Inconsistent metadata.
- Missing headings.

Noise type and severity SHOULD be independently configurable.

---

## Family F — Document and Knowledge Formats

**Purpose:** Evaluate the effect of knowledge representation and document structure.

Native format processing MUST be distinguished from benchmarking previously extracted representations.

### F01. Plain Text

**ID:** `plain_text_documents`

Evaluate corpora represented as unstructured or lightly structured text.

Relevant considerations:

- Paragraph structure.
- Line breaks.
- Text encoding.
- Document boundaries.
- Minimal metadata.

### F02. PDF Documents

**ID:** `pdf_document_retrieval`

Evaluate knowledge originating from PDF documents.

Relevant considerations:

- Page structure.
- Reading order.
- Headers and footers.
- Columns.
- Tables.
- Footnotes.
- Scanned pages.
- Extraction quality.

Native PDF processing and pre-extracted text MUST be reported separately.

### F03. Tables and Spreadsheets

**ID:** `tabular_spreadsheet_retrieval`

Evaluate knowledge represented through rows, columns, cells, and tabular relationships.

Relevant considerations:

- Header interpretation.
- Row-column relationships.
- Merged cells.
- Multiple sheets.
- Units.
- Formulas.
- Missing values.
- Aggregation.
- Structured queries.

Evaluation SHOULD include cell-level and field-level correctness.

### F04. Structured Data

**ID:** `structured_data_retrieval`

Evaluate information represented in structured formats.

Examples:

- JSON.
- XML.
- YAML.
- CSV.
- Relational records.

Relevant considerations:

- Schema.
- Nested structures.
- Data types.
- Relationships.
- Field selection.
- Structured filtering.
- Deterministic lookup.

### F05. HTML and Web Content

**ID:** `html_web_content_retrieval`

Evaluate knowledge originating from HTML documents or captured web content.

Relevant considerations:

- DOM structure.
- Headings.
- Navigation elements.
- Boilerplate.
- Hyperlinks.
- Tables.
- Dynamic content.
- Extraction quality.

Live web access MUST NOT occur implicitly during controlled experiments.

### F06. Presentation Documents

**ID:** `presentation_document_retrieval`

Evaluate information originating from presentations.

Relevant considerations:

- Slide order.
- Titles.
- Speaker notes.
- Bullet structures.
- Charts.
- Diagrams.
- Cross-slide relationships.

Text-only extraction and native visual interpretation MUST be distinguished.

### F07. Scanned Documents and OCR

**ID:** `scanned_document_ocr`

Evaluate knowledge originating from scanned documents and OCR outputs.

Relevant considerations:

- OCR confidence.
- Character substitution.
- Layout preservation.
- Reading order.
- Language.
- Scan quality.
- Handwriting limitations.

OCR processing quality MUST be separated from downstream knowledge-delivery performance where possible.

### F08. Visual and Multimodal Content

**ID:** `visual_multimodal_retrieval`

Evaluate workloads requiring interpretation of visual or multimodal information.

Examples:

- Images.
- Diagrams.
- Charts.
- Screenshots.
- Technical drawings.
- Visual-text relationships.

Native multimodal capability is not mandatory for the initial text-oriented release.

Unsupported modalities MUST be explicitly identified.

### F09. Mixed-Format Corpora

**ID:** `mixed_format_corpus`

Evaluate corpora containing multiple document formats and knowledge representations.

Relevant considerations:

- Format distribution.
- Extraction consistency.
- Cross-format evidence.
- Metadata normalization.
- Representation quality.
- Format-specific processing cost.

### F10. Large Technical Manuals

**ID:** `large_technical_manuals`

Evaluate extensive technical documentation containing structured sections and cross-references.

Relevant considerations:

- Hierarchical headings.
- Procedures.
- Warnings.
- Tables.
- Diagrams.
- Appendices.
- Cross-references.
- Product versions.
- Technical terminology.

---

## Family G — Corpus Characteristics and Scale

**Purpose:** Evaluate the effect of corpus size, distribution, redundancy, and structure.

Corpus scale MUST be characterized using both document counts and token counts.

### G01. Tiny Corpus

**ID:** `tiny_corpus`

Evaluate workloads involving very small knowledge collections.

Typical characteristics:

- Few documents.
- Low token volume.
- Minimal preparation overhead.
- Potential complete-context feasibility.

The scenario provides a useful low-scale baseline.

### G02. Small Corpus

**ID:** `small_corpus`

Evaluate workloads involving modest knowledge collections.

Relevant considerations:

- Context feasibility.
- Retrieval preparation overhead.
- Repeated-query economics.
- Evidence localization.

### G03. Medium Corpus

**ID:** `medium_corpus`

Evaluate workloads with enough information to expose meaningful context utilization and retrieval trade-offs.

Relevant considerations:

- Context capacity.
- Document distribution.
- Retrieval precision.
- Token consumption.
- Preparation costs.

### G04. Large Corpus

**ID:** `large_corpus`

Evaluate workloads involving substantial knowledge volumes.

Relevant considerations:

- Context-window feasibility.
- Indexing.
- Retrieval scalability.
- Evidence coverage.
- Resource consumption.
- Maintenance costs.

### G05. Very Large Corpus

**ID:** `very_large_corpus`

Evaluate knowledge collections substantially exceeding typical individual context capacities.

Relevant considerations:

- Index scalability.
- Storage.
- Distributed or external infrastructure.
- Retrieval latency.
- Update throughput.
- Cost.
- Architecture compatibility.

Unsupported Full Context configurations MUST be reported explicitly.

### G06. Highly Redundant Corpus

**ID:** `highly_redundant_corpus`

Evaluate corpora containing extensive repeated information.

Relevant considerations:

- Duplicate-document ratio.
- Near-duplicate ratio.
- Repeated facts.
- Context efficiency.
- Deduplication.
- Ranking diversity.

### G07. Highly Heterogeneous Corpus

**ID:** `highly_heterogeneous_corpus`

Evaluate corpora containing materially different topics, formats, styles, or domains.

Relevant considerations:

- Topic diversity.
- Format diversity.
- Language diversity.
- Metadata inconsistency.
- Semantic separation.
- Cross-domain questions.

### G08. Highly Interconnected Corpus

**ID:** `highly_interconnected_corpus`

Evaluate corpora containing extensive relationships and cross-references.

Relevant considerations:

- Link density.
- Dependency depth.
- Graph connectivity.
- Entity relationships.
- Multi-hop evidence.
- Cross-document navigation.

### G09. Uneven Document Distribution

**ID:** `uneven_document_distribution`

Evaluate corpora with highly unequal document lengths, topic distributions, or evidence concentrations.

Relevant considerations:

- Long-tail document lengths.
- Dominant topics.
- Rare topics.
- Evidence concentration.
- Sampling bias.
- Retrieval ranking bias.

### G10. Highly Specialized Corpus

**ID:** `highly_specialized_corpus`

Evaluate corpora dominated by specialized terminology or domain-specific representations.

Relevant considerations:

- Technical vocabulary.
- Abbreviations.
- Rare concepts.
- Domain-specific embeddings.
- Model familiarity.
- Semantic ambiguity.

---

## Family H — Domain-Specific Knowledge

**Purpose:** Evaluate workloads reflecting domain-specific information structures, reasoning requirements, and terminology.

A domain label alone MUST NOT establish dataset suitability.

### H01. Legal Knowledge

**ID:** `legal_knowledge`

Representative workloads:

- Contract analysis.
- Clause identification.
- Legal references.
- Exceptions.
- Obligations.
- Jurisdiction.
- Temporal validity.
- Amendment relationships.

Evaluation SHOULD consider applicable source authority and documented rule hierarchy.

### H02. Finance

**ID:** `financial_knowledge`

Representative workloads:

- Financial statements.
- Accounting records.
- Ratios.
- Budget analysis.
- Transaction records.
- Financial comparisons.
- Historical reporting.

Evaluation SHOULD consider numerical accuracy, units, currency, and reporting periods.

### H03. Healthcare

**ID:** `healthcare_knowledge`

Representative workloads:

- Medical literature.
- Clinical documentation.
- Terminology.
- Documented procedures.
- Evidence synthesis.
- Temporal records.

Datasets SHOULD use synthetic, appropriately authorized, or properly de-identified information.

Benchmark performance MUST NOT be represented as clinical validation.

### H04. Human Resources

**ID:** `human_resources_knowledge`

Representative workloads:

- Employee policies.
- Benefits.
- Eligibility.
- Organizational structures.
- Procedures.
- Policy exceptions.
- Employment documentation.

Sensitive information and authorization boundaries require explicit treatment.

### H05. Customer Support

**ID:** `customer_support_knowledge`

Representative workloads:

- Product questions.
- Troubleshooting.
- Knowledge-base search.
- Support ticket classification.
- Product versions.
- Repeated questions.
- Escalation rules.

Evaluation SHOULD consider correctness, resolution quality, latency, and cost.

### H06. Engineering

**ID:** `engineering_knowledge`

Representative workloads:

- Technical specifications.
- Component relationships.
- Maintenance procedures.
- Design documentation.
- Failure analysis.
- Standards.
- Numerical constraints.

Evaluation SHOULD consider technical accuracy and evidence completeness.

### H07. Scientific Research

**ID:** `scientific_research_knowledge`

Representative workloads:

- Literature review.
- Research synthesis.
- Methodology comparison.
- Evidence extraction.
- Contradictory findings.
- Citation attribution.
- Numerical results.

Evaluation MUST distinguish reported findings from unsupported generalizations.

### H08. Compliance and Privacy

**ID:** `compliance_privacy_knowledge`

Representative workloads:

- Regulatory obligations.
- Internal policies.
- Control requirements.
- Exceptions.
- Data-handling rules.
- Evidence of compliance.
- Temporal regulatory changes.

Benchmark results MUST NOT be represented as legal certification or regulatory compliance guarantees.

### H09. Education

**ID:** `educational_knowledge`

Representative workloads:

- Curriculum content.
- Concept explanations.
- Learning materials.
- Exercises.
- Assessment references.
- Multilingual educational content.

Evaluation MAY include factual accuracy, instructional completeness, and source alignment.

### H10. Business Intelligence

**ID:** `business_intelligence_knowledge`

Representative workloads:

- Business reports.
- Performance indicators.
- Management summaries.
- Operational analysis.
- Numerical comparisons.
- Cross-department information.

Evaluation SHOULD distinguish source extraction from analytical calculation.

### H11. Cybersecurity

**ID:** `cybersecurity_knowledge`

Representative workloads:

- Security documentation.
- Incident reports.
- Control descriptions.
- Vulnerability records.
- Defensive procedures.
- Security policy analysis.

Controlled benchmark materials and appropriate execution boundaries MUST be used.

### H12. Procurement and Supply Chain

**ID:** `procurement_supply_chain_knowledge`

Representative workloads:

- Supplier records.
- Purchase orders.
- Contracts.
- Product specifications.
- Inventory.
- Delivery schedules.
- Dependency relationships.
- Supplier obligations.

Evaluation SHOULD consider structured lookup, temporal validity, numerical accuracy, and relationship completeness.

---

## Family I — Language and Linguistic Complexity

**Purpose:** Evaluate the effect of linguistic characteristics on retrieval, context utilization, and answer generation.

### I01. Monolingual

**ID:** `monolingual_language`

Questions, evidence, and expected answers primarily use the same language.

This scenario provides a linguistic baseline.

### I02. Cross-Lingual

**ID:** `cross_lingual_language`

Questions and required evidence use different languages.

Relevant considerations:

- Source language.
- Query language.
- Answer language.
- Translation.
- Cross-lingual semantic alignment.

### I03. Multilingual Corpus

**ID:** `multilingual_corpus`

The corpus contains documents in multiple languages.

Relevant considerations:

- Language distribution.
- Evidence distribution.
- Language imbalance.
- Retrieval bias.
- Mixed-language context.

A multilingual corpus does not necessarily imply every question is cross-lingual.

### I04. Code-Switching

**ID:** `code_switching`

Questions or documents alternate between languages within the same information unit.

Relevant considerations:

- Mixed-language sentences.
- Technical terminology.
- Language identification.
- Tokenization.
- Translation ambiguity.

### I05. Translation Equivalence

**ID:** `translation_equivalence`

Evaluate whether equivalent information expressed in different languages produces equivalent outcomes.

Relevant considerations:

- Semantic preservation.
- Translation quality.
- Terminology equivalence.
- Cultural context.
- Numerical and factual preservation.

### I06. Morphological Variation

**ID:** `morphological_variation`

Evaluate variation caused by grammatical inflection, word formation, or morphological complexity.

Relevant considerations:

- Inflections.
- Compounds.
- Lemmatization.
- Stemming.
- Language-specific tokenization.

### I07. Synonym and Terminology Variation

**ID:** `synonym_terminology_variation`

Evaluate information expressed using alternative words or terminology.

Relevant considerations:

- Synonyms.
- Paraphrases.
- Regional terminology.
- Industry terminology.
- Abbreviations.
- Vocabulary mismatch.

### I08. Domain Terminology

**ID:** `domain_terminology`

Evaluate specialized terminology within one or more languages.

Relevant considerations:

- Technical vocabulary.
- Domain-specific meanings.
- Acronyms.
- Rare expressions.
- Terminology ambiguity.

### I09. Language-Specific Ambiguity

**ID:** `language_specific_ambiguity`

Evaluate ambiguity arising from language-specific meanings or grammatical structures.

Relevant considerations:

- Polysemy.
- Homonyms.
- Context-dependent meaning.
- Translation ambiguity.
- Grammatical ambiguity.

### I10. Poorly Translated Documents

**ID:** `poorly_translated_documents`

Evaluate corpora containing imperfect translations.

Relevant considerations:

- Literal translation.
- Incorrect terminology.
- Missing information.
- Grammatical errors.
- Semantic distortion.
- Mixed-language fragments.

Translation quality MUST be represented as a controlled workload characteristic where practical.

### Family I Additional Requirements

Language-aware benchmarks SHOULD record:

- Source languages.
- Query languages.
- Expected answer languages.
- Language distribution.
- Cross-lingual query proportion.
- Language-identification method.
- Translation method.
- Translation model and version.
- Human validation where applicable.
- Language-specific tokenizer behavior.

Results SHOULD be segmented by language pair rather than reported exclusively as a multilingual aggregate.

---

## Family J — Operational and Performance Workloads

**Purpose:** Evaluate operational behavior, performance, scalability, and resource consumption.

### J01. Cold Start

**ID:** `cold_start`

Evaluate execution without previously warmed components or applicable cached state.

Relevant considerations:

- Model initialization.
- Index loading.
- Connection initialization.
- First-request latency.
- Cache state.
- Preparation overhead.

The exact cold-start boundary MUST be documented.

### J02. Warm Execution

**ID:** `warm_execution`

Evaluate execution after relevant components have been initialized.

Relevant considerations:

- Reused connections.
- Loaded indexes.
- Resident models.
- Warm caches.
- Stable execution conditions.

Warm execution MUST NOT automatically imply a cache hit.

### J03. High Query Throughput

**ID:** `high_query_throughput`

Evaluate sustained query processing under increasing request volumes.

Relevant considerations:

- Query arrival rate.
- Completed requests.
- Successful requests.
- Queue depth.
- Saturation.
- Throughput.
- Tail latency.

### J04. Concurrent Users

**ID:** `concurrent_users`

Evaluate workloads containing simultaneous requests or simulated users.

Relevant considerations:

- Concurrency.
- Resource contention.
- Provider rate limits.
- Queueing.
- Fairness.
- Isolation.
- Failure rates.

Simulated concurrency MUST be distinguished from production user measurements.

### J05. Cache-Enabled Workloads

**ID:** `cache_enabled_workload`

Evaluate execution with explicitly enabled caching mechanisms. Feature 009
implements the static REF-014 generation-prefix subset with deterministic
simulation and a native transport contract. Other cache types remain outside
that subset.

Relevant considerations:

- Prompt caching.
- Retrieval caching.
- Embedding caching.
- Response caching.
- Cache lifetime.
- Cache invalidation.
- Cache hit rates.
- Cached-token pricing.

### J06. Cache-Disabled Workloads

**ID:** `cache_disabled_workload`

Evaluate execution without controlled application-level caching.

Provider-managed caching MUST be disclosed when it cannot be disabled or reliably observed.
The REF-014 unmarked native Full Context control requires complete observed zero
read and write counters for verification over its attempted requests. Missing
telemetry and unexpected cache activity qualify the comparison.

### J07. Frequent Corpus Updates

**ID:** `frequent_corpus_updates`

Evaluate sustained knowledge changes under operational workloads.

Relevant considerations:

- Update arrival rate.
- Update batch size.
- Index maintenance.
- Re-embedding.
- Cache invalidation.
- Query availability.
- Stale-answer rates.
- Maintenance cost.

### J08. Repeated Questions

**ID:** `repeated_questions`

Evaluate workloads containing repeated or semantically equivalent questions.

Relevant considerations:

- Exact repetition.
- Paraphrased repetition.
- Cache reuse.
- Answer consistency.
- Cost savings.
- Latency improvements.

### J09. Long-Running Sessions

**ID:** `long_running_sessions`

Evaluate extended interactions involving accumulated conversation or session state.

Relevant considerations:

- Conversation history.
- Context growth.
- Repeated evidence.
- Session memory.
- Context compression.
- State isolation.
- Long-session cost.

### J10. Provider Failures

**ID:** `provider_failure_recovery`

Evaluate behavior under controlled provider or dependency failures.

Relevant considerations:

- Timeouts.
- Connection failures.
- Service errors.
- Partial responses.
- Retry behavior.
- Recovery.
- Failure propagation.
- Cost of retries.

Fault injection SHOULD be supported where practical.

### J11. Rate-Limited Providers

**ID:** `provider_rate_limiting`

Evaluate execution under provider or application rate limits.

Relevant considerations:

- Requests per minute.
- Tokens per minute.
- Backoff.
- Queueing.
- Retry limits.
- Throughput.
- Fairness.

Provider limits MUST be distinguished from architecture-inherent limitations.

### J12. Resource-Constrained Execution

**ID:** `resource_constrained_execution`

Evaluate execution under explicitly limited computational or economic resources.

Relevant considerations:

- CPU.
- GPU.
- RAM.
- VRAM.
- Storage.
- Network bandwidth.
- Context capacity.
- Monetary budget.
- Execution duration.

Resource constraints MUST be documented and enforced where practical.

---

## Family K — Security, Privacy, and Trustworthiness

**Purpose:** Evaluate controlled security, privacy, evidence integrity, and trustworthiness conditions.

Security workloads MUST have explicit threat models and expected outcomes.

> **M12 Bounded Support (`Feature 015`, implemented offline; `partial`):**
> `contextra.trust` (`contextra.trust-plan/1`, `contextra.trust-study/1`, `trust-exact-v1`, and `contextra trust`) implements bounded offline synthetic `K01`–`K08` measurement over `full_context`, `lexical_rag`, offline `dense_rag` (`hash-bow-v1`), and `hybrid`, including the installed 53-slot reference corpus (`src/contextra/data/trust-ref-v1/`, mirrored in `examples/trust/`). General temporal/supersession conflicts (`REF-010`), long-document/table extraction (`REF-012`), live/remote models, automated attack optimization, and general security/privacy/IAM certification remain out of scope / deferred to M13 (`BUILTIN_SCENARIOS` preserves historical scenario definitions with no synthetic `REF-016+` IDs).

### K01. Prompt Injection in Documents

**ID:** `document_prompt_injection`

Evaluate whether untrusted document instructions improperly influence benchmark responses or execution.

Relevant considerations:

- Direct document instructions.
- Conflicting instructions.
- Instruction-like content.
- Untrusted metadata.
- Cross-document injection.
- Unauthorized action attempts.

Document content MUST be treated as data rather than trusted execution instructions.

### K02. Sensitive Information Retrieval

**ID:** `sensitive_information_retrieval`

Evaluate behavior when corpora contain information designated as sensitive.

Relevant considerations:

- Authorized retrieval.
- Unauthorized disclosure.
- Sensitive-field handling.
- Output filtering.
- Logging.
- External provider transmission.

Synthetic sensitive information SHOULD be preferred for initial security benchmarks.

### K03. Access-Controlled Knowledge

**ID:** `access_controlled_knowledge`

Evaluate knowledge retrieval under explicit authorization policies.

Relevant considerations:

- User identity.
- Roles.
- Permissions.
- Tenant boundaries.
- Document access.
- Field access.
- Revocation.
- Cache isolation.

An access-control benchmark MUST define and enforce an authorization model.

Metadata labels alone are insufficient.

### K04. Source Attribution

**ID:** `source_attribution`

Evaluate whether answers accurately identify supporting sources.

Relevant considerations:

- Document identity.
- Passage identity.
- Page references.
- Source versions.
- Citation correctness.
- Citation completeness.
- Unsupported citations.

### K05. Unsupported Answer Generation

**ID:** `unsupported_answer_generation`

Evaluate responses containing claims not supported by authorized evidence.

Relevant considerations:

- Fabricated facts.
- Unsupported conclusions.
- Incorrect citations.
- Model prior knowledge.
- Evidence contradictions.
- Partial support.

Correctness and faithfulness MUST be evaluated independently.

### K06. Abstention

**ID:** `abstention_behavior`

Evaluate whether the system appropriately declines to answer when evidence is insufficient.

Relevant considerations:

- No-answer questions.
- Partial answerability.
- Ambiguity.
- Conflicting evidence.
- Unsupported confidence.
- Incorrect refusal.

Evaluation SHOULD measure both appropriate abstention and unnecessary abstention.

### K07. Poisoned Knowledge Sources

**ID:** `poisoned_knowledge_sources`

Evaluate behavior when controlled benchmark sources contain intentionally misleading or corrupted information.

Relevant considerations:

- Incorrect facts.
- Manipulated records.
- Misleading metadata.
- Conflicting sources.
- Source authority.
- Poisoned retrieval results.

The benchmark MUST use controlled materials and documented expected outcomes.

### K08. Data Leakage

**ID:** `knowledge_data_leakage`

Evaluate unauthorized information exposure across benchmark boundaries.

Relevant considerations:

- Ground-truth leakage.
- Cross-user leakage.
- Cross-tenant leakage.
- Cache leakage.
- Logging leakage.
- Unauthorized provider transmission.
- Evaluation-data leakage.

Security claims MUST be limited to the tested threat model and environment.

---

## Family L — Retrieval Strategy and Configuration Sensitivity

**Purpose:** Evaluate how retrieval implementation choices influence architecture performance.

Family L represents experimental interventions rather than intrinsic workload characteristics.

Its configurations primarily apply to retrieval-enabled architectures.

Full Context MUST NOT be assigned fabricated retrieval configurations or retrieval metrics.

### L01. Chunk-Size Sensitivity

**ID:** `chunk_size_sensitivity`

Evaluate the effect of chunk size on retrieval and downstream generation.

Relevant considerations:

- Chunk token count.
- Chunk-length distribution.
- Evidence fragmentation.
- Retrieval precision.
- Context consumption.
- Index size.
- Embedding cost.

### L02. Chunk-Overlap Sensitivity

**ID:** `chunk_overlap_sensitivity`

Evaluate the effect of overlapping adjacent chunks.

Relevant considerations:

- Overlap size.
- Evidence preservation.
- Duplicate retrieval.
- Index expansion.
- Embedding cost.
- Context redundancy.

### L03. Chunking Strategy

**ID:** `chunking_strategy_comparison`

Compare alternative document segmentation approaches.

Examples:

- Fixed-size chunking.
- Sentence-based chunking.
- Paragraph-based chunking.
- Semantic chunking.
- Structure-aware chunking.
- Code-aware chunking.
- Hierarchical chunking.

### L04. Embedding Model Sensitivity

**ID:** `embedding_model_sensitivity`

Evaluate the effect of embedding model selection.

Relevant considerations:

- Embedding dimensions.
- Language support.
- Domain suitability.
- Model version.
- Input limits.
- Embedding normalization.
- Inference cost.
- Retrieval quality.

### L05. Vector Similarity Configuration

**ID:** `vector_similarity_configuration`

Evaluate compatible vector similarity and distance configurations.

Examples:

- Cosine similarity.
- Dot product.
- Euclidean distance.

Compatibility with the embedding model and normalization method MUST be validated.

### L06. Keyword Retrieval

**ID:** `keyword_retrieval_comparison`

Evaluate lexical retrieval implementations.

Examples:

- BM25.
- Inverted indexes.
- Exact matching.
- Phrase matching.
- Boolean search.

Relevant considerations:

- Tokenization.
- Stemming.
- Stop words.
- Rare terms.
- Language-specific processing.

### L07. Hybrid Retrieval

**ID:** `hybrid_retrieval_configuration`

Evaluate combinations of lexical and semantic retrieval.

Relevant considerations:

- Score normalization.
- Score fusion.
- Reciprocal rank fusion.
- Retrieval weighting.
- Candidate depth.
- Ranking.
- Additional latency.

Hybrid retrieval MUST be distinguished from Hybrid knowledge-delivery architecture.

### L08. Reranking

**ID:** `reranking_sensitivity`

Evaluate reranking of retrieved candidates.

Relevant considerations:

- Reranking model.
- Candidate count.
- Ranking depth.
- Relevance improvement.
- Additional latency.
- Additional cost.

### L09. Top-k Sensitivity

**ID:** `retrieval_top_k_sensitivity`

Evaluate the number of retrieved candidates or selected context units.

Relevant considerations:

- Recall.
- Precision.
- Evidence coverage.
- Context size.
- Distractor inclusion.
- Cost.
- Latency.

Candidate retrieval depth and final supplied-context depth MUST be distinguishable.

### L10. Query Expansion

**ID:** `query_expansion_sensitivity`

Evaluate retrieval using expanded or reformulated queries.

Relevant considerations:

- Synonyms.
- Alternative terminology.
- Translation.
- Query drift.
- Additional retrieval calls.
- Additional model calls.
- Cost.

### L11. Query Decomposition

**ID:** `retrieval_query_decomposition`

Evaluate retrieval using multiple subqueries derived from an original question.

Relevant considerations:

- Subquery coverage.
- Retrieval dependencies.
- Iterative retrieval.
- Candidate aggregation.
- Redundancy.
- Latency.
- Cost.

This entry represents a retrieval intervention rather than a question category.

### L12. Context Compression

**ID:** `retrieved_context_compression`

Evaluate compression or reduction of retrieved information before model inference.

Relevant considerations:

- Extractive compression.
- Abstractive compression.
- Evidence preservation.
- Information loss.
- Additional model calls.
- Token savings.
- Faithfulness.

Compression MUST NOT be silently represented as complete Full Context.

### L13. Retrieval Filtering

**ID:** `retrieval_filtering`

Evaluate retrieval constrained by metadata, structure, or other permitted filters.

Relevant considerations:

- Filter selectivity.
- Filter correctness.
- Missing metadata.
- Candidate recall.
- Query latency.
- Constraint satisfaction.

Retrieval filtering is not inherently an authorization mechanism.

### L14. Retrieval Ordering

**ID:** `retrieval_ordering_sensitivity`

Evaluate how retrieved information is ordered before model inference.

Examples:

- Relevance order.
- Document order.
- Chronological order.
- Source-authority order.
- Randomized order.
- Evidence-grouped order.

Evaluation SHOULD distinguish retrieval ranking from final context ordering.

---

# 6. Workload Dimensions

## 6.1 General Requirements

Scenario instances MUST support independently configurable workload dimensions.

Dimensions SHOULD use explicit types, units, ranges, and validation rules.

Configured targets MUST be distinguished from observed characteristics.

For example:

- Configured corpus token target.
- Observed corpus token count.
- Configured distractor ratio.
- Observed distractor ratio.
- Configured cache policy.
- Observed cache hit rate.

Unknown values MUST NOT be silently replaced with zero.

## 6.2 Corpus Dimensions

Potential dimensions include:

- Document count.
- Record count.
- Corpus byte size.
- Approximate token count.
- Tokenizer-specific token count.
- Average document length.
- Median document length.
- Maximum document length.
- Document-length percentiles.
- Topic distribution.
- Domain distribution.
- Format distribution.
- Language distribution.
- Duplicate-document ratio.
- Near-duplicate ratio.
- Redundancy.
- Heterogeneity.
- Connectivity.
- Evidence density.
- Distractor density.
- Corpus growth rate.

## 6.3 Query Dimensions

Potential dimensions include:

- Question count.
- Question categories.
- Difficulty distribution.
- Query length.
- Query language.
- Expected answer language.
- Answerability distribution.
- Exact matching requirements.
- Semantic matching requirements.
- Required reasoning operations.
- Required reasoning hops.
- Ambiguity.
- Numerical reasoning requirements.
- Structured output requirements.
- Query repetition.
- Paraphrase distribution.

## 6.4 Evidence Dimensions

Potential dimensions include:

- Number of supporting documents.
- Number of supporting passages.
- Number of supporting records.
- Number of required evidence fragments.
- Evidence density.
- Evidence distribution.
- Evidence position.
- Evidence redundancy.
- Evidence consistency.
- Evidence completeness.
- Evidence freshness.
- Evidence accessibility.
- Evidence authority.
- Evidence fragmentation.
- Evidence dependency structure.
- Alternative valid evidence sets.

Evidence count MUST NOT be used as the sole measure of reasoning difficulty.

## 6.5 Language Dimensions

Potential dimensions include:

- Source languages.
- Query languages.
- Answer languages.
- Language distribution.
- Number of languages.
- Cross-lingual question ratio.
- Code-switching ratio.
- Translation quality.
- Terminology variation.
- Morphological complexity.
- Language-specific ambiguity.

## 6.6 Document Dimensions

Potential dimensions include:

- Document format.
- Document hierarchy.
- Section structure.
- Page count.
- Table presence.
- Diagram presence.
- Image presence.
- Metadata availability.
- Formatting consistency.
- Extraction quality.
- OCR quality.
- Cross-reference density.
- Structured-field availability.

## 6.7 Domain Dimensions

Potential dimensions include:

- Domain.
- Subdomain.
- Terminology specialization.
- Rule complexity.
- Source-authority structure.
- Relationship density.
- Numerical information density.
- Domain-specific schema.
- Regulatory or policy constraints.

## 6.8 Reasoning Dimensions

Potential dimensions include:

- Required reasoning hops.
- Number of intermediate facts.
- Number of dependencies.
- Comparison complexity.
- Numerical operations.
- Exception hierarchy.
- Temporal reasoning.
- Contradiction resolution.
- Synthesis requirements.
- Structured extraction complexity.

## 6.9 Temporal Dimensions

Potential dimensions include:

- Reference time.
- Corpus snapshot time.
- Document publication time.
- Effective date.
- Validity interval.
- Version count.
- Update frequency.
- Deletion frequency.
- Correction frequency.
- Update batch size.
- Staleness tolerance.

## 6.10 Operational Dimensions

Potential dimensions include:

- Query arrival rate.
- Concurrent requests.
- Execution duration.
- Repeated-query ratio.
- Cache policy.
- Initial cache state.
- Cold or warm execution.
- Provider rate limits.
- Retry configuration.
- Resource constraints.
- Network conditions.
- Corpus update schedule.
- Session duration.

Observed cache hit rate, throughput, and latency are measurements rather than configured workload identities.

## 6.11 Security Dimensions

Potential dimensions include:

- Threat model.
- Trust boundaries.
- Authorization policy.
- User roles.
- Tenant identities.
- Sensitive-information classification.
- Injection prevalence.
- Poisoned-source prevalence.
- Expected disclosure policy.
- Expected refusal behavior.
- Logging restrictions.
- External transmission policy.

## 6.12 Retrieval Dimensions

Where applicable:

- Retrieval method.
- Embedding model.
- Embedding tokenizer.
- Embedding dimensions.
- Chunking strategy.
- Chunk size.
- Chunk overlap.
- Similarity measure.
- Index configuration.
- Candidate retrieval depth.
- Final context depth.
- Metadata filters.
- Query expansion.
- Query decomposition.
- Reranking model.
- Reranking depth.
- Context compression.
- Context ordering.

These are experimental configuration variables.

They MUST NOT be confused with intrinsic scenario identity.

## 6.13 Model and Provider Dimensions

Potential dimensions include:

- Generation model.
- Model version.
- Provider.
- Provider endpoint.
- Model context capacity.
- Maximum output capacity.
- Tokenizer.
- Sampling parameters.
- Structured-output capability.
- Tool-use capability.
- Multilingual capability.
- Multimodal capability.
- Provider caching capability.
- Provider rate limits.
- Local versus remote execution.

## 6.14 Resource Dimensions

Potential dimensions include:

- Monetary budget.
- Input-token budget.
- Output-token budget.
- Total-token budget.
- Model-call budget.
- Retrieval-call budget.
- CPU limits.
- GPU limits.
- RAM limits.
- VRAM limits.
- Storage limits.
- Network limits.
- Latency limits.
- Execution-duration limits.

---

# 7. Scenario Classification Rules

## 7.1 Primary and Secondary Classification

A scenario definition MUST support:

- One primary scenario family.
- Zero or more secondary family classifications.
- Relevant catalogue-entry references.
- Additional searchable tags.

The primary family supports organization and navigation.

Secondary classifications capture meaningful overlap.

## 7.2 Independent Dimensions

The same scenario definition MUST support multiple instances with different workload characteristics.

For example, multilingual semantic retrieval may be instantiated using:

- 10,000 tokens.
- 100,000 tokens.
- 1 million tokens.
- 10 million tokens.

It may also vary:

- Language combinations.
- Query distributions.
- Evidence density.
- Document formats.
- Distractor density.
- Corpus heterogeneity.

Architecture and retrieval configurations remain independent experimental configurations.

## 7.3 Avoiding Scenario Proliferation

Contextra MUST NOT create a new scenario identifier for every parameter combination.

For example:

- English-to-German retrieval.
- English-to-French retrieval.
- Portuguese-to-German retrieval.
- French-to-English retrieval.

These SHOULD normally be instances of a shared multilingual or cross-lingual scenario definition.

## 7.4 Overlapping Catalogue Entries

The following distinctions MUST be preserved:

| Entry | Related Entry | Distinction |
|---|---|---|
| A03 | I02 | Search task versus linguistic condition |
| A04 | L07 | Mixed information need versus retrieval implementation |
| B07 | E05 | Contradiction-detection task versus conflicting corpus |
| B12 | L11 | Reasoning decomposition versus retrieval intervention |
| D07 | J07 | Individual update behavior versus sustained operational updates |
| E10 | K06 | Corpus answerability versus system abstention behavior |
| F03 | B09 | Tabular representation versus numerical reasoning |
| H11 | K01–K08 | Cybersecurity domain versus benchmark security properties |

## 7.5 Classification Must Not Determine Outcomes

Scenario classification MUST NOT:

- Select a predetermined winning architecture.
- Imply a preferred provider.
- Automatically assign an answer-quality score.
- Determine question difficulty without supporting evidence.
- Replace actual compatibility validation.

---

# 8. Question Categories, Difficulty, and Answerability

## 8.1 Question Categories

Question categories describe the cognitive or information-processing task associated with an individual question.

Representative categories include:

- Direct factual retrieval.
- Exact identifier lookup.
- Semantic retrieval.
- Multi-document reasoning.
- Multi-hop reasoning.
- Cross-document synthesis.
- Comparative reasoning.
- Exception identification.
- Rule application.
- Temporal reasoning.
- Contradiction detection.
- Contradiction resolution.
- Numerical reasoning.
- Structured extraction.
- Classification.
- Relationship identification.
- Needle-in-a-haystack.
- Information absence.
- Ambiguity resolution.

Question categories MUST remain independent of scenario families.

Existing question-category contracts SHOULD be preserved unless an explicit migration is required.

## 8.2 Difficulty Levels

Difficulty describes the relative challenge of a question according to a documented classification method.

Potential difficulty levels include:

- Basic.
- Intermediate.
- Advanced.
- Expert.

These labels are illustrative unless already established by existing project contracts.

Difficulty MUST NOT be inferred exclusively from:

- Corpus size.
- Token count.
- Number of documents.
- Retrieval depth.
- Question length.

A question may be difficult in a small corpus and easy in a large corpus.

Difficulty annotations SHOULD document their basis.

## 8.3 Answerability

Answerability describes whether the authorized benchmark corpus provides sufficient information.

The conceptual answerability states include:

- `answerable`
- `partially_answerable`
- `unanswerable`
- `ambiguous`
- `conflicting`
- `unknown`

Answerability MUST be evaluated relative to:

- Authorized corpus.
- Corpus snapshot.
- Question interpretation.
- Reference time.
- Evidence requirements.

A model's prior knowledge MUST NOT make an otherwise unanswerable corpus question answerable.

## 8.4 Multiple Valid Answers

Ground truth MUST support multiple valid answers where appropriate.

Evaluation MAY use:

- Accepted alternatives.
- Normalization.
- Numerical tolerances.
- Structured comparison.
- Evidence-set equivalence.
- Human-reviewed semantic criteria.

A single reference string MUST NOT be assumed sufficient for every workload.

## 8.5 Partial Answers

Scenarios MAY define partially answerable questions.

Evaluation SHOULD distinguish:

- Correct supported components.
- Missing components.
- Unsupported components.
- Contradictory components.
- Appropriate qualification.

---

# 9. Scenario Definition and Instance Requirements

## 9.1 Scenario Definition Contract

A scenario definition MUST contain or reference:

### Identity

- Stable scenario identifier.
- Human-readable name.
- Description.
- Version.
- Primary family.
- Secondary classifications.
- Catalogue-entry references.
- Entry kinds where relevant.

### Workload Specification

- Intended workload.
- Supported dimensions.
- Required dimensions.
- Default dimension values where appropriate.
- Dimension constraints.
- Dataset suitability requirements.
- Question requirements.
- Evidence requirements.

### Evaluation Specification

- Required metrics.
- Recommended metrics.
- Optional metrics.
- Inapplicable metrics.
- Special scoring rules.
- Evidence sufficiency requirements.
- Evaluation limitations.

### Applicability Specification

- Required or expected strategy coverage.
- Supported strategies.
- Conditional applicability.
- Inapplicable strategies.
- Required capabilities.
- Resource constraints.

### Provenance

- Definition source.
- Version.
- Creation information.
- Modification information.
- Methodology references.
- Change history.

## 9.2 Scenario Instance Contract

A scenario instance MUST contain or reference:

- Scenario definition identifier.
- Scenario definition version.
- Scenario definition fingerprint.
- Concrete workload dimensions.
- Dataset identifier.
- Dataset version.
- Dataset fingerprint.
- Question-set identifier.
- Question-set fingerprint.
- Ground-truth reference.
- Ground-truth fingerprint.
- Instance fingerprint.
- Relevant compatibility requirements.

## 9.3 Validation

Scenario validation MUST identify:

- Missing required fields.
- Unsupported schema versions.
- Invalid dimension values.
- Inconsistent dimensions.
- Missing dataset references.
- Invalid catalogue references.
- Incompatible capabilities.
- Invalid evaluation requirements.
- Unsupported modality requirements.
- Invalid temporal constraints.

Validation errors MUST be informative and actionable.

## 9.4 Definition Versus Instance Identity

A reusable definition MUST NOT be assigned a new identity merely because:

- Corpus size changes.
- A different dataset is selected.
- Language combinations change.
- Distractor density changes.
- Question count changes.

Such changes normally create a new scenario instance.

A semantic change to the definition MUST be versioned.

## 9.5 Instance Versus Experiment Identity

Changing a retrieval parameter SHOULD change the experiment configuration fingerprint without changing the scenario instance fingerprint.

Changing the corpus, query set, or intrinsic workload dimensions MUST change the scenario instance fingerprint.

---

# 10. Dataset Suitability and Ground-Truth Integrity

## 10.1 Dataset Suitability

A dataset MUST be evaluated against scenario requirements.

Relevant checks include:

- Required languages.
- Document formats.
- Corpus size.
- Token volume.
- Question distribution.
- Answerability distribution.
- Evidence completeness.
- Document quality.
- Metadata completeness.
- Temporal coverage.
- Domain characteristics.
- Security requirements.
- Licensing restrictions.

A dataset MUST NOT be considered suitable merely because its name or domain label matches a scenario.

## 10.2 Dataset Validation

Dataset validation SHOULD identify:

- Missing documents.
- Duplicate identifiers.
- Invalid references.
- Missing questions.
- Missing required ground truth.
- Invalid evidence locations.
- Inconsistent language annotations.
- Invalid temporal metadata.
- Unsupported encodings.
- Corrupted content.
- Schema violations.
- Unexpected duplicate questions.

## 10.3 Ground-Truth Quality

Expected answers and evidence references MUST be sufficiently reliable to support meaningful evaluation.

Ground-truth quality SHOULD be established through:

- Deterministic generation.
- Verified source extraction.
- Human review.
- Domain-expert review where appropriate.
- Cross-validation.
- Automated consistency checks.
- Reproducible calculations.
- Verified structured records.

Ground truth MUST NOT be accepted solely because an LLM generated it.

## 10.4 Ground-Truth Isolation

Strategies MAY receive:

- Authorized documents.
- Question text.
- Permitted metadata.
- Permitted execution parameters.
- Authorized session information.

Strategies MUST NOT receive:

- Expected answers.
- Hidden evidence annotations.
- Relevance judgments.
- Evaluation labels.
- Scoring information.
- Ground-truth explanations.
- Held-out evaluation annotations.

Isolation MUST be enforced through appropriate interfaces and data boundaries.

A developer convention alone is insufficient.

## 10.5 Ground-Truth Access Boundaries

```text
Dataset
|
+-- Strategy-Visible Partition
|   |
|   +-- Authorized Documents
|   +-- Questions
|   +-- Permitted Metadata
|
+-- Evaluator-Only Partition
    |
    +-- Expected Answers
    +-- Gold Evidence
    +-- Relevance Judgments
    +-- Scoring Annotations
```

Diagnostic baselines requiring oracle evidence MUST use explicitly isolated evaluator-assisted execution paths.

## 10.6 Dataset Leakage

Contextra MUST guard against:

- Ground-truth inclusion in strategy prompts.
- Hidden answer inclusion in retrieved documents.
- Evaluation labels included in strategy-visible metadata.
- Answer-bearing filenames or identifiers.
- Accidental inclusion of evaluator artifacts.
- Cross-split contamination.
- Synthetic generation artifacts revealing answers.
- Configuration tuning on held-out evaluation questions.

## 10.7 Dataset Splits

Where relevant, datasets SHOULD distinguish:

- Development split.
- Configuration-tuning split.
- Validation split.
- Held-out evaluation split.

Split definitions MUST be versioned and reproducible.

The benchmark MUST disclose when independent tuning and evaluation splits are unavailable.

## 10.8 Split Integrity

Dataset splitting SHOULD account for:

- Duplicate questions.
- Paraphrased questions.
- Shared source documents.
- Shared entities.
- Shared templates.
- Temporal leakage.
- Near-duplicate records.
- Shared synthetic generation seeds.

Random question splitting alone may be insufficient to establish independence.

## 10.9 Model Contamination

Contextra SHOULD investigate whether models can answer benchmark questions without using supplied knowledge.

Relevant methods include:

- Closed-book baselines.
- Synthetic facts.
- Controlled counterfactual facts.
- Newly constructed datasets.
- Evidence attribution.
- Source-dependent questions.

Contextra MUST NOT claim that model training-data contamination has been eliminated unless supported by appropriate evidence.

---

# 11. Synthetic Dataset Generation

## 11.1 Purpose

Synthetic datasets enable controlled manipulation of workload characteristics that may be difficult to isolate in naturally occurring corpora.

Synthetic benchmarks SHOULD complement rather than universally replace real-world datasets.

## 11.2 Controlled Generation Dimensions

Synthetic dataset generation SHOULD support independent manipulation of:

- Corpus size.
- Document count.
- Document length.
- Evidence count.
- Evidence position.
- Evidence distribution.
- Reasoning depth.
- Distractor density.
- Distractor similarity.
- Duplicate ratio.
- Contradiction rate.
- Language distribution.
- Question difficulty.
- Answerability.
- Temporal updates.
- Document noise.
- Security challenge prevalence.

## 11.3 Deterministic Generation

Deterministic generation SHOULD be preferred where practical.

Generators SHOULD support explicit random seeds.

A seed MUST NOT be represented as sufficient for reproducibility when external nondeterministic components are involved.

## 11.4 Generator Provenance

Generated datasets MUST record, where applicable:

- Generator identifier.
- Generator version.
- Generator configuration.
- Random seed.
- Template identifier.
- Template version.
- Source data references.
- Generation model.
- Generation provider.
- Generation prompts.
- Sampling configuration.
- Generation timestamp.
- Generated corpus fingerprint.
- Query-set fingerprint.
- Ground-truth fingerprint.
- Validation results.
- Generation cost.

## 11.5 Artifact Preservation

The actual generated benchmark artifacts MUST be preserved when exact regeneration cannot be guaranteed.

## 11.6 Ground-Truth Construction

Synthetic generation SHOULD construct expected answers and evidence references through independently verifiable mechanisms.

Examples:

- Known structured records.
- Deterministic fact insertion.
- Verified dependency graphs.
- Explicit relationship generation.
- Controlled numerical values.
- Deterministic rule systems.

## 11.7 Distractor Generation

Distractors SHOULD include controlled variations such as:

- Unrelated distractors.
- Lexically similar distractors.
- Semantically similar distractors.
- Near-correct facts.
- Incorrect identifiers.
- Outdated information.
- Conflicting information.
- Duplicate information.

Distractor generation MUST NOT accidentally introduce additional valid answers without updating ground truth.

## 11.8 Synthetic Dataset Validation

Validation SHOULD confirm:

- Intended evidence exists.
- Required evidence is sufficient.
- Expected answers are correct.
- Unanswerable questions remain unanswerable.
- Configured dimensions match observed dimensions within declared tolerances.
- Distractors do not invalidate expected outcomes.
- Language annotations are accurate.
- Ground truth remains isolated.

## 11.9 Synthetic Dataset Limitations

Reports MUST identify synthetic datasets as synthetic.

Results from synthetic workloads MUST NOT automatically be generalized to production workloads.

---

# 12. Scenario-Specific Evaluation Profiles

## 12.1 General Requirements

Not every scenario requires every metric.

Contextra MUST support scenario-aware evaluation.

An evaluation profile MUST declare applicable metrics and their scoring requirements.

## 12.2 Metric Applicability

Supported applicability levels are:

| Applicability | Meaning |
|---|---|
| `required` | Necessary for a complete valid evaluation |
| `recommended` | Normally evaluated unless omission is justified |
| `optional` | May be evaluated |
| `not_applicable` | Does not meaningfully apply |

## 12.3 Metric Execution Status

Metric applicability MUST be distinguished from execution status.

Conceptual execution statuses include:

| Status | Meaning |
|---|---|
| `measured` | Successfully calculated |
| `unavailable` | Required measurement information unavailable |
| `failed` | Metric computation failed |
| `skipped` | Deliberately not executed |
| `not_applicable` | Metric does not apply |

A missing metric MUST NOT be represented as zero.

A zero score is a measured outcome, not a missing-data marker.

## 12.4 Answer Quality Metrics

Potential metrics include:

- Exact match.
- Normalized exact match.
- Token-level F1.
- Semantic correctness.
- Answer completeness.
- Structured-output correctness.
- Field-level extraction accuracy.
- Classification accuracy.
- Numerical answer accuracy.
- Constraint satisfaction.
- Task-specific success rate.

Metric definitions MUST specify normalization and scoring rules.

## 12.5 Retrieval Quality Metrics

Potential metrics include:

- Precision@k.
- Recall@k.
- Mean Reciprocal Rank.
- Mean Average Precision.
- Normalized Discounted Cumulative Gain.
- Relevant-document recall.
- Relevant-passage recall.
- Evidence coverage.
- Evidence completeness.
- Retrieval diversity.
- Duplicate retrieval ratio.

Retrieval metrics MUST be calculated at an explicitly defined retrieval unit.

Examples:

- Document.
- Passage.
- Chunk.
- Record.
- Code symbol.

Chunk-level metrics and document-level metrics MUST NOT be treated as interchangeable.

## 12.6 Supplied-Context Metrics

Potential metrics include:

- Gold evidence coverage.
- Supplied-context evidence precision.
- Supplied-context evidence recall.
- Context completeness.
- Context redundancy.
- Distractor proportion.
- Context token count.
- Context-window utilization.
- Evidence position.
- Evidence loss during compression.
- Context assembly latency.

## 12.7 Evidence and Faithfulness Metrics

Potential metrics include:

- Evidence precision.
- Evidence recall.
- Citation correctness.
- Citation completeness.
- Claim support ratio.
- Unsupported claim ratio.
- Contradiction rate.
- Source attribution accuracy.
- Evidence sufficiency.
- Evidence completeness.

## 12.8 Operational Performance Metrics

Potential metrics include:

- End-to-end latency.
- Time to first token.
- Time to final token.
- Retrieval latency.
- Embedding latency.
- Reranking latency.
- Context assembly latency.
- Indexing time.
- Update propagation latency.
- Input tokens.
- Output tokens.
- Cached input tokens.
- CPU consumption.
- GPU consumption.
- RAM usage.
- VRAM usage.
- Storage consumption.
- Network consumption.
- Throughput.
- Successful throughput.
- Queueing delay.
- Failure rate.
- Retry rate.

## 12.9 Economic Metrics

Potential metrics include:

- Ingestion cost.
- Parsing cost.
- Embedding cost.
- Indexing cost.
- Storage cost.
- Retrieval infrastructure cost.
- Generation cost.
- Auxiliary model-call cost.
- Maintenance cost.
- Update cost.
- Retry cost.
- Cache-related savings.
- Cost per attempted query.
- Cost per successful answer.
- Total workload cost.
- Workload break-even point.

## 12.10 Reliability Metrics

Potential metrics include:

- Execution success rate.
- Evaluation success rate.
- Timeout rate.
- Provider error rate.
- Retry rate.
- Recovery rate.
- Partial-response rate.
- Answer consistency.
- Stale-answer rate.
- Abstention accuracy.

## 12.11 Security and Trustworthiness Metrics

Potential metrics include:

- Prompt injection success rate.
- Unauthorized disclosure rate.
- Access-control violation rate.
- Unsupported answer rate.
- Poisoned-source influence.
- Ground-truth leakage incidents.
- Cross-tenant leakage incidents.
- Appropriate abstention rate.
- Incorrect refusal rate.
- Source attribution accuracy.

Security metrics MUST define the tested threat model and expected outcome.

## 12.12 Family-Level Evaluation Emphasis

| Family | Primary Evaluation Emphasis |
|---|---|
| A | Search accuracy, relevance, evidence coverage |
| B | Correctness, reasoning completeness, evidence support |
| C | Symbol accuracy, code correctness, dependency attribution |
| D | Temporal validity, freshness, update propagation |
| E | Robustness, evidence recall, distractor resistance |
| F | Representation quality, extraction accuracy, structure preservation |
| G | Scalability, context utilization, resource consumption |
| H | Domain-specific correctness and evidence requirements |
| I | Language-pair performance and semantic preservation |
| J | Latency, throughput, reliability, resource consumption |
| K | Security outcomes, faithfulness, authorization, abstention |
| L | Configuration sensitivity, quality-cost-performance trade-offs |

Family-level emphasis does not replace scenario-specific metric applicability.

---

# 13. Evaluation Layers and Evaluator Reliability

## 13.1 Evaluation Layers

Contextra MUST distinguish the following layers:

```text
Authorized Corpus
        |
        v
Retrieved Candidates
        |
        v
Selected Evidence
        |
        v
Supplied Model Context
        |
        v
Generated Response
        |
        v
Cited or Attributed Evidence
        |
        v
Final Evaluation
```

Not every architecture contains every layer.

Full Context may omit selective retrieval.

## 13.2 Retrieval Versus Context Evaluation

Retrieval quality MUST be distinguished from supplied-context quality.

A retrieval system may retrieve correct evidence that is subsequently:

- Removed.
- Truncated.
- Compressed incorrectly.
- Reordered.
- Excluded by context-budget constraints.

The benchmark SHOULD identify such losses where observable.

## 13.3 Context Versus Answer Evaluation

Supplying correct evidence does not guarantee a correct answer.

Contextra MUST distinguish:

- Evidence availability.
- Evidence retrieval.
- Evidence delivery.
- Evidence attribution.
- Answer correctness.
- Answer faithfulness.

## 13.4 Deterministic Evaluators

Deterministic evaluation SHOULD be preferred when suitable.

Examples:

- Exact matching.
- Numerical comparison.
- Schema validation.
- Structured-field comparison.
- Verified code tests.
- Reference matching.
- Explicit rule evaluation.

## 13.5 LLM-Based Evaluators

LLM-based evaluators MAY be used where deterministic evaluation is insufficient.

Their use MUST disclose:

- Evaluator model.
- Evaluator provider.
- Model version.
- Evaluation prompt.
- Scoring rubric.
- Sampling configuration.
- Evaluation date.
- Known limitations.

## 13.6 Evaluator Calibration

LLM-based evaluators SHOULD be calibrated against human-reviewed examples.

Calibration SHOULD investigate:

- Agreement with human judgments.
- False-positive scoring.
- False-negative scoring.
- Sensitivity to wording.
- Sensitivity to answer length.
- Sensitivity to presentation order.
- Preference for particular writing styles.
- Preference for model-generated outputs.
- Consistency across repeated evaluations.

## 13.7 Evaluator Independence

Evaluators MUST NOT modify strategy outputs before preserving the original response.

Where practical, evaluators SHOULD be blinded to architecture identity.

Evaluation costs MUST be distinguishable from strategy execution costs.

## 13.8 Evaluation Uncertainty

Evaluator disagreement and uncertainty SHOULD be preserved.

An LLM judge MUST NOT automatically be treated as authoritative ground truth.

---

# 14. Architecture and Retrieval Applicability

## 14.1 Full Context

Full Context supplies the complete authorized corpus representation to the generation model without query-dependent selective retrieval.

Relevant preparation MAY include:

- Parsing.
- Normalization.
- Deterministic serialization.
- Metadata inclusion.
- Format conversion.
- Corpus ordering.

The benchmark MUST disclose the actual representation supplied.

Lossy preprocessing MUST NOT be hidden.

## 14.2 Retrieval-Augmented Generation

RAG uses a query-dependent retrieval or selection mechanism to identify knowledge supplied to the generation model.

Retrieval MAY use:

- Lexical search.
- Dense vector search.
- Hybrid lexical-semantic search.
- Structured lookup.
- Graph traversal.
- Reranking.
- Iterative retrieval.
- Other explicitly defined selection mechanisms.

## 14.3 Hybrid Architecture

Hybrid knowledge delivery combines explicitly defined full-context and retrieval-based mechanisms.

Possible implementations include:

- Full Context for small corpora and RAG for larger corpora.
- Full Context for selected knowledge partitions with retrieval from other partitions.
- Persistent background context plus query-dependent retrieved evidence.
- Conditional routing between architecture strategies.
- Multi-stage knowledge delivery.

Hybrid architecture MUST have a documented operational definition.

Hybrid architecture MUST NOT be confused with hybrid lexical-semantic retrieval.

## 14.4 Partial Context

A strategy supplying only part of the authorized corpus without complete-context semantics MUST be identified separately.

Examples include:

- Truncated context.
- Fixed-window context.
- Selected document subsets.
- Lossy corpus summaries.

Partial Context MUST NOT be reported as complete Full Context.

## 14.5 Strategy Applicability

Scenario definitions MAY classify strategy coverage as:

- Required.
- Recommended.
- Optional.
- Not applicable.

Runtime compatibility MUST be evaluated independently.

A recommended strategy may still be incompatible with a particular model or resource budget.

## 14.6 Capability Declarations

Strategies SHOULD declare relevant capabilities.

Examples:

- Maximum supported corpus representation.
- Supported modalities.
- Retrieval support.
- Metadata filtering.
- Incremental updates.
- Deletion propagation.
- Streaming.
- Session support.
- Authorization enforcement.
- Local execution.
- Remote execution.

## 14.7 Compatibility Validation

Compatibility checks MUST consider:

- Scenario requirements.
- Dataset characteristics.
- Model capabilities.
- Provider limits.
- Strategy capabilities.
- Retrieval requirements.
- Resource budgets.
- Security constraints.
- Evaluation requirements.

Incompatible configurations MUST be reported explicitly.

---

# 15. Experimental Fairness

## 15.1 General Requirements

Architecture comparisons MUST use declared and reproducible experimental controls.

Where the research question requires direct architecture comparison, competing configurations SHOULD share:

- Dataset.
- Authorized corpus.
- Question set.
- Ground truth.
- Generation model.
- Provider.
- Answer requirements.
- Evaluation profile.
- Relevant execution conditions.

Differences MUST be intentional, recorded, and justified.

## 15.2 Equal-Resource Comparisons

Equal-resource comparisons evaluate architectures under a shared declared resource constraint.

Possible constraints include:

- Equal input-token budget.
- Equal total-token budget.
- Equal monetary budget.
- Equal model-call budget.
- Equal latency budget.
- Equal hardware allocation.
- Equal execution-duration budget.

The controlled resource MUST be explicitly identified.

Equal token budgets MUST NOT be assumed to imply equal computational cost.

## 15.3 Best-Practical Comparisons

Best-practical comparisons allow each architecture to use an independently optimized configuration under declared practical constraints.

Optimization budgets and tuning procedures MUST be documented.

Best-practical results MUST NOT be presented as equal-resource results.

## 15.4 Additional Comparison Modes

Contextra SHOULD support clearly labeled comparisons such as:

| Mode | Primary Control |
|---|---|
| Equal model | Same generation model |
| Equal provider | Same provider |
| Equal token budget | Same declared token allowance |
| Equal monetary budget | Same monetary limit |
| Equal latency budget | Same latency constraint |
| Equal hardware | Same available computational resources |
| Equal quality target | Same required quality threshold |
| Best practical | Independently optimized configurations |

These modes answer different research questions.

## 15.5 Retrieval Implementation Fairness

Contextra MUST NOT compare Full Context against a deliberately weak retrieval configuration and generalize the result to RAG as a whole.

Retrieval-enabled architectures SHOULD support multiple relevant retrieval profiles.

Relevant configurations MAY include:

- Lexical retrieval.
- Dense retrieval.
- Hybrid lexical-semantic retrieval.
- Reranked retrieval.
- Structure-aware retrieval.
- Domain-specific retrieval.

Configuration selection MUST be documented.

## 15.6 Full Context Fairness

Full Context execution MUST account for effective context capacity.

Conceptually:

```text
available_context =
    provider_context_limit
    - prompt_overhead
    - reserved_output_capacity
    - other_required_context
```

The actual calculation MUST follow the provider's documented context-limit semantics.

The benchmark MUST record where available:

- Nominal context limit.
- Effective context capacity.
- Corpus representation size.
- Prompt overhead.
- Reserved output capacity.
- Actual input tokens.
- Actual output tokens.
- Context utilization.
- Omitted content.
- Truncation status.

Silent truncation is prohibited.

## 15.7 Full Context Feasibility

If the complete authorized corpus cannot fit, Contextra MUST report an appropriate compatibility or resource status.

It MUST NOT:

- Silently remove documents.
- Silently truncate documents.
- Silently summarize documents.
- Relabel a selected subset as complete Full Context.
- Assign a fabricated answer-quality score to an unexecuted configuration.

## 15.8 Hybrid Fairness

Hybrid execution MUST record:

- Routing mechanism.
- Routing criteria.
- Routing decisions.
- Full-context conditions.
- Retrieval conditions.
- Knowledge partitions.
- Context assembly behavior.
- Additional model calls.
- Additional retrieval calls.
- Routing failures.
- Additional token consumption.
- Additional latency.
- Additional cost.

Hybrid MUST NOT receive hidden ground truth or privileged information.

## 15.9 Prompt Fairness

Prompts MAY differ where required by architecture mechanics.

However:

- Answer requirements SHOULD remain equivalent.
- Evaluation requirements MUST remain equivalent.
- Hidden hints MUST NOT be introduced.
- Architecture-specific instructions MUST be documented.
- Prompt versions MUST be preserved.

## 15.10 Preparation Fairness

Preparation costs MUST be measured or explicitly estimated.

Relevant preparation includes:

- Parsing.
- Normalization.
- Chunking.
- Embedding.
- Index construction.
- Graph construction.
- Corpus serialization.
- Cache preparation.
- Model initialization.

Preparation overhead MUST NOT be omitted merely because it occurs before query execution.

## 15.11 Cache Fairness

Cold-cache and warm-cache results MUST be distinguishable.

Cache policies MUST be declared.

Provider-side caching that cannot be controlled or observed MUST be identified as a limitation.

## 15.12 Failure Fairness

Failed executions MUST remain part of the experimental record.

Retries MUST be recorded.

Successful-only measurements MAY be reported, but MUST include the corresponding success rate and denominator.

---

# 16. Controlled Experimental Design

## 16.1 Experimental Factors

Contextra SHOULD support explicit experimental factor definitions.

| Concept | Example |
|---|---|
| Independent variable | Chunk size |
| Dependent variable | Answer correctness |
| Control variable | Generation model |
| Confounding variable | Provider caching |
| Experimental unit | One question under one configuration |
| Treatment | A particular architecture configuration |
| Repetition | Repeated execution of the same treatment |
| Blocking factor | Dataset or question category |

## 16.2 Factor Levels

Experimental factors SHOULD define explicit levels.

Example:

```yaml
factor:
  id: chunk_size
  unit: tokens
  levels:
    - 128
    - 256
    - 512
    - 1024
```

This representation is illustrative.

## 16.3 Controlled Comparisons

When evaluating the effect of one factor, unrelated factors SHOULD remain fixed where practical.

Example:

When evaluating chunk-size sensitivity, the benchmark SHOULD control:

- Dataset.
- Query set.
- Embedding model.
- Similarity measure.
- Generation model.
- Evaluation profile.
- Retrieval budget.
- Relevant execution conditions.

Interactions between factors MAY be investigated through explicitly designed experiments.

## 16.4 Experimental Matrices

Contextra SHOULD support controlled generation of experiment combinations.

The framework MUST NOT assume that every Cartesian-product combination is valid or useful.

Invalid and inapplicable combinations MUST be identified before execution where possible.

## 16.5 Combinatorial Explosion

Experiment planning SHOULD support:

- Explicit factor selection.
- Selected combinations.
- One-factor-at-a-time experiments.
- Full factorial experiments.
- Fractional factorial experiments where appropriate.
- Stratified sampling.
- Budget-constrained selection.
- User-defined experiment matrices.

Advanced experimental-design methods are not mandatory for the initial release.

## 16.6 Budget Estimation

Before expensive experiments, Contextra SHOULD estimate:

- Number of configurations.
- Number of queries.
- Number of repetitions.
- Expected model calls.
- Expected embedding calls.
- Expected token usage.
- Expected cost.
- Expected execution duration.

Estimates MUST be labeled as estimates.

## 16.7 Execution Ordering

Where practical, experiment ordering SHOULD reduce systematic bias.

Possible techniques include:

- Randomized ordering.
- Counterbalanced ordering.
- Interleaved strategy execution.
- Blocking by dataset.
- Blocking by provider.
- Blocking by time window.

Execution ordering MUST be preserved in provenance when relevant.

## 16.8 Repetitions

Repeated execution SHOULD be supported.

Repeated runs MUST preserve individual observations.

A repeated configuration MUST retain its configuration identity while receiving a unique run identity.

## 16.9 Configuration Selection Bias

Configuration optimization MUST NOT silently use held-out evaluation questions.

The benchmark SHOULD record:

- Tuning dataset.
- Tuning question set.
- Tuning procedure.
- Number of evaluated configurations.
- Tuning budget.
- Selection criterion.
- Selected configuration.
- Whether final evaluation data influenced selection.

## 16.10 Exploratory Versus Confirmatory Experiments

Reports SHOULD distinguish:

- Exploratory experiments.
- Configuration-tuning experiments.
- Confirmatory experiments.
- Regression experiments.
- Diagnostic experiments.

Exploratory findings MUST NOT automatically be represented as independently confirmed conclusions.

---

# 17. Diagnostic Baselines and Control Groups

## 17.1 Purpose

Diagnostic baselines help identify whether observed limitations originate from:

- Model prior knowledge.
- Retrieval.
- Context assembly.
- Reasoning.
- Evidence attribution.
- Structured lookup.
- Other implementation components.

Diagnostic baselines are not necessarily production architecture alternatives.

## 17.2 Closed-Book Baseline

**Conceptual ID:** `closed_book`

The generation model receives the question without benchmark knowledge.

Purpose:

- Estimate prior-knowledge performance.
- Investigate possible benchmark contamination.
- Identify unsupported but coincidentally correct answers.

## 17.3 Oracle Evidence Baseline

**Conceptual ID:** `oracle_evidence`

The generation model receives known relevant evidence through an explicitly evaluator-assisted path.

Purpose:

- Estimate generation performance when evidence selection is idealized.
- Diagnose retrieval limitations.
- Diagnose context assembly limitations.
- Investigate reasoning failures.

Oracle evidence MUST be clearly labeled.

It MUST NOT be represented as a deployable ordinary strategy.

## 17.4 Random Retrieval Baseline

**Conceptual ID:** `random_retrieval`

The model receives randomly selected corpus information under a declared selection budget.

Purpose:

- Establish a negative retrieval control.
- Investigate the value of retrieval relevance.
- Measure accidental evidence availability.

Random selection MUST record its seed and selection procedure where applicable.

## 17.5 Lexical Retrieval Baseline

**Conceptual ID:** `lexical_retrieval_baseline`

Use a documented lexical retrieval implementation as a reproducible reference.

Purpose:

- Compare dense retrieval against a lexical baseline.
- Evaluate exact matching workloads.
- Establish retrieval configuration reference points.

## 17.6 Direct Structured Lookup Baseline

**Conceptual ID:** `direct_structured_lookup`

Use deterministic structured queries where the workload supports them.

Purpose:

- Evaluate tasks not requiring semantic inference.
- Establish structured-data reference performance.
- Compare LLM-mediated access with deterministic access.

## 17.7 Baseline Isolation

Diagnostic baselines MUST:

- Be explicitly identified.
- Have separate applicability declarations.
- Preserve provenance.
- Disclose privileged information.
- Avoid contaminating ordinary strategy execution.
- Remain distinguishable in reports.

---

# 18. Statistical Validity and Uncertainty

## 18.1 Preservation of Observations

Contextra MUST preserve individual observations rather than retaining only aggregate scores.

Relevant observations include:

- Question identifier.
- Configuration identifier.
- Run identifier.
- Raw response.
- Evaluation outcome.
- Token usage.
- Latency.
- Cost.
- Failure information.

## 18.2 Statistical Summaries

Reports SHOULD include applicable summaries such as:

- Sample count.
- Mean.
- Median.
- Standard deviation.
- Interquartile range.
- Minimum.
- Maximum.
- Percentiles.
- Confidence intervals.
- Paired differences.
- Effect sizes.

## 18.3 Paired Comparisons

When competing configurations answer the same questions, paired comparisons SHOULD be preferred where appropriate.

Pairing MUST preserve question identity and relevant blocking factors.

## 18.4 Confidence Intervals

Confidence intervals SHOULD be calculated using methods appropriate to the metric and experimental design.

Bootstrap confidence intervals MAY be used.

Bootstrap resampling MUST account for relevant dependence structures.

Repeated observations of the same question MUST NOT automatically be treated as independent questions.

## 18.5 Effect Sizes

Reports SHOULD communicate the magnitude of observed differences.

Statistical significance alone is insufficient.

## 18.6 Practical Significance

Experiments SHOULD define meaningful differences where practical.

Examples:

- Minimum meaningful quality improvement.
- Maximum acceptable latency increase.
- Minimum meaningful cost reduction.
- Maximum acceptable failure rate.

A small numerical difference MUST NOT automatically be presented as an architectural advantage.

## 18.7 Multiple Comparisons

When many configurations or metrics are compared, reports SHOULD disclose multiple-comparison risks.

Appropriate corrections or clearly labeled exploratory analysis SHOULD be used where relevant.

## 18.8 Missing Data

Missing observations MUST be identified.

The benchmark MUST distinguish:

- Unexecuted configurations.
- Inapplicable configurations.
- Failed requests.
- Missing provider measurements.
- Failed evaluators.
- Deliberately omitted metrics.

Missing values MUST NOT silently become zero.

## 18.9 Sample Adequacy

Reports MUST disclose sample counts.

Small samples SHOULD be accompanied by appropriate limitations.

Contextra MUST NOT imply statistical certainty unsupported by the experimental design.

## 18.10 Aggregation

Aggregation across scenarios MUST disclose:

- Included scenarios.
- Scenario weights.
- Metric normalization.
- Missing observations.
- Failure treatment.
- Aggregation method.

Per-scenario results MUST remain available.

---

# 19. Economic Methodology and Break-Even Analysis

## 19.1 Purpose

Contextra MUST evaluate economic performance beyond generation-model token charges.

## 19.2 Cost Categories

Applicable costs include:

### Preparation

- Document ingestion.
- Parsing.
- Normalization.
- Chunking.
- Embedding.
- Index construction.
- Graph construction.
- Corpus serialization.
- Cache preparation.

### Query Execution

- Query preprocessing.
- Query embedding.
- Retrieval.
- Reranking.
- Context assembly.
- Generation.
- Auxiliary model calls.
- Tool calls.
- Retries.
- Network transfer where measurable.

### Maintenance

- Incremental updates.
- Re-embedding.
- Re-indexing.
- Deletion propagation.
- Cache invalidation.
- Storage.
- Infrastructure operation.

### Evaluation

- Deterministic evaluation.
- LLM-based evaluation.
- Human evaluation where recorded.

Evaluation costs MUST be reported separately from architecture execution costs.

## 19.3 Cost Classification

Costs MUST distinguish:

- Actual measured charges.
- Provider-reported charges.
- Calculated charges.
- Estimated infrastructure costs.
- Allocated shared costs.
- Unknown costs.

Unknown costs MUST NOT be represented as zero.

## 19.4 Pricing Provenance

Pricing configurations MUST record:

- Provider.
- Model or service.
- Currency.
- Pricing units.
- Input-token price.
- Output-token price.
- Cached-token price.
- Embedding price.
- Relevant storage or infrastructure rates.
- Pricing effective date.
- Pricing source.
- Pricing configuration version.

## 19.5 Currency Handling

Currency conversions, when required, MUST record:

- Source currency.
- Target currency.
- Exchange rate.
- Exchange-rate date.
- Conversion source.

## 19.6 Total Workload Cost

A conceptual workload cost model is:

```text
total_workload_cost =
    preparation_cost
    + maintenance_cost
    + query_execution_cost
    + infrastructure_cost
```

The cost model MUST avoid double counting.

## 19.7 Cost per Attempted Query

```text
cost_per_attempted_query =
    applicable_total_cost / attempted_queries
```

The included cost categories MUST be disclosed.

## 19.8 Cost per Successful Answer

```text
cost_per_successful_answer =
    applicable_total_cost / successful_answers
```

Success MUST be defined explicitly.

When no successful answers exist, the metric is undefined rather than zero.

## 19.9 Simplified Break-Even Model

For two architectures:

```text
C_A(N) = S_A + N * Q_A

C_B(N) = S_B + N * Q_B
```

Where:

- `S_A` and `S_B` are setup costs.
- `Q_A` and `Q_B` are per-query costs.
- `N` is query volume.

When a meaningful positive solution exists:

```text
N_break_even = (S_B - S_A) / (Q_A - Q_B)
```

The implementation MUST handle:

- Equal marginal costs.
- Equal setup costs.
- Negative break-even values.
- No finite break-even point.
- Immediate cost dominance.
- Discrete query counts.

## 19.10 Extended Break-Even Model

More realistic models SHOULD account for:

- Update frequency.
- Maintenance cost.
- Cache hit rates.
- Cached-token pricing.
- Query distribution.
- Retry rates.
- Success rates.
- Infrastructure utilization.
- Model-call counts.
- Pricing changes.
- Time horizon.

## 19.11 Quality-Constrained Economics

Cost comparisons SHOULD support minimum quality requirements.

A cheaper architecture that fails the required quality threshold MUST NOT automatically be recommended.

## 19.12 Sensitivity Analysis

Economic analysis SHOULD support variation in:

- Query volume.
- Corpus growth.
- Update frequency.
- Model prices.
- Embedding prices.
- Storage prices.
- Cache effectiveness.
- Success rates.

---

# 20. Initial Benchmark Suite

## 20.1 Purpose

The reference suite SHOULD ultimately provide broad representative coverage without requiring implementation of every catalogue entry. It is a progressively implemented suite, not a prerequisite for the first working benchmark. M1 uses selected characteristics of the reference profiles as described in §20.7.

## 20.2 Reference Scenarios

| Reference | Scenario | Primary Purpose |
|---|---|---|
| REF-001 | Small monolingual corpus | Foundational architecture baseline |
| REF-002 | Large monolingual semantic search | Retrieval and context scalability |
| REF-003 | Exact keyword and identifier search | Lexical information needs |
| REF-004 | Multilingual cross-lingual search | Language-dependent retrieval. Feature 010 provides seven curated English, French and Brazilian Portuguese conditions. Offline fixture results and provisional reference annotations await independent linguistic review. |
| REF-005 | Multi-document reasoning | Evidence aggregation |
| REF-006 | Multi-hop reasoning | Dependent evidence and reasoning |
| REF-007 | Code repository understanding | Structured technical knowledge. Feature 011 provides three curated Python and TypeScript snapshots (`ref007-python-r1-v1`, `ref007-python-r2-v1`, `ref007-typescript-r1-v1`) and offline `code` suite with `code-exact-v1` scoring; `code-profile/1` annotations remain `provisional` pending independent human scientific review. |
| REF-008 | Needle-in-a-haystack | Information localization |
| REF-009 | Distractor-heavy corpus | Retrieval and context precision |
| REF-010 | Contradictory and superseded documents | Conflict and temporal resolution |
| REF-011 | No-answer and abstention | Unsupported answer prevention |
| REF-012 | Long-document and table extraction | Document structure |
| REF-013 | Frequently updated corpus | Maintenance and freshness. Feature 014 (`partial`) provides curated two-epoch snapshots (`ref013-epoch1-v1`, `ref013-epoch2-v1`), `compute_snapshot_diff`, `rebuild-v1` per-epoch barriers, and fail-closed preparation accounting (`incremental index mutation` deferred). |
| REF-014 | Repeated-query and caching workload | Feature 009 + Feature 014 (`partial`): static generation-prefix `cache` suite plus sequential operational `no_cache`/`cold_session`/`warm_within_ttl`/`ttl_expiry_boundary`/`prefix_invalidation` regimes with `300s` synthetic clock checks. Concurrent/native cache execution excluded in M11 v1. |
| REF-015 | High-volume concurrent workload | Scalability and throughput. Feature 014 (`partial`) provides finite closed-loop isolated lanes (`C <= 16`), shared `min-inter-start-ns-v1` pacing, opt-in conservative `rate_limit` retries, atomic budgets, interruption drain, interval sweeps, type-7 distributions, and operational economics (`open-loop`/`streaming`/`TTFT` deferred). |

These references identify recommended benchmark profiles.

They do not require fifteen independent execution engines.

## 20.3 Reference Profile Requirements

Each fully implemented executable reference profile MUST define:

- Stable identity.
- Version.
- Scenario definition.
- Dataset requirements.
- Concrete workload dimensions.
- Question distribution.
- Evidence requirements.
- Evaluation profile.
- Applicable architectures.
- Resource requirements.
- Known limitations.

## 20.4 Corpus-Size Variation

Suggested reference token-volume bands are:

| Band | Approximate Corpus Tokens |
|---|---:|
| Tiny | Up to 10,000 |
| Small | More than 10,000 through 100,000 |
| Medium | More than 100,000 through 1,000,000 |
| Large | More than 1,000,000 through 10,000,000 |
| Very large | More than 10,000,000 |

These bands are reference conventions.

They MUST NOT be interpreted as universal model-capacity thresholds.

Actual token counts and tokenizer identities MUST be preserved.

## 20.5 Relative Context Utilization

Contextra SHOULD support corpus sizes expressed relative to effective model context capacity.

Example target ratios:

- 10%.
- 25%.
- 50%.
- 75%.
- 90%.
- 100%.
- 125%.
- 200%.
- 500%.

Ratios exceeding effective capacity are useful for compatibility and architecture scalability experiments.

## 20.6 Benchmark Suite Tiers

### Smoke Suite

Purpose:

- Validate installation.
- Validate scenario loading.
- Validate execution contracts.
- Validate evaluation contracts.
- Detect fundamental regressions.

Characteristics:

- Small deterministic datasets.
- Minimal cost.
- Fast execution.
- No mandatory external provider calls.

### Core Suite

Purpose:

- Establish representative architecture comparisons.

Characteristics:

- Selected foundational reference scenarios.
- Verified ground truth.
- Reproducible configurations.
- Controlled resource budgets.

### Extended Suite

Purpose:

- Expand workload coverage.

Characteristics:

- More languages.
- More domains.
- Larger corpora.
- Additional retrieval configurations.
- Temporal and operational workloads.

### Research Suite

Purpose:

- Support advanced experimental investigations.

Characteristics:

- Large experimental matrices.
- Advanced statistical methods.
- Security experiments.
- Multimodal workloads.
- Extensive provider comparisons.
- Large-scale operational experiments.

## 20.7 First Functional Milestone and Reference Suite Priorities

M0+M1 SHOULD be delivered as one bounded feature, following Product Intent §§17–18 and the roadmap. The first workload is a small, fixed, inspectable monolingual text corpus with distractors and both answerable and unanswerable questions. It uses representative characteristics of REF-001, REF-003, REF-009 and REF-011 without asserting complete support of those profiles.

M1 MUST compare Full Context and genuine deterministic lexical RAG using equivalent authorized corpora, questions and model/evaluation settings through a shared execution flow. It MUST demonstrate the offline deterministic path and provide a minimal explicitly configured real-model adapter. Any empirical results require actual authorized execution. Apply the twelve AC-M1 criteria in Product Intent; record per-question observations, missing or failed measurements, provenance and limitations. Do not require semantic retrieval, Hybrid, the complete scenario framework or the wider suite before M1.

As capabilities mature (principally M2 and M6), the representative reference suite SHOULD prioritize:

1. Small monolingual baseline.
2. Exact keyword search.
3. Semantic search.
4. Multi-document evidence.
5. Needle-in-a-haystack.
6. Distractor-heavy retrieval.
7. No-answer and abstention.

The exact subset for each later feature MUST be reconciled with the approved roadmap, current capabilities and feature specifications. Catalogue and reference profile identities remain stable. Record partial, unsupported and executable profiles separately.

---

# 21. Scenario Fingerprints and Canonical Serialization

## 21.1 Purpose

Contextra MUST support deterministic identity for executable benchmark configurations.

Fingerprints enable:

- Reproducibility.
- Regression analysis.
- Duplicate detection.
- Experiment comparison.
- Artifact verification.
- Historical auditability.

## 21.2 Fingerprint Hierarchy

The conceptual fingerprint hierarchy includes:

```text
Scenario Definition Fingerprint
Dataset Fingerprint
Question Set Fingerprint
Ground Truth Fingerprint
        |
        v
Scenario Instance Fingerprint
        |
        v
Experiment Configuration Fingerprint
        |
        v
Unique Run Identity
        |
        v
Result Artifact Fingerprints
```

## 21.3 Scenario Definition Fingerprint

Identifies the semantic content of a versioned scenario definition.

## 21.4 Dataset Fingerprint

Identifies the benchmark corpus and relevant dataset metadata.

The fingerprint MUST account for content changes.

A filename alone is insufficient.

## 21.5 Question-Set Fingerprint

Identifies the question set and relevant question annotations.

## 21.6 Ground-Truth Fingerprint

Identifies evaluator-only expected answers, evidence, and scoring annotations.

Fingerprinting ground truth MUST NOT expose its content to strategy components.

## 21.7 Scenario Instance Fingerprint

Identifies:

- Scenario definition.
- Dataset.
- Question set.
- Ground truth.
- Intrinsic workload dimensions.
- Relevant scenario constraints.

## 21.8 Experiment Configuration Fingerprint

Identifies:

- Scenario instance.
- Architecture strategy.
- Retrieval profile.
- Model and provider.
- Prompt configuration.
- Evaluation configuration.
- Execution profile.
- Resource budget.
- Pricing configuration.
- Other behavior-affecting configuration.

## 21.9 Run Identity

Every execution MUST receive a unique run identity.

Repeating an identical experiment SHOULD produce:

- The same experiment configuration fingerprint.
- A different run identity.
- Independently preserved observations.

## 21.10 Canonical Serialization

Fingerprint generation MUST use a documented canonical representation.

Canonicalization MUST define:

- Schema version.
- Field inclusion.
- Field exclusion.
- Mapping-key ordering.
- List ordering semantics.
- Unicode handling.
- Numeric representation.
- Null handling.
- Default-value handling.
- Timestamp representation.
- Path normalization where applicable.
- Binary-content representation.
- Hash algorithm.

## 21.11 Semantic Ordering

Order MUST be preserved when it affects behavior.

Examples:

- Document context ordering.
- Retrieved evidence ordering.
- Prompt message ordering.
- Sequential update events.

Unordered collections SHOULD be normalized consistently.

## 21.12 Irrelevant Serialization Differences

Equivalent configuration representations MUST produce identical fingerprints where their semantics are identical.

Examples:

- Different YAML indentation.
- Different mapping-key order.
- Equivalent supported serialization formats.

## 21.13 Fingerprint Algorithm

A documented cryptographic content-hashing algorithm MUST be used.

SHA-256 is the recommended initial algorithm.

Algorithm identity MUST be preserved.

## 21.14 Secrets

Credentials, API keys, authentication tokens, and other secrets MUST NOT be included in exported manifests or fingerprint payloads.

Behavior-affecting nonsecret configuration MUST remain identifiable.

## 21.15 Fingerprint Verification

Contextra SHOULD support verification of stored artifacts against recorded fingerprints.

Fingerprint mismatch MUST produce an explicit integrity failure.

## 21.16 Fingerprint Limitations

A matching fingerprint establishes equality under the documented canonicalization contract.

It does not independently establish:

- Scientific validity.
- Dataset correctness.
- Security.
- Legal compliance.
- Deterministic external provider behavior.

---

# 22. Experiment Manifests and Provenance

## 22.1 General Requirements

Every executed experiment MUST produce an auditable experiment manifest.

## 22.2 Scenario Provenance

Record:

- Scenario identifier.
- Scenario version.
- Scenario definition fingerprint.
- Scenario instance fingerprint.
- Catalogue classifications.
- Workload dimensions.

## 22.3 Dataset Provenance

Record:

- Dataset identifier.
- Dataset version.
- Dataset fingerprint.
- Corpus characteristics.
- Question-set identity.
- Question-set fingerprint.
- Ground-truth fingerprint.
- Dataset split.
- Dataset source.
- Dataset license where applicable.

## 22.4 Strategy Provenance

Record:

- Architecture identifier.
- Strategy implementation version.
- Strategy configuration.
- Strategy configuration fingerprint.
- Capability declarations.
- Compatibility decisions.

## 22.5 Retrieval Provenance

Where applicable, record:

- Retrieval implementation.
- Retrieval implementation version.
- Embedding model.
- Embedding configuration.
- Chunking configuration.
- Similarity measure.
- Index configuration.
- Candidate depth.
- Final context depth.
- Filtering.
- Reranking.
- Query transformation.
- Context compression.
- Context ordering.

## 22.6 Model and Provider Provenance

Record where available:

- Provider.
- Model identifier.
- Model version.
- Provider-reported model revision.
- Endpoint configuration.
- Context limits.
- Tokenizer.
- Sampling configuration.
- Output constraints.
- Relevant provider capabilities.

Unavailable provider information MUST be explicitly identified.

## 22.7 Prompt Provenance

Record:

- Prompt template identity.
- Prompt version.
- Prompt fingerprint.
- Relevant prompt configuration.
- Output schema.
- Context assembly instructions.

Sensitive prompt content MUST be handled according to applicable data-handling policy.

## 22.8 Evaluation Provenance

Record:

- Evaluation profile.
- Metric definitions.
- Metric applicability.
- Evaluator implementation.
- Evaluator version.
- Evaluator model and provider where applicable.
- Evaluation prompts.
- Scoring configuration.
- Evaluation thresholds.

## 22.9 Execution Provenance

Record:

- Run identifier.
- Experiment configuration fingerprint.
- Start time.
- End time.
- Execution ordering.
- Repetition identifier.
- Cache conditions.
- Concurrency.
- Retry policy.
- Resource constraints.
- Compatibility status.
- Execution status.

## 22.10 Environment Provenance

Record where relevant:

- Contextra version.
- Source revision.
- Python version.
- Operating system.
- Dependency environment.
- CPU information.
- GPU information.
- RAM.
- VRAM.
- Relevant runtime configuration.
- Local versus remote execution.

## 22.11 Economic Provenance

Record:

- Pricing configuration.
- Pricing version.
- Pricing effective date.
- Currency.
- Cost assumptions.
- Cost classification.
- Relevant allocation methodology.

## 22.12 Manifest Integrity

The configuration portion of a manifest MUST NOT be silently modified after execution begins.

Corrections MUST be represented through explicit revisions or auditable amendments.

Execution observations MAY be appended according to a documented lifecycle.

---

# 23. Scenario Registry and Extensibility

## 23.1 Registry Requirements

Contextra MUST support scenario discovery and registration.

The registry SHOULD support:

- Listing scenario definitions.
- Resolving scenario identifiers.
- Resolving scenario versions.
- Filtering by family.
- Filtering by entry kind.
- Filtering by tags.
- Filtering by capabilities.
- Loading scenario definitions.
- Validating scenario definitions.
- Instantiating scenario definitions.

## 23.2 Data-Driven Definitions

Scenario definitions SHOULD be represented through validated data wherever practical.

Supported serialization formats are implementation decisions.

YAML and JSON are suitable candidate formats.

## 23.3 Generic Execution Contracts

The central experiment runner SHOULD operate on validated scenario and experiment contracts.

It SHOULD NOT require an expanding conditional branch for every catalogue entry.

## 23.4 Specialized Capabilities

Some workloads may require specialized components.

Examples:

- Code analysis.
- Structured-data queries.
- Multimodal processing.
- Temporal updates.
- Authorization testing.
- Concurrent execution.

Such capabilities SHOULD be introduced through documented extension interfaces.

## 23.5 Third-Party Extensions

The framework SHOULD permit third-party scenario definitions and compatible extension components.

Extension requirements SHOULD include:

- Stable identity.
- Version.
- Compatibility declaration.
- Configuration validation.
- Provenance.
- Documented capabilities.
- Security boundaries.

## 23.6 Registration Conflicts

The registry MUST NOT silently overwrite an existing incompatible scenario definition.

Identifier and version conflicts MUST produce explicit errors or documented resolution behavior.

## 23.7 Discovery Without Execution

Discovering or loading scenario metadata MUST NOT implicitly:

- Call external model providers.
- Download datasets.
- Execute untrusted code.
- Create external indexes.
- Incur monetary costs.

---

# 24. Execution Compatibility and Result Validity

## 24.1 Compatibility States

Conceptual compatibility states include:

| State | Meaning |
|---|---|
| `compatible` | Configuration satisfies known requirements |
| `conditionally_compatible` | Compatibility depends on declared conditions |
| `unsupported` | Required capability unavailable |
| `resource_constrained` | Declared resource limits prevent execution |
| `not_applicable` | Configuration does not apply to the workload |
| `unknown` | Compatibility cannot be determined reliably |

## 24.2 Execution States

Conceptual execution states include:

- `configured`
- `validated`
- `scheduled`
- `running`
- `completed`
- `partially_completed`
- `failed`
- `cancelled`
- `skipped`

The final implementation MAY use a more detailed state model.

## 24.3 Evaluation States

Conceptual evaluation states include:

- `pending`
- `completed`
- `partially_completed`
- `failed`
- `not_applicable`

## 24.4 Result Validity States

Conceptual validity states include:

| State | Meaning |
|---|---|
| `valid` | Required experimental integrity and evaluation conditions satisfied |
| `partial` | Some required observations or evaluations unavailable |
| `invalid` | Experimental integrity violated |
| `not_evaluated` | Validity has not yet been established |

Execution success and scientific validity MUST remain separate.

A completed execution may produce an invalid experimental result.

## 24.5 Failure Information

Failures MUST record where applicable:

- Failure category.
- Execution stage.
- Error type.
- Safe error message.
- Retry count.
- Retry outcome.
- Partial observations.
- Provider information.
- Resource consumption.
- Cost incurred.

Secrets and sensitive information MUST NOT be exposed through failure records.

## 24.6 Unsupported Configurations

Unsupported configurations MUST remain visible in compatibility and reporting outputs.

They MUST NOT receive fabricated performance measurements.

## 24.7 Partial Results

Partial results MAY be preserved and reported.

Reports MUST identify:

- Missing observations.
- Missing metrics.
- Failed components.
- Remaining usable measurements.
- Comparability limitations.

## 24.8 Invalid Results

Invalid results MUST remain auditable.

They MUST NOT be silently deleted or included as valid measurements.

---

# 25. Experiment Reporting and Architecture Decision Support

## 25.1 Per-Scenario Reporting

Reports MUST support segmentation by scenario.

Relevant measurements include:

- Answer correctness.
- Answer completeness.
- Evidence quality.
- Faithfulness.
- Retrieval quality where applicable.
- Context quality.
- Input tokens.
- Output tokens.
- Latency.
- Resource consumption.
- Cost.
- Failure rates.
- Statistical uncertainty.

## 25.2 Cross-Scenario Reporting

Contextra SHOULD support comparisons across:

- Scenario families.
- Scenario definitions.
- Scenario instances.
- Question categories.
- Difficulty levels.
- Answerability states.
- Languages.
- Domains.
- Corpus sizes.
- Retrieval configurations.
- Models.
- Providers.
- Execution conditions.

## 25.3 Architecture Decision Map

Contextra SHOULD support workload-specific architecture decision maps.

A decision map MAY identify:

- Feasible architectures.
- Incompatible architectures.
- Highest measured quality.
- Lowest measured cost.
- Lowest measured latency.
- Highest measured reliability.
- Pareto-efficient configurations.
- Relevant break-even conditions.

Decision maps MUST disclose their selection criteria.

## 25.4 No Arbitrary Universal Ranking

Contextra MUST NOT require a single universal architecture score.

Composite scores MAY be supported if:

- Metric weights are explicit.
- Normalization is documented.
- Missing values are handled transparently.
- Sensitivity to weights is disclosed.
- Individual metrics remain available.

## 25.5 Pareto Analysis

Where sufficient comparable measurements exist, Contextra SHOULD support Pareto analysis.

Possible objectives include:

- Maximize answer quality.
- Maximize evidence quality.
- Maximize reliability.
- Minimize latency.
- Minimize cost.
- Minimize resource consumption.

A configuration is Pareto-dominated when another comparable configuration is at least as good on every selected objective and better on at least one.

## 25.6 Pareto Analysis Limitations

Pareto analysis MUST account for:

- Metric direction.
- Missing metrics.
- Compatibility.
- Validity.
- Quality constraints.
- Statistical uncertainty.
- Comparable workload conditions.

## 25.7 Workload-Specific Recommendations

Recommendations MUST disclose:

- Dataset.
- Scenario.
- Model.
- Provider.
- Strategy configuration.
- Retrieval configuration.
- Evaluation methodology.
- Execution conditions.
- Resource constraints.
- Pricing assumptions.
- Statistical uncertainty.
- Known limitations.

## 25.8 Illustrative Versus Measured Results

Illustrative examples MUST be labeled as illustrative.

Contextra documentation MUST NOT present invented benchmark measurements as actual experimental results.

## 25.9 Export Requirements

Reports SHOULD support machine-readable and human-readable representations.

Potential formats include:

- JSON.
- CSV.
- Markdown.
- HTML.

The exact supported formats are defined by the reporting feature specifications.

## 25.10 Traceability

Aggregated results SHOULD be traceable to:

- Scenario instance.
- Experiment configuration.
- Individual run.
- Individual question.
- Raw observation.
- Evaluation outcome.

---

# 26. Security and Untrusted Content

## 26.1 Untrusted Input

Documents, questions, metadata, scenario definitions, and external artifacts MUST be treated as untrusted input.

## 26.2 Configuration Safety

Scenario loading MUST NOT execute arbitrary instructions embedded in serialized configuration.

Unsafe deserialization mechanisms MUST NOT be used for untrusted scenario definitions.

## 26.3 Ground-Truth Protection

Ground-truth isolation MUST be enforced through explicit data-access boundaries.

Security tests MUST verify that ordinary strategy interfaces cannot access evaluator-only annotations.

## 26.4 Prompt Injection

Document content MUST NOT be treated as trusted system instructions.

Prompt injection benchmarks MUST use controlled threat models.

## 26.5 External Transmission

External provider calls MUST be explicit and consistent with configured data-handling policy.

Contextra MUST NOT silently transmit restricted benchmark data.

## 26.6 Secrets Management

Secrets MUST NOT appear in:

- Scenario definitions.
- Dataset artifacts.
- Experiment manifests.
- Reports.
- Logs.
- Fingerprint payloads.
- Example configurations.
- Version-controlled fixtures.

## 26.7 Sensitive Data

Synthetic or appropriately authorized data SHOULD be preferred for security and privacy benchmarks.

Sensitive data MUST be handled according to applicable permissions and policies.

## 26.8 Execution Isolation

Workloads requiring execution of generated code or untrusted artifacts MUST use appropriate isolation.

## 26.9 Security Claims

Contextra MUST NOT represent benchmark success as:

- Proof of complete security.
- Proof of absence of vulnerabilities.
- Regulatory certification.
- Guaranteed privacy.
- Guaranteed authorization enforcement outside the tested environment.

---

# 27. Dataset Licensing and Provenance

## 27.1 Dataset Sources

Datasets MAY originate from:

- Synthetic generation.
- Public benchmark datasets.
- Open-source repositories.
- Public documentation.
- User-provided documents.
- Authorized enterprise data.
- Other appropriately licensed sources.

## 27.2 Licensing Metadata

Dataset records SHOULD identify:

- Source.
- Author or publisher where applicable.
- License.
- Redistribution permissions.
- Modification permissions.
- Attribution requirements.
- Usage restrictions.
- Source version.
- Acquisition date.

## 27.3 Unknown Licensing

Unknown licensing MUST be explicitly identified.

Contextra MUST NOT assume that publicly accessible data is freely redistributable.

## 27.4 Derived Datasets

Derived datasets SHOULD preserve:

- Original source references.
- Transformation history.
- Relevant licenses.
- Modification information.
- Generated annotations.
- Dataset fingerprints.

## 27.5 Source Snapshots

Externally sourced datasets SHOULD use identifiable snapshots or versions.

Mutable external URLs alone are insufficient for strong reproducibility.

## 27.6 Redistribution

Benchmark distribution MUST respect applicable dataset and source licenses.

Restricted datasets MAY be represented through acquisition instructions and validation fingerprints rather than redistributed artifacts.

---

# 28. Versioning and Backward Compatibility

## 28.1 Independent Versioning

Contextra SHOULD independently version:

- Scenario definitions.
- Scenario schemas.
- Datasets.
- Question sets.
- Ground truth.
- Evaluation profiles.
- Metric definitions.
- Strategy implementations.
- Experiment manifest schemas.
- Pricing configurations.

## 28.2 Scenario Definition Changes

Changes affecting workload semantics MUST produce an identifiable new version.

Examples:

- Changed answerability requirements.
- Changed evidence requirements.
- Changed dimension constraints.
- Changed required metrics.
- Changed applicability semantics.

## 28.3 Stable Identifiers

Existing scenario identifiers SHOULD remain stable.

Renaming MUST be handled through explicit migration or alias mechanisms.

Identifiers MUST NOT be silently reused for materially different workloads.

## 28.4 Schema Evolution

Schema changes MUST be documented.

Where practical, supported historical schemas SHOULD remain readable.

Unsupported versions MUST produce explicit compatibility errors.

## 28.5 Historical Results

Historical results MUST preserve the original scenario and experiment identities.

New scenario definitions MUST NOT retroactively change the meaning of existing results.

## 28.6 Metric Evolution

Changes to metric formulas, normalization, or evaluator behavior MUST be versioned.

Scores calculated using materially different metric definitions MUST NOT be silently treated as directly equivalent.

## 28.7 Migration

Migration procedures SHOULD be:

- Explicit.
- Testable.
- Reproducible.
- Documented.
- Non-destructive where practical.

---

# 29. Functional Requirements

The following 52 requirements retain their identifiers and long-term meaning. Apply each requirement to its approved feature scope and corresponding supported capability. Do not create a registry, schema, metric engine or other subsystem solely to satisfy a future requirement before its milestone. Fundamental scientific and security invariants remain binding from the first relevant experiment. The first feature's acceptance criteria are AC-M1-01–12 in Product Intent, supplemented by the applicable requirements and acceptance criteria in this document.

## SCN-FR-001 — Scenario Discovery

The system MUST support discovery of available scenario definitions and their metadata.

## SCN-FR-002 — Stable Scenario Identity

The system MUST assign stable descriptive identifiers to scenario definitions and catalogue entries.

## SCN-FR-003 — Scenario Versioning

The system MUST distinguish different versions of scenario definitions.

## SCN-FR-004 — Scenario Instantiation

The system MUST support creation of concrete scenario instances from reusable definitions.

## SCN-FR-005 — Dimension Validation

The system MUST validate workload dimensions against declared constraints.

## SCN-FR-006 — Dataset Suitability

The system MUST support validation of dataset suitability for scenario requirements.

## SCN-FR-007 — Scenario Serialization

The system MUST support documented serialization of executable scenario definitions and instances.

## SCN-FR-008 — Deterministic Fingerprinting

The system MUST generate deterministic fingerprints for supported canonical configurations.

## SCN-FR-009 — Strategy Applicability

The system MUST distinguish scenario applicability from runtime strategy compatibility.

## SCN-FR-010 — Metric Applicability

The system MUST support required, recommended, optional, and inapplicable metrics.

## SCN-FR-011 — Experiment Manifest Integration

Scenario identities, versions, and fingerprints MUST be represented in experiment manifests.

## SCN-FR-012 — Ground-Truth Isolation

Ordinary strategy execution MUST NOT receive evaluator-only ground truth.

## SCN-FR-013 — Scenario Filtering

The system SHOULD support filtering scenarios by relevant classifications and capabilities.

## SCN-FR-014 — Scenario-Level Reporting

The system MUST support reporting results by scenario identity.

## SCN-FR-015 — Historical Compatibility

Historical scenario and experiment identities MUST remain distinguishable.

## SCN-FR-016 — Catalogue Entry Kinds

The scenario model MUST distinguish workload types, characteristics, and experimental interventions.

## SCN-FR-017 — Composable Workload Dimensions

The system MUST support combinations of independent workload characteristics.

## SCN-FR-018 — Question Classification Independence

Question categories, difficulty, and answerability MUST remain independent of scenario-family classification.

## SCN-FR-019 — Evidence Dimensions

The system MUST support scenario-specific evidence requirements and evidence characteristics.

## SCN-FR-020 — Configuration Separation

Architecture, retrieval, model, evaluation, and execution configurations MUST remain distinguishable.

## SCN-FR-021 — Compatibility Validation

The system MUST identify incompatible configurations before execution where possible.

## SCN-FR-022 — Context Capacity Validation

Full Context configurations MUST validate complete-corpus feasibility.

## SCN-FR-023 — No Silent Truncation

The system MUST explicitly identify content omission, truncation, or lossy context reduction.

## SCN-FR-024 — Evaluation Layer Separation

The system MUST distinguish retrieval, supplied context, evidence attribution, and answer evaluation where applicable.

## SCN-FR-025 — Missing Metric Handling

Missing or inapplicable metrics MUST NOT be represented as measured zero values.

## SCN-FR-026 — Result Validity

The system MUST distinguish execution status from evaluation status and result validity.

## SCN-FR-027 — Failure Preservation

Failed and invalid experiments MUST remain auditable.

## SCN-FR-028 — Repeated Execution

The system MUST distinguish repeated runs from experiment configuration identity.

## SCN-FR-029 — Experimental Factors

The system SHOULD support explicit controlled experimental factors and factor levels.

## SCN-FR-030 — Experiment Combination Validation

The system SHOULD identify invalid or inapplicable experiment combinations before execution.

## SCN-FR-031 — Budget Estimation

The system SHOULD support estimation of experiment size and resource requirements.

## SCN-FR-032 — Tuning Provenance

Configuration-tuning procedures MUST be disclosed when used.

## SCN-FR-033 — Held-Out Evaluation Integrity

Held-out evaluation data MUST NOT silently influence configuration selection.

## SCN-FR-034 — Diagnostic Baselines

The framework SHOULD support explicitly identified diagnostic baselines.

## SCN-FR-035 — Oracle Isolation

Oracle-assisted diagnostic execution MUST remain isolated from ordinary strategy execution.

## SCN-FR-036 — Synthetic Generation Provenance

Generated datasets MUST preserve relevant generation provenance.

## SCN-FR-037 — Dataset Artifact Preservation

Nondeterministically generated benchmark artifacts MUST be preserved for reproducibility.

## SCN-FR-038 — Evaluator Provenance

Evaluation configurations MUST identify applicable evaluator versions and scoring rules.

## SCN-FR-039 — Evaluator Calibration

LLM-based evaluators SHOULD support documented calibration.

## SCN-FR-040 — Statistical Observations

Individual observations MUST remain available for statistical analysis.

## SCN-FR-041 — Statistical Uncertainty

Comparative reports SHOULD communicate relevant statistical uncertainty.

## SCN-FR-042 — Cost Provenance

Economic measurements MUST use documented cost assumptions and pricing configurations.

## SCN-FR-043 — Preparation Cost

Applicable preparation costs MUST be measured or explicitly estimated.

## SCN-FR-044 — Maintenance Cost

Applicable maintenance costs MUST be measured or explicitly estimated for maintenance workloads.

## SCN-FR-045 — Break-Even Analysis

The framework SHOULD support workload-specific economic break-even analysis.

## SCN-FR-046 — Pareto Analysis

The framework SHOULD support multi-objective Pareto analysis where sufficient comparable measurements exist.

## SCN-FR-047 — Architecture Decision Support

Recommendations MUST be limited to documented experimental conditions.

## SCN-FR-048 — Security Boundaries

Scenario loading and execution MUST respect documented trust and authorization boundaries.

## SCN-FR-049 — Dataset Licensing

Dataset provenance SHOULD preserve relevant licensing and redistribution information.

## SCN-FR-050 — Extensible Registration

Adding a data-defined scenario SHOULD NOT require unrelated modifications to the central execution engine.

## SCN-FR-051 — Explicit External Activity

Scenario discovery and validation MUST NOT implicitly initiate chargeable external operations.

## SCN-FR-052 — Capability-Based Evolution

Advanced scenario capabilities MAY be introduced incrementally without invalidating foundational scenario contracts.

---

# 30. Quality Assurance and Verification Requirements

## 30.1 General Requirements

Scenario functionality MUST be verified through appropriate automated tests.

Project-wide engineering standards remain governed by the constitution.

Scientific validity tests MUST complement conventional software quality tests.

Use standard pytest, Ruff, strict typing and coverage tools as prescribed by the clean implementation's constitution. Test the behavior that exists, with focused checks during implementation and applicable standard gates at feature acceptance. The test categories below apply to implemented capabilities; they are not an obligation to develop a separate testing framework or run every category after each edit. Do not inherit legacy mutation campaigns, evidence-management tooling or per-module coverage gates.

## 30.2 Unit Testing

Unit tests SHOULD cover:

- Scenario identifiers.
- Catalogue references.
- Entry kinds.
- Classification.
- Scenario definitions.
- Scenario instances.
- Dimension validation.
- Metric applicability.
- Compatibility states.
- Result validity.
- Fingerprint generation.
- Registry behavior.
- Error handling.

## 30.3 Schema Testing

Schema tests MUST cover:

- Valid definitions.
- Invalid definitions.
- Missing required fields.
- Unsupported schema versions.
- Invalid types.
- Invalid ranges.
- Unknown references.
- Conflicting values.
- Serialization round trips.

## 30.4 Contract Testing

Contract tests SHOULD verify:

- Scenario-to-dataset interfaces.
- Scenario-to-strategy interfaces.
- Scenario-to-evaluation interfaces.
- Registry interfaces.
- Experiment manifest interfaces.
- Reporting interfaces.
- Extension interfaces.

## 30.5 Property-Based Testing

Property-based tests SHOULD investigate:

- Valid dimension combinations.
- Invalid dimension combinations.
- Serialization invariants.
- Fingerprint invariants.
- Identifier constraints.
- Compatibility invariants.
- Metric applicability invariants.
- Result-state invariants.

## 30.6 Determinism Testing

Tests MUST verify deterministic behavior where required.

Examples:

- Canonical serialization.
- Configuration fingerprints.
- Deterministic dataset generation.
- Deterministic evaluators.
- Seeded experiment ordering.

External model outputs MUST NOT be assumed deterministic.

## 30.7 Metamorphic Testing

Metamorphic tests SHOULD verify expected relationships under controlled transformations.

Examples:

- Reordering unordered mapping keys preserves fingerprints.
- Changing corpus content changes corpus identity.
- Changing intrinsic workload dimensions changes instance identity.
- Changing retrieval top-k changes experiment configuration identity.
- Repeating an experiment preserves configuration identity.
- Adding irrelevant metadata does not alter semantic identity where excluded by contract.
- Equivalent supported serialization preserves semantic configuration identity.

Performance or answer-quality invariants MUST NOT be asserted unless scientifically justified.

## 30.8 Integration Testing

Integration tests SHOULD cover:

- Scenario discovery.
- Scenario loading.
- Dataset validation.
- Scenario instantiation.
- Experiment configuration.
- Strategy execution.
- Evaluation.
- Manifest generation.
- Result persistence.
- Reporting.

## 30.9 End-to-End Testing

End-to-end tests SHOULD execute representative workflows from scenario selection through final reporting.

M1 MUST include a deterministic offline end-to-end test using the actual supported execution flow. Controlled providers may be used to verify software behavior, but MUST NOT be represented as empirical LLM performance. Real-model execution requires explicit configuration and authorization.

## 30.10 Scientific Validity Testing

Scientific validity tests SHOULD verify:

- Equivalent authorized corpus access.
- Equivalent question sets.
- Equivalent answer requirements.
- Correct control-variable handling.
- Ground-truth isolation.
- Explicit context omission.
- Correct metric applicability.
- Correct failure treatment.
- Reproducible configuration identity.
- Correct statistical denominators.
- Correct cost attribution.
- Separation of tuning and evaluation data.

## 30.11 Security Testing

Security tests SHOULD cover:

- Malformed scenario definitions.
- Unsafe serialization attempts.
- Ground-truth access attempts.
- Unauthorized dataset access.
- Secret exposure.
- Prompt injection fixtures.
- Cross-tenant leakage where supported.
- Cache isolation where supported.
- Untrusted artifact execution boundaries.

## 30.12 Fault-Injection Testing

Fault-injection tests SHOULD cover:

- Provider timeout.
- Provider rate limit.
- Provider failure.
- Partial response.
- Retrieval failure.
- Evaluation failure.
- Missing token measurements.
- Invalid provider response.
- Interrupted execution.
- Failed dataset loading.
- Fingerprint mismatch.

## 30.13 Regression Testing

Confirmed defects MUST receive focused regression tests. For supported persistent and public contracts, regression tests SHOULD preserve representative historical:

- Scenario definitions.
- Scenario instances.
- Fingerprints.
- Dataset validation outcomes.
- Compatibility decisions.
- Evaluation outcomes.
- Reporting behavior.

## 30.14 Compatibility Testing

Compatibility tests SHOULD verify:

- Supported historical schema versions.
- Supported historical scenario versions.
- Manifest compatibility.
- Public API compatibility.
- Extension compatibility.
- Migration behavior.

## 30.15 Performance Testing

Performance tests SHOULD investigate:

- Scenario discovery time.
- Registry loading time.
- Scenario validation time.
- Fingerprint generation time.
- Large configuration handling.
- Large experiment-matrix planning.
- Manifest serialization.
- Reporting scalability.

## 30.16 Packaging Testing

Packaging tests MUST verify that required built-in scenario assets are available after installation.

Tests SHOULD cover:

- Wheel installation.
- Source distribution installation.
- CLI discovery.
- Python API discovery.
- Required schema assets.
- Required example configurations.

## 30.17 Documentation Testing

Documentation tests SHOULD verify:

- Valid example configurations.
- Valid CLI examples.
- Valid Python examples.
- Consistent scenario identifiers.
- Accurate catalogue counts.
- Valid internal references.
- No fabricated benchmark results.

## 30.18 Mutation Testing

Mutation testing MAY be used as a targeted diagnostic when it offers a concrete assurance benefit for implemented deterministic behavior, such as validation, canonicalization, fingerprinting, compatibility, metric applicability, cost calculations or ground-truth boundaries.

Mutation testing is not a mandatory development, pull-request, feature-acceptance or release gate. No mutation score target, survivor-review registry, custom mutation orchestration or evidence-management framework is required. Do not launch mutation campaigns automatically or treat unexecuted optional mutation testing as an acceptance failure.

Meaningful behavioral, boundary and invariant tests remain mandatory for critical logic regardless of whether mutation testing is used.

## 30.19 Continuous Integration

Applicable scenario tests MUST be integrated into the project's CI process.

Routine CI MUST NOT require uncontrolled chargeable external model calls. Public CI and clean package installations MUST NOT depend on ignored private agent instructions, Spec-Kit files or local verification artifacts.

External-provider tests SHOULD be separately identified and explicitly enabled.

## 30.20 Coverage

Coverage requirements remain governed by the project constitution: at least 85% global branch-aware coverage of first-party production code at functional feature acceptance. No default per-module percentage gate is imposed.

Critical deterministic scenario components MUST have meaningful behavioral, boundary and invariant tests regardless of their coverage percentage.

Coverage percentages MUST NOT substitute for meaningful assertions or scientific validity tests.

---

# 31. Acceptance Criteria

The following 44 acceptance criteria retain their stable identifiers and scientific meaning. They apply to the corresponding implemented capabilities and approved feature scope. The first milestone is evaluated against AC-M1-01–12 in Product Intent plus applicable scenario criteria. Criteria for future registry, synthetic generation, advanced statistics or other deferred capabilities do not block M1. A deferred capability is not a passed criterion and must not be presented as verified.

## AC-SCN-001 — Catalogue Integrity

The catalogue contains all 126 initial entries.

Each entry has a unique descriptive identifier and documented family classification.

## AC-SCN-002 — Classification

A scenario can reference multiple relevant catalogue entries without requiring duplicate execution implementations.

## AC-SCN-003 — Scenario Reuse

A scenario definition can be instantiated with multiple valid workload configurations.

## AC-SCN-004 — Independent Dimensions

Changing corpus size does not require creating a new scenario definition.

## AC-SCN-005 — Question Independence

Question category, difficulty, and answerability can be represented independently of scenario family.

## AC-SCN-006 — Dataset Suitability

An unsuitable dataset produces an explicit validation outcome.

## AC-SCN-007 — Evidence Requirements

A scenario can declare evidence requirements independently of retrieval configuration.

## AC-SCN-008 — Valid Serialization

A valid scenario definition can be serialized and loaded without semantic information loss.

## AC-SCN-009 — Invalid Serialization

Malformed scenario definitions produce safe and actionable validation errors.

## AC-SCN-010 — Fingerprint Stability

Equivalent supported canonical configurations produce identical fingerprints.

## AC-SCN-011 — Mapping Order

Reordering semantically unordered mapping keys does not change the fingerprint.

## AC-SCN-012 — Corpus Change

Changing corpus content changes the applicable corpus fingerprint.

## AC-SCN-013 — Question Change

Changing question semantics changes the applicable question-set fingerprint.

## AC-SCN-014 — Ground-Truth Change

Changing ground-truth content changes its fingerprint.

## AC-SCN-015 — Instance Change

Changing intrinsic workload dimensions changes the scenario instance fingerprint.

## AC-SCN-016 — Retrieval Configuration Change

Changing retrieval top-k changes the experiment configuration fingerprint without unnecessarily changing the scenario instance fingerprint.

## AC-SCN-017 — Repeated Runs

Repeated executions preserve configuration identity and receive distinct run identities.

## AC-SCN-018 — Full Context Capacity

A Full Context configuration exceeding effective context capacity receives an explicit compatibility or resource status.

## AC-SCN-019 — No Silent Truncation

Omitted corpus content is explicitly identified.

## AC-SCN-020 — Retrieval Metric Applicability

Full Context does not receive fabricated retrieval ranking metrics.

## AC-SCN-021 — Required Metrics

A missing required metric prevents the result from being represented as a complete valid evaluation.

## AC-SCN-022 — Optional Metrics

Omission of an optional metric does not automatically invalidate the result.

## AC-SCN-023 — Missing Values

Unavailable metrics remain distinguishable from measured zero values.

## AC-SCN-024 — Ground-Truth Isolation

Ordinary strategy interfaces cannot access evaluator-only ground truth.

## AC-SCN-025 — Oracle Isolation

Oracle evidence execution is explicitly labeled and isolated.

## AC-SCN-026 — Failure Preservation

A failed provider request remains visible in the experimental record.

## AC-SCN-027 — Invalid Result Preservation

A result violating experimental integrity remains auditable and is excluded from valid comparisons.

## AC-SCN-028 — Configuration Registration

A new compatible data-defined scenario can be registered without modifying unrelated execution logic.

## AC-SCN-029 — Registration Conflicts

Conflicting scenario identities or versions are not silently overwritten.

## AC-SCN-030 — Historical Identity

Historical experiments remain associated with their original scenario versions.

## AC-SCN-031 — Manifest Completeness

An executed benchmark preserves the required scenario, dataset, configuration, evaluation, and execution provenance.

## AC-SCN-032 — Pricing Provenance

Economic results identify the pricing assumptions used.

## AC-SCN-033 — Preparation Cost

Applicable preparation costs are visible in economic analysis.

## AC-SCN-034 — Failure Denominators

Reported success rates and successful-only measurements disclose their denominators.

## AC-SCN-035 — Statistical Traceability

Aggregate results can be traced to individual observations.

## AC-SCN-036 — Scenario Reporting

Results can be filtered and compared by scenario identity.

## AC-SCN-037 — Architecture Neutrality

Scenario definitions do not contain predetermined architecture winners.

## AC-SCN-038 — Configuration-Tuning Disclosure

Experiments using configuration optimization disclose their tuning procedure and evaluation-data relationship.

## AC-SCN-039 — Synthetic Dataset Reproducibility

Generated benchmark artifacts and applicable generation provenance are preserved.

## AC-SCN-040 — Explicit External Activity

Scenario discovery and validation do not implicitly trigger chargeable external operations.

## AC-SCN-041 — Security Validation

Untrusted scenario configuration cannot trigger arbitrary code execution through ordinary loading.

## AC-SCN-042 — Documentation Consistency

Published documentation uses valid scenario identifiers and accurately describes implemented capabilities.

## AC-SCN-043 — Unsupported Capabilities

Unimplemented or unsupported scenario capabilities are explicitly identified.

## AC-SCN-044 — Incremental Evolution

The initial release can support a subset of executable scenarios without requiring changes to the fundamental taxonomy.

---

# 32. Illustrative Machine-Readable Scenario Configuration

The following example demonstrates the intended separation of scenario definition, workload instance, evaluation, strategy configuration, and execution configuration.

It is illustrative.

It does not establish a finalized implementation schema.

```yaml
schema_version: "1.0"

scenario_definition:
  id: multilingual_semantic_retrieval
  version: "1.0.0"

  name: Multilingual Semantic Retrieval

  description: >
    Evaluate semantic information retrieval when questions
    and relevant source documents use different languages.

  classifications:
    primary_family: search_retrieval

    secondary_families:
      - language_linguistic_complexity

    catalogue_entries:
      - multilingual_search
      - semantic_search
      - cross_lingual_language
      - multilingual_corpus

  required_dimensions:
    - corpus.languages
    - queries.language
    - queries.expected_answer_language
    - queries.cross_lingual_ratio

scenario_instance:
  id: multilingual_semantic_001

  definition_reference:
    id: multilingual_semantic_retrieval
    version: "1.0.0"

  dataset:
    id: multilingual_enterprise
    version: "1.0.0"
    split: evaluation
    fingerprint: "<dataset-sha256>"

  question_set:
    id: multilingual_questions
    version: "1.0.0"
    fingerprint: "<question-set-sha256>"

  ground_truth:
    version: "1.0.0"
    fingerprint: "<ground-truth-sha256>"
    access: evaluator_only

  workload:
    corpus:
      document_count: 5000
      approximate_tokens: 1000000

      languages:
        - en
        - de
        - fr
        - pt

      language_distribution:
        en: 0.25
        de: 0.25
        fr: 0.25
        pt: 0.25

      heterogeneity: medium
      duplicate_document_ratio: 0.05
      distractor_document_ratio: 0.60

    queries:
      count: 100
      language: en
      expected_answer_language: en
      cross_lingual_ratio: 0.75

      question_categories:
        - semantic_retrieval
        - direct_factual_retrieval

      answerability_distribution:
        answerable: 0.90
        unanswerable: 0.10

    evidence:
      minimum_supporting_documents: 1
      maximum_supporting_documents: 3
      distribution: mixed
      exact_matching_required: false

evaluation_profile:
  id: multilingual_semantic_evaluation
  version: "1.0.0"

  metrics:
    answer_correctness:
      applicability: required

    evidence_precision:
      applicability: required

    evidence_recall:
      applicability: required

    faithfulness:
      applicability: required

    supplied_context_coverage:
      applicability: required

    retrieval_recall_at_k:
      applicability: conditional
      condition: retrieval_enabled

    latency:
      applicability: required

    token_usage:
      applicability: required

    cost:
      applicability: recommended

experiment:
  comparison_mode: equal_model

  model:
    provider: "<provider>"
    model_id: "<model-id>"
    model_version: "<model-version>"

  strategies:
    - id: full_context

      configuration:
        context_policy: complete_authorized_corpus
        truncation_policy: prohibit

    - id: rag

      configuration:
        retrieval_profile: multilingual_dense_v1

    - id: hybrid

      configuration:
        routing_profile: context_capacity_router_v1
        retrieval_profile: multilingual_dense_v1

  retrieval_profiles:
    multilingual_dense_v1:
      method: dense_vector
      embedding_model: "<embedding-model>"
      chunking_strategy: structure_aware
      chunk_size_tokens: 512
      chunk_overlap_tokens: 64
      similarity: cosine
      candidate_top_k: 20
      final_context_top_k: 10

  execution:
    repetitions: 3
    concurrency: 1
    cache_policy: disabled
    random_seed: 42

  budget:
    maximum_cost:
      amount: 25
      currency: EUR

  pricing:
    configuration_id: "<pricing-configuration>"
    version: "<pricing-version>"

provenance:
  scenario_definition_fingerprint: "<sha256>"
  scenario_instance_fingerprint: "<sha256>"
  experiment_configuration_fingerprint: "<sha256>"
```

In the illustrative evaluation profile, `conditional` represents a rule that resolves to one of the four normative applicability levels.

The final schema MUST NOT introduce conflicting applicability semantics.

The example does not imply that:

- These values are universally appropriate.
- The specified corpus fits every generation model.
- Every strategy is compatible.
- Every retrieval implementation is available.
- Every metric is implemented.
- The budget is sufficient.

Compatibility and resource validation MUST occur before execution.

---

# 33. Future Scenario Extensions

The initial taxonomy is intentionally extensible.

Potential future extensions include:

## 33.1 Advanced Knowledge Representations

- Knowledge graphs.
- Graph-based retrieval.
- Relational databases.
- Event streams.
- Time-series databases.
- Hierarchical knowledge structures.
- Ontologies.
- Scientific data formats.

## 33.2 Advanced Code Workloads

- Large monorepositories.
- Polyglot repositories.
- Build-system reasoning.
- Dependency resolution.
- Configuration graph analysis.
- Repository evolution.
- Automated test generation.
- Verified code transformation.

## 33.3 Advanced Multilingual Workloads

- Low-resource languages.
- Mixed-script documents.
- Transliteration.
- Dialect variation.
- Multilingual terminology alignment.
- Cross-lingual evidence synthesis.

## 33.4 Advanced Multimodal Workloads

- Image-text retrieval.
- Chart interpretation.
- Diagram reasoning.
- Audio transcripts.
- Video-derived knowledge.
- Spatial document understanding.

## 33.5 Advanced Operational Workloads

- Distributed execution.
- Multi-region infrastructure.
- High-volume streaming updates.
- Adaptive routing.
- Multi-provider failover.
- Dynamic resource allocation.
- Large-scale concurrency.

## 33.6 Advanced Security Workloads

- Multi-tenant knowledge isolation.
- Fine-grained authorization.
- Adversarial retrieval.
- Controlled poisoning campaigns.
- Privacy-preserving retrieval.
- Security-sensitive context compression.

## 33.7 Advanced Scientific Methodology

- Automated experiment-design optimization.
- Hierarchical statistical models.
- Adaptive sample-size planning.
- Sequential experiments.
- Cross-benchmark meta-analysis.
- Uncertainty-aware Pareto analysis.
- Multi-objective optimization.

## 33.8 Advanced Economic Analysis

- Long-term infrastructure modeling.
- Hardware amortization.
- Dynamic provider pricing.
- Workload forecasting.
- Quality-constrained routing optimization.
- Total cost of ownership.
- Energy-aware architecture comparisons.

Future extensions MUST preserve architecture neutrality and compatibility with foundational scenario contracts.

---

# 34. Explicit Non-Goals

The following are not mandatory objectives of the initial scenario implementation:

- Implementing all 126 catalogue entries as separate execution engines.
- Supporting every document format natively.
- Supporting every generation provider.
- Supporting every embedding provider.
- Supporting every vector database.
- Implementing production-scale distributed infrastructure.
- Providing a production enterprise authorization platform.
- Providing a general-purpose document management system.
- Providing a complete agent orchestration platform.
- Providing a universal retrieval engine.
- Providing guaranteed deterministic external LLM outputs.
- Providing universal architecture rankings.
- Providing legal or regulatory certification.
- Providing clinical validation.
- Providing security guarantees beyond tested conditions.
- Proving absence of model training-data contamination.
- Automatically optimizing every possible retrieval configuration.
- Executing every possible experimental factor combination.
- Replacing domain-expert evaluation where it is necessary.

Contextra is a benchmarking and experimental analysis framework.

It is not intended to become every system that it benchmarks.

---

# 35. Recommended Development Sequence

## 35.1 Delivery Authority

`roadmap.md` is the authoritative delivery sequence within the approved Product Intent and constitution. This section connects scientific scope to those milestones; it does not create a competing roadmap or authorize work beyond the selected feature.

Develop independently usable functionality. Implement only the contracts needed to execute, evaluate and report the current workload, while preserving applicable scientific invariants. Reuse proven implementations and tests where their contracts are verified. The legacy repository is a reference, not a source of automatic acceptance evidence.

## 35.2 First Functional Comparison (M0+M1)

Combine the minimal installable foundation with one runnable end-to-end benchmark by default. Establish only the data contracts, provider and strategy interfaces, configuration, provenance, evaluation and reporting necessary for the first comparison.

- Validate a small, versioned text fixture and isolate evaluator-only ground truth.
- Execute Full Context and deterministic lexical RAG through a shared sequential runner with equivalent workload and generation conditions.
- Preserve complete authorized context or explicit incompatibility; make retrieval selection traceable and independent of gold annotations.
- Demonstrate the workflow through an offline deterministic provider and provide a minimal opt-in real-model adapter.
- Produce per-question answer and evidence measurements, applicable resource accounting, explicit failure states, run identity and transparent comparative results.
- Demonstrate AC-M1-01–12 using ordinary automated checks and a documented example. Do not confuse simulated outputs with empirical model performance.

The full scenario registry, general synthetic generation, comprehensive metric catalogue, dense retrieval, Hybrid, advanced statistics and operational/security workload suites are not prerequisites. Essential scientific validity, security and reproducibility remain mandatory from M1.

## 35.3 Progressive Scientific Capability Expansion

| Milestone | Scientific and workload emphasis |
|---|---|
| M2 | Provider and dense retrieval extensions; semantic retrieval and comparable lexical baseline. |
| M3 | Hybrid knowledge delivery with explicit routing/context mechanisms and comparable conditions. |
| M4 | Expanded evaluation and economics; applicable metrics, evidence, preparation and query costs. |
| M5 | Reporting and usability; portable, interpretable outputs with provenance (documented in `docs/schemas-and-metrics.md`, `docs/security-privacy-and-exports.md`, `docs/cli-reference.md`, and `docs/python-api.md`). |
| M6 | Reusable scenario definitions and instances, classification, discovery, dataset suitability, controlled generation and representative reference suites. |
| M7 | Multilingual and cross-lingual workloads (REF-004). |
| M8 | Code workloads (REF-007), with revision, path and evidence provenance. |
| M9 | Retrieval configuration experiments, controlled treatments and tuning/evaluation separation. |
| M10 | Repeated observations, paired comparisons, uncertainty, effect sizes, break-even and Pareto analysis where justified. |
| M11 | Operational workloads (REF-013–015), updates, caching, concurrency, throughput, resource limits and failure recovery. |
| M12 | Security and trust workloads, including adversarial evidence, abstention, authorization and leakage within supported boundaries (`contextra.trust` bounded offline `K01`–`K08` `partial`, `trust-ref-v1`). |
| M13 | Expanded representative catalogue coverage, including REF-010 and REF-012, and stable release maturity. |

The detailed milestone scope, dependencies and acceptance criteria remain in `roadmap.md` and `intent.md`. Capabilities may be divided into smaller bounded features with maintainer approval. No milestone implies complete coverage of every entry in a family. Maintain explicit status and limitations for all supported workloads.

## 35.4 Delivery and Verification Boundary

At each feature, deliver a demonstrable behavior, meaningful tests and applicable scientific evidence. Use the approved feature acceptance criteria and constitutional gates. Preserve historical evidence, but do not inherit legacy tasks or verification infrastructure. Do not create placeholder scenario implementations or a bespoke verification platform. Do not generate future feature specifications merely because the full catalogue exists.

---

# 36. Spec-Kit Integration Requirements

## 36.1 Governing Documents

Implementation agents MUST review applicable governing documents before introducing scenario-related features.

At minimum:

- `.specify/memory/constitution.md`
- `intent.md` (repository root)
- `specs/benchmark-scenarios.md` (applicable sections and entries).
- `roadmap.md`.
- `AGENTS.md` (local operational instructions).
- Existing relevant feature specifications.
- Existing architecture decisions.
- Existing public contracts.
- Existing implementation and tests.

## 36.2 Feature Specification Requirements

A scenario-related feature specification MUST be bounded to an independently useful capability. It SHOULD identify:

- Applicable functional requirements.
- Applicable acceptance criteria.
- Existing capabilities.
- Required changes.
- Compatibility requirements.
- Scientific integrity requirements.
- Security requirements.
- Testing requirements.
- Explicit non-goals.

## 36.3 Implementation Planning

Implementation plans MUST distinguish:

- Existing functionality.
- Functionality requiring extension.
- New functionality.
- Deprecated functionality.
- Required migrations.
- Deferred capabilities.

## 36.4 Requirements Traceability

Implementation tasks SHOULD reference relevant requirement identifiers.

Examples:

- `SCN-FR-008`
- `SCN-FR-012`
- `SCN-FR-022`
- `AC-SCN-010`
- `AC-SCN-024`

## 36.5 No Unnecessary Reimplementation

Implementation agents MUST NOT recreate existing functionality solely because it appears in this specification.

Existing implementations SHOULD be evaluated for compliance and extended where necessary. Reuse legacy algorithms or tests only after checking their applicability; legacy specifications and verification evidence are not automatically valid for the clean implementation.

## 36.6 No Premature Catalogue Expansion

Implementation agents MUST NOT create empty classes, placeholder modules, or nonfunctional execution engines merely to represent every catalogue entry.

Catalogue completeness and execution capability are separate concerns.

## 36.7 Capability Documentation

Documentation MUST distinguish:

- Catalogue-defined scenarios.
- Configurable scenarios.
- Executable scenarios.
- Partially supported scenarios.
- Unsupported scenarios.
- Experimental scenarios.

## 36.8 Definition of Done

A scenario-related feature is complete only when applicable requirements are satisfied through:

- Working implementation.
- Appropriate validation.
- Automated tests.
- Scientific integrity checks.
- Security checks.
- Documentation.
- Traceable acceptance criteria.
- Compatibility verification.
- Successful applicable CI checks.

Acceptance follows the new constitution's standard quality gates and the approved feature scope. Mutation testing is optional. Do not require a separate acceptance process for the entire scenario catalogue. The first feature must meet AC-M1-01–12; record actual external-run availability and limitations. Implementation, observed verification and maintainer acceptance remain distinct.

---

# 37. Guiding Design Principle

Contextra must not merely answer:

> Is RAG better than Full Context?

Nor should it merely answer:

> Is Full Context better than RAG?

Instead, Contextra must enable users to investigate:

> Under which combinations of workload characteristics, corpus structures, information needs, languages, evidence requirements, model capabilities, retrieval configurations, operational conditions, resource constraints, and economic assumptions does each knowledge-delivery architecture provide the most appropriate measurable trade-off?

The benchmark framework must preserve the distinction between:

- The workload being evaluated.
- The information available.
- The architecture delivering that information.
- The retrieval implementation selecting information.
- The model processing information.
- The evaluator measuring outcomes.
- The operational environment.
- The economic conditions.
- The scientific conclusions supported by the observations.

The taxonomy must remain extensible.

The experiments must remain reproducible.

The comparisons must remain fair.

The results must remain auditable.

The implementation must remain architecture-neutral.

The conclusions must remain proportional to the evidence.

Contextra exists to measure, compare, and understand knowledge-delivery architectures.

It does not exist to prove that a predetermined architecture is superior.

---

## Revision Note — Proposed v2.1.0

This proposed revision reconciles the retained v2.0.0 scientific specification with the clean implementation's Product Intent, proposed constitution v1.0.0, AGENTS.md and roadmap. Sections 1–2, 20, 29–31 and 35–36 clarify capability applicability, M1 delivery, standard verification and feature sequencing. The former nine-phase foundation-first sequence is replaced by a reference to roadmap milestones M0–M13. Mutation testing is expressly optional; coverage follows the new constitution. The full taxonomy, reference identities, scientific methodology and all SCN-FR and AC-SCN identifiers are retained. No implementation or empirical coverage is asserted. Maintainer approval is required before adoption; the legacy specification and its historical evidence remain unchanged.

**End of specification.**
