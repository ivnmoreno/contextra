<p align="center">
  <img src="https://raw.githubusercontent.com/ivnmoreno/contextra/main/assets/banner.svg" alt="Contextra — Measure. Compare. Understand." width="100%" />
</p>

<h1 align="center">Contextra</h1>

<p align="center">
  <strong>Measure. Compare. Understand.</strong>
</p>

<p align="center">
  An open-source benchmarking engine for the controlled, reproducible,
  and scientifically rigorous comparison of
  <strong>Full Context</strong>,
  <strong>Retrieval-Augmented Generation (RAG)</strong>,
  and <strong>Hybrid knowledge-delivery architectures</strong>.
</p>

<p align="center">
  <a href="https://github.com/ivnmoreno/contextra/actions/workflows/ci.yml">
    <img src="https://github.com/ivnmoreno/contextra/actions/workflows/ci.yml/badge.svg" alt="Continuous Integration" />
  </a>
  <a href="https://www.python.org/downloads/">
    <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+" />
  </a>
  <a href="https://github.com/ivnmoreno/contextra/blob/main/LICENSE">
    <img src="https://img.shields.io/badge/License-Apache%202.0-2EA44F?logo=apache&logoColor=white" alt="Apache 2.0 License" />
  </a>
  <a href="https://github.com/ivnmoreno/contextra/blob/main/pyproject.toml">
    <img src="https://img.shields.io/badge/Version-0.2.0-2563EB" alt="Version 0.2.0" />
  </a>
  <a href="https://github.com/ivnmoreno/contextra/blob/main/pyproject.toml">
    <img src="https://img.shields.io/badge/Runtime%20Dependencies-0-0D9488" alt="Zero Python Runtime Dependencies" />
  </a>
</p>

<p align="center">
  <a href="https://docs.astral.sh/ruff/">
    <img src="https://img.shields.io/badge/Code%20Quality-Ruff-D7FF64?logo=ruff&logoColor=black" alt="Ruff" />
  </a>
  <a href="https://mypy-lang.org/">
    <img src="https://img.shields.io/badge/Type%20Checking-Strict%20mypy-2A6DB2" alt="Strict mypy" />
  </a>
  <a href="https://github.com/ivnmoreno/contextra/blob/main/CONTRIBUTING.md">
    <img src="https://img.shields.io/badge/Coverage%20Gate-%E2%89%A585%25-0D9488" alt="Minimum 85% Branch-Aware Coverage" />
  </a>
  <a href="https://docs.pytest.org/">
    <img src="https://img.shields.io/badge/Testing-pytest-0A9EDC?logo=pytest&logoColor=white" alt="pytest" />
  </a>
  <a href="https://hypothesis.readthedocs.io/">
    <img src="https://img.shields.io/badge/Property%20Testing-Hypothesis-6D28D9" alt="Hypothesis" />
  </a>
</p>

<p align="center">
  <a href="https://github.com/ivnmoreno/contextra/blob/main/SECURITY.md">
    <img src="https://img.shields.io/badge/Security-Policy-007EC6?logo=github&logoColor=white" alt="Security Policy" />
  </a>
  <a href="https://github.com/ivnmoreno/contextra/blob/main/CODE_OF_CONDUCT.md">
    <img src="https://img.shields.io/badge/Contributor%20Covenant-2.1-5E5CE6" alt="Contributor Covenant 2.1" />
  </a>
  <a href="https://github.com/ivnmoreno/contextra/blob/main/CONTRIBUTING.md">
    <img src="https://img.shields.io/badge/Contributions-Welcome-2EA44F" alt="Contributions Welcome" />
  </a>
  <a href="https://github.com/ivnmoreno/contextra/blob/main/roadmap.md">
    <img src="https://img.shields.io/badge/Development-Active-F59E0B" alt="Active Development" />
  </a>
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#benchmark-strategies">Strategies</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="https://github.com/ivnmoreno/contextra/blob/main/assets/tutorials/tutorial.html">Interactive Tutorial</a> ·
  <a href="https://github.com/ivnmoreno/contextra/blob/main/docs/getting-started.md">Docs</a> ·
  <a href="https://github.com/ivnmoreno/contextra/blob/main/docs/cli-reference.md">CLI</a> ·
  <a href="https://github.com/ivnmoreno/contextra/blob/main/docs/python-api.md">Python API</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#benchmark-methodology">Methodology</a> ·
  <a href="#development-roadmap">Roadmap</a> ·
  <a href="#contributing">Contributing</a>
</p>

---

## Overview

> **Statistical, Operational, Trust & Catalogue Research Preview — v0.2.0 baseline + M12 integrated (PR #22) + M13 Feature 016 (implemented offline).**
> Contextra is early-stage scientific software (`0.2.0`, `Alpha`) with accepted reproducible
> offline workflows through M12 (`contextra analyze`, `contextra operate`, `contextra trust`) and
> implemented offline M13 catalogue & release-readiness work (`contextra catalogue`, `catalogue` suite, `docs/release-readiness.md`, pending independent acceptance).
> Independent human certifications of REF-004 A05, REF-007, and M13 (`REF-006`/`REF-010`/`REF-012`) remain pending.
> Offline fixtures do not establish live model performance or universal superiority.
> General security/privacy certification, live endpoint validation, and stable classifier/version promotion require separate maintainer authorization.

Contextra includes a paired multilingual reference workload for studying corpus,
query and requested answer language across English, French and Brazilian
Portuguese. The offline fixtures demonstrate reproducible execution and analysis.
REF-004 is technically accepted with provisional reference annotations.
Scientific certification requires qualified independent human review of the
exact dataset and reference-profile versions.

### Is RAG always necessary?

Modern large language models support increasingly large context windows.

Entire documents, technical manuals, source-code repositories, research
collections, and organizational knowledge bases can sometimes be delivered
directly to a model without a retrieval pipeline.

At the same time, retrieval-augmented generation can substantially reduce
context size, improve evidence selection, and potentially reduce operational
costs.

Neither approach is universally superior.

The relevant question is not simply:

> Is RAG better than Full Context?

It is:

> Under which conditions does each knowledge-delivery architecture provide
> the best balance of correctness, evidence availability, latency, resource
> consumption, operational cost, and reliability?

**Contextra exists to investigate that question.**

Contextra is an open-source Python library and command-line benchmarking
engine designed to compare knowledge-delivery architectures under controlled
experimental conditions.

Rather than assuming that one architecture is superior, Contextra provides
the infrastructure to measure their actual behavior.

> [!NOTE]
> Contextra is a benchmarking engine, not a general-purpose RAG framework,
> chatbot platform, vector database, or production knowledge-management
> system.

---

## The Problem

Architecture comparisons frequently suffer from inconsistent experimental
conditions:

- Different models are used for different strategies.
- Different prompts influence generation behavior.
- Retrieval configurations change between experiments.
- Context truncation is not disclosed.
- Ground-truth information leaks into retrieval or generation.
- Failed requests disappear from reported statistics.
- Preparation and indexing costs are omitted.
- Token estimates are presented as actual provider usage.
- Small datasets are used to justify broad architectural conclusions.

Contextra addresses these issues by making the experimental methodology
explicit, inspectable, and measurable.

```mermaid
flowchart LR
    A["Controlled workload"] --> B["Same questions"]
    B --> C["Same generation model"]
    C --> D["Same generation settings"]
    D --> E["Different knowledge-delivery strategies"]
    E --> F["Shared evaluation methodology"]
    F --> G["Inspectable comparative results"]

    classDef input fill:#1D4ED8,color:#FFFFFF,stroke:#60A5FA
    classDef process fill:#1E293B,color:#F1F5F9,stroke:#64748B
    classDef output fill:#0F766E,color:#FFFFFF,stroke:#2DD4BF

    class A input
    class B,C,D,E,F process
    class G output
```

---

## Benchmark Strategies

Contextra is designed around multiple knowledge-delivery architectures.

Each architecture determines **how authorized corpus information reaches
the same generation model**.

```mermaid
flowchart TB
    CORPUS["Authorized Corpus"]

    CORPUS --> FC["Full Context"]
    CORPUS --> BM["Lexical RAG"]
    CORPUS --> DR["Dense RAG"]
    CORPUS --> HY["Hybrid Delivery"]

    FC --> ALL["Entire Corpus"]
    BM --> LEX["BM25 Passage Ranking"]
    DR --> VEC["Embedding Similarity"]
    HY --> CAP["Capacity Routing"]
    CAP -->|Within routing cap| ALL
    CAP -->|Above routing cap| LEX

    ALL --> LLM["Shared Generation Model"]
    LEX --> LLM
    VEC --> LLM

    LLM --> EVAL["Shared Evaluation"]
    EVAL --> RESULTS["Comparative Results"]

    classDef corpus fill:#1D4ED8,color:#FFFFFF,stroke:#60A5FA
    classDef implemented fill:#0F766E,color:#FFFFFF,stroke:#2DD4BF
    classDef shared fill:#172554,color:#FFFFFF,stroke:#60A5FA
    classDef result fill:#312E81,color:#FFFFFF,stroke:#818CF8

    class CORPUS corpus
    class FC,BM,DR,HY,ALL,LEX,VEC,CAP implemented
    class LLM,EVAL shared
    class RESULTS result
```

| Strategy | Knowledge delivery | Retrieval mechanism | Status |
|:---|:---|:---|:---|
| **Full Context** | Entire authorized corpus | None | Implemented |
| **Lexical RAG** | Selected passages | BM25 lexical ranking | Implemented |
| **Dense RAG** | Selected passages | Exact cosine similarity over embeddings | Implemented |
| **Hybrid Delivery** | Entire corpus or selected passages, chosen before generation | BM25 on the lexical route | Implemented, opt-in |

### Full Context

The complete authorized corpus is rendered and delivered to the generation
model in deterministic corpus order.

No retrieval selection, summarization, or silent truncation is performed.

If the complete request exceeds the configured context budget, the
observation is recorded as incompatible.

### Lexical RAG

The corpus is segmented into passages, indexed, and searched using a genuine
BM25 ranking algorithm.

The highest-ranked qualifying passages are delivered to the generation
model.

### Dense RAG

Dense RAG supports a deterministic offline embedding fixture, native local Ollama
embeddings, and opt-in direct Perplexity v2 (`/v1/embeddings`) and OpenRouter
(`/api/v1/embeddings`) remote embeddings across `independent` (default) and
`contextual` (whole-document grouped) modes. It ranks all passages by exact
cosine similarity and reuses corpus embeddings within one run. Both RAG
strategies share paragraph-v1 segmentation, passage IDs, rendering and top-k.

### Hybrid Delivery

Enable `hybrid` to estimate whether the entire authorized corpus fits a
configured routing cap for each question. Hybrid uses Full Context when
the estimate including reserved output is within the cap. Above the cap,
it uses the existing lexical BM25 strategy. The result records `hybrid`
as the configured strategy and the selected route separately.

Hybrid uses a single route and makes the decision before generation.
Dense RAG remains available as a standalone comparator.

---

### Cache-Augmented Generation (CAG)

`cag` is an opt-in Full Context treatment that marks the stable corpus prefix
for generation caching. REF-014 provides a static repeated-query workload and a
deterministic simulator. The native Anthropic adapter supports a same-model
unmarked control and has offline contract evidence. See [prompt caching and
the REF-014 demo](https://github.com/ivnmoreno/contextra/blob/main/docs/prompt-caching.md).

## What Contextra Measures

Contextra evaluates more than answer correctness.

| Measurement | Purpose |
|:---|:---|
| **Correct outcome rate** | Measures correct answers and justified abstentions |
| **Answerable accuracy** | Measures correctness on completed answerable questions |
| **Evidence coverage** | Determines whether required source evidence was delivered |
| **Abstention behavior** | Measures explicit insufficient-information responses |
| **Preparation latency** | Measures strategy preparation overhead |
| **Retrieval latency** | Measures evidence selection time |
| **Generation latency** | Measures generation-provider execution time |
| **End-to-end latency** | Measures the complete question-execution path |
| **Input tokens** | Measures or estimates generation input consumption |
| **Output tokens** | Measures or estimates generated output consumption |
| **Estimated cost** | Applies explicitly supplied pricing to applicable usage |
| **Failure categories** | Identifies operational and provider failures |
| **Context incompatibility** | Identifies requests exceeding configured constraints |
| **Retrieval traces** | Records evidence selection and ranking behavior |
| **Result fingerprints** | Identifies deterministic result content |

Dense results separate segmentation and corpus embedding from query
embedding, similarity search and generation. Embedding tokens and costs
are reported separately from generation resources.

---

## Feature Highlights

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>Controlled Experiments</h3>
      <ul>
        <li>Shared generation-provider configuration</li>
        <li>Deterministic question ordering</li>
        <li>Common generation instructions</li>
        <li>Explicit context-budget validation</li>
        <li>Equivalent evaluation methodology</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>Scientific Transparency</h3>
      <ul>
        <li>Ground-truth isolation</li>
        <li>Inspectable retrieval traces</li>
        <li>Span-level evidence coverage</li>
        <li>Explicit failure attribution</li>
        <li>Documented measurement populations</li>
      </ul>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>Engineering Simplicity</h3>
      <ul>
        <li>Zero Python runtime dependencies</li>
        <li>Python 3.11+</li>
        <li>Responsibility-oriented architecture</li>
        <li>Library and CLI interfaces</li>
        <li>Strict static type checking</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>Reproducible Workloads</h3>
      <ul>
        <li>Versioned benchmark datasets</li>
        <li>Immutable configuration models</li>
        <li>Deterministic offline provider</li>
        <li>Content-addressed experiment identity</li>
        <li>Schema-versioned result artifacts</li>
      </ul>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>Provider Interoperability</h3>
      <ul>
        <li>OpenAI-compatible generation endpoints</li>
        <li>Hosted and compatible local services</li>
        <li>Explicit network authorization</li>
        <li>Provider-reported usage where available</li>
        <li>Provider failure classification</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>Inspectable Results</h3>
      <ul>
        <li>Structured JSON artifacts</li>
        <li>Human-readable Markdown reports</li>
        <li>Effective configuration snapshots</li>
        <li>Deterministic content fingerprints</li>
        <li>Explicit measurement limitations</li>
      </ul>
    </td>
  </tr>
</table>

---

## Quick Start

To install this release from PyPI after publication:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install contextra==0.2.0
contextra --help
contextra validate-dataset --builtin reference-v1
contextra suite show retrieval
```

The repository-based walkthrough below provides the accompanying example files.

Run the paired REF-004 reference suite offline.

```bash
contextra suite run multilingual --evaluate --output-dir multilingual-run
```

The suite schedules 168 observations across Full Context, Lexical RAG and Dense
RAG. Find the paired report in `multilingual-run/language/`. The extractive and
hash fixtures use lexical overlap, and the companion records requested answer
language and annotated evidence relations. Output-language adherence is
unmeasured. See the [REF-004 walkthrough](https://github.com/ivnmoreno/contextra/blob/main/docs/getting-started.md#multilingual-ref-004)
for source verification and export.

For REF-007 code-repository comparisons (`192` scheduled offline observations across
Python and TypeScript snapshots without executing fixture source code):

```bash
contextra suite run code --evaluate --output-dir code-run
```

See the [REF-007 walkthrough](https://github.com/ivnmoreno/contextra/blob/main/docs/getting-started.md#code-workloads-ref-007)
and [examples/code_offline_demo.py](https://github.com/ivnmoreno/contextra/blob/main/examples/code_offline_demo.py) for source-verified
`contextra.code-report/1` derivation and limitations.


### Requirements

- Python 3.11 or later.
- Git, when installing from the repository.
- No external model service for offline experiments.
- No API credentials for the offline demonstration.
- No third-party Python runtime dependencies.

### 1. Clone the repository

```bash
git clone https://github.com/ivnmoreno/contextra.git

cd contextra
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv

source .venv/bin/activate
```

### 3. Install Contextra

For ordinary usage:

```bash
python -m pip install .
```

For development:

```bash
python -m pip install -e '.[dev]'
```

> [!NOTE]
> Installation may download build or development dependencies.
> Once installed, the offline demonstration requires neither network
> access nor external credentials.

### 4. Validate the reference dataset

```bash
contextra validate-dataset --builtin reference-v1
```

### 5. Execute an offline benchmark

```bash
contextra run examples/offline-demo/config.toml --output-dir out
```

For the offline Full Context, BM25 and Dense RAG comparison:

```bash
contextra validate-dataset --builtin semantic-v1
contextra run examples/dense-offline/config.toml --output-dir out
```

For an offline comparison that exercises both Hybrid routes alongside
Full Context and lexical RAG:

```bash
contextra run examples/hybrid-offline/config.toml --output-dir out
```

### 6. Inspect the results

Each persisted execution creates a uniquely reserved result directory.

```text
out/
└── <run-directory>/
    ├── result.json
    └── report.md
```

Portable M5 export bundles (`contextra export` / `write_export_bundle`) publish an
exact, verified 5-file directory:

```text
bundle/
├── manifest.json   # contextra.export_bundle/1 inventory & digests
├── report.json     # contextra.reporting_projection/1 or contextra.comparison/1
├── report.csv      # Formula-safe typed CSV
├── report.md       # Context-escaped Markdown summary
└── report.html     # Static offline CSP HTML5 report with SVG & semantic tables
```

See [docs/schemas-and-metrics.md](https://github.com/ivnmoreno/contextra/blob/main/docs/schemas-and-metrics.md) and
[docs/security-privacy-and-exports.md](https://github.com/ivnmoreno/contextra/blob/main/docs/security-privacy-and-exports.md)
for evidence tiers (`recorded_inspection` vs `verified_join`), comparison
compatibility rules, default export aliasing and heuristic canary filtering (not
comprehensive DLP or anonymization), and bundle verification
scope (`manifest_consistency_only_not_source_authenticity`).

To render a report from a saved result:

```bash
contextra report out/<run-directory>/result.json
```

Replace `<run-directory>` with the directory reported by the previous
command.

### 7. Run the Python API demonstration

```bash
python examples/offline_demo.py
python examples/dense_offline_demo.py
python examples/hybrid_offline_demo.py
python examples/economics_offline_demo.py
python examples/reporting_offline_demo.py
python examples/scenario_framework_offline_demo.py
```

### 8. Inspect, compare, export and verify portable bundles (M5)

Inspect any saved result at `"recorded_inspection"` tier without external files, or bind it to its exact dataset, `eval-v2` profile/evaluation, and `pricing` for `"verified_join"` reporting and cross-run comparison:

```bash
work=$(mktemp -d)
contextra run examples/evaluation-demo/config.toml --output-dir "$work/runs"
set -- "$work"/runs/*/result.json
contextra evaluate "$1" --evaluator eval-v2 \
  --reference-profile examples/evaluation-demo/profile.json \
  --dataset examples/evaluation-demo/dataset --output-dir "$work/eval-v2"

contextra inspect "$1" --format summary
contextra export "$1" \
  --dataset examples/evaluation-demo/dataset \
  --evaluator eval-v2 \
  --reference-profile examples/evaluation-demo/profile.json \
  --evaluation "$work/eval-v2/evaluation.json" \
  --pricing examples/economics-demo/pricing.json \
  --output-dir "$work/proj-bundle"

contextra compare \
  "$work/proj-bundle/report.json" \
  "$work/proj-bundle/report.json" \
  --from-projections \
  --strategy-pair full_context:lexical_rag \
  --output-dir "$work/cmp-bundle"

contextra verify "$work/proj-bundle"
contextra verify "$work/cmp-bundle" --format json
```

See the full user guide suite in [docs/getting-started.md](https://github.com/ivnmoreno/contextra/blob/main/docs/getting-started.md), [docs/cli-reference.md](https://github.com/ivnmoreno/contextra/blob/main/docs/cli-reference.md), [docs/python-api.md](https://github.com/ivnmoreno/contextra/blob/main/docs/python-api.md), [docs/schemas-and-metrics.md](https://github.com/ivnmoreno/contextra/blob/main/docs/schemas-and-metrics.md), [docs/security-privacy-and-exports.md](https://github.com/ivnmoreno/contextra/blob/main/docs/security-privacy-and-exports.md), and [docs/troubleshooting.md](https://github.com/ivnmoreno/contextra/blob/main/docs/troubleshooting.md).

> [!TIP]
> Start with the offline demonstration. It verifies dataset loading,
> strategy execution, evaluation, resource accounting, and report generation
> without introducing model availability, provider cost, or network
> variability.

---

### Optional offline evaluation of saved runs

The benchmark still writes its original result using `eval-v1`. Run the separately
versioned component evaluator on a saved result with its exact original dataset and
a complete, explicitly authored reference profile. The profile belongs only to
evaluation and does not change benchmark requests or rankings.

From the repository root with Contextra installed:

```bash
work=$(mktemp -d)
contextra run examples/evaluation-demo/config.toml --output-dir "$work/runs"
set -- "$work"/runs/*/result.json
contextra evaluate "$1" --evaluator eval-v2 \
  --reference-profile examples/evaluation-demo/profile.json \
  --dataset examples/evaluation-demo/dataset --output-dir "$work/new-evaluation"

contextra evaluate tests/fixtures/results/m1-offline-v1.json --evaluator eval-v2 \
  --reference-profile examples/evaluation-demo/reference-v1-profile.json \
  --builtin reference-v1 --output-dir "$work/historical-evaluation"
```

The first workflow yields one strict lexical match and one justified abstention per
strategy. Its answerable lexical row returns one gold passage at configured `k=3`,
so recall and reciprocal rank equal 1 and fixed-k precision equals 1/3. The second
workflow replays the pinned v1 result and yields 12/12 Full Context and 11/12 lexical
outcome successes under the authored profile. Schema-1 span annotations supply no
passage relevance. An eligible v2 or v3 source can also be replayed. A result whose
exact dataset is unavailable remains readable through the original `report` command.

Each command writes `evaluation.json` and `evaluation.md` to a new directory.
The JSON binds the original bytes and the profile fingerprint. The Markdown reports
answer outcomes, ranking and delivery separately, with metric denominators and
missingness. Unsaved facts produce no numeric value. Full Context and Hybrid Full
do not produce ranks. The evaluator measures lexical presence, so negation, reversed
roles, contradictory statements and irrelevant mentions can still match. Retrieval
and delivery measure evidence availability. Actual answer attribution is unavailable.

replay runs
offline without provider initialization. The original source and legacy report
remain separate.

### Offline workload economics of saved runs

Derive source-bound retrospective workload economics (`contextra.economics/1`) from a
saved `contextra.result/1`, `/2`, or `/3` file against its exact original dataset, an
explicit `contextra.pricing/1` schedule, and an explicit evaluator choice (`eval-v1` or
`eval-v2`):

```bash
work=$(mktemp -d)
contextra run examples/evaluation-demo/config.toml --output-dir "$work/runs"
set -- "$work"/runs/*/result.json
contextra economics "$1" --pricing examples/economics-demo/pricing.json \
  --dataset examples/evaluation-demo/dataset --evaluator eval-v1 \
  --output-dir "$work/economics-v1"
contextra evaluate "$1" --evaluator eval-v2 \
  --reference-profile examples/evaluation-demo/profile.json \
  --dataset examples/evaluation-demo/dataset \
  --output-dir "$work/evaluation-v2"
contextra economics "$1" --pricing examples/economics-demo/pricing.json \
  --dataset examples/evaluation-demo/dataset --evaluator eval-v2 \
  --reference-profile examples/evaluation-demo/profile.json \
  --evaluation "$work/evaluation-v2/evaluation.json" \
  --output-dir "$work/economics-v2"

contextra evaluate tests/fixtures/results/m1-offline-v1.json --evaluator eval-v2 \
  --reference-profile examples/evaluation-demo/reference-v1-profile.json \
  --builtin reference-v1 \
  --output-dir "$work/evaluation-historical"
contextra economics tests/fixtures/results/m1-offline-v1.json \
  --pricing examples/economics-demo/pricing.json --builtin reference-v1 \
  --evaluator eval-v2 \
  --reference-profile examples/evaluation-demo/reference-v1-profile.json \
  --evaluation "$work/evaluation-historical/evaluation.json" \
  --output-dir "$work/economics-historical"
```

- **CLI options & exit codes**: requires `--pricing PATH`, mutually exclusive `--builtin NAME`
  or `--dataset PATH`, `--evaluator {eval-v1,eval-v2}`, `--output-dir PATH`, and under `eval-v2`
  requires both `--reference-profile PATH` and `--evaluation PATH`. `eval-v1` rejects
  `--reference-profile` and `--evaluation`. Exit codes: `0` when published (including after a
  post-commit reporting/cleanup fault once `economics.json` is atomically linked), `2` on invalid
  arguments/inputs or pre-commit storage errors, `130` on pre-commit cancellation/interruption.
- **Additive Python API**: `PricingModel`, `EconomicsArtifact`, `EconomicsError`, `load_pricing`,
  `derive_economics`, `load_economics`, `write_economics`, and `render_economics_report` (see
  `examples/economics_offline_demo.py`). `load_economics` independently validates artifact shape,
  digest, bounds, and byte-exact equivalence against source recomputation.
- **Historical admission boundaries**: pinned `tests/fixtures/results/m1-offline-v1.json` +
  `reference-v1` is admitted under `eval-v1` and `eval-v2`; pinned
  `tests/fixtures/results/m2-offline-v2.json` remains readable via `load_result`/`render_report`,
  while `economics` rejects it with exit `2` because its original external dataset is absent.
- **Disclosures & exclusions**: `examples/economics-demo/pricing.json` uses a
  `uniform_hypothetical` schedule (synthetic uniform rates across architectures, distinct from
  `provider_model_bound` pricing) assuming non-overlap across fixed and variable categories.
  `attempt_is_local`: attempted requests and offline fixture counts do not establish provider
  billing, empirical model performance, or TCO. Multi-run forecasting, break-even modeling,
  full TCO, and budget optimization remain deferred beyond M4 (`workload-economics-v1` is
  implemented and locally verified offline; maintainer/independent review and public CI pending).

## Benchmark Execution Flow

```mermaid
flowchart TD
    START(["Start Experiment"]) --> CONFIG["Load TOML Configuration"]
    CONFIG --> DATA["Load and Validate Dataset"]
    DATA --> PREFLIGHT["Validate Configuration and Authorization"]

    PREFLIGHT --> VALID{"Valid?"}

    VALID -->|No| STOP["Reject Execution"]
    VALID -->|Yes| OUTPUT["Reserve Output Directory"]

    OUTPUT --> PREP["Prepare Enabled Strategies"]
    PREP --> QUESTION["Select Next Question"]

    QUESTION --> STRATEGY["Select Next Strategy"]
    STRATEGY --> CONTEXT["Construct Delivered Context"]

    CONTEXT --> BUDGET{"Within Context Budget?"}

    BUDGET -->|No| INCOMP["Record Incompatibility"]
    BUDGET -->|Yes| GENERATE["Invoke Generation Provider"]

    GENERATE --> RESPONSE{"Valid Response?"}

    RESPONSE -->|Yes| EVAL["Evaluate Answer and Evidence"]
    RESPONSE -->|No| FAILURE["Record Provider Failure"]

    EVAL --> RECORD["Record Observation and Measurements"]
    FAILURE --> RECORD
    INCOMP --> RECORD

    RECORD --> CONTINUE{"More Observations and Run May Continue?"}

    CONTINUE -->|Yes| QUESTION
    CONTINUE -->|No| AGG["Aggregate Applicable Results"]

    AGG --> JSON["result.json"]
    AGG --> REPORT["report.md"]

    JSON --> END(["Experiment Complete or Partial"])
    REPORT --> END

    classDef start fill:#1D4ED8,color:#FFFFFF,stroke:#60A5FA
    classDef process fill:#1E293B,color:#F8FAFC,stroke:#64748B
    classDef decision fill:#854D0E,color:#FFFFFF,stroke:#FACC15
    classDef failure fill:#7F1D1D,color:#FFFFFF,stroke:#F87171
    classDef success fill:#0F766E,color:#FFFFFF,stroke:#2DD4BF

    class START start
    class CONFIG,DATA,PREFLIGHT,OUTPUT,PREP,QUESTION,STRATEGY,CONTEXT,GENERATE,EVAL,RECORD,AGG process
    class VALID,BUDGET,RESPONSE,CONTINUE decision
    class STOP,INCOMP,FAILURE failure
    class JSON,REPORT,END success
```

This diagram represents the principal persisted execution flow. The actual
runner also handles interruption, fatal authorization failures, explicit
storage errors, and in-memory API execution.

---

## Python API

Contextra can be used as a Python library without invoking the CLI.

```python
from pathlib import Path

import contextra

config = contextra.load_config("examples/offline-demo/config.toml")

result = contextra.run_experiment(
    config,
    output_dir=Path("out"),
)

print(contextra.render_report(result))
```

### In-memory execution

Experiments can also be executed without immediately persisting their results.

```python
import contextra

config = contextra.load_config("examples/offline-demo/config.toml")

result = contextra.run_experiment(
    config,
    output_dir=None,
)

print(contextra.render_report(result))
```

Persisted execution reserves its output location before strategy preparation
or provider calls.

An explicit storage failure is represented by `OutputError`, which retains
the available in-memory result and relevant reserved or partial paths.

An already-computed in-memory result can optionally be saved using
`write_result`.

For M4 evaluation/economics and M5 projection, compatibility-aware comparison,
safe CSV/Markdown/HTML rendering, and atomic 5-file bundle publication/verification
(`project_run`, `load_projection`, `compare_runs`, `load_comparison`,
`write_export_bundle`, `verify_bundle`), see [docs/python-api.md](https://github.com/ivnmoreno/contextra/blob/main/docs/python-api.md).

---

## Command-Line Interface

Contextra intentionally maintains a small command surface.

| Command | Purpose |
|:---|:---|
| `contextra validate-dataset` | Validate dataset structure and integrity |
| `contextra run` | Execute a configured benchmark, optionally overriding the dataset with `--builtin NAME` |
| `contextra report` | Render a report from an existing result |
| `contextra evaluate` | Evaluate an existing saved result offline under `eval-v2` |
| `contextra economics` | Derive workload economics (`contextra.economics/1`) from a saved run |
| `contextra inspect` | Project and inspect a run (`recorded_inspection` or `verified_join`) offline |
| `contextra compare` | Compare 2–16 runs or projections with metric-level compatibility checks |
| `contextra export` | Atomically write an exact 5-file portable bundle offline |
| `contextra verify` | Offline verification of portable bundle inventory, SHA-256 digests, and schemas |
| `contextra scenarios` | List, inspect, validate, and generate reusable scenario workloads |
| `contextra suite` | List and run offline `smoke`, `core`, `cache`, `multilingual`, `code`, `retrieval`, and `catalogue` suites |
| `contextra catalogue` | Derive, publish, or source-verify `contextra.catalogue-report/1` (`catalogue-exact-v1`) |
| `contextra analyze` | Derive or source-verify declarative statistical analyses (`contextra.analysis-plan/1`) |
| `contextra operate` | Execute, inspect, or source-verify bounded operational studies (`contextra.operational-plan/1`) |
| `contextra trust` | Execute, inspect, or source-verify bounded offline security & trust studies (`contextra.trust-plan/1`) |

General help:

```bash
contextra --help
```

Command-specific help:

```bash
contextra validate-dataset --help

contextra run --help

contextra report --help

contextra inspect --help

contextra compare --help

contextra export --help

contextra verify --help

contextra scenarios --help

contextra suite --help
```

See [docs/cli-reference.md](https://github.com/ivnmoreno/contextra/blob/main/docs/cli-reference.md) for all flags and exit codes (`0`, `1`, `2`, `3`, `130`).

---

## Experiment Configuration

Experiments are defined using validated TOML configuration files.

The following configuration represents the existing offline reference
experiment.

```toml
schema_version = 1

[dataset]
builtin = "reference-v1"

[strategies]
enabled = [
    "full_context",
    "lexical_rag",
]

[rag]
top_k = 3

[generation]
temperature = 0.0
max_output_tokens = 256
seed = 7

[budget]
context_window_tokens = 8192

[provider]
kind = "offline"

[output]
retain_delivered_context = false
```

The configuration specifies:

| Configuration section | Responsibility |
|:---|:---|
| `dataset` | Benchmark workload selection |
| `strategies` | Enabled knowledge-delivery strategies |
| `rag` | Retrieval configuration |
| `prompt` | Shared generation instructions |
| `generation` | Generation parameters |
| `budget` | Context-window constraints |
| `hybrid` | Optional routing cap for `hybrid` |
| `provider` | Generation-provider configuration |
| `embedding` | Required with `dense_rag`. Select `offline`, `ollama`, `perplexity`, or `openrouter`; set `mode` (`independent` or `contextual`), prefixes/roles, batch size, dimensions, and limits. |
| `embedding_pricing` | Optional pricing ID, currency and `embedding_per_million_tokens` for embedding input |
| `pricing` | Optional supplied generation pricing |
| `output` | Result retention behavior |

Effective configuration defaults are validated and recorded in an immutable
snapshot.

Unknown fields, malformed inputs, invalid numerical settings, and
unsupported configuration values are rejected.

The default remains Full Context and BM25 on the configured dataset.
To enable Dense RAG, include `dense_rag` in `strategies.enabled` and use
an explicit `embedding` table. See the
[offline](https://github.com/ivnmoreno/contextra/blob/main/examples/dense-offline/config.toml),
[Ollama](https://github.com/ivnmoreno/contextra/blob/main/examples/dense-ollama/config.toml),
[Perplexity contextual](https://github.com/ivnmoreno/contextra/blob/main/examples/remote-perplexity-contextual/config.toml), and
[OpenRouter](https://github.com/ivnmoreno/contextra/blob/main/examples/remote-openrouter/config.toml) configurations. The Python API
can independently inject an embedding provider through `embedding_provider=`;
its identity must match the effective configuration, and custom providers
require explicit injection authorization.

To enable Hybrid, include `hybrid` in `strategies.enabled`. Set
`hybrid.full_context_max_tokens` to a positive integer up to the hard context
window. The cap defaults to the window. The example uses a cap of 1,630
tokens and a window of 2,048 tokens, with 256 tokens reserved for output.

---

## Architecture

Contextra follows a modular, responsibility-oriented architecture.

The design deliberately avoids speculative abstraction layers, mandatory
external infrastructure, and unnecessary framework dependencies.

```mermaid
flowchart TB
    subgraph INTERFACE["Interface Layer"]
        CLI["CLI"]
        API["Python API"]
    end

    subgraph INPUT["Input and Validation"]
        CONFIG["Configuration"]
        DATASET["Dataset Loader"]
    end

    subgraph CORE["Benchmark Execution"]
        RUNNER["Shared Experiment Runner"]

        subgraph STRATEGIES["Knowledge-Delivery Strategies"]
            FULL["Full Context"]
            LEX["Lexical RAG"]
            DENSE["Dense RAG — M2"]
        end

        RETRIEVAL["Passage Segmentation and BM25"]
        EMBED["Embedding Provider — M2"]
        VECTOR["Exact Vector Index — M2"]
    end

    subgraph GENERATION["Generation Layer"]
        CONTRACT["Generation Provider Contract"]
        OFFLINE["Deterministic Offline Provider"]
        HTTP["OpenAI-Compatible Adapter"]
    end

    subgraph ASSESSMENT["Measurement and Evaluation"]
        EVAL["Answer and Evidence Evaluation"]
        ACCOUNT["Resource Accounting"]
    end

    subgraph OUTPUT["Result Layer"]
        RESULT["Structured Result Model"]
        JSON["JSON Artifact"]
        MARKDOWN["Markdown Report"]
    end

    CLI --> RUNNER
    API --> RUNNER
    CONFIG --> RUNNER
    DATASET --> RUNNER

    RUNNER --> FULL
    RUNNER --> LEX
    RUNNER -.-> DENSE

    LEX --> RETRIEVAL
    DENSE -.-> EMBED
    DENSE -.-> VECTOR

    FULL --> CONTRACT
    LEX --> CONTRACT
    DENSE -.-> CONTRACT

    CONTRACT --> OFFLINE
    CONTRACT --> HTTP

    OFFLINE --> EVAL
    HTTP --> EVAL
    RUNNER --> ACCOUNT

    EVAL --> RESULT
    ACCOUNT --> RESULT

    RESULT --> JSON
    RESULT --> MARKDOWN

    classDef existing fill:#1E293B,color:#F8FAFC,stroke:#64748B
    classDef new fill:#334155,color:#E2E8F0,stroke:#94A3B8,stroke-dasharray:5 5
    classDef central fill:#1D4ED8,color:#FFFFFF,stroke:#60A5FA
    classDef output fill:#0F766E,color:#FFFFFF,stroke:#2DD4BF

    class CLI,API,CONFIG,DATASET,FULL,LEX,RETRIEVAL,CONTRACT,OFFLINE,HTTP,EVAL,ACCOUNT existing
    class DENSE,EMBED,VECTOR new
    class RUNNER central
    class RESULT,JSON,MARKDOWN output
```

Dashed components identify the Dense RAG path added in M2.

### Architectural Principles

| Principle | Application |
|:---|:---|
| **Single responsibility** | Modules have clearly defined responsibilities |
| **Dependency minimization** | Standard-library-only Python runtime |
| **Controlled extensibility** | Extend actual provider and strategy contracts |
| **Shared execution** | Strategies use the same benchmark runner |
| **Explicit boundaries** | Separate corpus, provider inputs, and evaluation annotations |
| **Immutable inputs** | Validated dataset and configuration models |
| **Failure transparency** | Failed observations remain inspectable |
| **Incremental evolution** | Existing functionality is preserved as capabilities expand |

---

## Benchmark Methodology

### Experimental Fairness

Contextra attempts to isolate knowledge delivery as the principal
experimental variable.

```mermaid
flowchart TB
    CONSTANT["Controlled Experimental Variables"]

    CONSTANT --> A["Dataset"]
    CONSTANT --> B["Question Set"]
    CONSTANT --> C["Generation Model"]
    CONSTANT --> D["Generation Parameters"]
    CONSTANT --> E["System Instructions"]
    CONSTANT --> F["Evaluation Rules"]

    A --> EXP["Benchmark Experiment"]
    B --> EXP
    C --> EXP
    D --> EXP
    E --> EXP
    F --> EXP

    VARIABLE["Independent Variable"] --> DELIVERY["Knowledge-Delivery Strategy"]
    DELIVERY --> EXP

    EXP --> OBSERVED["Observed Outcomes"]

    OBSERVED --> ACC["Correctness"]
    OBSERVED --> EVID["Evidence Coverage"]
    OBSERVED --> LAT["Latency"]
    OBSERVED --> TOK["Token Usage"]
    OBSERVED --> COST["Estimated Cost"]
    OBSERVED --> FAIL["Failures"]

    classDef control fill:#172554,color:#FFFFFF,stroke:#60A5FA
    classDef variable fill:#854D0E,color:#FFFFFF,stroke:#FACC15
    classDef experiment fill:#1E293B,color:#FFFFFF,stroke:#64748B
    classDef measurement fill:#0F766E,color:#FFFFFF,stroke:#2DD4BF

    class CONSTANT,A,B,C,D,E,F control
    class VARIABLE,DELIVERY variable
    class EXP experiment
    class OBSERVED,ACC,EVID,LAT,TOK,COST,FAIL measurement
```

### Controlled Variables

The following remain equivalent across compared strategies:

- Authorized corpus.
- Benchmark questions and execution order.
- Generation provider and model.
- Generation parameters.
- System instructions.
- Evaluation methodology.
- Configured context-budget checking.

### Intentional Differences

The following may differ because they characterize the strategies:

- Corpus preparation.
- Retrieval mechanism.
- Evidence selection.
- Context construction.
- Context size.
- Preparation and retrieval resource consumption.
- Ranking and retrieval traces.

Different strategies are not forced to deliver identical context sizes.
Their different context-delivery behavior is part of what is being measured.

---

## Ground-Truth Isolation

Ground-truth isolation is a fundamental Contextra design requirement.

Expected answers, gold evidence, and evaluation annotations must not influence
retrieval ranking or generation-provider inputs.

```mermaid
flowchart LR
    subgraph DATASET["Benchmark Dataset"]
        DOCS["Corpus Documents"]
        QUESTIONS["Benchmark Questions"]
        GOLD["Gold Answers and Evidence"]
    end

    subgraph EXECUTION["Execution Boundary"]
        RETRIEVAL["Knowledge-Delivery Strategy"]
        CONTEXT["Delivered Context"]
        MODEL["Generation Provider"]
    end

    subgraph EVALUATION["Evaluation Boundary"]
        EVALUATOR["Evaluator"]
        METRICS["Evaluation Metrics"]
    end

    DOCS --> RETRIEVAL
    QUESTIONS --> RETRIEVAL
    RETRIEVAL --> CONTEXT

    QUESTIONS --> MODEL
    CONTEXT --> MODEL

    MODEL --> EVALUATOR
    CONTEXT --> EVALUATOR
    GOLD --> EVALUATOR

    EVALUATOR --> METRICS

    classDef workload fill:#1D4ED8,color:#FFFFFF,stroke:#60A5FA
    classDef groundtruth fill:#854D0E,color:#FFFFFF,stroke:#FACC15
    classDef execution fill:#1E293B,color:#FFFFFF,stroke:#64748B
    classDef evaluation fill:#0F766E,color:#FFFFFF,stroke:#2DD4BF

    class DOCS,QUESTIONS workload
    class GOLD groundtruth
    class RETRIEVAL,CONTEXT,MODEL execution
    class EVALUATOR,METRICS evaluation
```

Ground truth enters the evaluation boundary only.

> [!IMPORTANT]
> Evaluator isolation is an experimental integrity safeguard. It does not
> constitute a general-purpose sandbox, complete access-control system,
> or guarantee against all prompt-injection attacks.

---

## Retrieval Methodology

### Full Context

Full Context:

- Preserves authorized corpus ordering.
- Includes complete authorized documents.
- Includes source document identifiers.
- Does not query-select documents.
- Does not summarize documents.
- Does not silently truncate context.

If the rendered request cannot fit within the configured budget, the
observation is marked incompatible without invoking the provider.

### Lexical Retrieval

Lexical RAG uses the existing `paragraph-v1` segmentation contract.

Documents are split on blank lines while preserving source character offsets.
Empty paragraphs are omitted.

The `lexical-v1` normalization method uses:

- Unicode NFKC normalization.
- Case folding.
- Lexical token extraction.
- A fixed stopword list.
- Internal hyphen, underscore, and period handling.

Token extraction uses the following pattern:

```text
\w+(?:[-_.]\w+)*
```

The fixed stopwords are:

```text
a an and are as at be by for from how in is it of on or
that the this to was what when where which who with
```

Ranking uses BM25 with the following parameters:

| Parameter | Value |
|:---|:---|
| `k1` | 1.5 |
| `b` | 0.75 |
| Query term handling | Distinct normalized terms |
| Score ordering | Descending |
| Tie-breaking | Original corpus order, then passage position |
| Score precision for ordering | Nine decimal places |

The inverse document frequency is calculated as:

$$
\mathrm{IDF}(t)=
\ln\left(1+\frac{N-df(t)+0.5}{df(t)+0.5}\right)
$$

The BM25 score is calculated as:

$$
\mathrm{BM25}(q,d)=
\sum_{t\in q}
\mathrm{IDF}(t)
\frac{f(t,d)(k_1+1)}
{f(t,d)+k_1\left(1-b+b\frac{|d|}{\mathrm{avgdl}}\right)}
$$

Only passages with positive qualifying scores are selected, up to the
configured `top_k`.

Empty queries, empty passage collections, zero average document length,
and queries without shared lexical terms are handled explicitly.

An empty retrieval still invokes the generation provider with the same
generation instructions.

### Dense Retrieval — M2

Dense RAG embeds the authorized corpus and each question with the configured
embedding provider.

```mermaid
flowchart LR
    subgraph PREPARATION["Once per Run"]
        CORPUS["Corpus"]
        PASSAGES["Shared Paragraph Segmentation"]
        DOCUMENTS["Document Embeddings"]
        INDEX["In-Memory Vector Index"]

        CORPUS --> PASSAGES
        PASSAGES --> DOCUMENTS
        DOCUMENTS --> INDEX
    end

    subgraph EXECUTION["Per Question"]
        QUERY["Question"]
        QVEC["Query Embedding"]
        RANK["Exact Cosine Ranking"]
        TOPK["Top-k Passages"]
        CONTEXT["Delivered Context"]

        QUERY --> QVEC
        QVEC --> RANK
        RANK --> TOPK
        TOPK --> CONTEXT
    end

    INDEX --> RANK

    classDef preparation fill:#172554,color:#FFFFFF,stroke:#60A5FA
    classDef execution fill:#1E293B,color:#FFFFFF,stroke:#64748B
    classDef index fill:#0F766E,color:#FFFFFF,stroke:#2DD4BF

    class CORPUS,PASSAGES,DOCUMENTS preparation
    class QUERY,QVEC,RANK,TOPK,CONTEXT execution
    class INDEX index
```

Cosine similarity is defined as:

$$
\mathrm{cosine}(q,d)=
\frac{q\cdot d}
{\lVert q\rVert_2\lVert d\rVert_2}
$$

The reference embedding configuration uses:

```text
Provider: Ollama
Model:    nomic-embed-text:latest
```

Results record the requested and resolved model, the vector dimension and
any provider-supplied digest or version. A model name alone does not pin
weights behind the mutable `latest` tag. Literal prefixes default to
`search_document: ` and `search_query: `.

Dense retrieval uses:

- Shared paragraph segmentation.
- Existing passage identifiers and rendering.
- Explicit document and query formatting.
- Exact exhaustive vector search.
- Binary64 cosine scores sorted without rounding. Exact ties follow corpus order.
- Corpus embedding reuse within an experiment.
- Explicit vector validation.
- No silent embedding-input truncation.
- Corpus and query vector fingerprints. Vectors are kept only in memory for the run.

Dense RAG ranks every passage, including zero and negative scores, then
selects up to top-k. BM25 selects only positively scored passages.
Dense search scans the in-memory index for every query.

---

## Context Budget

Contextra validates rendered requests against a configured context budget.

The current estimator uses:

$$
\mathrm{estimate}(text)=
\left\lceil
\frac{\mathrm{UTF8Bytes}(text)}{4}
\right\rceil
$$

A request is considered compatible when:

$$
T_{system}+T_{user}+T_{max-output}
\leq T_{context-window}
$$

This check includes the rendered instructions, identifiers, delimiters,
context, and question.

Hybrid uses the same estimate on the complete request to choose a route.
A total equal to the routing cap selects Full Context. The selected request
then uses the shared hard window. If the selected lexical request exceeds
that window, the observation is incompatible and makes no generation
attempt.

> [!WARNING]
> The current context estimator is a heuristic, not the generation model's
> actual tokenizer. It may overestimate or underestimate token counts
> and does not include every provider-specific framing token.

A provider may therefore reject a request that passed the local estimate.

Contextra records such failures instead of silently reducing the delivered
context and retrying.

---

## Evaluation

### Answer Correctness

The current evaluator uses deterministic normalized answer-variant
containment.

Normalization includes:

- Unicode NFKC.
- Case folding.
- Alphanumeric token extraction.
- Internal punctuation joiners.
- Whitespace normalization.

A reference answer variant must occur on normalized token boundaries.

This method is transparent and reproducible, but it is not a complete
semantic correctness evaluator.

It may:

- Miss valid paraphrases.
- Accept responses containing contradictory additional text.
- Fail to capture complex reasoning quality.

These limitations are intentional disclosures of the current evaluation
methodology.

### Abstention

Contextra recognizes the following explicit sentinel:

```text
INSUFFICIENT_INFORMATION
```

Recognition is case-insensitive after trimming surrounding whitespace.

An exact sentinel is:

- A justified abstention for an unanswerable question.
- An unjustified abstention for an answerable question.

Punctuation, paraphrased refusals, and answers merely containing the
sentinel are not treated as exact abstentions.

### Evidence Coverage

Evidence coverage measures whether the annotated source evidence was
actually present in the delivered context.

$$
\text{EvidenceCoverage}=
\frac{\text{Delivered Gold Evidence Spans}}
{\text{All Required Gold Evidence Spans}}
$$

Evidence is matched within the corresponding source document using
whitespace-normalized spans.

Merely retrieving a document identifier does not earn span-level evidence
credit.

For `semantic-v1`, document coverage divides distinct gold documents
with at least one delivered passage by all distinct gold documents.
Passage coverage divides delivered gold passages by distinct gold passages.
Whole documents supplied by Full Context cover their contained passages.
Each aggregate averages applicable per-observation ratios. Unanswerable and
unattempted observations have no applicable document or passage coverage.
The existing span-quote metric is preserved.

The result reader checks coverage against retained passage IDs, their source
intervals and whole-document references. For interval-only slices without
enough retained passage offsets, it checks what the references can establish.
The matching source dataset is needed to resolve any remaining ambiguity or
to verify that the retained references and gold annotations match the corpus.

### Outcome Classification

| Outcome | Interpretation |
|:---|:---|
| Correct | Expected normalized answer variant identified |
| Incorrect | Expected answer not identified, or substantive answer to an unanswerable question |
| Justified abstention | Exact sentinel returned for an unanswerable question |
| Unjustified abstention | Exact sentinel returned for an answerable question |
| Incompatible | Request exceeds configured compatibility constraints |
| Failed | Execution encountered a provider or operational failure |
| Interrupted | Execution was interrupted |
| Skipped | Observation was not executed following an applicable fatal condition |

Non-completed executions do not receive fabricated answer-correctness scores.

---

## Benchmark Datasets

Contextra uses versioned, inspectable benchmark workloads.

### Built-in datasets

| Dataset | Purpose | Status |
|:---|:---|:---|
| `reference-v1` | Original controlled English-language reference workload | Available |
| `semantic-v1` | Balanced lexical and semantic retrieval workload | Available |
| Seven `ref004-*-v1` conditions | Aligned multilingual workload and reference profiles | Available with provisional annotations |
| Three `ref007-*-v1` snapshots | Python `harbor-routing` (`r1`/`r2`) and TypeScript `orchard-routing` (`r1`) code workloads | Available with provisional `code-profile/1` annotations |

The original `reference-v1` fixture contains:

| Attribute | Value |
|:---|---:|
| Documents | 12 |
| Questions | 12 |
| Answerable questions | 10 |
| Unanswerable questions | 2 |
| Language | English |

The English-language `semantic-v1` fixture contains 20 questions, with four
each for paraphrases, exact identifiers, hard distractors, multi-passage
evidence and unanswerable cases. Each gold span identifies its paragraph-v1
passage. The fixture demonstrates comparison mechanics on one small workload.

### Custom datasets

External datasets use the following structure:

```text
my-dataset/
├── manifest.json
├── documents.jsonl
├── questions.jsonl
└── annotations.jsonl
```

#### Corpus document

```json
{
  "id": "d1",
  "text": "The service port is 7443.",
  "metadata": {
    "category": "operations"
  }
}
```

#### Benchmark question

```json
{
  "id": "q1",
  "text": "What is the service port?"
}
```

#### Evaluation annotation

```json
{
  "question_id": "q1",
  "answerable": true,
  "expected_answers": ["7443"],
  "evidence": [
    {
      "document_id": "d1",
      "quote": "service port is 7443"
    }
  ]
}
```

The formatted records above are shown for readability. Each actual JSONL
record must occupy one nonblank line.

Validate an external dataset using:

```bash
contextra validate-dataset my-dataset/
```

Dataset validation includes unique identifiers, valid references, supported
schema versions, valid evidence quotations, strict JSON parsing, and
directory-boundary protections.

Every question must have exactly one corresponding annotation.

Unanswerable annotations use `answerable: false` with empty answer and
evidence arrays.

---

## Benchmark Scenario Families

The long-term benchmark catalogue covers 111 proposed scenarios organized
into eleven lettered families.

| Family | Domain |
|:---|:---|
| A | Search and retrieval |
| B | Reasoning complexity |
| C | Code and software engineering |
| D | Temporal and evolving information |
| E | Difficult retrieval conditions |
| F | Document and data formats |
| G | Corpus scale |
| H | Domain-specific workloads |
| I | Language and linguistic complexity |
| J | Operational performance |
| K | Security and trustworthiness |

These scenarios describe the intended benchmark coverage, not workloads
that are all currently executable.

See the complete
[Benchmark Scenario Catalogue](https://github.com/ivnmoreno/contextra/blob/main/specs/benchmark-scenarios.md)
for the individual scenario definitions.

---

## Provider Interoperability

Generation providers are independent of knowledge-delivery strategies.

```mermaid
flowchart LR
    ENGINE["Contextra Benchmark Engine"]
    CONTRACT["Generation Provider Contract"]

    ENGINE --> CONTRACT

    CONTRACT --> OFFLINE["Offline Provider"]
    CONTRACT --> COMPAT["OpenAI-Compatible Adapter"]

    COMPAT --> GROQ["Groq"]
    COMPAT --> TOGETHER["Together AI"]
    COMPAT --> OTHER["Other Compatible Endpoints"]

    classDef engine fill:#1D4ED8,color:#FFFFFF,stroke:#60A5FA
    classDef contract fill:#1E293B,color:#FFFFFF,stroke:#64748B
    classDef provider fill:#0F766E,color:#FFFFFF,stroke:#2DD4BF

    class ENGINE engine
    class CONTRACT,COMPAT contract
    class OFFLINE,GROQ,TOGETHER,OTHER provider
```

| Provider or integration | Capability | Status |
|:---|:---|:---|
| Deterministic offline provider | Offline generation simulation | Implemented |
| OpenAI-compatible API | Remote or compatible local generation | Implemented |
| Anthropic Messages | Native text generation with explicit prefix caching and unmarked control | Offline transport verification |
| Groq | OpenAI-compatible generation | Empirically exercised |
| Together AI | OpenAI-compatible generation | Empirically exercised |
| Other compatible endpoints | Generation through the existing adapter | Compatibility-dependent |
| Ollama native embeddings | Local semantic embeddings | Implemented, live validation pending |
| Perplexity v2 embeddings (`independent` / `contextual`) | Direct remote embeddings (`base64_int8`, role contract, whole-document grouping, non-invoice `usage.cost`) | Implemented, offline synthetic verification; live validation pending |
| OpenRouter embeddings (`independent` / gated `contextual`) | Remote `float` embeddings (`provider` routing allowlist; contextual gated to `perplexity/pplx-embed-v2-context-*`) | Implemented, offline synthetic verification; live validation & OpenAPI alignment pending |
| Deterministic offline embedding fixture | Hashed token counts for retrieval tests | Implemented |

Compatibility with an API format does not guarantee that every endpoint
implements all supported fields, usage reporting, or context behavior
identically. See the canonical
[Embedding Capability Matrix](https://github.com/ivnmoreno/contextra/blob/main/docs/python-api.md#embedding-capability-matrix)
for exact supported model IDs, dimensions, encoding and role contracts,
grouped wire shapes, configurable request bounds, official provider documentation
links (checked 2026-12-05), and live-validation limitations (`document_index`
plus contiguous global `index` contextual mapping on OpenRouter remains gated to
`perplexity/pplx-embed-v2-context-*` pending live verification).

### Offline Provider

The offline provider is a deterministic extractive test heuristic.

It is not a large language model and does not demonstrate semantic reasoning
or real-model answer quality.

It supports reproducible software verification without external credentials,
network access, or paid inference.

### Real-Model Execution

The repository includes a configurable real-model experiment:

```text
examples/real-model/config.toml
```

Create a local configuration copy and configure:

- Authorized endpoint.
- Model identifier.
- Named credential environment variable.
- Applicable generation parameters.
- Explicit authorization for external requests.

For Dense RAG, use a local copy of
[examples/dense-ollama/config.toml](https://github.com/ivnmoreno/contextra/blob/main/examples/dense-ollama/config.toml),
[examples/remote-perplexity-contextual/config.toml](https://github.com/ivnmoreno/contextra/blob/main/examples/remote-perplexity-contextual/config.toml),
or [examples/remote-openrouter/config.toml](https://github.com/ivnmoreno/contextra/blob/main/examples/remote-openrouter/config.toml),
or run the credential-free offline paired simulation:

```bash
python examples/contextual_offline_demo.py
```

For local Ollama, start Ollama and pull the reference model:

```bash
ollama pull nomic-embed-text:latest
```

Configure an explicit loopback IP such as `127.0.0.1` or `[::1]` and
authorize embedding and generation independently. Loopback HTTP requires
its own opt-in and HTTPS requires a valid certificate. For Perplexity or
OpenRouter, copy the template, set `PERPLEXITY_API_KEY` or `OPENROUTER_API_KEY`
in the environment, and explicitly enable `authorize_external_requests = true`
only on an authorized local copy. For an initial bounded live smoke test, see
[docs/getting-started.md](https://github.com/ivnmoreno/contextra/blob/main/docs/getting-started.md#minimal-unexecuted-live-remote-embedding-smoke-procedure)
(`--split validation` tiny synthetic workload, `strategies.enabled = ["dense_rag"]`,
`[provider] kind = "offline"` without `[provider.openai_compatible]`, unexecuted
offline). Results record effective formatting, `mode`
(`independent` vs `contextual`), `simulated` / `execution_source` provenance,
and requested vs. resolved metadata. All public templates ship with
authorization disabled (`false`).

> [!CAUTION]
> Real-model and remote-embedding execution transmits authorized corpus passages
> and benchmark questions over TLS to the configured endpoint (`api.perplexity.ai`
> or `openrouter.ai`), may traverse OpenRouter upstream providers unless
> restricted with `[embedding.openrouter.provider]`, and may incur provider
> charges. Contextra omits attribution headers (`HTTP-Referer`, `X-Title`) and
> user/session identifiers, disables redirects and proxy environment handlers,
> and applies bounded metadata checks alongside heuristic, run-scoped canary
> detection (these safeguards are not comprehensive DLP or anonymization);
> review dataset sensitivity and provider terms before executing live requests.

---

## Empirical Baseline

Contextra's completed M1 implementation has been exercised against real
generation models through Groq and Together AI.

These observations provide initial empirical evidence of the benchmark's
functionality and illustrate the trade-offs between Full Context and
lexical retrieval.

They are exploratory results, not general architecture-performance claims.

### Reference Experiment Configuration

| Parameter | Value |
|:---|:---|
| Dataset | `reference-v1` |
| Documents | 12 |
| Questions | 12 |
| Strategies | Full Context and Lexical RAG |
| Lexical top-k | 3 |
| Temperature | 0.0 |
| Maximum output tokens | 256 |
| Configured context budget | 8,192 tokens |

### Together AI

**Model:** `zai-org/GLM-5.3`

All 24 observations completed successfully.

| Measurement | Full Context | Lexical RAG |
|:---|---:|---:|
| Completed observations | 12/12 | 12/12 |
| Correct outcome rate | 100% | 91.67% |
| Answerable accuracy | 100% | 90% |
| Evidence coverage | 100% | 90% |
| Total input tokens | 12,017 | 1,212 |
| Total output tokens | 594 | 519 |
| Mean question latency | 1,154.45 ms | 1,018.74 ms |
| Estimated monetary cost | Unavailable | Unavailable |

### Observed Generation Input Consumption

```mermaid
xychart-beta
    title "Generation Input Tokens — Together AI"
    x-axis ["Full Context", "Lexical RAG"]
    y-axis "Input Tokens" 0 --> 13000
    bar [12017, 1212]
```

Lexical RAG used approximately **89.9% fewer generation input tokens**
in this particular experiment.

However, it also missed required evidence for one answerable question.

The reduction in generation input consumption does not establish total
experiment-cost savings.

### Groq

**Model:** `openai/gpt-oss-120b`

| Measurement | Full Context | Lexical RAG |
|:---|---:|---:|
| Completed observations | 9/12 | 12/12 |
| HTTP 429 failures | 3 | 0 |
| Answerable accuracy | 100% among completed answerable questions | 90% |
| Authentication failures | 0 | 0 |
| Access-denied failures | 0 | 0 |

A total of 21 out of 24 observations completed.

> [!WARNING]
> The Groq strategies have different completion populations.
> Their aggregate correctness and performance measurements must not be
> treated as directly matched comparisons without accounting for the
> missing observations.

### Retrieval Failure Investigation

Both real generation models encountered the same lexical retrieval failure.

**Question:**

> What is the harbor repair interval?

| Strategy | Generated answer | Evidence coverage |
|:---|:---|---:|
| Full Context | `7 days` | 100% |
| Lexical RAG | `INSUFFICIENT_INFORMATION` | 0% |
| Dense RAG | Not yet measured | Not yet measured |

```mermaid
flowchart TB
    QUESTION["Harbor Repair Interval Question"]

    QUESTION --> FULL["Full Context"]
    QUESTION --> RAG["Lexical RAG"]

    FULL --> GOLD["Required Evidence Delivered"]
    RAG --> MISS["Required Evidence Missing"]

    GOLD --> RIGHT["Answer: 7 days"]
    MISS --> ABSTAIN["INSUFFICIENT_INFORMATION"]

    classDef question fill:#1D4ED8,color:#FFFFFF,stroke:#60A5FA
    classDef success fill:#0F766E,color:#FFFFFF,stroke:#2DD4BF
    classDef missing fill:#854D0E,color:#FFFFFF,stroke:#FACC15

    class QUESTION question
    class FULL,GOLD,RIGHT success
    class RAG,MISS,ABSTAIN missing
```

This observation supports the diagnosis of an evidence-retrieval failure,
rather than necessarily a failure of the generation model's reasoning.

Dense RAG provides another controlled comparison. The measurements above
are historical M1 observations, and real-model Dense validation is pending.

> [!IMPORTANT]
> These results come from a small reference workload. They do not establish
> the general superiority of Full Context, BM25, Dense RAG, or any particular
> generation model.
>
> The original experiment records and execution environment are required
> for a complete reproducibility assessment.

---

## Resource Accounting

Contextra distinguishes between different resource measurements.

```mermaid
flowchart LR
    PREP["Strategy Preparation"]
    RETRIEVE["Question Retrieval"]
    GENERATE["Answer Generation"]
    EVALUATE["Evaluation"]

    PREP --> RETRIEVE
    RETRIEVE --> GENERATE
    GENERATE --> EVALUATE

    PREP --> P["Preparation Resources"]
    RETRIEVE --> R["Retrieval Resources"]
    GENERATE --> G["Generation Resources"]

    P --> RESULT["Recorded Measurements"]
    R --> RESULT
    G --> RESULT

    classDef stage fill:#1E293B,color:#FFFFFF,stroke:#64748B
    classDef measure fill:#172554,color:#FFFFFF,stroke:#60A5FA
    classDef result fill:#0F766E,color:#FFFFFF,stroke:#2DD4BF

    class PREP,RETRIEVE,GENERATE,EVALUATE stage
    class P,R,G measure
    class RESULT result
```

Preparation is measured separately from per-question execution.

End-to-end question latency covers context construction through the
parsed response or terminal failure. Evaluation is excluded from this
measurement.

Generation latency measures the generation-provider call, and retrieval
latency measures ranking.

Successful-request summaries and all-attempt resource consumption are
different measurement populations.

Failed requests retain legitimate timing and usage information.
Pending observations do not receive invented measurements.

### Token Accounting

Contextra distinguishes:

- Provider-reported usage.
- Estimated usage.
- Unsent request-size estimates.
- Unavailable usage.

An estimate is never presented as provider-reported consumption.

### Cost Accounting

Optional supplied pricing can be configured:

```toml
[pricing]
pricing_id = "illustrative-v1"
currency = "USD"
input_per_million_tokens = 1.0
output_per_million_tokens = 2.0
```

The generation-cost estimate is calculated as:

$$
C_{generation}=
\frac{T_{input}P_{input}+T_{output}P_{output}}
{1{,}000{,}000}
$$

The prices above are illustrative arithmetic inputs, not an actual
provider tariff.

Missing applicable prices or usage produce unavailable or explicitly
partial estimates rather than invented costs.

Generation cost estimates do not necessarily include:

- Embedding computation.
- Corpus preparation.
- Hardware.
- Electricity.
- Infrastructure.
- Storage.
- Evaluation.
- Provider-specific billing adjustments.

Ollama and remote embedding tokens use provider-reported batch totals when
available (annotated with `"endpoint"` or `"simulated_transport"` source).
Otherwise each submitted formatted input is estimated as
`ceil(UTF-8 bytes / 4)`. Corpus usage is counted once in preparation.
Query totals sum attempted Dense queries. Timing measures segmentation,
corpus embedding, query embedding, similarity search and generation
separately. End-to-end latency includes query execution and excludes run
preparation and evaluation.

Supplied-price embedding cost is applicable input tokens multiplied by the
supplied per-million-token rate and divided by 1,000,000. Unknown price or
usage is explicitly unavailable, known partial totals disclose missing
components, and offline or simulated-transport estimates are marked illustrative.
Direct Perplexity `usage.cost` is persisted separately under
`provider_reported_cost` with `non_invoice = true` and is never merged with
supplied-price generation or modeled costs. Generation cost remains separate.

---

## Results and Reporting

Contextra produces structured and human-readable artifacts.

```text
out/
└── <run-directory>/
    ├── result.json
    └── report.md
```

Portable M5 export bundles (`contextra export` / `write_export_bundle`) publish an
exact, verified 5-file directory:

```text
bundle/
├── manifest.json   # contextra.export_bundle/1 inventory & digests
├── report.json     # contextra.reporting_projection/1 or contextra.comparison/1
├── report.csv      # Formula-safe typed CSV
├── report.md       # Context-escaped Markdown summary
└── report.html     # Static offline CSP HTML5 report with SVG & semantic tables
```

See [docs/schemas-and-metrics.md](https://github.com/ivnmoreno/contextra/blob/main/docs/schemas-and-metrics.md) and
[docs/security-privacy-and-exports.md](https://github.com/ivnmoreno/contextra/blob/main/docs/security-privacy-and-exports.md)
for evidence tiers (`recorded_inspection` vs `verified_join`), comparison
compatibility rules, default export aliasing and heuristic canary filtering (not
comprehensive DLP or anonymization), and bundle verification
scope (`manifest_consistency_only_not_source_authenticity`).

### JSON Result

The structured result contains information such as:

- Result schema version.
- Execution identity.
- Dataset identity and fingerprint.
- Effective experiment configuration.
- Actual provider identity.
- Strategy outcomes.
- Individual question observations.
- Context and retrieval references.
- Generated answers.
- Evaluation results.
- Resource measurements.
- Aggregate metrics.
- Failure classifications.
- Deterministic result fingerprint.

### Markdown Report

The report provides an inspectable summary suitable for:

- Experiment review.
- Strategy comparison.
- Technical documentation.
- Regression investigations.
- Research notes.
- Reproducibility records.

### Schema Compatibility

| Schema | Purpose | Status |
|:---|:---|:---|
| `contextra.result/1` | Original M1 result contract | Readable and reportable |
| `contextra.result/2` | Embedding-aware result contract | Written by runs without Hybrid |
| `contextra.result/3` | Hybrid routing and resource contract | Written by runs with Hybrid |

Historical v1 and v2 results are read and reported without rewriting them.
V2 adds these fields when applicable:

| Section | Meaning |
|:---|:---|
| `dataset.question_ids` | Declared workload order used to validate all question/strategy pairs |
| `embedding` | Provider, requested/resolved model, digest/version, tokenizer, dimension, fixture/simulated/execution-source flags, formatting, `mode`/`role_contract`/`encoding_format`/`batch_unit`, and retrieval settings |
| `embedding_preparation` and `embedding_preparation_timings` | Corpus attempt and completion counts (`batches_*`, `items_*`, and `groups_*` in contextual mode), status, usage, supplied-price cost, non-invoice `provider_reported_cost`, corpus vector fingerprint, and separate segmentation and embedding times |
| Dense observation `embedding`, `timings`, `trace` | Query attempt and completion flags, usage, cost, query fingerprint, query embedding and similarity search times, `embedding_mode`, complete ranked passage IDs/scores and top-k selection |
| `evaluation` | Evaluator-only category and passage links for schema-2 datasets, plus document and passage coverage |
| `aggregates` | Per-strategy failure breakdowns and applicable embedding resource and coverage totals or means |
| `retention.embedding_vectors` | Always false |

Results mark unavailable identity, rankings and measurements with reasons.
The offline embedding fixture records its `lexical-v1` tokenizer. Ollama and
remote tokenizer identity is unavailable unless the response reports it. The
UTF-8 token estimator is recorded separately from tokenizer identity.
Embedding failures identify `corpus_embedding` or `query_embedding` in
`failure_stage`. Generation attempt flags and existing span and generation
measurements retain their M1 meaning.

V3 records the configured strategy, effective route, routing reason,
complete-corpus estimate, selected budget check, and delivered references.
It reports Hybrid preparation once and separates routing, retrieval and
generation measurements. Generation usage covers attempted requests only.
Saved reports can be rendered without the source dataset or model access.

### Measurement Transparency

Aggregates identify their applicable populations, denominators, exclusion
counts, units, and calculation methodology.

Unavailable measurements remain unavailable.

Failed or incompatible observations are not silently converted into
successful observations or fabricated numerical scores.

---

## Reproducibility

Contextra distinguishes between an individual execution and deterministic
experimental content.

```mermaid
flowchart TD
    DATA["Dataset Content"]
    CONFIG["Effective Configuration"]
    PROVIDER["Actual Provider Identity"]
    METHODS["Software and Methodology"]

    DATA --> EXP["Experiment Fingerprint"]
    CONFIG --> EXP
    PROVIDER --> EXP
    METHODS --> EXP

    EXP --> RUN1["Execution A"]
    EXP --> RUN2["Execution B"]

    RUN1 --> ID1["Unique Run Identity"]
    RUN2 --> ID2["Unique Run Identity"]

    RUN1 --> HASH1["Deterministic Result Fingerprint"]
    RUN2 --> HASH2["Deterministic Result Fingerprint"]

    classDef input fill:#172554,color:#FFFFFF,stroke:#60A5FA
    classDef process fill:#1E293B,color:#FFFFFF,stroke:#64748B
    classDef output fill:#0F766E,color:#FFFFFF,stroke:#2DD4BF

    class DATA,CONFIG,PROVIDER,METHODS input
    class EXP,RUN1,RUN2 process
    class ID1,ID2,HASH1,HASH2 output
```

Contextra records distinct identities for:

| Identity | Responsibility |
|:---|:---|
| Dataset identity | Names the benchmark workload |
| Dataset fingerprint | Identifies dataset content |
| Configuration fingerprint | Identifies effective settings |
| Experiment fingerprint | Identifies workload, methods, configuration, and provider |
| Run identity | Identifies one execution |
| Result fingerprint | Identifies deterministic result content |

Result fingerprints exclude designated volatile execution information,
including run identifiers, timestamps, artifact paths, and timing-derived
measurements.

Deterministic offline executions can therefore produce equivalent result
fingerprints despite having different execution identities and elapsed times.

External model execution remains subject to:

- Model changes.
- Provider implementation changes.
- Tokenizer changes.
- Hardware differences.
- Numerical nondeterminism.
- Service load.
- Network conditions.
- Undocumented serving behavior.

A fingerprint does not guarantee external model reproducibility.

---

## Failure Handling

Operational failures are part of the benchmark evidence.

They are not automatically removed to make a comparison appear more
successful.

| Failure category | Behavior |
|:---|:---|
| `timeout` | Record failure |
| `authentication` | Fail the affected observation and stop pending work in the failing provider's scope |
| `access_denied` | Fail the affected observation and stop pending work in the failing provider's scope |
| `input_too_long` | Reject an over-limit embedding input without shortening it |
| `model_unavailable` | Record that the configured embedding service lacks the requested model |
| `rate_limit` | Record failure without automatic retry |
| `context_limit` | Record provider context rejection |
| `provider_error` | Record provider failure |
| `malformed_response` | Record invalid provider response |
| Interruption | Preserve available partial results where possible |
| Storage failure | Raise an explicit output error |

Generation authentication and access-denied failures abort the whole run.
Embedding authentication and access-denied failures stop Dense RAG only.
An ordinary corpus embedding failure affects all Dense observations, and
an ordinary query failure affects only that question's Dense observation.
Full Context and BM25 continue. There are no automatic retries.

Invalid configuration or missing required authorization is a preflight
error before requests or result creation. An authorized but unreachable
embedding service produces recorded execution failures.

### Failure Demonstration

```bash
contextra run examples/failure-demo/config.toml --output-dir out
```

The failure demonstration exercises context incompatibility and simulated
provider failure behavior.

### CLI Exit Codes

| Code | Meaning |
|---:|:---|
| `0` | Complete or partial run successfully persisted |
| `1` | Unexpected internal error |
| `2` | Invalid input or explicit storage failure |
| `3` | Missing authorization or credentials |
| `130` | Interrupted execution successfully persisted |

---

## Security and Privacy

Contextra can process information that may be confidential, sensitive,
regulated, or proprietary.

Its security-relevant design properties include:

- Explicit authorization of networked generation.
- HTTPS requirements for remote provider endpoints.
- Explicitly authorized loopback HTTP exceptions.
- Certificate and hostname verification.
- Disabled transport proxies.
- Redirect rejection.
- Bounded HTTP responses.
- Bounded and sanitized provider diagnostics.
- Exclusion of configured credentials from effective configuration artifacts.
- Protection against persistence of configured credentials in provider
  errors and Ollama resolved identity metadata.
- Ground-truth isolation.
- Explicit delivered-context retention controls.

These safeguards do not constitute a formal security certification.

> [!CAUTION]
> Result artifacts may contain generated answers, source references,
> expected answers, evaluation annotations, or sensitive corpus information.
>
> Review generated artifacts before publishing or sharing them.

### Report a Vulnerability

Please do not disclose security vulnerabilities through public GitHub
issues.

Use the following private reporting channels:

| Channel | Link |
|:---|:---|
| Preferred | [Private GitHub Vulnerability Report](https://github.com/ivnmoreno/contextra/security/advisories/new) |
| Alternative | [ivnmoreno@gmail.com](mailto:ivnmoreno@gmail.com?subject=Contextra%20Security%20Report) |
| Security policy | [SECURITY.md](https://github.com/ivnmoreno/contextra/blob/main/SECURITY.md) |
| Published advisories | [GitHub Security Advisories](https://github.com/ivnmoreno/contextra/security/advisories) |

Contextra supports responsible, coordinated vulnerability disclosure.

Read the complete [Security Policy](https://github.com/ivnmoreno/contextra/blob/main/SECURITY.md) for reporting procedures,
supported versions, security boundaries, and responsible research
guidelines.

---

## Repository Structure

```text
contextra/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── assets/
│   ├── banner.svg
│   └── tutorials/
│       └── tutorial.html                # Canonical cumulative standalone tutorial
│
├── docs/
│   ├── getting-started.md
│   ├── cli-reference.md
│   ├── python-api.md
│   ├── schemas-and-metrics.md
│   ├── security-privacy-and-exports.md
│   └── troubleshooting.md
│
├── examples/
│   ├── dense-offline/
│   │   └── config.toml
│   ├── dense-ollama/
│   │   └── config.toml
│   ├── economics-demo/
│   │   └── pricing.json
│   ├── evaluation-demo/
│   │   ├── config.toml
│   │   ├── dataset/
│   │   ├── profile.json
│   │   └── reference-v1-profile.json
│   ├── failure-demo/
│   │   └── config.toml
│   ├── hybrid-offline/
│   │   └── config.toml
│   ├── offline-demo/
│   │   └── config.toml
│   ├── real-model/
│   │   └── config.toml
│   ├── remote-openrouter/
│   │   └── config.toml
│   ├── remote-perplexity-contextual/
│   │   └── config.toml
│   ├── contextual_offline_demo.py
│   ├── dense_offline_demo.py
│   ├── economics_offline_demo.py
│   ├── hybrid_offline_demo.py
│   ├── offline_demo.py
│   ├── reporting_offline_demo.py
│   └── scenario_framework_offline_demo.py
│
├── specs/
│   └── benchmark-scenarios.md
│
├── src/
│   └── contextra/
│       ├── data/
│       │   ├── reference-v1/
│       │   └── semantic-v1/
│       ├── __init__.py
│       ├── __main__.py
│       ├── accounting.py
│       ├── cli.py
│       ├── config.py
│       ├── dataset.py
│       ├── economics.py
│       ├── economics_model.py
│       ├── embeddings.py
│       ├── evaluation.py
│       ├── expanded_metrics.py
│       ├── jsonio.py
│       ├── ollama.py
│       ├── openai_compat.py
│       ├── passages.py
│       ├── pricing.py
│       ├── providers.py
│       ├── reference_profile.py
│       ├── remote_embeddings.py
│       ├── replay.py
│       ├── replay_source.py
│       ├── report.py
│       ├── report_export.py
│       ├── reporting.py
│       ├── reporting_model.py
│       ├── results.py
│       ├── retrieval.py
│       ├── runner.py
│       ├── scenarios.py
│       ├── generators.py
│       ├── suites.py
│       ├── strategies.py
│       └── py.typed
│
├── tests/
│   ├── e2e/
│   ├── fixtures/
│   ├── integration/
│   └── unit/
│
├── CHANGELOG.md
├── CODE_OF_CONDUCT.md
├── CONTRIBUTING.md
├── SECURITY.md
├── LICENSE
├── README.md
├── intent.md
├── roadmap.md
├── pyproject.toml
└── .gitignore
```

The public repository excludes local coding-agent configuration, private
development state, generated experiment outputs, credentials, model
artifacts, and local environments.

---

## Engineering Standards

Contextra prioritizes working functionality, maintainability, scientific
integrity, and proportionate verification.

### Quality Requirements

| Quality dimension | Standard |
|:---|:---|
| Python compatibility | Python 3.11+ |
| Continuous integration matrix | Python 3.11 and 3.12 on Linux |
| Runtime dependencies | Standard library only |
| Formatting | Ruff |
| Linting | Ruff |
| Static type checking | Strict mypy |
| Behavioral testing | pytest |
| Property-based testing | Hypothesis |
| Coverage requirement | Minimum 85% global branch-aware coverage |
| Integration testing | Offline and controlled loopback testing |
| End-to-end testing | Installable package and CLI verification |
| Live-model verification | Separately authorized empirical experiments |

The coverage badge represents the configured acceptance threshold, not a
live measurement of repository coverage.

### Verification Strategy

```mermaid
flowchart TB
    UNIT["Unit and Property-Based Tests"]
    INTEGRATION["Integration Tests"]
    E2E["Offline End-to-End Tests"]
    SECURITY["Security and Isolation Tests"]
    EMPIRICAL["Authorized Real-Model Experiments"]

    UNIT --> INTEGRATION
    INTEGRATION --> E2E
    SECURITY --> E2E
    E2E --> EMPIRICAL

    E2E --> ACCEPT["Software Acceptance"]
    EMPIRICAL --> EVIDENCE["Empirical Evidence"]

    ACCEPT --> RELEASE["Maintainer Acceptance"]
    EVIDENCE --> RELEASE

    classDef testing fill:#172554,color:#FFFFFF,stroke:#60A5FA
    classDef empirical fill:#854D0E,color:#FFFFFF,stroke:#FACC15
    classDef acceptance fill:#0F766E,color:#FFFFFF,stroke:#2DD4BF

    class UNIT,INTEGRATION,E2E,SECURITY testing
    class EMPIRICAL,EVIDENCE empirical
    class ACCEPT,RELEASE acceptance
```

Software correctness verification and empirical architecture evaluation
are deliberately treated as different activities.

Passing automated tests does not establish the scientific validity of
general architecture-performance claims.

### Local Development Checks

Install the development dependencies:

```bash
python -m pip install -e '.[dev]'
```

Check formatting:

```bash
ruff format --check src tests examples/*.py
```

Run linting:

```bash
ruff check src tests examples/*.py
```

Run strict static type checking:

```bash
mypy --strict src tests examples/*.py
```

Execute the test suite:

```bash
pytest
```

Execute the complete branch-aware coverage check:

```bash
pytest --cov=contextra --cov-branch --cov-fail-under=85
```

### Continuous Integration

The public GitHub Actions workflow verifies:

- Formatting.
- Linting.
- Strict static type checking.
- Automated tests.
- Minimum branch-aware coverage.
- Installation into a fresh environment.
- Offline CLI execution outside the source checkout.

Automated CI does not require external model credentials or paid model
requests.

See [CONTRIBUTING.md](https://github.com/ivnmoreno/contextra/blob/main/CONTRIBUTING.md) for the complete development
guidelines.

---

## Development Roadmap

Contextra follows an incremental, milestone-oriented development strategy.

```mermaid
flowchart LR
    M0["M0<br/>Foundation"]
    M1["M1<br/>First Benchmark"]
    M2["M2<br/>Dense Retrieval"]
    M3["M3<br/>Hybrid Delivery"]
    M4["M4<br/>Evaluation and Economics"]
    M5["M5<br/>Reporting and Exports"]
    M6["M6<br/>Scenarios & Sufficiency"]
    M7["M7<br/>Multilingual Workloads"]
    M8["M8–M11<br/>Accepted Expansion"]
    M12["M12<br/>Security & Trust"]
    M13["M13<br/>Maturity & Catalogue"]

    M0 --> M1 --> M2 --> M3 --> M4 --> M5 --> M6 --> M7 --> M8 --> M12 --> M13

    classDef complete fill:#0F766E,color:#FFFFFF,stroke:#2DD4BF
    classDef implemented fill:#1D4ED8,color:#FFFFFF,stroke:#93C5FD
    classDef planned fill:#334155,color:#E2E8F0,stroke:#94A3B8

    class M0,M1,M2,M3,M4,M5,M6,M7,M8,M12 complete
    class M13 implemented
```

| Milestone | Focus | Status |
|:---|:---|:---|
| M0 | Minimal project foundation | Complete |
| M1 | First Full Context versus RAG comparison | Complete |
| M2 | Provider and dense retrieval extensions | Complete |
| M3 | Hybrid knowledge delivery | Complete (offline verification) |
| M4 | Expanded evaluation and economics | Complete (offline verification; `eval-v2`, `workload-economics-v1`) |
| M5 | Reporting and usability | Complete (offline verification; `inspect`, `compare`, `export`, `verify`) |
| M6 | Reusable scenario and dataset framework | Complete (accepted on `main`; `scenarios`, `generators`, `suites`, `evaluation/2`) |
| M7 | Multilingual workloads | Feature 010 integrated with provisional REF-004 annotations; A05 independent human review pending |
| M8 | Code workloads | Feature 011 integrated in PR #14; REF-007 code profiles remain provisional pending independent human review |
| M9 | Retrieval configuration experiments | Complete (accepted on `main` PR #16; `schema_version = 2`, `contextra.result/5`, `retrieval` suite, `contextra.retrieval-study/1`) |
| M10 | Statistical analysis | Complete (accepted on `main` PR #18; `contextra analyze`, `contextra.analysis-plan/1`, `contextra.statistical-analysis/1`, zero new runtime dependencies) |
| M11 | Operational benchmarks | Complete (accepted on `main` through PR #20; `contextra.operations`, `contextra operate`, `REF-013`–`REF-015` `partial`, zero new runtime dependencies) |
| M12 | Security and trust workloads | Complete (accepted on `main` through PR #22; Feature 015 `contextra.trust`, `contextra trust`, `trust-plan/1`, `trust-study/1`, `trust-exact-v1`, `K01`–`K08` bounded partial) |
| M13 | Expanded catalogue and release maturity | Implemented offline (Feature 016; `REF-010`/`REF-012`/`REF-006` bounded partial, 120-slot `catalogue` suite, `contextra catalogue`, [docs/release-readiness.md](docs/release-readiness.md); independent acceptance & human certification pending) |

The authoritative milestone definitions and acceptance requirements are
maintained in [roadmap.md](https://github.com/ivnmoreno/contextra/blob/main/roadmap.md).

---

## Design Philosophy

Contextra is guided by the following principles.

### Functionality over Administration

Prefer working software and meaningful verification over unnecessary
governance artifacts or procedural overhead.

### Scientific Neutrality

No knowledge-delivery architecture is assumed to be universally superior.

### Experimental Transparency

Expose the configuration, methodology, measurements, and limitations
necessary to interpret a benchmark.

### Simplicity over Speculation

Introduce abstractions and infrastructure when actual functionality
justifies them.

### Reproducibility over Convenience

Preserve inspectable workloads, effective settings, and meaningful
experiment identity.

### Evidence over Assertions

Distinguish measured results from estimates, assumptions, predictions,
and planned capabilities.

### Incremental Evolution

Preserve working functionality while introducing independently useful
product increments.

---

## Non-Goals

Contextra is not intended to become:

- A general-purpose chatbot framework.
- A production vector database.
- A document ingestion platform.
- A complete enterprise knowledge-management system.
- A model training framework.
- A general agent-orchestration platform.
- A universal LLM leaderboard.
- A formal security certification system.
- A system that proves one architecture universally superior.

Contextra focuses on controlled benchmarking of knowledge-delivery
architectures and the capabilities required to perform those comparisons.

---

## Current Limitations

Contextra is under active development.

The completed M1 baseline has several intentionally disclosed limitations:

- The original reference workload is small.
- Deterministic variant containment is not complete semantic evaluation.
- The current token estimator is heuristic.
- BM25 is not representative of every retrieval system.
- Hosted generation models may remain nondeterministic.
- Provider-reported usage is not always available.
- Supplied-price estimates are not actual provider invoices.
- Provider failures can create unmatched observation populations.
- Sequential `runner.run_experiment` executes single-attempt sequentially; bounded
  pacing and opt-in conservative retries are confined to explicit M11
  `contextra.operations` studies (never enabled for `cag`, `anthropic`,
  ambiguous timeouts, or arbitrary 5xx failures).
- The offline embedding fixture exercises ranking and accounting. It
  provides no evidence of semantic quality or billing.
- Dense retrieval is exhaustive and keeps its index in memory for each run.
  There is no persistent cache or vector database.
- Hybrid has deterministic offline acceptance evidence. Broader workloads
  and live Hybrid measurements remain outside that evidence.
- Remote Perplexity v2 and OpenRouter embedding adapters (`independent`
  and whole-document `contextual` modes, OpenRouter `document_index` + global
  `index` contract gated to explicit `perplexity/pplx-embed-v2-context-*` IDs)
  have been exercised strictly offline over synthetic transport doubles; live
  remote execution and empirical quality comparisons require explicit owner
  authorization and remain unverified live.
- M6 (`scenarios`, `suite`, `contextra.evaluation/2` DNF sufficiency) is complete
  and accepted on `main`; M7 (`REF-004`) and M8 (`REF-007`) remain provisionally
  annotated pending independent human scientific certification.
- M9 (`schema_version = 2`, `contextra.result/5`, `whitespace-window-v1`,
  `identifier-v1`, `fusion_rag` via `rrf-v1`, `exact-token-coverage-v1`, and the
  58-run offline `retrieval` suite + `contextra.retrieval-study/1`) excludes
  AST/neural rerankers, contextual/Anthropic v5 runs, generic v5
  economics/portable exports, and equal-token packing.
- M10 (`contextra.statistics`, `contextra.analysis-plan/1`,
  `contextra.statistical-analysis/1`, `contextra analyze`) is accepted on `main`
  (PR #18); built-in datasets, synthetic generators, offline fixtures,
  provisional REF-004/REF-007 artifacts, CAG prefix runs, and M9 ablation
  suites remain strictly `descriptive_only` (inferential methods suppressed),
  and M10 excludes hierarchical/mixed-effects models, uncertainty-aware Pareto
  ranking, currency conversion, and full TCO forecasting.
- M11 (`contextra.operations`, `contextra.operational-plan/1`,
  `contextra.operational-study/1`, `contextra operate`) adds finite closed-loop
  isolated execution lanes (`<= 16` active lanes), `rebuild-v1` corpus updates
  (`REF-013`), sequential synthetic-clock `REF-014` cache regimes, and bounded
  `REF-015` pacing/opt-in `rate_limit` retries (`max 3` attempts/slot) under
  explicit three-layer authorization. Excluded in M11 v1: open-loop arrivals,
  distributed clusters, streaming/TTFT, incremental index compaction, crash
  resume, operational `contextra.result/5`, concurrent/retried `cag`, native
  cache concurrency, external `anthropic`, concurrent/retried remote
  embeddings, and live/paid endpoint runs during offline CI (demo:
  `examples/operations_offline_demo.py`).
- M12 (`contextra.trust`, `contextra.trust-plan/1`, `contextra.trust-study/1`,
  `trust-exact-v1`, `contextra trust`, integrated through PR #22) adds bounded
  offline synthetic security and trust evaluations (`K01`–`K08` bounded partial
  via `examples/trust/` and `examples/trust_offline_demo.py`). Excluded in M12 v1:
  remote/Ollama providers or embeddings, `cag`, `schema_version = 2` (`result/5`),
  grouped embeddings, automated attack optimization, modeled pricing, and
  live-model or general security/privacy/IAM certification; source verification
  (`verified_sources_recorded_response_evidence`) proves source and recorded-ledger
  consistency rather than replaying unretained raw model outputs.
- M13 (`contextra.catalogue_workload`, `contextra.catalogue_report`,
  `contextra catalogue`, `catalogue-profile/1`, `catalogue-report/1`,
  `catalogue-exact-v1`, Feature 016 implemented offline) adds bounded `partial`
  coverage of `REF-010` (`ref010-temporal-v1`), `REF-012` (`ref012-long-table-v1`),
  and `REF-006` (`ref006-two-hop-v1`), plus the 4-entry 120-slot offline
  `catalogue` suite (112 completed, 8 expected `full_context` `incompatible` on
  `ref012` at 2,048 tokens) and `examples/catalogue_offline_demo.py`. Excluded in
  M13 v1: general `REF-016+` catalogue expansion, PDF/OCR parsing, 3+ hop chains,
  live model evaluations, Python 3.11 local verification (CI workflow covers
  `3.11` and `3.12`), and independent human certifications (`REF-004` A05,
  `REF-007`, M13); package version remains `0.2.0` (`Alpha`) pending separate
  maintainer decision (see `docs/release-readiness.md`).

These limitations are part of the project's documented experimental
boundary rather than hidden assumptions.

---

## Frequently Asked Questions

<details>
<summary><strong>Does Contextra require an API key?</strong></summary>

No. The deterministic offline provider requires no external credentials.

Real-model experiments may require credentials depending on the configured
provider.

</details>

<details>
<summary><strong>Does Contextra require a vector database?</strong></summary>

No.

The existing lexical retrieval implementation uses local data structures.

Dense retrieval uses exact in-memory vector search.
A vector database is not required.

</details>

<details>
<summary><strong>Does Contextra require PyTorch or Transformers?</strong></summary>

No.

Contextra's Python runtime is standard-library-only.

Real Ollama embedding inference requires an independently installed
loopback model service. The offline fixture runs entirely in Python.

</details>

<details>
<summary><strong>Can Contextra use local language models?</strong></summary>

Compatible local generation services can be configured through the existing
OpenAI-compatible adapter, subject to the documented transport and
authorization requirements.

</details>

<details>
<summary><strong>Can I benchmark my own documents?</strong></summary>

Yes.

Create a dataset using the supported manifest, corpus, question, and
evaluation annotation formats.

Validate the dataset before execution.

</details>

<details>
<summary><strong>Does Contextra determine which architecture is best?</strong></summary>

It measures the behavior of configured architectures under specific
experimental conditions.

The appropriate architecture depends on the workload, required evidence,
model, context budget, acceptable failure rate, latency constraints, and
operational economics.

</details>

<details>
<summary><strong>Are benchmark results deterministic?</strong></summary>

Offline software behavior is designed to be deterministic where applicable.

External models, providers, and execution environments may remain
nondeterministic.

</details>

<details>
<summary><strong>Does the offline provider simulate a real LLM?</strong></summary>

No.

It is a deterministic extractive test heuristic intended to verify
software behavior.

Its results must not be interpreted as empirical real-model answer quality.

</details>

<details>
<summary><strong>Does Contextra automatically retry failed requests?</strong></summary>

No.

Current provider failures are classified and recorded explicitly.

Automatic retries could introduce additional experimental variables and
are intentionally deferred until their behavior can be evaluated and
documented appropriately.

</details>

<details>
<summary><strong>Can benchmark results contain sensitive information?</strong></summary>

Yes.

Generated answers, expected answers, evidence references, configuration
metadata, and optionally retained delivered context may reveal sensitive
information.

Review all artifacts before sharing them.

</details>

---

## Contributing

Contributions that improve Contextra's functionality, scientific
methodology, reliability, security, and usability are welcome.

Useful contributions include:

- Reproducible bug reports.
- Benchmark workloads.
- Methodological improvements.
- Provider compatibility fixes.
- Retrieval correctness improvements.
- Behavioral and property-based tests.
- Documentation improvements.
- Security fixes.
- Reproducibility investigations.

Before contributing, please review:

| Document | Purpose |
|:---|:---|
| [CONTRIBUTING.md](https://github.com/ivnmoreno/contextra/blob/main/CONTRIBUTING.md) | Development and verification guidelines |
| [CODE_OF_CONDUCT.md](https://github.com/ivnmoreno/contextra/blob/main/CODE_OF_CONDUCT.md) | Community participation standards |
| [SECURITY.md](https://github.com/ivnmoreno/contextra/blob/main/SECURITY.md) | Responsible vulnerability disclosure |
| [intent.md](https://github.com/ivnmoreno/contextra/blob/main/intent.md) | Product vision and design intent |
| [roadmap.md](https://github.com/ivnmoreno/contextra/blob/main/roadmap.md) | Development milestones |
| [Benchmark Scenarios](https://github.com/ivnmoreno/contextra/blob/main/specs/benchmark-scenarios.md) | Intended benchmark coverage |

Contextra welcomes rigorous technical disagreement, evidence-based
criticism, and constructive review.

Scientific neutrality applies to the project itself as much as to the
architectures it benchmarks.

### Community

- [GitHub Issues](https://github.com/ivnmoreno/contextra/issues)
- [Pull Requests](https://github.com/ivnmoreno/contextra/pulls)
- [Security Advisories](https://github.com/ivnmoreno/contextra/security/advisories)

Ordinary defects and feature discussions belong in public repository
channels.

Security vulnerabilities and confidential conduct reports should use the
appropriate private reporting channels.

---

## Citing Contextra

If you reference Contextra in technical documentation, research notes,
academic work, or benchmark comparisons, identify the project version
or exact Git commit used.

Suggested citation:

```bibtex
@software{contextra,
  author  = {Moreno, Ivan},
  title   = {Contextra: A Knowledge-Delivery Architecture Benchmarking Engine},
  url     = {https://github.com/ivnmoreno/contextra},
  version = {0.2.0}
}
```

When reporting results, include sufficient experimental context to make
the comparison interpretable:

- Contextra version or Git commit.
- Dataset identity and fingerprint.
- Model and provider identity.
- Strategy configurations.
- Context budget.
- Generation parameters.
- Relevant completion and failure populations.
- Result artifacts, when safe to share.
- Applicable measurement limitations.

---

## License

Contextra is licensed under the
[Apache License, Version 2.0](https://github.com/ivnmoreno/contextra/blob/main/LICENSE).

The Apache-2.0 license permits use, modification, and distribution subject
to its terms.

Dataset licenses and provenance are recorded independently in applicable
dataset manifests.

Third-party models, external services, tools, and dependencies remain
subject to their respective terms and licenses.

---

<p align="center">
  <strong>CONTEXTRA</strong>
</p>

<p align="center">
  Measure the architecture.<br />
  Compare the evidence.<br />
  Understand the trade-offs.
</p>

<p align="center">
  <a href="https://github.com/ivnmoreno/contextra">
    <img src="https://img.shields.io/badge/GitHub-Contextra-181717?style=for-the-badge&logo=github&logoColor=white" alt="Contextra on GitHub" />
  </a>
</p>

<p align="center">
  <sub>
    Open-source engineering · Controlled experimentation · Scientific neutrality
  </sub>
</p>
