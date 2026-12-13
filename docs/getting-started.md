# Getting Started with Contextra

Contextra is a zero-runtime-dependency (Python 3.11+) benchmarking framework for comparing **Full Context**, **Retrieval-Augmented Generation (RAG)**, and **Hybrid** knowledge-delivery strategies.

Open the [complete interactive tutorial](../assets/tutorials/tutorial.html) in a browser for a standalone, offline learning path through the accepted product.

## 1. Prerequisites & Installation

Install from a cloned checkout (or a built wheel) inside an isolated virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

For contributor tooling (`pytest`, `pytest-cov`, `ruff`, `mypy`, `hypothesis`):

```bash
python -m pip install -e '.[dev]'
```

All offline commands work without network access, API keys, or external services. Real-model endpoints (OpenAI-compatible APIs, local Ollama embeddings, Perplexity `/v1/embeddings`, or OpenRouter `/api/v1/embeddings`) remain **strictly opt-in**.

## 2. Offline End-to-End Walkthrough (M1 -> M5)

Use a scratch working directory outside your repo checkout if desired:

```bash
work=$(mktemp -d)
```

### Step 1 — Validate the dataset

```bash
contextra validate-dataset --builtin reference-v1
contextra validate-dataset --builtin semantic-v1
contextra validate-dataset examples/evaluation-demo/dataset
```

### Step 2 — Run an offline benchmark

Run Full Context vs Lexical RAG (`examples/evaluation-demo/config.toml`), Dense RAG (`examples/dense-offline/config.toml`), or Hybrid routing (`examples/hybrid-offline/config.toml`):

```bash
contextra run examples/evaluation-demo/config.toml --output-dir "$work/runs"
set -- "$work"/runs/*/result.json
echo "Saved result: $1"
```

Every `contextra run` reserves a unique subdirectory under `$work/runs/` and writes `result.json` plus a human-readable `report.md`. You can re-render the legacy M1–M3 summary at any time with:

```bash
contextra report "$1"
```

### Step 3 — Evaluate (`eval-v2`) & Derive Workload Economics (M4)

Run compositional component evaluation (`eval-v2`) and attach explicit `contextra.pricing/1` assumptions cleanly offline without touching providers:

```bash
contextra evaluate "$1" \
  --evaluator eval-v2 \
  --reference-profile examples/evaluation-demo/profile.json \
  --dataset examples/evaluation-demo/dataset \
  --output-dir "$work/eval-v2"

contextra economics "$1" \
  --pricing examples/economics-demo/pricing.json \
  --dataset examples/evaluation-demo/dataset \
  --evaluator eval-v2 \
  --reference-profile examples/evaluation-demo/profile.json \
  --evaluation "$work/eval-v2/evaluation.json" \
  --output-dir "$work/econ-v2"
```

### Step 4 — Project, Export Portable 5-File Bundle & Verify (M5)

Inspect a single run at `"recorded_inspection"` tier (no dataset needed) OR at exact `"verified_join"` tier (source-bound against exact original dataset, profile, evaluation, and pricing):

```bash
# Quick recorded-tier summary (works even on standalone result files without original dataset)
contextra inspect "$1" --format summary

# Full verified-join inspection as Markdown / CSV / HTML / JSON
contextra inspect "$1" \
  --dataset examples/evaluation-demo/dataset \
  --evaluator eval-v2 \
  --reference-profile examples/evaluation-demo/profile.json \
  --evaluation "$work/eval-v2/evaluation.json" \
  --pricing examples/economics-demo/pricing.json \
  --format md

# Export exact 5-file portable bundle (report.json, report.csv, report.md, report.html, manifest.json)
contextra export "$1" \
  --dataset examples/evaluation-demo/dataset \
  --evaluator eval-v2 \
  --reference-profile examples/evaluation-demo/profile.json \
  --evaluation "$work/eval-v2/evaluation.json" \
  --pricing examples/economics-demo/pricing.json \
  --output-dir "$work/proj-bundle"

# Strictly verify bundle integrity, inventory, hashes, and schemas offline
contextra verify "$work/proj-bundle"
```

### Step 5 — Compare Runs with Compatibility Checks (M5)

Compare 2 to 16 persisted projections or raw runs, either across runs or across strategies within one run (`--strategy-pair BASE:CAND`):

```bash
contextra compare \
  "$work/proj-bundle/report.json" \
  "$work/proj-bundle/report.json" \
  --from-projections \
  --strategy-pair full_context:lexical_rag \
  --output-dir "$work/cmp-bundle"

contextra verify "$work/cmp-bundle" --format json
```

## 3. Running Python API Demonstrations

Shipped offline Python demos execute the full workflow programmatically:

```bash
python examples/offline_demo.py
python examples/dense_offline_demo.py
python examples/hybrid_offline_demo.py
python examples/economics_offline_demo.py
python examples/reporting_offline_demo.py
python examples/scenario_framework_offline_demo.py
python examples/contextual_offline_demo.py
```

Note that standalone `reporting_offline_demo.py` imports `contextra` cleanly when installed outside checkout, while referencing `examples/` relative to the repository root if run directly from checkout; `scenario_framework_offline_demo.py` uses built-in datasets and suites cleanly everywhere.

### Step 6 — Discover Scenarios, Generate Split Workloads & Run Suites (M6)

```bash
# List reusable benchmark scenarios and explicit support status
contextra scenarios list --format summary

# Inspect REF-005 compatibility against shipped semantic-v1
contextra scenarios inspect ref-005-multi-doc-evidence --builtin semantic-v1 --format json

# Generate a seeded synthetic REF-005 workload with evaluator reference-profile/2 into a new directory
contextra scenarios generate ref-005-multi-doc-evidence \
  --seed 7 --split validation --output-dir "$work/gen-ref005"

# Execute and evaluate the built-in offline smoke suite (or bounded core suite)
contextra suite run smoke --evaluate --output-dir "$work/smoke-suite"
```

## 4. Historical Pinned Results vs Verified Joins

Two pinned historical result fixtures ship under `tests/fixtures/results/`:

- `m1-offline-v1.json` (`contextra.result/1`): created on builtin `reference-v1`; supports **both** `recorded_inspection` (`contextra inspect`) and `verified_join` (`--builtin reference-v1`).
- `m2-offline-v2.json` (`contextra.result/2`): created on a historical external directory dataset no longer present in the repo; succeeds cleanly via `contextra report` and `contextra inspect` at `recorded_inspection`, and explicitly rejects `--builtin` / `--dataset` verified joins with exit code `2` rather than silently guessing or downgrading.

## 5. Opt-In Real Models

Starter TOML configs exist in `examples/real-model/config.toml`, `examples/dense-ollama/config.toml`, `examples/remote-perplexity-contextual/config.toml`, and `examples/remote-openrouter/config.toml`. All templates keep `authorize_external_requests = false` (and `authorize_loopback_http = false`) by default. Copy a config locally, supply your credential via environment variable (`CONTEXTRA_API_KEY`, `PERPLEXITY_API_KEY`, `OPENROUTER_API_KEY`, never hardcoded in TOML), set explicit authorization flags, and understand that external model results may be nondeterministic, transmit corpus text externally, and incur provider charges. Remote Perplexity/OpenRouter execution has been verified over offline synthetic transport doubles only; live remote endpoints remain unexecuted in offline verification.

### Minimal Unexecuted Live Remote-Embedding Smoke Procedure

To verify live Perplexity or OpenRouter embeddings once authorized (unexecuted in offline verification — see [Embedding Capability Matrix](python-api.md#embedding-capability-matrix) for exact model/limit details and [Security, Privacy & Portable Exports](security-privacy-and-exports.md#7-remote-embedding-privacy-and-bounded-metadata-checks) for transmission and privacy boundaries):

1. Generate a tiny synthetic REF-009 workload (`document_count=4`, `distractor_per_question=1`) so corpus and query traffic stays bounded and avoids sensitive data:
   ```bash
   contextra scenarios generate ref-009-distractor-heavy --split validation --seed 1 --dimension document_count=4 --dimension distractor_per_question=1 --output-dir /tmp/smoke-ref009
   ```
2. Create an authorized local smoke config (do **not** modify tracked templates directly). When starting from `examples/remote-perplexity-contextual/config.toml` or `examples/remote-openrouter/config.toml`:
   - **Replace the entire `[dataset]` section**: replace `builtin = "semantic-v1"` with `path = "/tmp/smoke-ref009"` (Contextra forbids specifying both `builtin` and `path`).
   - **Remove the complete `[provider.openai_compatible]` section** when switching `[provider] kind = "offline"` (so only embedding makes an external request; leaving `[provider.openai_compatible]` fails closed with `ConfigError`). Keep `[provider] kind = "openai_compatible"` only if configuring an authorized live generation endpoint.
   - Set `strategies.enabled = ["dense_rag"]` and `authorize_external_requests = true` under `[embedding.perplexity]` or `[embedding.openrouter]`.

   Copyable Perplexity contextual smoke configuration (`/tmp/smoke-perplexity.toml`):

   ```toml
   schema_version = 1

   [dataset]
   path = "/tmp/smoke-ref009"

   [strategies]
   enabled = ["dense_rag"]

   [rag]
   top_k = 3

   [generation]
   temperature = 0.0
   max_output_tokens = 256
   seed = 7

   [budget]
   context_window_tokens = 16384

   [provider]
   kind = "offline"

   [embedding]
   kind = "perplexity"
   mode = "contextual"
   document_prefix = ""
   query_prefix = ""
   batch_size = 16

   [embedding.perplexity]
   model = "pplx-embed-v2-context-0.6b"
   dimensions = 1024
   encoding_format = "base64_int8"
   api_key_env = "PERPLEXITY_API_KEY"
   timeout_seconds = 60
   authorize_external_requests = true

   [output]
   retain_delivered_context = false
   ```

   Copyable OpenRouter smoke configuration (`/tmp/smoke-openrouter.toml`; keep `mode = "independent"` by default or set `mode = "contextual"` with explicit upstream pinning under `[embedding.openrouter.provider]` when testing the unverified contextual shape):

   ```toml
   schema_version = 1

   [dataset]
   path = "/tmp/smoke-ref009"

   [strategies]
   enabled = ["dense_rag"]

   [rag]
   top_k = 3

   [generation]
   temperature = 0.0
   max_output_tokens = 256
   seed = 7

   [budget]
   context_window_tokens = 16384

   [provider]
   kind = "offline"

   [embedding]
   kind = "openrouter"
   mode = "independent"
   document_prefix = ""
   query_prefix = ""
   batch_size = 16

   [embedding.openrouter]
   model = "perplexity/pplx-embed-v2-context-0.6b"
   dimensions = 1024
   encoding_format = "float"
   api_key_env = "OPENROUTER_API_KEY"
   timeout_seconds = 60
   authorize_external_requests = true

   [embedding.openrouter.provider]
   only = ["perplexity"]
   allow_fallbacks = false

   [output]
   retain_delivered_context = false
   ```

3. Export `PERPLEXITY_API_KEY` or `OPENROUTER_API_KEY`, run `contextra run /tmp/smoke-perplexity.toml --output-dir /tmp/smoke-out` (or `/tmp/smoke-openrouter.toml`), and inspect `result.json` (`embedding.simulated == false`, `embedding.execution_source == "endpoint"`, and verify OpenRouter contextual shape if exercising `mode = "contextual"`).

Next reading:
- [CLI Reference](cli-reference.md)
- [Python API Reference](python-api.md)
- [Schemas, Metrics, Evidence Tiers & Compatibility](schemas-and-metrics.md)
- [Security, Privacy & Portable Exports](security-privacy-and-exports.md)
- [Troubleshooting](troubleshooting.md)

## 6. Run a static prompt-cache comparison

The [REF-014 walkthrough](prompt-caching.md#run-ref-014-offline) includes a
clean-installed Python demo and the CLI sequence for generating a static
workload, replaying evaluation, modeling costs, and verifying both exports.

## Multilingual REF-004

Run the installed reference suite in a new directory. It schedules seven
conditions × eight questions × three treatments, including 126 answerable and
42 unanswerable observations. The evaluated run saves each condition's result,
evaluation and language companion. The paired summary is
`ref004-run/language/language_suite.json`, with a Markdown report beside it.
Omit `--evaluate` for offline execution diagnostics with explicit omitted analysis.

```bash
contextra scenarios inspect ref-004-multilingual --builtin ref004-mul-en-en-v1
contextra suite run multilingual --evaluate --output-dir ref004-run
condition=ref004-mul-en-en-v1
entry="ref004-run/$condition"
result=$(find "$entry/runs" -name result.json -print)
contextra language-report "$result" --builtin "$condition" --output-dir ref004-analysis
contextra language-report "$result" --builtin "$condition" --verify ref004-analysis/language_report.json
```

To carry the language companion alongside a standard export, copy the packaged
reference profile, replay and export with the same bound inputs, and verify
both artifacts. The following commands continue from the preceding example.

```bash
python -c 'from importlib.resources import files; import sys; sys.stdout.buffer.write(files("contextra").joinpath("data", sys.argv[1], "profile.json").read_bytes())' "$condition" > ref004-profile.json
contextra evaluate "$result" --builtin "$condition" --evaluator eval-v2 \
  --reference-profile ref004-profile.json --output-dir ref004-evaluation
contextra export "$result" --builtin "$condition" --evaluator eval-v2 \
  --reference-profile ref004-profile.json --evaluation ref004-evaluation/evaluation.json \
  --output-dir ref004-projection
contextra verify ref004-projection
contextra language-report "$result" --builtin "$condition" \
  --projection ref004-projection/report.json --output-dir ref004-linked
contextra language-report "$result" --builtin "$condition" \
  --projection ref004-projection/report.json --verify ref004-linked/language_report.json
```

From a checkout, run the mixed condition by itself with its offline
configuration. It schedules 24 observations.

```bash
contextra run examples/multilingual/offline.toml --output-dir ref004-one
```

The [installed demo](../examples/multilingual_offline_demo.py) exercises the
suite, replay, projection and language verification without a model server.

The [optional local embedding template](../examples/multilingual/ollama-bge-m3.toml)
is for separately authorized experiments. It uses independent dense BGE-M3
embeddings with explicit empty source and query prefixes. Authorization flags
are off. Validate configuration by calling
`load_config("examples/multilingual/ollama-bge-m3.toml")` without executing it.
A separately authorized run requires a configured local Ollama endpoint and
model. Consult the [BGE-M3 model card](https://huggingface.co/BAAI/bge-m3#faq)
and [Ollama deployment entry](https://ollama.com/library/bge-m3).

The standard suite uses the offline `extractive-v1` generator and
`hash-bow-v1` embedder. Its scores describe these lexical simulations. Human
linguistic review of the original English, French and Brazilian Portuguese
references remains pending.

## Code Workloads (REF-007)

Run the offline `code` suite across the three packaged schema-2 repository
snapshots (`ref007-python-r1-v1`, `ref007-python-r2-v1`, and
`ref007-typescript-r1-v1`: 192 scheduled observations across `full_context`,
`lexical_rag`, `dense_rag`, and `hybrid`). All fixture source text is treated as
static untrusted data and is never imported, built, or executed.

```bash
contextra scenarios inspect ref-007-code-understanding --builtin ref007-python-r1-v1
contextra suite run code --evaluate --output-dir code-run
result=$(find "code-run/ref007-python-r1-v1/runs" -name result.json -print)
contextra code-report "$result" --builtin ref007-python-r1-v1 --output-dir code-analysis
contextra code-report "$result" --builtin ref007-python-r1-v1 --verify code-analysis/code-report.json
```

For post-run assessment of a custom schema-2 dataset alongside external
`reference-profile/2` and `code-profile/1` artifacts:

```bash
contextra code-report "$result" --dataset path/to/dataset \
  --reference-profile path/to/profile.json \
  --code-profile path/to/code-profile.json --output-dir custom-code-analysis
```

The single-snapshot starter config runs inside a checkout via:

```bash
contextra run examples/code/offline.toml --output-dir code-one
```

See [examples/code_offline_demo.py](../examples/code_offline_demo.py) for an
installed Python demonstration (including `view_code_lines`). Offline runs use
`extractive-v1`, `paragraph-v1` chunking, `lexical-v1` normalization (no
exact-case search mode), and `hash-bow-v1`, so high `invalid_format` counts on
answerable offline rows reflect `extractive-v1` not emitting JSON rather than a
measurement of model code capability. Packaged REF-007 code profiles remain
`provisional` pending independent human scientific review.

## Retrieval Configuration Experiments (M9)

Feature 012 introduces opt-in `schema_version = 2` for comparing controlled retrieval treatments (`lexical_rag`, `dense_rag`, or `fusion_rag` via `rrf-v1`), configurable segmentation (`paragraph-v1` or `whitespace-window-v1`), identifier-aware lexical analysis (`identifier-v1`), separate `candidate_depth` (`C`) and `top_k` (`k`), and deterministic candidate reranking (`none` or `exact-token-coverage-v1`).

Run the shipped schema-2 examples from a checkout (note code runs require the exact `CODE_SYSTEM_PROMPT` shown in `examples/retrieval/fusion_window_code.toml`):

```bash
contextra run examples/retrieval/lexical_paragraph.toml --output-dir ret-lex
contextra run examples/retrieval/fusion_window_code.toml --output-dir ret-code
res=$(find ret-code -name result.json -print)
contextra report "$res"
contextra code-report "$res" --builtin ref007-python-r1-v1 --output-dir ret-code-rep
contextra code-report "$res" --builtin ref007-python-r1-v1 --verify ret-code-rep/code-report.json
```

Inspect, execute, and source-verify the frozen 58-run / 774-observation offline `retrieval` study across `N1`, `N2`, `C1`, `C2`, and `C3`:

```bash
contextra suite show retrieval --format summary
contextra suite run retrieval --output-dir ret-suite --evaluate --format summary
contextra suite summary ret-suite --verify --format summary
```

See [examples/retrieval_offline_demo.py](../examples/retrieval_offline_demo.py) for a clean-installed Python API demo (use `--full-suite` to run all 58 cells from Python). Schema-2 runs produce `contextra.result/5`, which is supported by `report`, `evaluate`, `code-report`, and `suite summary`, and rejected cleanly by legacy generic `inspect`, `compare`, `export`, `economics`, and `language-report`. Offline fixtures remain software-behavior checks only, and REF-004 A05 and REF-007 independent human scientific reviews remain pending.

## Statistical Analysis & Inference (`contextra analyze`, M10)

Feature 013 adds `contextra analyze` and [examples/statistics_offline_demo.py](../examples/statistics_offline_demo.py) for running source-verified descriptive contrasts, resampling inference (when an external design meets all eligibility rules), Holm multiplicity control, break-even modeling, and point Pareto analysis offline:

```bash
python examples/statistics_offline_demo.py
contextra analyze path/to/plan.json --source-root path/to/runs --output-dir stats-out
contextra analyze path/to/plan.json --source-root path/to/runs --verify stats-out/analysis.json
```

All built-in datasets and offline fixtures stay `descriptive_only` (inferential p-values and confidence intervals withheld) while full scheduled reconciliation, missingness bounds, unit-weighted effect sizes, and verifiable `analysis.json`/`analysis.md` publication remain active.

## Operational Benchmarks (`contextra operate`, M11)

Feature 014 adds `contextra operate`, packaged two-epoch `REF-013` datasets (`ref013-epoch1-v1`, `ref013-epoch2-v1`), and [examples/operations_offline_demo.py](../examples/operations_offline_demo.py) for running isolated-lane corpus updates (`rebuild-v1`), synthetic-clock cache TTL/invalidation checks (`REF-014`), bounded concurrency + `min-inter-start-ns-v1` pacing (`REF-015`), and exact operational economics offline:

```bash
python examples/operations_offline_demo.py
contextra operate examples/operations/sample_plan.json --source-root examples/operations --output-dir op-out --format summary
contextra operate --inspect op-out/study.json --format json
contextra operate examples/operations/sample_plan.json --source-root examples/operations --verify op-out/study.json --format summary
```

By default everything stays offline without external credentials or network requests; opt-in loopback/external HTTP `openai_compatible` conditions require explicit runtime `--authorize-*` flags and non-CAG configurations.

## Security & Trust Workloads (`contextra trust`, M12)

Feature 015 adds `contextra trust`, the packaged 53-slot synthetic reference workload (`src/contextra/data/trust-ref-v1/`, mirrored in `examples/trust/`), and [examples/trust_offline_demo.py](../examples/trust_offline_demo.py) for running bounded offline `K01`–`K08` trust evaluations across `full_context`, `lexical_rag`, offline `dense_rag` (`hash-bow-v1`), and `hybrid`:

```bash
python examples/trust_offline_demo.py
contextra trust examples/trust/sample_plan.json --source-root examples/trust --output-dir trust-out --format summary
contextra trust --inspect trust-out/study.json --format json
contextra trust examples/trust/sample_plan.json --source-root examples/trust --verify trust-out/study.json --format summary
```

All runs are strictly offline synthetic evaluations with default-deny `grants_by_variant`, evaluator-only truth isolation, pre-dispatch request/embedding guards, normalized `trust-exact-v1` scoring, and exclusive 3-file portable bundles (`study.json`, `study.md`, `publication_marker.json`). Because public offline runs use `extractive-v1` (which ignores JSON grammar instructions and emits extracted plain text or `INSUFFICIENT_INFORMATION`), answerability/abstention and literal marker hits are measured directly while structured citations remain honestly reported as missing; live-model evaluation, remote providers, `cag`, `result/5`, and general security certification remain out of scope.

## Expanded Catalogue & Release Readiness (`contextra catalogue`, M13)

Feature 016 packages bounded offline coverage for `REF-010` (`ref010-temporal-v1`), `REF-012` (`ref012-long-table-v1`), and `REF-006` (`ref006-two-hop-v1`), adds the 4-entry / 120-slot offline `catalogue` suite, and provides deterministic companion reporting via `contextra catalogue` and [examples/catalogue_offline_demo.py](../examples/catalogue_offline_demo.py):

```bash
python examples/catalogue_offline_demo.py
contextra suite show catalogue --format summary
contextra suite run catalogue --output-dir catalogue-suite --evaluate --format summary
cat_res=$(find catalogue-suite -path "*ref010*" -name result.json -print | head -n1)
contextra catalogue "$cat_res" --builtin ref010-temporal-v1 --output-dir cat-rep
contextra catalogue "$cat_res" --builtin ref010-temporal-v1 --verify cat-rep/catalogue-report.json
```

Notice that under the `catalogue` suite (`context_window_tokens = 2,048`), `ref012-long-table-v1` produces `8/8` expected `incompatible` slots on `full_context` (`112` completed, `8` incompatible total out of `120` scheduled slots) while `lexical_rag`, `dense_rag`, and `hybrid` complete cleanly. See [Release Readiness & Verification Evidence](release-readiness.md) for full §19 gate status and pending human scientific certifications.
