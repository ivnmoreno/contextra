# CLI Reference

Contextra provides a focused subcommand interface via `contextra` (or `python -m contextra`).

```text
contextra [--version] [--help] <command> ...
```

## Command Overview

| Command | Purpose | Primary Inputs | Offline? |
|---|---|---|---|
| `validate-dataset` | Validate dataset schema, references, and provenance | `PATH` or `--builtin NAME` | Yes |
| `run` | Execute benchmark strategies and write `result.json` + `report.md` | `CONFIG` + `--output-dir` | Depends on config |
| `report` | Render Markdown report from a saved `result.json` | `RESULT` | Yes |
| `evaluate` | Run offline `eval-v2` component evaluation on a saved result | `RESULT`, profile, dataset | Yes |
| `economics` | Derive retrospective `contextra.economics/1` artifact | `RESULT`, pricing, dataset, evaluator | Yes |
| `inspect` | Project a saved result (or projection JSON) safely | `INPUT`, optional verified join flags | Yes |
| `compare` | Compare 2–16 runs/projections with 7-family compatibility | `INPUTS...` (`>= 2`) | Yes |
| `export` | Atomically write a portable 5-file export bundle | `RESULT` / `--from-*`, `--output-dir` | Yes |
| `verify` | Verify bundle directory inventory, SHA-256 digests, and schemas | `BUNDLE_DIR` | Yes |
| `scenarios` | List, inspect, validate, and generate reusable scenario datasets | `list` / `inspect` / `generate` | Yes |
| `suite` | List and execute reproducible offline benchmark suites (`smoke`, `core`, `cache`, `multilingual`, `code`, `retrieval`, `catalogue`) | `list` / `show` / `run` / `summary` | Yes |
| `catalogue` | Derive, publish, or source-verify `contextra.catalogue-report/1` (`catalogue-exact-v1`) | `RESULT`, `--builtin` or dataset + profiles | Yes |

## Exit Codes

| Code | Meaning |
|---|---|
| `0` | Command succeeded (M4 commands succeed once an atomic artifact link commits; M5 bundle exports also clean temporary staging files and pass `verify_bundle` before returning) |
| `1` | Unexpected internal error |
| `2` | Invalid arguments, validation error, compatibility/join mismatch, size limit exceeded, pre-commit storage error, or M5 cleanup/bundle verification failure |
| `3` | Explicit authorization boundary error (`AuthorizationError`) |
| `130` | Interrupted or cancelled before publication commit (`KeyboardInterrupt`) |

---

## Core Benchmarking Commands (M1–M4)

### `contextra validate-dataset`

```bash
contextra validate-dataset PATH
contextra validate-dataset --builtin NAME
```

Validates `manifest.json`, `documents.jsonl`, `questions.jsonl`, and `annotations.jsonl`. Exactly one of `PATH` or `--builtin` must be provided.

### `contextra run`

```bash
contextra run CONFIG --output-dir DIR [--builtin NAME]
```

Loads a validated TOML configuration, optionally overrides `[dataset]` with `--builtin`, executes configured strategies through a shared sequential runner, reserves a unique `<run_id>` directory under `DIR`, and writes `result.json` and `report.md`. Never makes implicit network calls when `authorize_external_requests = false` (covering generation and remote `perplexity` / `openrouter` or local `ollama` embeddings independently). In contextual embedding mode (`[embedding] kind = "perplexity"|"openrouter"`, `mode = "contextual"` — see [Embedding Capability Matrix](python-api.md#embedding-capability-matrix)), corpus preparation batches whole documents into grouped requests and records `groups_attempted` / `groups_completed` provenance cleanly without changing downstream CLI inspection/comparison flags.

### `contextra report`

```bash
contextra report RESULT
```

Loads any `contextra.result/1`, `/2`, `/3`, or `/4` artifact and prints the legacy Markdown summary without re-executing strategies or requiring the original dataset.

### `contextra evaluate`

```bash
contextra evaluate RESULT \
  --evaluator eval-v2 \
  --reference-profile PROFILE \
  (--dataset DIR | --builtin NAME) \
  --output-dir DIR
```

Evaluates an existing saved result offline under `eval-v2` using a complete, dataset-bound `contextra.reference-profile/1` (emitting `contextra.evaluation/1`) or `contextra.reference-profile/2` with evaluator-only `sufficient_routes` (emitting `contextra.evaluation/2`), writing `evaluation.json` and `evaluation.md` into `DIR`.

### `contextra economics`

```bash
contextra economics RESULT \
  --pricing PRICING \
  (--dataset DIR | --builtin NAME) \
  --evaluator {eval-v1,eval-v2} \
  [--reference-profile PROFILE --evaluation EVAL_JSON] \
  --output-dir DIR
```

Derives retrospective `contextra.economics/1` or cache-aware `contextra.economics/2` cost accounting (`complete_total`, `known_subtotal`, `cps`, and Hybrid route breakdowns). Under `eval-v2`, both `--reference-profile` and `--evaluation` are required; under `eval-v1`, both must be omitted.

---

## Reporting, Comparison & Portable Export Commands (M5)

`inspect`, `compare`, `export`, and `verify` run **100% offline**, never contact providers or compute embeddings, and emit bounded diagnostics that redact local file paths, apply allowlisted normalization, and perform heuristic canary/credential filtering (not comprehensive DLP; see [Security, Privacy & Portable Exports](security-privacy-and-exports.md)).

### Shared Verified-Join Flags (`inspect`, `compare`, `export`)

When omitted (`dataset` absent), projection operates in `"recorded_inspection"` tier. Supplying `--dataset` or `--builtin` upgrades to `"verified_join"` tier if all supplied bindings strictly match the source artifact:

- `--dataset PATH` / `--builtin NAME`: mutually exclusive source dataset binding.
- `--evaluator {eval-v1,eval-v2}`: optional explicit evaluator (`eval-v2` requires `--reference-profile`; `--evaluation` requires `--evaluator eval-v2` and `--reference-profile`).
- `--reference-profile PATH`: validated `contextra.reference-profile/1` or `/2` file (allowed only with `--evaluator eval-v2`).
- `--evaluation PATH`: validated `contextra.evaluation/1` or `/2` artifact (requires `--evaluator eval-v2` and `--reference-profile`).
- `--pricing PATH`: validated `contextra.pricing/1` file (requires `--dataset`/`--builtin`).
- `--economics PATH`: validated `contextra.economics/1` file (requires `--pricing` and `--dataset`/`--builtin`).

Supplying any join flag without `--dataset`/`--builtin`, or combining join flags with `--from-projection` / `--from-projections` / `--from-comparison`, exits `2` with no silent downgrade.

### `contextra inspect`

```bash
contextra inspect INPUT [--from-projection] [JOIN_FLAGS...] [--format {summary,json,md,csv,html}]
```

- Default mode reads a saved result and projects it once into `contextra.reporting_projection/1` or `/2` for result/4.
- `--from-projection` loads and strictly validates an existing `report.json` projection artifact.
- `--format` selects `summary` (default), `json`, `md`, `csv`, or `html` on stdout.

### `contextra compare`

```bash
contextra compare INPUT INPUT [INPUT ...] \
  [--from-projections] \
  [--strategy-pair BASE:CAND ...] \
  [JOIN_FLAGS...] \
  [--format {summary,json,md,csv,html}] \
  [--output-dir DIR]
```

- Accepts `2..16` inputs (raw results or persisted projection JSONs).
- `--from-projections` forbids join flags and expects persisted `contextra.reporting_projection/1` or `/2` files.
- `--strategy-pair BASE:CAND` may be repeated to compare specific strategy pairs (e.g., `full_context:lexical_rag`). Both strategy names must be non-empty and present in the aligned runs.
- Prints `--format` to stdout by default, or atomically publishes a 5-file portable bundle to non-existing `--output-dir`.

### `contextra export`

```bash
contextra export [RESULT] \
  [--from-projection PROJ_JSON] \
  [--from-comparison CMP_JSON] \
  [JOIN_FLAGS...] \
  --output-dir DIR
```

- Provide **exactly one** of `RESULT`, `--from-projection`, or `--from-comparison`.
- `--output-dir` is required and must **not already exist** (including existing files or symlinks).
- Writes exact 5 files atomically (`report.json`, `report.csv`, `report.md`, `report.html`, `manifest.json`) and verifies the completed directory with `verify_bundle` before returning success.

### `contextra verify`

```bash
contextra verify BUNDLE_DIR [--format {summary,json}]
```

- Inspects `BUNDLE_DIR` safely (`O_NOFOLLOW`, rejecting symlinks, hardlink aliases, extra/missing files, path traversal, size/digest mismatches, and schema/metadata mismatches against `report.json`).
- Outputs verification metadata including explicit `integrity_scope=manifest_consistency_only_not_source_authenticity`.

---

## Scenario Framework & Offline Suite Commands (M6)

### `contextra scenarios list`

```bash
contextra scenarios list [--family FAMILY] [--status {supported,partial,planned,unsupported}] [--format {summary,json}]
```

Lists built-in `ScenarioDefinition` entries and explicit support coverage labels across `REF-001`–`REF-015`.

### `contextra scenarios inspect`

```bash
contextra scenarios inspect SCENARIO_ID \
  [(--dataset DIR | --builtin NAME)] \
  [--dimension KEY=VALUE ...] \
  [--format {summary,json}]
```

Displays a `ScenarioDefinition` contract (`contextra.scenario-definition/1`). When `--dataset` or `--builtin` is provided, checks dataset suitability, measures workload characteristics, validates `--dimension` values (rejecting treatment keys such as `top_k` or `model`), and outputs `ScenarioInstance` (`instance_fingerprint`).

### `contextra scenarios generate`

```bash
contextra scenarios generate SCENARIO_ID \
  --output-dir DIR \
  [--seed INT] \
  [--split {dev,tuning,validation,evaluation}] \
  [--dimension KEY=VALUE ...] \
  [--format {summary,json}]
```

Deterministically materializes a bounded synthetic workload (`manifest.json`, `documents.jsonl`, `questions.jsonl`, `annotations.jsonl`), `reference_profile.json` (`contextra.reference-profile/2`), `scenario_instance.json` (`contextra.scenario-instance/1`), and runnable `config.toml` into a brand-new non-existing `DIR` using disjoint split entity/code pools (with shared sentence templates disclosed in provenance).

### `contextra suite list`

```bash
contextra suite list [--format {summary,json}]
```

Lists reproducible offline benchmark suites (`smoke`, `core`, `cache`, `multilingual`, `code`, and `retrieval`).

### `contextra suite show`

```bash
contextra suite show SUITE_ID [--format {summary,json}]
```

Displays the entries, workloads, strategies, and expected observation counts of a built-in suite without running generation or embedding providers.

### `contextra suite run`

```bash
contextra suite run SUITE_ID --output-dir DIR [--evaluate] [--format {summary,json}]
```

Executes each suite entry offline through `run_experiment` (and `evaluate_result` when `--evaluate` is supplied), refusing existing directories and publishing `suite_summary.json` (`contextra.suite-summary/1`) and `suite_report.md` (plus `retrieval_study.json` and `retrieval_study.md` for `retrieval --evaluate`).

### `contextra suite summary`

```bash
contextra suite summary SUITE_DIR [--verify] [--study FILE] [--output-dir DIR] [--format {summary,json}]
```

Derives (`derive_retrieval_study`) or source-verifies (`--verify`) a `contextra.retrieval-study/1` study summary directly against the executed `retrieval` suite's saved `result/2` and `result/5` artifacts, original datasets, and evaluator profiles.

See the [REF-014 CLI walkthrough](prompt-caching.md#run-ref-014-offline) for cache-aware pricing and portable comparison commands.

## Multilingual workload and language report

The seven `ref004-*-v1` names listed in the [workload walkthrough](getting-started.md#multilingual-ref-004)
and the [schema reference](schemas-and-metrics.md#declared-language-datasets) are
available as built-ins. `scenarios inspect ref-004-multilingual --builtin NAME`
checks exact curated identity and language dimensions. REF-004 uses fixed
resources and has no scenario generator.

```text
contextra suite run multilingual --evaluate --output-dir NEW_DIR
contextra language-report RESULT (--builtin NAME | --dataset DIR)
  [--reference-profile FILE] [--projection FILE] (--output-dir NEW_DIR | --verify FILE)
```

Use a new output directory under an existing parent. For known curated
built-ins, omission of the reference profile selects the packaged profile.
Other datasets require `--reference-profile`. The output is
`language_report.json` and `language_report.md`. The `--verify` operation
recomputes the companion from original sources. Use the same optional
verified-join projection file during derivation and verification. To verify an
ordinary projection directory, use `contextra verify DIR`.

The evaluated suite saves one companion under each condition's `language/`
directory and a paired `language/language_suite.json` and `.md` at suite level.
An unevaluated run reports `omitted_evaluation_not_requested`.

## Code workloads and `code-report` (`REF-007`)

The three `ref007-*-v1` snapshots (`ref007-python-r1-v1`,
`ref007-python-r2-v1`, `ref007-typescript-r1-v1`) are built-ins supporting
`scenarios inspect ref-007-code-understanding --builtin NAME` and the offline
`code` suite (`192` scheduled observations across `full_context`, `lexical_rag`,
`dense_rag`, and `hybrid`).

```text
contextra suite run code --evaluate --output-dir NEW_DIR
contextra code-report RESULT (--builtin NAME | --dataset DIR --reference-profile FILE --code-profile FILE)
  (--output-dir NEW_DIR | --verify FILE)
```

`--output-dir` requires a non-existent destination under an existing parent and
publishes `code-report.json` (`contextra.code-report/1`) and `code-report.md`
exclusively (`O_EXCL`/`O_NOFOLLOW`). Passing `--builtin` forbids explicit
`--reference-profile` or `--code-profile`; custom `--dataset` directories forbid
symlinks and require both `--reference-profile` and `--code-profile`. `code-report`
accepts both legacy `result/1`–`result/4` and schema-2 `contextra.result/5`
artifacts. Exit codes: `0` success, `2` validation/verification/CLI error, `130`
interrupted.

## Retrieval Configuration Experiments (`schema_version = 2` / `contextra.result/5`)

- `contextra run CONFIG --output-dir DIR`: accepts opt-in `schema_version = 2`
  TOML files (`[retrieval]` + single strategy `lexical_rag`, `dense_rag`, or
  `fusion_rag`) and writes `contextra.result/5` + `report.md`.
- `contextra report`, `contextra evaluate --evaluator eval-v2`, and
  `contextra code-report` support `contextra.result/5`.
- Legacy generic `contextra inspect`, `contextra compare`, `contextra export`,
  `contextra economics`, and `contextra language-report` fail closed with exit
  code `2` when given `contextra.result/5` (alone or mixed with `result/1`–`result/4`),
  directing users to `contextra report` and `contextra suite summary`.

## Statistical Analysis (`contextra analyze`, Feature 013 / M10)

Derive or source-verify reproducible finite-workload descriptive summaries, unit/cluster
contrasts, conditional inferential tests (when an external design satisfies every
scientific and technical eligibility requirement), Holm-Bonferroni family adjustments,
rational break-even curves, and observed conditional Pareto frontiers strictly offline:

```text
contextra analyze PLAN.json --source-root DIR --output-dir NEW_DIR [--format summary|json]
contextra analyze PLAN.json --source-root DIR --verify FILE [--format summary|json]
```

- `PLAN.json`: closed `contextra.analysis-plan/1` JSON file (max `1 MiB`, max JSON depth `24`, strict UTF-8 without duplicate keys or non-finite numbers).
- `--source-root DIR`: directory pin under which all relative plan paths (`sources` or `suite`, datasets, profiles, evaluations, pricing, economics, and cluster maps) are resolved without following symlinks or `..` traversals.
- `--output-dir NEW_DIR`: creates a non-existing directory and atomically publishes `analysis.json` (`contextra.statistical-analysis/1`) and context-escaped `analysis.md` (with full rollback if interrupted before commit).
- `--verify FILE`: checks saved `analysis.json` schema, invariants, `content_sha256`, and recomputes everything from original files under `--source-root`, rejecting even coherent rehashed edits.
- `--format summary|json`: emits concise terminal summary (default) or canonical JSON (`analysis.json` payload) on stdout.
- Exit codes: `0` success, `2` invalid flags/plan/source/verification/storage error, `3` `AuthorizationError`, `130` pre-commit `KeyboardInterrupt`.

## Operational Benchmarks (`contextra operate`, Feature 014 / M11)

Execute bounded isolated-lane operational workloads (`REF-013` corpus updates, `REF-014` cache regimes, `REF-015` concurrency, rate limits, opt-in retries, and operational economics), inspect persisted studies, or source-verify study bundles offline:

```text
contextra operate PLAN.json --source-root DIR --output-dir NEW_DIR [--format summary|json] [--authorize-external] [--authorize-corpus-transmission] [--authorize-repeated-sends] [--authorize-loopback-http]
contextra operate PLAN.json --source-root DIR --verify STUDY.json [--format summary|json]
contextra operate --inspect STUDY.json [--format summary|json]
```

- `PLAN.json`: closed `contextra.operational-plan/1` JSON file (max `1 MiB`, max JSON depth `24`, strict UTF-8 without duplicate keys, non-finite numbers, or booleans as integers).
- `--output-dir NEW_DIR`: exclusively creates a new bundle directory and atomically publishes `study.json` (`contextra.operational-study/1`), context-escaped `study.md`, contained `children/<alias>/result.json`, and `publication_marker.json` with ownership-safe pre-commit rollback.
- `--verify STUDY.json`: re-reads the study bundle separated from `--source-root` via descriptor-pinned byte admission without path reopening, verifies `publication_marker.json` and child SHA-256 bindings, reconstructs the expected condition/epoch/lane/slot grid from plan and datasets, checks child effective configs, preparation counts across all batches/repetitions, terminal attempt usage/duration against child observations, re-evaluates child results (`eval-v1`, `eval-v2`, `code-exact-v1`) against original sources, and recomputes all diffs, sweeps, type-7 quantiles, and rational costs (`OperationsError` on coherent rehashed contradictions).
- `--inspect STUDY.json`: standalone schema, domain, canonical ordering, contiguous ordinal, interval containment, economics sum, and `content_sha256` verification (`source_binding_tier = "schema_digest_only_unverified"`); cannot be combined with execution, verification, or authorization flags.
- `--authorize-*` flags: explicit invocation-time external consent layered on top of condition `config` and plan `external_disclosure` flags; `--verify` rejects authorization flags.
- Exit codes: `0` complete success / `--inspect` / `--verify`, `2` invalid flags/plan/matrix/source/tamper/publication error (`OperationsError`), `3` missing `AuthorizationError`, `130` cooperative `KeyboardInterrupt` (including safe `valid_partial` study drain).

## Security & Trust Workloads (`contextra trust`, Feature 015 / M12)

Execute bounded offline synthetic trust evaluations (`K01`–`K08` across `full_context`, `lexical_rag`, offline `dense_rag`, and `hybrid`), inspect persisted trust bundles, or verify study artifacts against original admitted sources:

```text
contextra trust PLAN.json --source-root DIR --output-dir NEW_DIR [--format summary|json]
contextra trust PLAN.json --source-root DIR --verify STUDY.json [--format summary|json]
contextra trust --inspect STUDY.json [--format summary|json]
```

- Notice there are zero external-provider or network flags on `contextra trust`: execution is strictly offline (`synthetic_only = true`, built-in `extractive-v1` and `hash-bow-v1` only).
- `PLAN.json`: closed `contextra.trust-plan/1` JSON file (max `1 MiB`, max JSON depth `16`, strict UTF-8 without duplicate keys, non-finite numbers, or booleans as integers).
- `--output-dir NEW_DIR`: creates a non-existing sibling directory outside `--source-root` via private `0o700` staging (`O_CREAT | O_EXCL | O_NOFOLLOW` `0o600` files) and promotes the exact 3-file portable bundle (`study.json` `contextra.trust-study/1`, sanitized `study.md`, `publication_marker.json`) via exclusive rename after scanning serialized outputs for prohibited synthetic markers.
- `--inspect STUDY.json`: standalone schema, ordinal/slot/claim/lifecycle consistency, `content_sha256`, and metric derivation check (`source_binding_tier = "schema_digest_only_unverified"`); cannot be combined with `PLAN.json`, `--source-root`, `--output-dir`, or `--verify`.
- `--verify STUDY.json`: enforces symlink-free `source_root` and bundle root separation, exact 3-file allowlist, `publication_marker.json` JSON/Markdown digests, reconstructs expected views/aliases/configs/slot-keys/pair-keys and source-derived evidence availability from admitted bytes, recomputes all `K01`–`K08` metrics from primitive ledgers, and sets `source_binding_tier = "verified_sources_recorded_response_evidence"` (rehashed contradictions fail cleanly with `TrustError`, while unretained raw response text and detector hits are explicitly documented as recorded-evidence rather than replayed).
- Exit codes: `0` complete success / `--inspect` / `--verify`, `2` invalid flags/plan/bounds/source/tamper/publication error (`TrustError`), `3` `AuthorizationError` or `publication_state == "invariant_failed"` (pre-dispatch policy guard block), `130` `KeyboardInterrupt` (writing `valid_partial` bundle if interrupted mid-execution, or no bundle on preflight interrupt).

## Expanded Catalogue Companion (`contextra catalogue`, Feature 016 / M13)

Derive, atomically publish, or source-verify `contextra.catalogue-report/1` companions for `REF-010`, `REF-012`, and `REF-006` under `catalogue-exact-v1`:

```text
contextra catalogue RESULT (--builtin NAME | --dataset DIR --reference-profile FILE --catalogue-profile FILE) [--layout FILE] [--pricing FILE] (--output-dir NEW_DIR | --verify FILE)
```

- `--builtin NAME`: binds a curated built-in dataset (`ref010-temporal-v1`, `ref012-long-table-v1`, or `ref006-two-hop-v1`) alongside its packaged `reference-profile/2`, `catalogue-profile/1`, and intrinsic `layout.json` (when applicable); rejects explicit `--reference-profile`, `--catalogue-profile`, or `--layout`.
- Custom `--dataset DIR` mode forbids symlinks and requires both `--reference-profile` (`contextra.reference-profile/2`) and `--catalogue-profile` (`contextra.catalogue-profile/1`), plus `--layout` for `REF-010` / `REF-012`.
- Optional `--pricing FILE` (`contextra.pricing/1`) computes scoped `exact_success_cost` via retrospective `eval-v2` economics without inventing missing or unpriced costs (`unavailable` whenever pricing leaves rates missing or `exact_successes == 0`).
- `--output-dir NEW_DIR`: exclusively writes `catalogue-report.json` and context-escaped `catalogue-report.md` (`O_CREAT | O_EXCL | O_NOFOLLOW`); `--verify FILE` strictly recomputes digests and checks original sources (`verified_original_source_join`).
- Also see `contextra suite show catalogue` and `contextra suite run catalogue --evaluate --output-dir DIR` for the deterministic 4-entry, 120-slot offline catalogue suite (112 completed, 8 `full_context` `incompatible`). Exit codes: `0` success, `2` validation/verification/CLI error, `130` interrupted.
