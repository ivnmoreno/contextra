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
contextra validate-dataset --builtin {reference-v1,semantic-v1}
```

Validates `manifest.json`, `documents.jsonl`, `questions.jsonl`, and `annotations.jsonl`. Exactly one of `PATH` or `--builtin` must be provided.

### `contextra run`

```bash
contextra run CONFIG --output-dir DIR [--builtin NAME]
```

Loads a validated TOML configuration, optionally overrides `[dataset]` with `--builtin`, executes configured strategies through a shared sequential runner, reserves a unique `<run_id>` directory under `DIR`, and writes `result.json` and `report.md`. Never makes implicit network calls when `authorize_external_requests = false`.

### `contextra report`

```bash
contextra report RESULT
```

Loads any `contextra.result/1`, `/2`, or `/3` artifact and prints the legacy Markdown summary without re-executing strategies or requiring the original dataset.

### `contextra evaluate`

```bash
contextra evaluate RESULT \
  --evaluator eval-v2 \
  --reference-profile PROFILE \
  (--dataset DIR | --builtin NAME) \
  --output-dir DIR
```

Evaluates an existing saved result offline under `eval-v2` using a complete, dataset-bound `contextra.reference-profile/1` file, writing `evaluation.json` and `evaluation.md` into `DIR`.

### `contextra economics`

```bash
contextra economics RESULT \
  --pricing PRICING \
  (--dataset DIR | --builtin NAME) \
  --evaluator {eval-v1,eval-v2} \
  [--reference-profile PROFILE --evaluation EVAL_JSON] \
  --output-dir DIR
```

Derives retrospective `contextra.economics/1` cost accounting (`complete_total`, `known_subtotal`, `cps`, and Hybrid route breakdowns). Under `eval-v2`, both `--reference-profile` and `--evaluation` are required; under `eval-v1`, both must be omitted.

---

## Reporting, Comparison & Portable Export Commands (M5)

`inspect`, `compare`, `export`, and `verify` run **100% offline**, never contact providers or compute embeddings, and use sanitized diagnostics that strip local file paths and raw error/canary tokens.

### Shared Verified-Join Flags (`inspect`, `compare`, `export`)

When omitted (`dataset` absent), projection operates in `"recorded_inspection"` tier. Supplying `--dataset` or `--builtin` upgrades to `"verified_join"` tier if all supplied bindings strictly match the source artifact:

- `--dataset PATH` / `--builtin NAME`: mutually exclusive source dataset binding.
- `--evaluator {eval-v1,eval-v2}`: optional explicit evaluator (`eval-v2` requires `--reference-profile`; `--evaluation` requires `--evaluator eval-v2` and `--reference-profile`).
- `--reference-profile PATH`: validated `contextra.reference-profile/1` file (allowed only with `--evaluator eval-v2`).
- `--evaluation PATH`: validated `contextra.evaluation/1` artifact (requires `--evaluator eval-v2` and `--reference-profile`).
- `--pricing PATH`: validated `contextra.pricing/1` file (requires `--dataset`/`--builtin`).
- `--economics PATH`: validated `contextra.economics/1` file (requires `--pricing` and `--dataset`/`--builtin`).

Supplying any join flag without `--dataset`/`--builtin`, or combining join flags with `--from-projection` / `--from-projections` / `--from-comparison`, exits `2` with no silent downgrade.

### `contextra inspect`

```bash
contextra inspect INPUT [--from-projection] [JOIN_FLAGS...] [--format {summary,json,md,csv,html}]
```

- Default mode reads a `contextra.result/1|2|3` file and projects it once into `contextra.reporting_projection/1`.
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
- `--from-projections` forbids join flags and expects persisted `contextra.reporting_projection/1` files.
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
