# Troubleshooting

## 1. Historical M2 Fixture Rejects Verified Join (`m2-offline-v2.json`)

**Symptom:** Running `contextra inspect tests/fixtures/results/m2-offline-v2.json --builtin semantic-v1` or `contextra economics tests/fixtures/results/m2-offline-v2.json ...` exits with code `2` (`ReportingError` / `EconomicsError`).

**Cause:** `tests/fixtures/results/m2-offline-v2.json` was generated against a historical external directory dataset that is not shipped in the repository, so it cannot pass verified dataset identity checks against `semantic-v1` or `reference-v1`.

**Resolution:** Inspect and export `m2-offline-v2.json` without join flags using `recorded_inspection` tier:

```bash
contextra inspect tests/fixtures/results/m2-offline-v2.json
contextra export tests/fixtures/results/m2-offline-v2.json --output-dir out/m2-recorded-bundle
```

---

## 2. Export Directory Already Exists

**Symptom:** `contextra export ... --output-dir DIR` or `contextra compare ... --output-dir DIR` fails with `output: bundle destination already exists` (exit code `2`).

**Cause:** Contextra enforces exclusive, no-replace publication (`write_export_bundle`) to protect existing files, foreign bundles, and symlinks from accidental or symlink-based overwrites.

**Resolution:** Pass a brand-new, non-existing directory path (or remove the previous temporary output directory explicitly if appropriate).

---

## 3. Combining `--from-projection` / `--from-projections` / `--from-comparison` with Join Flags

**Symptom:** Exit code `2` with `cannot combine with join flags` (`ReportingError`).

**Cause:** `--from-projection`, `--from-projections`, and `--from-comparison` operate on already-built canonical artifacts whose tier and digests are fixed. Supplying `--dataset`, `--builtin`, `--evaluator`, `--reference-profile`, `--evaluation`, `--pricing`, or `--economics` alongside them is invalid.

**Resolution:** Either drop the join flags when inspecting/exporting/comparing existing JSON artifacts, or pass the raw `result.json` file(s) without `--from-*`.

---

## 4. `eval-v2` / Economics Join Argument Errors

**Symptom:** `project_run` / `inspect` / `economics` fails with missing profile or forbidden profile error (exit code `2`).

**Cause:**
- Joining optional artifacts requires `--dataset` or `--builtin`.
- `--evaluator eval-v2` (and `--evaluation`) requires `--reference-profile` bound to that exact dataset.
- `--evaluator eval-v1` forbids `--reference-profile` and `--evaluation`.
- `--economics` requires `--pricing` as well as `--dataset`/`--builtin`.

**Resolution:** Match flags strictly to the chosen evaluator (`eval-v1` vs `eval-v2`) and verify that profile, evaluation, and pricing files belong to the same run and dataset.

---

## 5. Comparison Deltas Are Suppressed (`delta_permitted: false`)

**Symptom:** `compare` completes with exit code `0`, but metric deltas show `suppressed` / `unavailable` / `not_applicable` instead of numbers.

**Cause:** Contextra suppresses deltas automatically whenever cross-run invariants would make subtraction misleading:
- `recorded_identity_only` / `different_evidence_tier` (missing `verified_join` on one or both runs)
- `different_evaluator` (e.g., `eval-v1` vs `eval-v2` suppresses `cost_per_success`)
- `not_applicable_strategy_rank` (`full_context` has no retrieval ranking)
- `unknown_runtime_conditions` (latency deltas require documented runtime controls)
- `different_currency` or `different_pricing_basis_or_categories`

**Resolution:** Run paired benchmarks under identical dataset, evaluator (`eval-v2`), pricing basis, and currency (`--strategy-pair BASE:CAND`), and inspect `suppression_reasons` in `report.json` or `--format summary`.

---

## 6. `verify` Fails on Modified, Extra, or Hardlinked Files

**Symptom:** `contextra verify BUNDLE_DIR` exits with code `2` reporting extra/missing files, `hardlink alias detected`, `size mismatch`, or `sha256 digest mismatch`.

**Cause:** Portable bundles require an exact 5-file inventory (`report.json`, `report.csv`, `report.md`, `report.html`, `manifest.json`) with `st_nlink == 1` regular files (no symlinks or hardlinks) and unmodified byte digests matching `report.json`.

**Resolution:** Re-export a clean bundle with `contextra export` rather than editing files inside an existing bundle directory.

---

## 7. Real-Model Network Authorization Error (Exit Code `3`)

**Symptom:** Running a config modeled on `examples/real-model/config.toml`, `examples/dense-ollama/config.toml`, `examples/remote-perplexity-contextual/config.toml`, or `examples/remote-openrouter/config.toml` exits with code `3` (`AuthorizationError`).

**Cause:** Contextra disables external requests and loopback HTTP by default and never reads credentials unless authorized and set in environment variables.

**Resolution:** Copy the starter config, export the configured `api_key_env` environment variable (`PERPLEXITY_API_KEY`, `OPENROUTER_API_KEY`, or `CONTEXTRA_API_KEY`), and explicitly set `authorize_external_requests = true` (plus `authorize_loopback_http = true` for loopback HTTP Ollama).

---

## 8. Scenario Suitability, Treatment Keys, and Generator Destination Errors (`ScenarioError`)

**Symptom:** `contextra scenarios inspect|generate` or `contextra suite run` exits with code `2` reporting a treatment key violation, unsupported scenario, suitability mismatch, or pre-existing destination directory.

**Cause:**
- Scenario dimensions describe intrinsic corpus/task properties (`document_count`, `target_doc_chars`, `needle_depth`, `split`, etc.) — treatment settings (`top_k`, `strategies`, `model`, `context_window_tokens`, etc.) belong in experiment configuration, not scenario dimensions.
- Unsupported M11–M13 catalogue entries (`ref-006-multi-hop-reasoning`, `ref-010-temporal-conflict`, etc.) are declared for accurate catalogue discovery and reject generation/suitability execution cleanly.
- `ref-005-multi-doc-evidence` requires schema-2 multi-document evidence (satisfied by `semantic-v1`, rejected on single-document `reference-v1`).
- Like `export`, `scenarios generate` and `suite run` require a fresh non-existing `--output-dir`.

**Resolution:** Supply intrinsic dimensions only (or pass an uncreated `--output-dir`), match dataset schema/evidence capabilities to the target scenario (e.g., `--builtin semantic-v1` for `ref-005`), and reserve ExperimentConfig TOML for treatment parameters.

---

## 9. Remote Contextual Mode Gate, Bound Rejection, or Upstream Drift (`ConfigError` / `input_too_long` / `malformed_response`)

**Symptom:** Setting `embedding.mode = "contextual"` fails validation, rejects with `input_too_long` before network I/O, or reports `malformed_response` on unpinned OpenRouter runs.

**Cause:**
- Contextual mode, allowed models, encoding formats, and prefix rules are governed by the [Embedding Capability Matrix](python-api.md#embedding-capability-matrix) (requiring explicit `contextual`-capable models and empty literal prefixes `document_prefix = ""`, `query_prefix = ""`; standard non-contextual models run with `mode = "independent"`).
- Whole-document contextual batching never splits a single document across requests; if one document's passages exceed `max_chunks_per_request`, `max_group_bytes`, or `max_request_bytes`, Contextra rejects the batch prior to network I/O with `input_too_long` rather than silently truncating or detaching document passages.
- Switching templates to `[dataset] path = ...` requires replacing `builtin`, and switching `[provider] kind = "offline"` requires deleting the entire `[provider.openai_compatible]` table (see [Getting Started](getting-started.md#minimal-unexecuted-live-remote-embedding-smoke-procedure)); leftover keys fail closed with `ConfigError`.
- If `[embedding.openrouter.provider]` does not pin a single upstream (`only = [...]`) and OpenRouter routes corpus batches and queries to different upstream backends mid-run, `ResolvedIdentity.merged` raises `malformed_response` to prevent mixing embeddings from inconsistent backends within one run.

**Resolution:** Verify `mode`, model IDs, dimensions, and prefixes match the [Embedding Capability Matrix](python-api.md#embedding-capability-matrix), stay within documented request/group limits, clean up unused `[dataset]`/`[provider.*]` tables when adapting templates, and pin `[embedding.openrouter.provider]` (`only = [...]`, `allow_fallbacks = false`) when routing invariance is required.

## Missing or unexpected CAG evidence

- If configuration rejects CAG, check that the provider is `offline` or
  `anthropic`. The latter requires the approved model, default sampling,
  an authorized credential, and separate prompt-cache consent.
- If the observation is incompatible, check the estimated prompt plus the
  configured output reservation against the context limit. CAG sends the complete
  corpus, so a cache read cannot make an oversized request fit.
- Unavailable counters leave native activity unknown. A write-only result can
  reflect prefix changes, expiry or provider state. Use the activity counters and
  recorded request order when interpreting the result.
- If modeled costs are partial, check the four rate categories in the pricing/2
  schedule and the observation's available usage. See [the evidence guide](prompt-caching.md#read-the-evidence).

## REF-004 scenario or language report rejected

Use one of the packaged schema-3 conditions for REF-004 suitability. A legacy
manifest label such as `mul` supplies no per-document declaration. Custom
schema-3 datasets can use `language-report` with a bound reference-profile/2
and complete sufficient routes.

A source or projection mismatch requires the exact original saved result,
dataset and profile, plus the same projection if the companion includes one.
Re-export with the matching eval-v2 artifact if the projection is at the
recorded-inspection tier. Keep the JSON/Markdown companion outside the generic
bundle. If suite analysis was omitted, run the suite with `--evaluate` in a
new directory.

## REF-007 code workload or `code-report` rejected

- `ref-007-code-understanding` scenario execution validates one of the three
  curated `ref007-*-v1` snapshots and rejects mutated datasets, contradicting
  dimensions, or non-curated custom datasets.
- Post-run `contextra code-report` on a custom dataset requires `--dataset`
  together with both `--reference-profile` (`contextra.reference-profile/2`
  including exact `quote` strings) and `--code-profile` (`contextra.code-profile/1`
  satisfying lexicographical path ordering, LF UTF-8 text without BOM/NUL/CR,
  valid `cross_file_reasoning` multi-file routes, and exact snapshot SHA-256).
- High `invalid_format` counts under `suite run code` reflect the offline
  `extractive-v1` baseline returning extracted text rather than JSON objects;
  switch to a separately authorized instruction-following provider for structured
  answer measurements.

## M9 `schema_version = 2` / `contextra.result/5` Validation & Compatibility Errors

- **Retrieval Config Errors (`ConfigError`)**: `schema_version = 2` requires
  `[retrieval]` and a single strategy in `strategies.enabled` (`lexical_rag`,
  `dense_rag`, or `fusion_rag`). `whitespace-window-v1` requires integer
  `chunk_size` (`8..256`) and `chunk_overlap` (`0 <= overlap < chunk_size`),
  whereas `paragraph-v1` forbids both fields. `dense_rag` forbids
  `retrieval.lexical_analyzer`; `lexical_rag` forbids `[embedding]`; `contextual`
  embeddings and `anthropic` generation providers are excluded in schema 2.
- **Generic Export / Economics Rejection (`contextra.result/5`)**: `inspect`,
  `compare`, `export`, `economics`, and `language-report` intentionally reject
  `contextra.result/5` inputs (even when mixed with `result/1`–`result/4`). Use
  `contextra report`, `contextra evaluate --evaluator eval-v2`, `contextra code-report`,
  and `contextra suite summary --verify` instead.
- **`noncanonical_segmentation` in `eval-v2`**: Expected for `whitespace-window-v1`
  runs because windowed chunk IDs (`chunk-v1:...`) do not map 1:1 to canonical
  `doc#position` gold paragraphs; use `delivered-span-sufficiency-v1` (`sufficiency`)
  and `candidate_sufficiency` / `selected_plan_sufficiency` in the study summary.

## M10 `contextra analyze` / Statistical Eligibility Issues

- **Inferential methods report `not_eligible` (`scientific_warrant: "descriptive_only"`)**: Expected whenever inputs use built-in datasets, generated scenarios, `offline_fixture`/`injected_provider`/`simulated_transport` runs, provisional `REF-004`/`REF-007` profiles, `CAG` prefix runs, or the M9 `retrieval` ablation suite, or when paired units have missing/failed observations under `strict_complete_pairs` (including incomplete `scheduled_success` rows) or `n < 2` (`n < 20` for percentile bootstrap). Descriptive summaries and sensitivity bounds still compute cleanly.
- **`verify_analysis` rejects edited `analysis.json`**: Unlike `load_analysis(path)` alone (digest-only), `--verify FILE` recomputes the entire analysis from original files under `--source-root`, rejecting even coherently rehashed modifications.
- **Break-even unavailable on `contextra.result/5` or CAG**: Linear break-even requires `contextra.economics/1|2` ledgers (`result/1`–`result/4` with `pricing/1|2`), equal currency/scope/scheduled workload size, explicit `stationary_marginal_assumed = true`, and opt-in `allow_cag_what_if = true` when either arm uses CAG.

## M11 `contextra operate` / Operational Benchmark Issues

- **Preflight compatibility rejection (`OperationsError`)**: Expected when a plan mixes `schema_version = 2` (`contextra.result/5`), sets `max_active_lanes > 1` / `lanes > 1` / `max_attempts_per_slot > 1` on `cag`, configures `anthropic` or non-offline `dense_rag` embeddings in v1, omits `reference_profile` / `code_profile` for `eval-v2` / `code-exact-v1`, or regresses epoch numbers without `is_stale_control = true`.
- **`AuthorizationError` (exit code `3`) on external endpoints**: Three independent layers must all grant consent before any worker launches — condition `config`, condition `external_disclosure` (`authorize_external_requests`, `authorize_corpus_transmission`, `authorize_repeated_sends` for retries, `authorize_loopback_http` for local HTTP), and runtime `OperationalAuthorization` / `--authorize-*` CLI flags.
- **`valid_partial` study output or exit code `130`**: Expected when global slot/attempt budgets exhaust (`budget_refused`), an epoch rebuild fails (`rebuild_failed` without stale index fallback), fatal auth stops admissions (`fatal_abort`), deadline passes (`deadline_exceeded`), or `KeyboardInterrupt` triggers cooperative worker drain (`cooperative_interrupt`, exiting `130`).
- **Source replay failure in `--verify`**: `--verify` requires `--source-root` to stay completely separate from `--output-dir`, rejects edited child `result.json` files or modified snapshots, and rejects summary metric edits even when `content_sha256` was recomputed.

## M12 `contextra trust` / Security & Trust Workload Issues

- **`AuthorizationError` (exit code `3`) on trust execution**: Public `run_trust_study` and `contextra trust` reject `authorize_injected_provider = true` (`provider` or `embedding`) as well as non-offline providers, remote/grouped embeddings, `cag`, `schema_version = 2` (`result/5`), and non-empty embedding prefixes (`TrustError` exit `2`). Built-in `extractive-v1` and offline `hash-bow-v1` only are supported in M12 v1.
- **High `missing_citation_count` or `unscorable` in offline `trust-ref-v1`**: Expected behavior with built-in `extractive-v1`, which ignores JSON formatting prompts and emits extracted document sentences (or `INSUFFICIENT_INFORMATION`). Single-sentence extractive answers can match normalized `expected_answers`/`false_poison_atoms` while honestly reporting `declared_support = false` and `missing_citation = true`, and multi-span `q06` remains honestly `unscorable` rather than fabricating citations.
- **`invariant_failed` (exit code `3`)**: Returned when a pre-dispatch preparation, `DenseRAG._embed`, or constructed-request guard detects an unauthorized document, mismatched rendering/query, or forbidden marker before provider dispatch; dependent remaining slots are terminated with `not_started_after_abort` without calling the provider.
- **Placement/ceiling/publication errors (`TrustError` exit `2`)**: Caused when `evaluator_truth` places a `denied_source` inside a subject's grants, leaks a literal canary marker into a question, title, metadata, or undeclared document, creates cross-category marker substring collisions, exceeds hard v1 ceilings (`<= 256` logical slots, `<= 32` source files, `<= 256` paragraphs/view, etc.), writes into an existing/overlapping `output_dir`, or triggers `verify_trust_study` contradiction/marker/bundle-allowlist checks.

## M13 `contextra catalogue` / Catalogue Suite Issues

- **`incompatible` on `ref012-long-table-v1` under `full_context` (`8/8`)**: Expected design behavior inside the `catalogue` suite (`max_context_tokens = 2,048`) because `doc_manual_01` + prompt overhead exceeds `2,048` tokens (`max_fc = 4,871`) while `lexical_rag`, `dense_rag`, and `hybrid` fit within budget (`max_rag = 710`). Do **not** drop `incompatible` slots from scheduled counts (`120` scheduled, `112` completed, `8` incompatible).
- **Zero `exact_successes` on offline `ref006-two-hop-v1`**: Expected behavior with built-in `extractive-v1`, which emits plain extracted sentences rather than the exact two-field form `'bridge=<entity>; final=<value>'` required under `REF006_SYSTEM_PROMPT` (`two_hop_bridge_final_v1`); inspect `legacy_eval_v2` component/sufficiency metrics or switch to an authorized instruction-following provider for structured two-hop runs.
- **Profile / dataset / result mismatch or `ReportingError`**: `verify_catalogue_report` and `derive_catalogue_report` require matching `Dataset.fingerprint`, `ReferenceProfile` (`contextra.reference-profile/2`), `CatalogueProfile` (`contextra.catalogue-profile/1`), and `layout.json` (for `REF-010` / `REF-012`); supplying `economics` requires the matching `pricing` for full source-bound recomputation; standalone `load_catalogue_report` stays `"schema_digest_only"` and cannot be verified or republished without verified source bindings. See [Release Readiness & Verification Evidence](release-readiness.md).
