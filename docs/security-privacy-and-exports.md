# Security, Privacy & Portable Exports

Contextra treats all corpus documents, retrieved passages, questions, provider responses, configurations, and result artifacts as untrusted input.

## 1. Default Portable Bundle Isolation

Default exports (`report.json`, `report.csv`, `report.md`, `report.html`, `manifest.json`) are designed to omit sensitive or evaluator-only raw strings:

- **Isolated / Omitted by Default**:
  - Raw corpus document text, passage text, document IDs, and passage IDs.
  - Raw question text, question IDs, expected answers, annotations, categories, and gold quotes.
  - Generated model answers and system prompts.
  - Free-form raw provider names, provider labels, model strings, embedding model identifiers, API key env variable names, endpoint URLs, and raw run/dataset/profile/pricing identifiers (`pricing_id`, `basis_description`, `fixed_charges.charge_id`, and `bindings.*.model` are omitted from `pricing_scope`, which retains only non-identifying basis kind, binding status/unused flags, rates, triggers, and normalized assumptions).
  - Arbitrary raw error diagnostics, secret/Bearer tokens, or untrusted limitation text (`reason_code`, `strategy_differences`, `contextra_version_token`, `currency`, and cost categories normalize strictly against closed allowlists; unrecognized values map to closed redaction markers such as `recorded_reason_redacted`, `recorded_strategy_difference_redacted`, `version_redacted`, `UNK`, and `redacted_category`; `limitations[]` entries must match trusted internal `(code, text)` definitions verbatim).
  - Local filesystem paths and environment variables. Furthermore, `project_run` reads `source` and file-backed optional artifacts once into private temporary snapshots so concurrent file mutation cannot mix different bytes into verified joins.

## 2. Safe Aliasing & Linkage Digest Disclosure

Portable outputs substitute deterministic, report-local ordinal aliases (`run-001`, `dataset-001`, `q-001`, `model-001`, `provider-001`, `profile-001`, `pricing-001`).

- **`match_digests` Disclosure**: Cross-run comparison uses domain-separated SHA-256 digests (`match_digests`, `question_match_digest`) so runs can be paired structurally without exposing raw identifiers. As disclosed in `limitations[]` (`code="match_digests_linkage_disclosure"`), digests allow equality linkage across reports containing the same hidden identifier and do **not** provide cryptographic anonymization or general DLP against low-entropy secrets.

## 3. Format-Specific Injection Defenses

### CSV (`render_projection_csv` / `render_comparison_csv`)

- **Formula Neutralization**: Text cells beginning with formula triggers (`=`, `+`, `-`, `@`) or leading ASCII whitespace/control characters (`\t`, `\r`, `\n`, space, C0 controls) before/including triggers are prefixed cleanly with a single quote `'`.
- **Signed Numerics Preserved**: Every non-empty typed numeric CSV slot enforces strict canonical decimal syntax (`_require_decimal_str`), preventing formula triggers from entering numeric columns while keeping signed decimals (such as `"-0.000014"`) unprefixed for spreadsheet tools.
- **RFC-4180 & Bounds**: Strict UTF-8 CSV quoting, `MAX_CELL_TEXT_CHARS = 4096`, `MAX_REPORTING_ROWS = 500000`, `MAX_CSV_BYTES = 33554432`.

### Markdown (`render_projection_markdown` / `render_comparison_markdown`)

- Context-escaped Markdown cells neutralize pipes (`|`), backticks, angle brackets, underscores/brackets, and line breaks so untrusted input cannot break tables or inject HTML/links.
- Enforces `MAX_MARKDOWN_BYTES = 16777216`.

### Static Offline Accessible HTML5 (`render_projection_html` / `render_comparison_html`)

- **Strict CSP**: Embedded `<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline';">` blocks all inline `<script>`, external CSS/JS/font/image fetches, frames, and network beacons.
- **Zero JavaScript & Zero Remote URLs**: No `<script>` tags, no `on*=` attributes, no `javascript:` URIs, no third-party CDN assets.
- **Accessible Charts & Tables**: Inline `<svg aria-hidden="true">` visualizations pair side-by-side with semantic `<th scope="col|row">` HTML tables for screen readers.
- Enforces `MAX_HTML_BYTES = 33554432`.

## 4. Exclusive POSIX Publication & Verification

### `write_export_bundle` / `contextra export`

1. Validates/renders all 4 content files plus canonical `manifest.json` (`contextra.export_bundle/1`) in memory against finite limits (`MAX_PROJECTION_JSON_BYTES`, `MAX_MANIFEST_BYTES`, `MAX_PATH_COMPONENT_CHARS`, `MAX_BUNDLE_FILES = 5`).
2. Checks destination does **not** already exist via `lstat()` (`O_NOFOLLOW`) — never overwrites existing directories, regular files, or dangling symlinks.
3. Creates the target directory exclusively (`mkdir(..., exist_ok=False)`), opens `dir_fd` with `O_DIRECTORY | O_NOFOLLOW`, writes members with `O_CREAT | O_EXCL | O_NOFOLLOW` + `fsync`, writes staging `.manifest.json.tmp`, and atomically commits `manifest.json` via `os.link(..., follow_symlinks=False)`.
4. Pre-commit failures/cancellations remove staging files and never leave a committed `manifest.json`. Post-link cleanup removes `.manifest.json.tmp`, and `write_export_bundle` runs `verify_bundle` on the destination before returning; if a cleanup failure leaves `.manifest.json.tmp` on disk or post-publication verification fails, publication raises `ReportingError` (`exit 2`) rather than reporting false success.

### `verify_bundle` / `contextra verify`

- Opens `bundle_dir` and members safely with `O_NOFOLLOW`, rejects directories containing anything other than the exact 5 expected files, rejects symlinks and hardlink aliases (`st_nlink != 1`), rejects path traversal (`../`) or oversized members, verifies byte size and SHA-256 of every file in `manifest.json`, and re-validates `report.json` against strict schemas and manifest metadata.
- **Explicit Integrity Scope**: `integrity_scope` is fixed to `"manifest_consistency_only_not_source_authenticity"`. `verify_bundle` proves internal consistency of the 5-file bundle against `manifest.json`; it does not replace cryptographic signatures or external origin authentication.

## 5. Bounded Input Protection & No-Execution Guarantee

| Limit Constant | Default Bound |
|---|---|
| `MAX_REPORTING_SOURCE_BYTES` | 536,870,912 (512 MiB) |
| `MAX_REPORTING_ARTIFACT_BYTES` | 805,306,368 (768 MiB) |
| `MAX_PROJECTION_JSON_BYTES` | 67,108,864 (64 MiB) |
| `MAX_CSV_BYTES` | 33,554,432 (32 MiB) |
| `MAX_MARKDOWN_BYTES` | 16,777,216 (16 MiB) |
| `MAX_HTML_BYTES` | 33,554,432 (32 MiB) |
| `MAX_MANIFEST_BYTES` | 1,048,576 (1 MiB) |
| `MAX_REPORTING_DEPTH` | 24 |
| `MAX_COMPARE_RUNS` | 16 |
| `MAX_POPULATION_QUESTIONS` | 100,000 |
| `MAX_REPORTING_ROWS` | 500,000 |
| `MAX_BUNDLE_FILES` | 5 |
| `MAX_CELL_TEXT_CHARS` | 4,096 |
| `MAX_PATH_COMPONENT_CHARS` | 255 |
| `MAX_SCENARIO_BYTES` | 1,048,576 (1 MiB) |
| `MAX_SUITE_BYTES` | 4,194,304 (4 MiB) |
| `MAX_GENERATED_DOCS` | 2,000 |
| `MAX_GENERATED_QUESTIONS` | 500 |
| `MAX_GENERATED_CORPUS_BYTES` | 4,194,304 (4 MiB) |

All reporting JSON parsers use strict UTF-8 decoding, reject duplicate JSON keys, reject non-finite numbers (`NaN`, `Infinity`), and reject surrogates. `inspect`, `compare`, `export`, `verify`, `scenarios list|inspect|generate`, and offline `suite run` never open sockets, load credentials from environment variables, or contact external endpoints.

## 6. M6 Scenario Split Isolation, Ground-Truth Isolation & Exclusive Publication

- **Ground-Truth `sufficient_routes` Isolation**: DNF `sufficient_routes` spans exist strictly inside evaluator-only `contextra.reference-profile/2` artifacts. Execution configs, corpus manifests (`manifest.json`), retrieval indexes, prompts, and `result.json` outputs never receive or leak `sufficient_routes`.
- **Disjoint Split Entity & Code Pools (with Shared Templates)**: `generate_scenario_dataset(..., split=...)` partitions document/question identifiers, split prefixes, code numeric ranges, facility bays, equipment items, marker labels, and supervisor entities across `"dev"`, `"tuning"`, `"validation"`, and `"evaluation"`, guaranteeing distinct full documents, questions, and expected answer entities/codes across splits even at identical seeds. However, underlying sentence templates, question framing, function words, and shared administrative filler sentences remain intentionally shared across splits, so token-level lexical overlap across splits is non-zero (`shared_prose_templates_across_splits`); synthetic splits do not isolate structural template phrasing.
- **Exclusive Materialization**: `write_generated_dataset` and `run_suite` reserve non-existing target directories (`exist_ok=False`) and publish files via `O_CREAT | O_EXCL | O_NOFOLLOW`, rejecting symlink destinations or existing directories.

## 7. Remote Embedding Privacy and Bounded Metadata Checks

- **Independent Opt-In & Credential Handling**: Remote embedding adapters (`perplexity` and `openrouter`) require explicit `authorize_external_requests = true` independently from generation authorization, load secrets strictly from configured environment variables (`PERPLEXITY_API_KEY`, `OPENROUTER_API_KEY`), and omit credentials, request/response bodies, and arbitrary provider error strings from configuration snapshots, `EmbeddingError` diagnostics, and persisted artifacts.
- **Bounded Metadata Validation & Heuristic Run-Scoped Canary Detection**:
  - Response identity and routing metadata (`resolved_model`, `digest`, `version`, `tokenizer`, `upstream_provider`, `request_id`) are validated against bounded non-whitespace ASCII rules (`1..256` printable ASCII characters `33..126`; OpenRouter routing options restricted to `only`, `order`, `allow_fallbacks`, `require_parameters`, `data_collection`, `zdr`).
  - `DenseRAG` maintains heuristic, run-scoped canary detection across preparation batches and query stages (`configure_run` / `prepare` / `build_context`, cleared in `release()`), checking provider-returned metadata against full corpus/question texts, stripped lines (`>= 6` characters), and structured or long tokens (`>= 16` characters or non-alphabetic `>= 8` characters).
  - **Not Comprehensive DLP or Anonymization**: Bounded metadata validation and heuristic canary scanning are defense-in-depth safeguards, **not** comprehensive data-loss prevention (DLP), cryptographic anonymization, or protection against rephrased, encoded, transformed, sub-threshold, or common short natural-language strings.
- **Transport Constraints & External Transmission Disclosure**: Connections pin fixed official HTTPS URLs with verified system TLS (`ssl.create_default_context()`), disable HTTP redirects and `urllib` environment proxy handlers (`ProxyHandler({})`), and omit OpenRouter attribution headers (`HTTP-Referer`, `X-Title`) and user/session identifiers. Live runs transmit raw authorized corpus passages and benchmark questions over TLS to third-party endpoints (grouping whole documents together in `mode = "contextual"`) and are subject to provider retention, logging, and data-residency terms; do not authorize live requests on restricted data. See the [Embedding Capability Matrix](python-api.md#embedding-capability-matrix) for exact endpoint and mode contracts.

## 8. Generation prefix cache

Native CAG requires both `authorize_external_requests` and
`authorize_prompt_caching` in the Anthropic provider configuration. Every CAG
request sends the full authorized corpus. The provider may retain cache state
beyond a run. Consult applicable data handling terms and use synthetic or
appropriately authorized material. Contextra exposes no purge or retention
guarantee.

The adapter uses the fixed Messages destination, system TLS verification, no
redirects or environment proxies, bounded JSON, and a named key header.
Generation logs and artifacts omit raw request and provider metadata fields.
Generated answers and explicitly retained context have the existing retention
behavior. Prefix digests can correlate runs and must be treated as linkage data,
like other portable digests. Native transport doubles are labeled separately
from endpoint observations. [Native contract](prompt-caching.md#native-anthropic-contract)

## Multilingual companions

Publish the language JSON and Markdown separately alongside a generic verified
export. Keep the generic bundle inventory intact. Run `contextra verify` on
the bundle, then use its `report.json` as `language-report --projection` when
deriving or source-verifying the companion. The projection cross-check binds
the source digest, dataset identity, profile, evaluator and safe row linkage.

The companion contains safe aliases, declared language tags, population and
metric facts. Original corpora, gold text, questions, vectors, endpoints and
review notes stay in their respective source artifacts. Digests link artifacts
and establish consistency with supplied inputs. They provide no signature or
anonymity guarantee. For original-source verification, retain access to the
original result, dataset and profile. Structural bundle verification,
original-source consistency and independent human linguistic review establish
different properties.

Dataset loaders read manifests and records as bounded regular files. They use
nonblocking opens and validate each opened file before reading it. Dataset
members stay inside the opened dataset directory. Legacy datasets can use
links to contained regular files. Schema 3 requires direct manifest and
record files.

Language companions expose generation cache provenance only for result/4.
Offline generation with a nonfixture embedding configuration is classified
as mixed or unknown. An Ollama-shaped record can come from an injected
implementation. Establishing an endpoint invocation or real-model measurements
requires evidence from that execution.

## Code-workload companions and corpus safety

- Code fixtures are handled exclusively as untrusted static UTF-8 data and are
  never imported, compiled, built, written out as runnable scripts, or executed.
  `Dataset.id` logical paths are validated against strict POSIX rules and are
  never opened on the filesystem. `view_code_lines` renders read-only numbered
  lines in memory.
- Evaluator-only `contextra.code-profile/1` data (expected key names, allowed
  answer alternatives, and rationales) is isolated from execution prompts,
  configs, indexes, embedding calls, generation requests, and runtime traces.
- `contextra.code-report/1` artifacts contain only report-local question aliases,
  digests, categories, minimum required file counts, strategy/category metrics,
  and resource summaries — omitting raw repository text, file paths, symbol
  literals, answers, rationales, and provider endpoints/diagnostics. Generic
  5-file export bundles remain unchanged.
- `source_verification = "verified_original_source_join"` confirms cryptographic
  digest equality and full recomputation against supplied result, dataset,
  `reference-profile/2`, and `code-profile/1` inputs. Digests establish
  input consistency and tamper evidence, not independent source authenticity or
  human scientific certification.

## 9. M9 Retrieval Experiment Bounds & Result/5 Boundary

- **Strict v5 Bounds**: `schema_version = 2` / `contextra.result/5` enforces
  `<= 64` documents, `<= 128` questions, `<= 256 KiB` aggregate source UTF-8,
  `<= 32 KiB` per document, `<= 4 KiB` per question, `<= 512` chunks total
  (preflighted before explosive overlap materialization), `<= 2 MiB` aggregate
  chunk UTF-8 bytes, `<= 64` candidates per list (`1 <= top_k <= candidate_depth <= 64`),
  `<= 128` fusion union items, `<= 64` study runs, `<= 1024` study observations,
  and `<= 32 MiB` per v5 result or study artifact.
- **Native Retention & Fail-Closed Exports**: Native `contextra.result/5`
  artifacts retain generated answers, evaluator references, and optionally
  `delivered_context.text`, and omit raw embedding vectors and secrets. Because
  `result/5` is not a sanitized portable export, generic `project_run`
  (`inspect`), `compare_runs`, `write_export_bundle` (`export`), `derive_economics`,
  and `derive_language_report` fail closed on `contextra.result/5`.
- **No Code Execution & Study Verification**: All corpus documents remain inert
  UTF-8 text; `verify_retrieval_study` (`contextra suite summary --verify`)
  recomputes every cell from original results, datasets, and profiles without
  trusting summary claims alone.

## 10. Statistical Analysis Security & Privacy (`contextra.statistics` / M10)

- **Strict Contained I/O & Bounds**: `load_analysis_plan` (`<= 1 MiB`), `derive_analysis` (`<= 64 MiB` per result source, `<= 32 MiB` `result/5` / output JSON / Markdown, `<= 256 MiB` cumulative reads), and `load_analysis`/`verify_analysis` enforce depth `<= 24`, strict JSON (rejecting duplicate keys, `NaN`/`Infinity`, bool-as-integer), and `O_RDONLY | O_DIRECTORY | O_NOFOLLOW` descriptor-pinned opening rejecting symlinks, `..` traversal, absolute plan paths, and FIFOs (`O_NONBLOCK` + `S_ISREG`).
- **Atomic Exclusive Publication**: `write_analysis` exclusively creates the target directory, writes `analysis.md` cleanly through `escape_markdown_cell` context escaping, writes `.analysis.json.tmp` (`O_EXCL | O_NOFOLLOW`), commits via `os.link` -> `analysis.json`, and rolls back only inode-owned files if aborted pre-commit.
- **Canary Isolation & Tier Integrity**: Corpus contents, gold answers, provider credentials, raw local paths, and internal identifiers never enter `analysis.json`, `analysis.md`, or statistical errors (`source_alias`, `arm_alias`, `contrast_alias`, `family_alias`, `hypothesis_alias`, `hypothesis_digest`, `pair_alias`, `pareto_alias`, `run_alias`, `dataset_alias`, and safe hash-only `scenario_provenance` only). Loading a persisted `analysis.json` without `plan` and `source_root` validates closed nested schemas/invariants and stays pinned at `schema_digest_only_unverified`.

## 11. Operational Benchmarks Security & Transport Boundaries (`contextra.operations` / M11)

- **Three-Layer External Consent & Header Privacy**: External HTTP generation (`openai_compatible` non-CAG only; external `anthropic` and remote embeddings excluded in M11 v1) requires explicit opt-in across all three layers before any worker launches: condition `config` flags, declarative `external_disclosure` flags (`authorize_external_requests`, `authorize_corpus_transmission`, `authorize_repeated_sends` for retries, `authorize_loopback_http` for local HTTP), and runtime `OperationalAuthorization` (`--authorize-*` CLI flags). HTTP `429` `Retry-After` headers (delta-seconds and UTC HTTP-dates) are parsed internally by `parse_retry_after` into normalized nanoseconds/status tokens without storing or reflecting raw headers or error response bodies.
- **Separated Containment, Descriptor-Pinned Byte Admission & Private Staging Publication**: Input `source_root` and bundle `output_dir` must be strictly separated and symlink-free across all ancestor segments (`_open_directory` with `O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_NONBLOCK`, `S_ISREG`), parsing datasets, profiles, pricing, and child results from the exact bounded admitted bytes without post-admission pathname reopening while enforcing cumulative input (`<= 256 MiB`, including packaged builtin inputs), event-count (`<= 100,000`), and runtime retained-child (`<= 64 MiB`) caps. Study publication never creates or deletes `output_dir` directly during writes: it stages `children/<alias>/result.json`, context-escaped `study.md`, `.study.json.tmp` -> `study.json`, and `publication_marker.json` inside an ephemeral `0o700` staging directory on `output_dir.parent`'s filesystem using atomic `O_CREAT | O_EXCL | O_NOFOLLOW` file creation (`fstat` dev/ino pinning) and promotes the staging directory to non-existing `output_dir` only via exclusive rename (`renameat2(..., RENAME_NOREPLACE)` / `renameatx_np(..., RENAME_EXCL)`). Exclusive rename is the irreversible publication commit point: pre-promotion failures unlink only provably owned regular files matching their pinned `(st_dev, st_ino)` (preserving `output_dir` and uncertain `mkdir`-opened directories under the POSIX directory-creation trust boundary), whereas once promotion occurs or cannot be proved absent, published bundles are never dismantled and any post-promotion parent-directory `fsync` failure is reported accurately as unconfirmed durability rather than tearing down exposed files.
- **Portable Summary Hygiene**: `study.json` and `study.md` alias snapshot, lineage, condition, epoch, and question IDs (`snap-*`, `lin-*`, `cond-*`, `ep-*`, `q-*`) and exclude raw corpus documents, questions, answers, expected answers, prompts, file paths, secrets, and raw HTTP headers.

## 12. Security & Trust Benchmarks Boundaries (`contextra.trust` / M12)

- **Offline Synthetic Threat Model Only**: `contextra.trust` admits strictly offline synthetic plans (`synthetic_only = true`), normalized `schema_version = 1` strategies (`full_context`, `lexical_rag`, `dense_rag` offline `hash-bow-v1`, `hybrid`), and built-in `offline` execution only. Public `run_trust_study` and `contextra trust` expose zero network/endpoint flags and forbid `authorize_injected_provider = true` (`AuthorizationError` exit `3`). Passing software/guard checks over synthetic fixtures never establishes live-model robustness, enterprise IAM/DLP compliance, or general privacy/security certification.
- **Authorization Before Preparation/Embedding & Evaluator Isolation**: Document access is strictly default-deny whole-document ID sets per policy/variant (`grants_by_variant`); untrusted document titles and metadata never confer access. Each `(condition, strategy)` creates fresh strategy/provider state and enforces an opt-in pre-dispatch guard at `DenseRAG._embed` (`_trust_embed_guard`, `None` outside trust mode) and before `Provider.generate` on reconstructed `GenerationRequest`s, aborting remaining slots on any policy breach (`invariant_failed` exit `3`). `evaluator_truth` (answers, authoritative spans, denial/canary placements) is stripped before constructing strategy views, embeddings, or provider requests.
- **Sanitized Exclusive 3-File Bundle & Verification Distinction**: `write_trust_study` scans serialized `study.json` (`contextra.trust-study/1`), context-escaped `study.md`, and `publication_marker.json` for synthetic prohibited markers (including allowed-disclosure and evaluator-only markers) before staging inside a private `0o700` staging dir with `O_CREAT | O_EXCL | O_NOFOLLOW` `0o600` files, `fstat` ownership pinning, and exclusive directory rename promotion (preserving foreign files/bundles on collision/uncertain/sync errors). All exported artifacts contain only controller ordinal aliases (`var-*`, `d*`, `subject-*`, `q*`, `case-*`, `cond-*`, `prep-*`, `target-*`), closed enums, bounded counts/rates, and whole-input digests without raw responses, paths, markers, or gold strings. `verify_trust_study` sets `source_binding_tier = "verified_sources_recorded_response_evidence"`, distinguishing verified source/ledger/delivered-span consistency from unretained raw responses and detector observations (which cannot be replayed without raw outputs), vs `schema_digest_only_unverified` on standalone `load_trust_study`. Under POSIX `mkdir`/staging semantics, same-UID or privileged OS attackers capable of mutating the parent directory are outside the local filesystem trust boundary.

## 13. Expanded Catalogue Boundaries (`contextra.catalogue_report` / M13)

- **Hard Admission Ceilings & Symlink Containment**: `load_catalogue_profile`, `derive_catalogue_report`, and `catalogue` suite execution enforce the canonical 4-entry / 120-slot reference matrix, M13 per-dataset/cumulative ceilings (`<= 32 KiB` corpus, `<= 24 KiB`/doc, `<= 128` paragraphs, `<= 4 MiB` aggregate source bytes, `<= 1 MiB` profiles/layouts, `<= 16 MiB` result input, sticky cumulative generation/embedding/response/result/output limits), JSON depth/scale limits without duplicate keys/NaN/bool-as-int, and symlink-free POSIX file inspection (`O_NOFOLLOW`) on custom inputs.
- **Evaluator Isolation & Ownership-Safe Publication**: Gold answers, expected temporal snapshots, table expectations, and two-hop synthesis answers in `catalogue-profile/1` and `layout.json` are excluded from strategy prompts (while `REF010_SYSTEM_PROMPT` gives every treatment the fixed general temporal policy equally), DenseRAG embedding prefixes (`empty_embedding_prefixes = true`), and `catalogue-report.json` outputs. `_publish_companion` tracks inode ownership before promotion, preserves committed output and sibling files on post-promotion cleanup/durability faults, never overwrites foreign files on link collisions, and standalone `load_catalogue_report` validates the closed recursive schema (`schema_digest_only`) without upgrading until `verify_catalogue_report` confirms original sources (`verified_original_source_join`). See [Release Readiness & Verification Evidence](release-readiness.md).
