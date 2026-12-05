# Schemas, Evidence Tiers, Metrics & Compatibility

Contextra separates persisted execution results from evaluation, economics, projection, comparison, and portable bundles using explicit schema identifiers, missingness states, and compatibility rules.

## 1. Persisted Schema Catalogue

| Artifact / Purpose | Schema Identifier | Produced By |
|---|---|---|
| M1 benchmark result | `contextra.result/1` | M1 runs (pinned in `m1-offline-v1.json`) |
| M2 embedding-aware result | `contextra.result/2` | `run` without Hybrid (pinned in `m2-offline-v2.json`) |
| M3 Hybrid routing result | `contextra.result/3` | `run` with Hybrid enabled |
| Compositional reference profile | `contextra.reference-profile/1` | User-authored for `eval-v2` |
| DNF sufficiency reference profile | `contextra.reference-profile/2` | User-authored or generator for M6 `eval-v2` |
| Offline `eval-v2` evaluation | `contextra.evaluation/1` | `evaluate` / `evaluate_result` (with profile v1) |
| Offline `eval-v2` sufficiency evaluation | `contextra.evaluation/2` | `evaluate` / `evaluate_result` (with profile v2) |
| Versioned pricing schedule | `contextra.pricing/1` | User-authored (`examples/economics-demo/pricing.json`) |
| Retrospective workload economics | `contextra.economics/1` | `economics` / `derive_economics` |
| Single-run normalized projection | `contextra.reporting_projection/1` | `inspect` / `export` / `project_run` |
| Multi-run compatibility comparison | `contextra.comparison/1` | `compare` / `compare_runs` |
| Portable 5-file export manifest | `contextra.export_bundle/1` | `export` / `compare --output-dir` / `write_export_bundle` |
| Reusable scenario definition | `contextra.scenario-definition/1` | `scenarios` / `ScenarioDefinition` |
| Bound scenario workload instance | `contextra.scenario-instance/1` | `scenarios inspect\|generate` / `instantiate_scenario` (separates intrinsic `instance_fingerprint` from `content_sha256` artifact integrity covering derived `measured_workload` and `compatibility`) |
| Offline suite execution summary | `contextra.suite-summary/1` | `suite run` / `run_suite` |

## 2. Evidence Tiers (No Silent Upgrade or Downgrade)

Every `contextra.reporting_projection/1` carries an explicit top-level `evidence_tier`:

### `recorded_inspection`

- Used when projecting a result file alone (`dataset=None`).
- Validates the result structure and hashes (`config_fingerprint`, `experiment_fingerprint`, `deterministic_content_sha256`), computes structural populations and failure/timing summaries from recorded fields, and isolates untrusted identifiers via report-local aliases.
- Leaves source-bound verified joins absent (`dataset="absent_unverified"`, `evaluation`/`economics`/`pricing`/`profile="absent"`).
- **Important**: Historical `m2-offline-v2.json` is inspectable and exportable at `recorded_inspection` tier without its external directory dataset.

### `verified_join`

- Used only when `dataset` is supplied and matches the result's exact dataset identity.
- Re-verifies result provenance and optionally admits/re-checks `eval-v2` (`profile` + `evaluation`) and `pricing`/`economics` bindings against source bytes.
- Never silently downgrades: if any supplied dataset, profile, evaluation, pricing, or economics binding fails verification, `project_run` raises `ReportingError` (`exit 2`).

## 3. MeasureState Invariants & Exact Decimals

Numeric and status cells across projections and comparisons use an explicit `MeasureState` discriminated structure:

| `state` | Meaning | `value` Present? |
|---|---|---|
| `known` | Deterministic or measured value available on explicit denominator/unit | Canonical decimal string (or int/null per field) |
| `partial` | Some subcomponents known; complete total omitted (never filled with 0) | `None` (subtotal in `known_subtotal`) |
| `unavailable` | Required measurement missing (e.g., provider omitted token usage, or no pricing) | `None` |
| `not_applicable` | Structurally undefined for the strategy/question (e.g., Full Context retrieval ranking metrics, unanswerable question delivery rank) | `None` |
| `unmodeled` | Pricing schedule explicitly omits a triggered category or charge | `None` |
| `undefined` | Mathematical denominator is zero (e.g., CPS when zero successful answers) | `None` |
| `suppressed` | Pairwise delta suppressed due to cross-run incompatibility | `None` |

- **Zero vs Missing**: True zero measurements retain `state="known"` and `value="0"` with explicit `zero_origin`; `not_applicable` economic slices retain `zero_origin` (such as `"no_consumption"`) when applicable, while unavailable or unmodeled metrics remain `None`, never `0`.
- **Exact Arithmetic & Origin Fidelity**: Projection ratios, means, costs, and comparison deltas compute via exact `Decimal` (`prec=64`, `ROUND_HALF_EVEN`) inside local contexts completely independent of caller `decimal.getcontext()`, formatting canonical decimal strings without scientific notation, trailing zeros, or `-0` (`"0"` for zero, e.g., `"-0.000014"`, `"0.000268"`, `"0.6421"`). Strategy token summaries preserve distinct measurement origins cleanly (`"provider_reported"`, `"estimated"`, or `"mixed"` when observations combine both).
- **Verified `eval-v2` Outcomes & Delivered Coverage**: All `expanded_metrics` outcomes (`strict_component_match`, `incomplete_component_match`, `no_component_match`, `non_abstention_on_unanswerable`, `not_evaluated`) and measured delivered evidence coverage (`document_coverage`, `passage_coverage`, `document_coverage_mean`, `passage_coverage_mean`) are preserved faithfully across all strategies, including `full_context`. Only retrieval ranking (`first_relevant_rank`, `ranking_state`, `mrr`, `mean_recall@k`, `mean_precision@k`) stays `not_applicable` (`full_context_not_applicable`) when executing Full Context.
- **Pricing Scope & Economics Preservation**: When pricing/economics are joined, `provenance.pricing_scope` preserves `basis_kind` (`"uniform_hypothetical"` vs `"provider_model_bound"`), `included_categories`, `excluded_categories`, `excluded_triggers`, safe `bindings_summary` & `unused_bindings`, `token_rates`, `fixed_charges`, and `modeled_assumptions`. Each strategy's `economics` preserves six-category `by_category` subtotals and ledger metadata (`lifecycle_scopes`, `provenance_kinds`, `quantity_origins`, `triggers`), `excluded_triggers`, and `ledger_ownership` (`owns_fixed_and_prep`), while `workload.preparation_scope` and `strategies[*].preparation` preserve stage timings/statuses without double-counting shared Hybrid or dense preparation.

## 4. Hybrid Decomposition (`contextra.result/3`)

When a run uses `hybrid`:

- Whole-strategy Hybrid metrics use `effective_route=None`.
- Routed subsets (`effective_route="full_context"` and `effective_route="lexical_rag"`) expose separate route-level populations, quality, latency, and `route_subtotals` (`owns_fixed_and_prep=false`, `ledger_ownership.scopes=["observation"]`) while preserving unreached routes explicitly and attributing shared preparation (`unallocated_shared_prep`) honestly rather than double-counting.

## 5. Multi-Run Comparison (`contextra.comparison/1`) & Compatibility Matrix

`compare_runs` aligns questions by domain-separated `question_match_digest` across `2..16` projections, binds exact `ReferenceProfile.fingerprint` values in `profile_identity_sha256`, incorporates `hybrid` routing caps and non-secret `embedding` settings (including remote `mode`, `dimensions`, `encoding_format`, grouped limits, and allowlisted OpenRouter `provider` routing) in `runtime_config_sha256` (disclosing changed settings as `declared_treatment_differences`, e.g., matched `independent` vs `contextual` comparisons emit `"runtime_config"` as a single-factor controlled comparison), and classifies the overall comparison:

For `perplexity` and `openrouter` runs, `result.json` additionally records `mode` (`"independent"` vs `"contextual"`), `role_contract`, `encoding_format`, `batch_unit`, `simulated`, `execution_source` (`"simulated_transport"` or `"endpoint"`), `requested_routing` / `upstream_provider`, `groups_attempted` / `groups_completed` (contextual), and separate non-invoice `provider_reported_cost` (USD Perplexity `usage.cost` when reported, falling back to `unavailable` if malformed or outside finite IEEE-754 aggregation range). Persisted result readers validate `resolved_model`, dimension compatibility with configured options and the [Embedding Capability Matrix](python-api.md#embedding-capability-matrix), and bounded ASCII `upstream_provider` metadata, while heuristic run-scoped canary scanning checks provider metadata for echoed corpus, question, and credential substrings across batches and stages (not comprehensive DLP or anonymization; see [Security, Privacy & Portable Exports](security-privacy-and-exports.md#7-remote-embedding-privacy-and-bounded-metadata-checks)). Projection provenance mirrors `embedding_mode` and `embedding_simulated`, and simulated remote embeddings never satisfy `"live_endpoint"` execution mode or non-illustrative cost labeling. OpenRouter contextual support remains gated and unverified against live remote endpoints pending empirical verification.

| Classification | Condition |
|---|---|
| `controlled` | All paired projections are `verified_join`, share population order, and differ across at most one controlled treatment axis (`strategy` / single condition) |
| `recorded_identity` | Both runs in compared pairs are `recorded_inspection` tier |
| `exploratory` | Mixed tiers or multiple differing experimental dimensions |

Notice `"statistical_inference_supported"` is explicitly `false` in M5 (`statistical inference` is planned for M10).

### The 7 Evaluated `MetricFamily` Domains

1. `answer_evidence_quality` (`configured_success_rate`, `answerable_correct_rate`, `strict_component_match_rate`, `mean_component_coverage`, `evidence_coverage_mean`, plus `outcome_correct_rate` when present)
2. `retrieval_coverage_rank` (`document_coverage_mean`, `passage_coverage_mean`, and cutoff metrics `@k`)
3. `execution_status` (`completion_rate`, `completed_count`, `failed_count`, `incompatible_count`, `skipped_count`, `interrupted_count`)
4. `token_usage` (`context_estimated_sum`, `prompt_provider_reported_sum`, `completion_provider_reported_sum`, `prompt_estimated_sum`, `completion_estimated_sum`, `embedding_preparation_sum`, `query_embedding_sum`)
5. `latency` (`end_to_end_ms_mean`, `retrieval_ms_mean`, `generation_ms_mean`, `routing_ms_mean`, `query_embedding_ms_mean`, `similarity_search_ms_mean`)
6. `complete_modeled_cost` (`complete_total`)
7. `cost_per_success` (`cps`)

### Suppression Rules

Whenever a prerequisite for meaningful comparison is violated, `delta_permitted` is `false`, `delta.value` is `None`, and exact machine-readable `suppression_reasons` are emitted—for example:
- `recorded_identity_only` / `different_evidence_tier`
- `different_dataset` / `different_question_population_or_order`
- `different_evaluator` / `different_profile` / `different_metric_or_denominator`
- `different_execution_mode` / `unknown_runtime_conditions`
- `not_applicable_strategy_rank` / `absent_gold_evidence`
- `different_tokenizer_or_scope` / `different_token_origin`
- `different_currency` / `different_pricing_basis_or_categories` / `incomplete_cost` / `zero_successes_undefined_cps`
- `unavailable_or_not_applicable_metric` / `multi_factor_exploratory`

No cross-evaluator CPS deltas, mismatched-profile `eval-v2` quality/CPS deltas, mixed-currency cost deltas, or mismatched pricing-basis (`uniform_hypothetical` vs `provider_model_bound`, differing categories, triggers, or assumptions) cost/CPS deltas are ever computed. All persisted projections and comparisons enforce strict recursive schema allowlists, trusted internal limitation definitions, closed token sets, identity uniqueness, provenance/tier mutual consistency, comparison classification/treatment/population-alignment/denominator coherence, suppressed-comparison delta invariants (suppressed rows cannot claim `controlled` or numeric `delta.value`), and exact arithmetic delta verification.

---

## 6. M6 Disjunctive/Conjunctive Evidence Sufficiency (`contextra.reference-profile/2` -> `contextra.evaluation/2`)

When `evaluate_result` receives a `contextra.reference-profile/2` profile:

- **Evaluator-only DNF structure**: Each answerable question may declare optional `sufficient_routes` as an OR-of-AND-of-OR tree:
  - A question has at least one `SufficientRoute` (disjunctive: satisfying any route makes `sufficient = true`).
  - A route contains conjunctive `EvidenceGroup` entries (ALL groups must be satisfied for the route to be satisfied).
  - A group contains alternative `EvidenceAtom` character spans (`[char_start, char_end)` in a verified corpus document, optionally checked against a containing `passage_id` and whitespace-normalized `quote`).
  - Unanswerable questions forbid `sufficient_routes` (`state="not_applicable"`, `reason="unanswerable"`). Answerable questions omitting `sufficient_routes` emit `state="unavailable"`, `reason="no_sufficiency_annotation"`.
- **Contiguous Span Merging**: Delivered segments per document are deduplicated and merged when overlapping or directly contiguous (`end == next_start`); an `EvidenceAtom` is satisfied iff a merged interval covers `[char_start, char_end)`.
- **Row & Summary Measurements**:
  - Row level: `sufficient` (`bool`), `best_route_id`, `best_route_group_coverage`, `satisfied_group_count`, `required_group_count`, `routes[]`. Non-attempted incompatible rows emit `not_applicable` (`incompatible`); non-attempted skipped/interrupted rows emit `not_evaluated`.
  - Summary level: `sufficiency_rate`, `best_route_group_coverage_mean`, and `joint_outcomes` reporting explicit denominators/exclusions alongside the four joint counts (`correct_sufficient`, `correct_insufficient`, `incorrect_sufficient`, `incorrect_insufficient`) plus conditional accuracies (`correctness_given_sufficient`, `correctness_given_insufficient`, emitting `unavailable` on zero denominator).
  - Limitations explicitly disclose `sufficiency_is_annotated_evidence_not_causality` and `sufficiency_does_not_guarantee_answerability`.
- **Backward Compatibility**: Profiles with schema `contextra.reference-profile/1` continue emitting `contextra.evaluation/1` identically with zero sufficiency keys added.

## 7. Generation cache evidence

| Schema | Used for |
| --- | --- |
| `contextra.result/4` | CAG or native Anthropic generation, including mixed Hybrid and Dense runs |
| `contextra.pricing/2` | Result/4 schedules. Adds a required ISO effective date and the `generation_cache_write` and `generation_cache_read` rate names |
| `contextra.economics/2` | Exact disjoint generation-token ledger and cumulative scheduled observation costs |
| `contextra.reporting_projection/2` | Result/4 observations, provenance, counters, attempt evidence and cache summaries |
| `contextra.comparison/2` | A comparison containing cache-aware projections and control qualification |
| `contextra.export_bundle/2` | Portable bundle for a cache-aware projection or comparison |

Historical workloads continue to use their existing formats. Cache-aware
observations preserve the requested policy, the experimental prefix digest if
constructed, the per-prefix attempt ordinal, activity and execution source.
Provider-reported logical input sums ordinary, write and read counters only
when all are known. `generation_input` prices ordinary input in economics/2.
A missing applicable component prevents a complete total, and known subtotals
remain visible. The exact ledger excludes unmodeled scope explicitly.

Observed latency strata and ordered-prefix totals carry measured sample counts
and missing counts. Latency prefixes sum measured elapsed times for attempted
observations, and cost prefixes aggregate modeled observation-owned charges in
the same scheduled order. [Interpretation and examples](prompt-caching.md#read-the-evidence)


Cache-aware projections validate the full question-by-strategy schedule in
question-major order, including unsuccessful rows. Portable readers check
offline simulator transitions against the recorded prefix and dispatch gaps.
A constructed CAG prefix stays fixed throughout the run.
Native telemetry retains its reported activity and unknown values.
Cache-aware comparisons reconcile activity, hit incidence and complete-input
token totals. Each cache summary’s scheduled count must match its run’s
configured question population. Cache-aware runs in a comparison require safe
generation and embedding provenance for execution-source checks. If mixed
execution and missing token provenance leave the native generation source
ambiguous, the comparison is exploratory.
These checks establish internal consistency and preserve the existing source
verification tiers.
