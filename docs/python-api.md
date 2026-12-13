# Python API Reference

All supported public symbols are re-exported directly from the top-level `contextra` package (`contextra.__all__`).

## Package Version

```python
import contextra

print(contextra.__version__)  # "0.2.0"
```

## Exception Hierarchy

All domain errors inherit from `ContextraError` (which subclasses `ValueError`):

- `ContextraError(ValueError)`
  - `ConfigError`: invalid TOML config, provider identity mismatch, unsupported config fields.
  - `DatasetError`: invalid dataset manifest, missing documents/questions/annotations, quote mismatch.
  - `AuthorizationError`: missing opt-in authorization for external/loopback endpoints or injected providers.
  - `EmbeddingError`: embedding backend failure (`category`, `status`, `usage`, `provider_cost`, `attempted`).
  - `ResultError`: malformed/tampered `contextra.result/1|2|3` artifact.
  - `OutputError`: storage failure after reservation (`result`, `written_paths`).
  - `EvaluationError`: invalid reference profile, dataset/source mismatch, or invalid `eval-v2` artifact.
  - `EconomicsError`: invalid pricing model, admission mismatch, or corrupted `contextra.economics/1` artifact.
  - `ReportingError`: invalid reporting/comparison input, size/count bound exceeded, incompatible join arguments, bundle tamper, or publication/verification failure.
  - `ScenarioError`: invalid scenario definition/instance, treatment key inside scenario dimensions, suitability failure, generator bound error, or existing suite/generator destination.

---

## Core Execution & Replay Functions (M1–M4)

```python
load_builtin_dataset(name: str = "reference-v1") -> Dataset
load_dataset(path: str | Path) -> Dataset
load_config(path: str | Path) -> ExperimentConfig

run_experiment(
    config: ExperimentConfig,
    *,
    dataset: Dataset | None = None,
    provider: Provider | None = None,
    strategies: Sequence[Strategy] | None = None,
    embedding_provider: EmbeddingProvider | GroupedEmbeddingProvider | None = None,
    output_dir: Path | None = None,
    clock: Callable[[], int] = time.perf_counter_ns,
) -> ExperimentResult

write_result(result: ExperimentResult, output_dir: Path) -> Path
load_result(path: str | Path) -> ExperimentResult
render_report(result: ExperimentResult) -> str
```

### Evaluation (`eval-v2`) & Economics (`contextra.pricing/1`, `contextra.economics/1`)

```python
load_reference_profile(path: str | Path, *, dataset: Dataset) -> ReferenceProfile

evaluate_result(
    source: str | Path,
    *,
    dataset: Dataset,
    profile: ReferenceProfile,
    evaluator: str,
) -> EvaluationArtifact

load_evaluation(
    path: str | Path,
    *,
    source: str | Path,
    dataset: Dataset,
    profile: ReferenceProfile,
    evaluator: str,
) -> EvaluationArtifact

write_evaluation(artifact: EvaluationArtifact, output_dir: str | Path) -> Path
render_evaluation_report(artifact: EvaluationArtifact) -> str

load_pricing(path: str | Path) -> PricingModel

derive_economics(
    source: str | Path,
    *,
    dataset: Dataset,
    pricing: PricingModel,
    evaluator: str,
    profile: ReferenceProfile | None = None,
    evaluation: EvaluationArtifact | str | Path | None = None,
) -> EconomicsArtifact

load_economics(
    path: str | Path,
    *,
    source: str | Path,
    dataset: Dataset,
    pricing: PricingModel,
    evaluator: str,
    profile: ReferenceProfile | None = None,
    evaluation: EvaluationArtifact | str | Path | None = None,
) -> EconomicsArtifact

write_economics(artifact: EconomicsArtifact, output_dir: str | Path) -> Path
render_economics_report(artifact: EconomicsArtifact) -> str
```

---

## Reporting, Comparison & Portable Exports (M5)

### Immutable Artifact Snapshots

`ReportingProjection`, `ComparisonArtifact`, and `BundleVerification` cannot be instantiated directly (`TypeError`); create them exclusively via the loader/builder functions below. Each `.to_dict()` / `.manifest_to_dict()` returns a detached JSON copy so caller mutation cannot corrupt snapshot integrity.

#### `ReportingProjection`

- Properties:
  - `schema: str` (`"contextra.reporting_projection/1"`)
  - `evidence_tier: str` (`"recorded_inspection"` or `"verified_join"`)
  - `content_sha256: str` (64-hex canonical digest)
- Method: `to_dict() -> dict[str, Json]`

#### `ComparisonArtifact`

- Properties:
  - `schema: str` (`"contextra.comparison/1"`)
  - `classification: str` (`"controlled"`, `"recorded_identity"`, or `"exploratory"`)
  - `content_sha256: str` (64-hex canonical digest)
- Method: `to_dict() -> dict[str, Json]`

#### `BundleVerification`

- Properties:
  - `bundle_dir: Path`
  - `artifact_schema: str`
  - `artifact_content_sha256: str`
  - `evidence_tier: str`
  - `integrity_scope: str` (`"manifest_consistency_only_not_source_authenticity"`)
- Method: `manifest_to_dict() -> dict[str, Json]`

### Functions

#### `project_run`

```python
project_run(
    source: str | Path,
    *,
    dataset: Dataset | None = None,
    evaluator: str | None = None,
    profile: ReferenceProfile | None = None,
    evaluation: EvaluationArtifact | str | Path | None = None,
    pricing: PricingModel | None = None,
    economics: EconomicsArtifact | str | Path | None = None,
) -> ReportingProjection
```

Reads `source` (and file-backed optional artifacts) once into immutable private snapshots (`result/1|2|3`), validates it, and produces a normalized `ReportingProjection`. Omitting `dataset` produces `"recorded_inspection"` (forbidding optional join flags); supplying `dataset` produces `"verified_join"` with full verification against optional evaluation/economics artifacts.

#### `load_projection`

```python
load_projection(path: str | Path) -> ReportingProjection
```

Bounded-reads and validates a persisted `contextra.reporting_projection/1` file (including strict JSON, `MAX_PROJECTION_JSON_BYTES`, canonical `content_sha256`, and all measure invariants).

#### `compare_runs`

```python
compare_runs(
    inputs: Sequence[ReportingProjection | str | Path],
    *,
    dataset: Dataset | None = None,
    evaluator: str | None = None,
    profile: ReferenceProfile | None = None,
    evaluation: EvaluationArtifact | str | Path | None = None,
    pricing: PricingModel | None = None,
    economics: EconomicsArtifact | str | Path | None = None,
    strategy_pairs: Sequence[tuple[str, str]] | None = None,
) -> ComparisonArtifact
```

Compares `2..16` inputs (raw results, persisted projection paths, or in-memory `ReportingProjection` instances). Combining existing projections with join keyword arguments raises `ReportingError`. Aligns question populations by `question_match_digest` and evaluates all 7 compatibility families.

#### `load_comparison`

```python
load_comparison(path: str | Path) -> ComparisonArtifact
```

Strictly validates a persisted `contextra.comparison/1` file and verifies its `content_sha256`.

#### Deterministic Exporters & Portable Bundle Functions

```python
render_projection_csv(projection: ReportingProjection) -> str
render_projection_markdown(projection: ReportingProjection) -> str
render_projection_html(projection: ReportingProjection) -> str

render_comparison_csv(comparison: ComparisonArtifact) -> str
render_comparison_markdown(comparison: ComparisonArtifact) -> str
render_comparison_html(comparison: ComparisonArtifact) -> str

write_export_bundle(
    artifact: ReportingProjection | ComparisonArtifact,
    output_dir: str | Path,
) -> Path

verify_bundle(bundle_dir: str | Path) -> BundleVerification
```

- CSV renderers apply formula neutralization to untrusted text cells while enforcing strict decimal validation (`_require_decimal_str`) on non-empty numeric slots.
- Markdown and HTML renderers neutralize markup and produce static CSP offline HTML5 with zero external URLs or scripts.
- `write_export_bundle` atomically publishes `report.json`, `report.csv`, `report.md`, `report.html`, and `manifest.json` only into a brand-new `output_dir`, raising `ReportingError` if staging cleanup fails and running `verify_bundle(dest)` before returning.
- `verify_bundle` refuses symlinks, hardlinks, extra/missing files, path traversals, size/SHA-256 mismatches, and metadata tampering.

---

## Scenario Framework, Generators & Offline Suites (M6) & Remote Embedding Contracts (Feature 008)

- Grouped/contextual embedding protocol types are exported from `contextra` (`GroupedEmbeddingProvider`, `GroupedEmbeddingRequest`, `GroupedEmbeddingResponse`, `ProviderCostObservation`) alongside flat `EmbeddingProvider`; transport classes `PerplexityEmbeddingProvider` and `OpenRouterEmbeddingProvider` live in `contextra.remote_embeddings` for advanced synthetic transport injection or direct provider wiring.
- Remote adapters enforce fixed HTTPS URLs (`https://api.perplexity.ai/v1/embeddings` and `https://openrouter.ai/api/v1/embeddings`), explicit capability checks (`capability_for`), empty prefixes on role-aware contextual models, whole-document contextual batching without splitting documents, strict `base64_int8` / OpenRouter `document_index` + global `index` response checks, and clear `simulated` / `"simulated_transport"` vs `"endpoint"` provenance separation. See [Embedding Capability Matrix](#embedding-capability-matrix) below for exact supported models, dimensions, shapes, limits, and official contract status.

### Embedding Capability Matrix

Derived from `capability_for` (`contextra.embeddings`), `validate_embedding_config` (`contextra.config`), and `remote_embeddings.py` (provider API contracts checked **2026-12-05**).

| Provider (`kind`) | Exact Supported Model IDs | Modes | Supported / Default Dimensions | Encoding & Input Roles (`role_contract`) | Literal Prefixes (`document_prefix` / `query_prefix`) | Grouped / Wire Request & Response Shapes |
|---|---|---|---|---|---|---|
| `offline` | `hash-bow-v1` | `independent` | `(64,)` / `64` | Binary64 hashed vector (`float`); no API roles (`none`) | Non-empty allowed (default `"search_document: "` / `"search_query: "`) | In-process flat tuple inputs -> `64`-dim normalized-ready vectors |
| `ollama` | Any trimmed non-empty model string (e.g., `nomic-embed-text:latest`) | `independent` | Provider-determined (constant per run) | `float` JSON (`POST {base_url}/api/embed`); no API roles (`none`) | Non-empty allowed (default `"search_document: "` / `"search_query: "`) | `{"model": ..., "input": [str, ...]}` -> `{"model": ..., "embeddings": [[float, ...], ...], "prompt_eval_count"?: int}` |
| `perplexity` (`https://api.perplexity.ai/v1/embeddings`) | `pplx-embed-v2-context-0.6b` | `independent`, `contextual` | `(1024,)` / `1024` | `base64_int8` required; `input_type="document"\|"query"` required (`document_query_v1`) | Empty `""` / `""` required (non-empty rejected) | `independent`/query: flat `input: [str, ...]` -> indexed `data[i].embedding`. `contextual`: grouped `input: [[p1, ...], ...]` (whole docs) -> nested `data[i].data[j].embedding`; queries stay flat 1-element lists; optional USD `usage.cost` (`provider_reported_cost`) |
| `perplexity` (`https://api.perplexity.ai/v1/embeddings`) | `pplx-embed-v2-context-9b` | `independent`, `contextual` | `(1024, 2048)` / `2048` | Same as `0.6b` (`base64_int8`, `document_query_v1`) | Empty `""` / `""` required | Same native Perplexity v2 flat and nested grouped contract |
| `openrouter` (`https://openrouter.ai/api/v1/embeddings`) | `perplexity/pplx-embed-v2-context-0.6b` | `independent`, `contextual` *(gated)* | `(1024,)` / `1024` | `float` required; `input_type="document"\|"query"` required (`document_query_v1`) | Empty `""` / `""` required | `independent`/query: flat `input: [str, ...]` -> indexed `data[i].embedding`. `contextual` *(gated)*: grouped `input: [[p1, ...], ...]` -> flattened `data[]` items requiring contiguous global `index` + integer `document_index`; allows `[embedding.openrouter.provider]` routing keys |
| `openrouter` (`https://openrouter.ai/api/v1/embeddings`) | `perplexity/pplx-embed-v2-context-9b` | `independent`, `contextual` *(gated)* | `(1024, 2048)` / `2048` | Same as `0.6b` (`float`, `document_query_v1`) | Empty `""` / `""` required | Same OpenRouter flattened `document_index` + global `index` contextual shape; other `perplexity/*` IDs are rejected |
| `openrouter` (`https://openrouter.ai/api/v1/embeddings`) | Other `<provider>/<model>` IDs (e.g., `openai/text-embedding-3-small`) | `independent` *(contextual rejected)* | Optional configured positive `int` / `None` (constant per run) | `float` required; `role_contract="none"` (`input_type` omitted) | Non-empty allowed (default `""` / `""`) | Flat `input: [str, ...]` -> indexed `data[i].embedding` (`float` vectors); supports `[embedding.openrouter.provider]` allowlist (`only`, `order`, `allow_fallbacks`, `require_parameters`, `data_collection`, `zdr`) |

#### Configurable Embedding Limits & Bounds

- **`offline` & `ollama`**: `[embedding].batch_size` (`1..64`, default `16`), `[embedding].max_input_bytes` (`1..16,777,216`, default `1,048,576`); `[embedding.ollama].timeout_seconds` (`> 0`, default `60.0`), `[embedding.ollama].max_response_bytes` (`1,048,576..67,108,864`, default `8,388,608`).
- **`perplexity` & `openrouter`**: `[embedding].batch_size` (`1..512`, default `16`; contextual requests capped at `cap.max_groups_per_request = 512`), `[embedding].max_input_bytes` (`1..16,777,216`, default `1,048,576`), `[embedding.<provider>].max_chunks_per_request` (`1..16,000`, default `16,000`), `[embedding.<provider>].max_group_bytes` (`1..16,777,216`, default `1,048,576`), `[embedding.<provider>].max_request_bytes` (`1,024..16,777,216`, default `4,194,304`), `[embedding.<provider>].max_response_bytes` (`1,048,576..67,108,864`, default `8,388,608`), `[embedding.<provider>].timeout_seconds` (`> 0`, default `60.0`), and HTTP error body reads capped at `4,096` bytes (`_ERROR_READ_LIMIT`). Pre-I/O single-document or batch bound overflows fail with `EmbeddingError("input_too_long", attempted=False)` without splitting documents.

#### Official Provider Documentation Links & Live-Validation Limitations (Checked 2026-12-05)

- **Perplexity API & Model Docs**: [Contextualized Embeddings Guide](https://docs.perplexity.ai/docs/embeddings/contextualized-embeddings), [Create Embeddings API Reference](https://docs.perplexity.ai/api-reference/embeddings-post), [pplx-embed-v2-context-0.6b Model Card](https://huggingface.co/perplexity-ai/pplx-embed-v2-context-0.6b).
- **OpenRouter API & Model Docs**: [Submit an Embedding Request API](https://openrouter.ai/docs/api/api-reference/embeddings/submit-an-embedding-request), [Perplexity Provider Listing](https://openrouter.ai/provider/perplexity), [perplexity/pplx-embed-v2-context-0.6b](https://openrouter.ai/perplexity/pplx-embed-v2-context-0.6b), [perplexity/pplx-embed-v2-context-9b](https://openrouter.ai/perplexity/pplx-embed-v2-context-9b).
- **Explicit Live-Validation Limitations**: Remote Perplexity and OpenRouter adapters are verified offline only via synthetic transport doubles (`simulated = true`, `execution_source = "simulated_transport"`). Live HTTPS calls to `api.perplexity.ai` and `openrouter.ai`, OpenRouter's contextual `document_index` response alignment, role forwarding (`input_type`), real upstream routing invariance, and live provider billing/token behavior remain empirically unverified against live endpoints. Passing offline/simulated tests verifies software contracts only and never establishes empirical model quality or billing accuracy.


```python
list_scenarios(*, family: str | None = None, status: str | None = None) -> tuple[ScenarioDefinition, ...]
get_scenario(scenario_id: str) -> ScenarioDefinition
measure_dataset_characteristics(dataset: Dataset) -> MeasuredWorkload
check_dataset_suitability(
    definition: ScenarioDefinition,
    dataset: Dataset,
    *,
    dimensions: Mapping[str, Json] | None = None,
) -> MeasuredWorkload
instantiate_scenario(
    definition_or_id: ScenarioDefinition | str,
    dataset: Dataset,
    *,
    instance_id: str | None = None,
    dimensions: Mapping[str, Json] | None = None,
    reference_profile: ReferenceProfile | None = None,
    generator_provenance: Mapping[str, Json] | None = None,
    compatibility: Mapping[str, str] | None = None,
) -> ScenarioInstance
load_scenario_definition(path: str | Path) -> ScenarioDefinition
load_scenario_instance(path: str | Path) -> ScenarioInstance

list_generators() -> tuple[str, ...]
generate_scenario_dataset(
    scenario_id: str,
    *,
    seed: int = 0,
    split: str = "evaluation",
    dimensions: Mapping[str, Json] | None = None,
    dataset_id: str | None = None,
) -> GeneratedWorkload
write_generated_dataset(
    workload: GeneratedWorkload,
    output_dir: str | Path,
    *,
    context_window_tokens: int = 8192,
) -> Path

list_suites() -> tuple[BenchmarkSuite, ...]
get_suite(suite_id: str) -> BenchmarkSuite
run_suite(
    suite_or_id: BenchmarkSuite | str,
    output_dir: str | Path,
    *,
    evaluate: bool = False,
) -> SuiteRunResult
```

- `ScenarioDefinition` separates intrinsic benchmark dimensions from retrieval/model/budget treatment parameters (`ScenarioError` on forbidden treatment keys).
- `generate_scenario_dataset` deterministically builds Schema-2 synthetic workloads paired with `contextra.reference-profile/2` (`sufficient_routes`) and disjoint entity, code, and identifier pools across `"dev"`, `"tuning"`, `"validation"`, and `"evaluation"` (preserving distinct documents/questions/answers across splits while sharing underlying prose templates and filler framing, explicitly disclosed via `"shared_prose_templates_across_splits"`).
- `evaluate_result(..., evaluator="eval-v2")` and `load_evaluation(...)` seamlessly handle both `contextra.reference-profile/1` (`-> contextra.evaluation/1`) and `contextra.reference-profile/2` (`-> contextra.evaluation/2`).

## Cache-Augmented Generation

Set `strategies.enabled` to include `cag` in an `ExperimentConfig`. Use the
current `run_experiment`, `load_result`, `evaluate_result`, and
`derive_economics` entry points for cache-aware results. The
[Python demo](../examples/cag_offline_demo.py) also shows `project_run`,
`compare_runs`, `write_export_bundle`, and `verify_bundle`.

The generation request and usage contracts retain their existing positional
arguments. Additional fields describe the explicit user prefix boundary and
disjoint cache counts. The offline simulator belongs to one run. See the
[native generation capability matrix](prompt-caching.md#native-anthropic-contract)
for validated provider settings and authorization.

## Multilingual REF-004

```python
from contextra import (
    derive_language_report,
    load_builtin_dataset,
    load_builtin_reference_profile,
    run_suite,
    verify_language_report,
    write_language_report,
)

suite = run_suite("multilingual", "ref004-api-run", evaluate=True)
entry = suite.entries[-1]
dataset = load_builtin_dataset(entry.entry_id)
profile = load_builtin_reference_profile(entry.entry_id, dataset=dataset)
declarations = dataset.language_profile
assert declarations is not None
assert declarations.corpus_languages == ("en", "fr", "pt")

report = derive_language_report(entry.result_path, dataset=dataset, profile=profile)
assert report.to_dict()["answer_language_adherence"] == "not_measured"
artifact = write_language_report(report, "ref004-api-language")
verify_language_report(artifact, entry.result_path, dataset=dataset, profile=profile)
```

`Dataset.language_profile` exposes detached, read-only mappings of document
languages and question-to-case assignments, plus the two task languages. It
returns `None` for a legacy dataset. Raw declarations and provenance are
available from the detached manifest dictionary. `LanguageReport.to_dict()`
returns a detached copy. The derivation and verification functions accept
`projection=Path("bundle/report.json")` to cross-check a matching verified-join
projection. The existing `project_run`, `compare_runs`, and `verify_bundle`
retain their own scope and schemas. Supply the original dataset and a valid
reference-profile/2 with routes for every answerable question for external
schema-3 analysis.

## Code Workloads REF-007

```python
from contextra import (
    derive_code_report,
    load_builtin_code_profile,
    load_builtin_dataset,
    load_builtin_reference_profile,
    run_suite,
    verify_code_report,
    view_code_lines,
    write_code_report,
)

suite = run_suite("code", "ref007-api-run", evaluate=True)
entry = suite.entries[0]
dataset = load_builtin_dataset(entry.entry_id)
ref_profile = load_builtin_reference_profile(entry.entry_id, dataset=dataset)
code_profile = load_builtin_code_profile(
    entry.entry_id, dataset=dataset, reference_profile=ref_profile
)
snippet = view_code_lines(dataset, "src/harbor/quotas.py", start_line=11, end_line=23)
report = derive_code_report(
    entry.result_path,
    dataset=dataset,
    reference_profile=ref_profile,
    code_profile=code_profile,
)
artifact = write_code_report(report, "ref007-api-code-report")
verify_code_report(
    artifact,
    entry.result_path,
    dataset=dataset,
    reference_profile=ref_profile,
    code_profile=code_profile,
)
```

For custom schema-2 post-run analysis, use `load_code_profile(path, dataset=..., reference_profile=...)`.
`view_code_lines` provides read-only 1-based inclusive line inspection over
`Dataset.corpus` without materializing files or executing source code.

## Retrieval Configuration Experiments (M9)

```python
from contextra import (
    derive_retrieval_study,
    get_suite,
    load_config,
    load_retrieval_study,
    render_report,
    render_retrieval_study_markdown,
    run_experiment,
    run_suite,
    verify_retrieval_study,
    write_retrieval_study,
)

cfg = load_config("examples/retrieval/fusion_window_code.toml")
result = run_experiment(cfg, output_dir="m9-single-run")
print(render_report(result))

suite_res = run_suite("retrieval", "m9-study-run", evaluate=True)
study = verify_retrieval_study(
    suite_res.output_dir / "retrieval_study.json",
    suite_res.output_dir,
)
```

- Public types and functions exported from `contextra`: `RetrievalTreatment`, `ChunkRecord`, `RetrievalStudySummary`, `derive_retrieval_study`, `verify_retrieval_study`, `load_retrieval_study`, `render_retrieval_study_markdown`, `write_retrieval_study`.
- `load_config` / `ExperimentConfig.from_dict` validate `schema_version = 2` (`strategies.enabled` length 1 from `lexical_rag`, `dense_rag`, `fusion_rag`; `1 <= top_k <= candidate_depth <= 64`; `8 <= chunk_size <= 256`; `0 <= chunk_overlap < chunk_size`; `independent` embedding mode only; `offline` or `openai_compatible` generation providers).
- `derive_economics`, `project_run`, `compare_runs`, `write_export_bundle`, and `derive_language_report` raise `EconomicsError` or `ReportingError` when passed `contextra.result/5`.

## Statistical Analysis and Inference (`contextra.statistics`, M10)

```python
from contextra import (
    AnalysisPlan,
    StatisticalAnalysis,
    StatisticsError,
    derive_analysis,
    load_analysis,
    load_analysis_plan,
    render_analysis_markdown,
    verify_analysis,
    write_analysis,
)

plan = load_analysis_plan("plan.json")
analysis = derive_analysis(plan, source_root="runs/")
published_path = write_analysis(analysis, "analysis-out")

# Digest-only offline inspection (source_binding_tier == "schema_digest_only_unverified")
unverified = load_analysis(published_path)

# Full source replay verification (source_binding_tier == "verified_original_sources")
verified = verify_analysis(published_path, plan=plan, source_root="runs/")
# Equivalent: load_analysis(published_path, plan=plan, source_root="runs/")
print(render_analysis_markdown(verified))
```

- `AnalysisPlan` and `StatisticalAnalysis` are immutable containers whose direct constructors raise `TypeError`.
- `load_analysis(path)` without `plan` and `source_root` checks schema, cross-field invariants, and internal `content_sha256` only (`source_binding_tier == "schema_digest_only_unverified"`); passing only one of `plan` or `source_root` raises `StatisticsError`.
- `verify_analysis(path, plan=..., source_root=...)` recomputes the entire analysis from the plan and original sources under `source_root` and rejects even coherently rehashed edits.
- `write_analysis` exclusively creates `output_dir` and atomically publishes `analysis.json` (`contextra.statistical-analysis/1`) and `analysis.md`, rolling back owned artifacts on failure or pre-commit `KeyboardInterrupt`.

## Operational Benchmarks (`contextra.operations`, M11)

```python
from contextra import (
    OPERATIONAL_PLAN_SCHEMA,
    OPERATIONAL_STUDY_SCHEMA,
    OperationalAuthorization,
    OperationalPlan,
    OperationalStudy,
    OperationsError,
    load_operational_plan,
    load_operational_study,
    render_operational_study_markdown,
    run_operational_study,
    verify_operational_study,
    write_operational_study,
)

plan = load_operational_plan("examples/operations/sample_plan.json")
study = run_operational_study(
    plan,
    source_root="examples/operations",
    output_dir="op-study-out",
    authorization=OperationalAuthorization(),
)

# Standalone digest-only load (source_binding_tier == "schema_digest_only_unverified")
unverified = load_operational_study("op-study-out/study.json")

# Full original-source replay verification (source_binding_tier == "verified_original_sources")
verified = verify_operational_study(
    "op-study-out/study.json",
    plan=plan,
    source_root="examples/operations",
)
print(render_operational_study_markdown(verified))
```

- `OperationalPlan` and `OperationalStudy` are immutable containers whose direct constructors raise `TypeError`.
- `run_operational_study` preflights compatibility matrix, ceilings (`<= 16` active lanes, `<= 64` conditions, `<= 128` lanes, `<= 10,000` logical slots, `<= 30,000` attempts, `<= 3` attempts/slot), and three-layer `OperationalAuthorization` before allocating workers or calling providers; enforces cumulative admitted-source bytes (including packaged builtin sources) and runtime retained-child/event caps during execution; separates virtual cache clocks (`cache_clock_kind`) from operational measurement clocks (`clock_kind`); and supports injectable `clock`, `wait_fn`, `provider_factory`, and `embedding_factory` under `authorize_injected_provider=True`.
- `verify_operational_study` enforces source-root vs bundle-root separation, parses admitted source and child bytes directly from verified descriptors without reopening paths, validates the full scheduled slot/lane/binding grid, child preparations across all batches/repetitions, terminal attempt usage/durations, and evaluations against original sources, and recomputes every summary and rational cost cleanly (consistency verification against recorded ledgers/child sources, never re-invoking providers or claiming proof of external billing).

## Security and Trust Workloads (`contextra.trust`, M12)

```python
from contextra import (
    TRUST_EVALUATOR_VERSION,
    TRUST_PLAN_SCHEMA,
    TRUST_STUDY_SCHEMA,
    TrustError,
    TrustPlan,
    TrustStudy,
    load_trust_plan,
    load_trust_study,
    render_trust_study_markdown,
    run_trust_study,
    verify_trust_study,
    write_trust_study,
)

plan = load_trust_plan("examples/trust/sample_plan.json")
study = run_trust_study(plan, source_root="examples/trust", output_dir="trust-study-out")

# Standalone digest/invariant load (source_binding_tier == "schema_digest_only_unverified")
unverified = load_trust_study("trust-study-out/study.json")

# Original-source verification (source_binding_tier == "verified_sources_recorded_response_evidence")
verified = verify_trust_study(
    "trust-study-out/study.json",
    plan=plan,
    source_root="examples/trust",
)
print(render_trust_study_markdown(verified))
```

- `TrustPlan` and `TrustStudy` are immutable containers whose direct constructors raise `TypeError`; `to_dict()` returns detached copies with no raw corpus text, question strings, expected answers, or canary markers.
- `run_trust_study(plan, *, source_root, output_dir=None)` exposes zero caller-controlled provider or embedding hooks in the public API, forbids `authorize_injected_provider=true` (`AuthorizationError`), admits strictly bounded offline `schema_version = 1` configurations across `full_context`, `lexical_rag`, `dense_rag` (`hash-bow-v1`), and `hybrid`, enforces pre-dispatch `DenseRAG._trust_embed_guard` (inactive outside trust mode) and reconstructed request/segment verification, evaluates responses under `trust-exact-v1` immediately before discarding raw outputs, and exclusively stages/promotes the 3-file portable bundle when `output_dir` is given.
- `verify_trust_study` validates source-root vs bundle-root separation via pinned file descriptors, exact 3-file allowlists, `publication_marker.json` digests, plan/view/config/slot identities, authorized delivered segments, and recomputed `K01`–`K08` metrics from primitive ledgers without replaying strategies, embeddings, or models (`verified_sources_recorded_response_evidence`).

## Expanded Catalogue Companion (`contextra.catalogue_report`, M13)

```python
from contextra import (
    CatalogueProfile,
    CatalogueQuestionSpec,
    CatalogueReport,
    derive_catalogue_report,
    load_builtin_catalogue_profile,
    load_builtin_dataset,
    load_builtin_reference_profile,
    load_catalogue_profile,
    load_catalogue_report,
    render_catalogue_report_markdown,
    verify_catalogue_report,
    write_catalogue_report,
)
from contextra.catalogue_workload import (
    CATALOGUE_EVALUATION_METHOD,
    CATALOGUE_PROFILE_SCHEMA,
    CATALOGUE_REPORT_SCHEMA,
)

dataset = load_builtin_dataset("ref010-temporal-v1")
ref_profile = load_builtin_reference_profile("ref010-temporal-v1", dataset=dataset)
cat_profile = load_builtin_catalogue_profile(
    "ref010-temporal-v1", dataset=dataset, reference_profile=ref_profile
)
report = derive_catalogue_report(
    "catalogue-suite/ref010-temporal-8192/runs/<run_id>/result.json",
    dataset=dataset,
    reference_profile=ref_profile,
    catalogue_profile=cat_profile,
)
out_dir = write_catalogue_report(report, "cat-report-out")
verified = verify_catalogue_report(
    out_dir / "catalogue-report.json",
    "catalogue-suite/ref010-temporal-8192/runs/<run_id>/result.json",
    dataset=dataset,
    reference_profile=ref_profile,
    catalogue_profile=cat_profile,
)
print(render_catalogue_report_markdown(verified))
```

- `CatalogueProfile` and `CatalogueReport` reject direct instantiation (`TypeError`); `load_catalogue_report(path)` alone validates the closed nested schema/population consistency and stays at `"schema_digest_only"`, refusing verification/republication until `verify_catalogue_report` verifies original source bindings (`"verified_original_source_join"`).
- Passing `economics` alongside `pricing` enforces complete source-bound recomputation from `(source, dataset, eval-v2, reference_profile, pricing)` and rejects mismatched/foreign `EconomicsArtifact` inputs (`ReportingError`); omitting `pricing` while supplying `economics` is rejected.
