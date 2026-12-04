# Python API Reference

All supported public symbols are re-exported directly from the top-level `contextra` package (`contextra.__all__`).

## Package Version

```python
import contextra

print(contextra.__version__)  # "0.1.0"
```

## Exception Hierarchy

All domain errors inherit from `ContextraError` (which subclasses `ValueError`):

- `ContextraError(ValueError)`
  - `ConfigError`: invalid TOML config, provider identity mismatch, unsupported config fields.
  - `DatasetError`: invalid dataset manifest, missing documents/questions/annotations, quote mismatch.
  - `AuthorizationError`: missing opt-in authorization for external/loopback endpoints or injected providers.
  - `EmbeddingError`: embedding backend failure (`category`, `status`, `usage`, `attempted`).
  - `ResultError`: malformed/tampered `contextra.result/1|2|3` artifact.
  - `OutputError`: storage failure after reservation (`result`, `written_paths`).
  - `EvaluationError`: invalid reference profile, dataset/source mismatch, or invalid `eval-v2` artifact.
  - `EconomicsError`: invalid pricing model, admission mismatch, or corrupted `contextra.economics/1` artifact.
  - `ReportingError`: invalid reporting/comparison input, size/count bound exceeded, incompatible join arguments, bundle tamper, or publication/verification failure.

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
    embedding_provider: EmbeddingProvider | None = None,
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
