"""Orchestration, source-bound join admission, exclusive publication and verification."""

from __future__ import annotations

import contextlib
import os
import stat
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Final

from .config import ConfigError
from .dataset import BUILTIN_DATASETS, Dataset, DatasetError
from .economics import (
    EconomicsArtifact,
    derive_economics,
    load_economics,
)
from .economics import (
    _snapshot as _econ_snapshot,
)
from .jsonio import (
    ContextraError,
    Json,
    ReportingError,
    _check_canonical_reporting_budget,
    _read_bounded_bytes,
    as_array,
    as_object,
    as_string,
    canonical,
    loads,
)
from .pricing import PricingModel, validate_pricing
from .providers import AuthorizationError
from .reference_profile import ReferenceProfile, validate_profile
from .replay import EvaluationArtifact, load_evaluation
from .replay import _snapshot as _eval_snapshot
from .replay_source import _read_replay_with_data
from .report_export import (
    render_comparison_csv_payload,
    render_comparison_html_payload,
    render_comparison_markdown_payload,
    render_projection_csv_payload,
    render_projection_html_payload,
    render_projection_markdown_payload,
)
from .reporting_model import (
    BUNDLE_FILE_NAMES,
    DEFAULT_LIMITS,
    PROJECTION_SCHEMAS,
    ReportingLimits,
    build_comparison_payload,
    build_manifest_payload,
    build_projection_payload,
    loads_bounded_reporting_json,
    validate_comparison_payload,
    validate_manifest_payload,
    validate_projection_payload,
)
from .results import ExperimentResult, ResultError, _parse_result
from .retrieval_treatments import RESULT_V5_SCHEMA

_MANIFEST_FILE: Final[str] = "manifest.json"
_MANIFEST_TEMP: Final[str] = ".manifest.json.tmp"
_REPORT_JSON: Final[str] = "report.json"

_JOIN_ERRORS = (
    ResultError,
    DatasetError,
    ConfigError,
    ContextraError,
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    OverflowError,
    UnicodeError,
    OSError,
)


class _PublicationCancelled(KeyboardInterrupt):
    """Pre-commit bundle publication interruption marker mapping cleanly to CLI exit 130."""


@dataclass(frozen=True, slots=True, init=False)
class ReportingProjection:
    """Immutable validated snapshot of a ``contextra.reporting_projection/1`` document."""

    _snapshot: str

    def __init__(self) -> None:
        raise TypeError("ReportingProjection must be created via project_run or load_projection")

    @property
    def schema(self) -> str:
        return as_string(self.to_dict()["schema"])

    @property
    def evidence_tier(self) -> str:
        return as_string(as_object(loads(self._snapshot))["evidence_tier"])

    @property
    def content_sha256(self) -> str:
        return as_string(as_object(loads(self._snapshot))["content_sha256"])

    def to_dict(self) -> dict[str, Json]:
        """Return a freshly parsed mutable copy detached from internal snapshot state."""
        return as_object(loads(self._snapshot))


@dataclass(frozen=True, slots=True, init=False)
class ComparisonArtifact:
    """Immutable validated snapshot of a ``contextra.comparison/1`` document."""

    _snapshot: str

    def __init__(self) -> None:
        raise TypeError("ComparisonArtifact must be created via compare_runs or load_comparison")

    @property
    def schema(self) -> str:
        return as_string(self.to_dict()["schema"])

    @property
    def classification(self) -> str:
        return as_string(as_object(loads(self._snapshot))["classification"])

    @property
    def content_sha256(self) -> str:
        return as_string(as_object(loads(self._snapshot))["content_sha256"])

    def to_dict(self) -> dict[str, Json]:
        """Return a freshly parsed mutable copy detached from internal snapshot state."""
        return as_object(loads(self._snapshot))


@dataclass(frozen=True, slots=True, init=False)
class BundleVerification:
    """Immutable verified consistency result of an offline portable directory bundle."""

    _bundle_dir: Path
    _manifest_snapshot: str

    def __init__(self) -> None:
        raise TypeError("BundleVerification must be created via verify_bundle")

    @property
    def bundle_dir(self) -> Path:
        return self._bundle_dir

    @property
    def artifact_schema(self) -> str:
        return as_string(as_object(loads(self._manifest_snapshot))["artifact_schema"])

    @property
    def artifact_content_sha256(self) -> str:
        return as_string(as_object(loads(self._manifest_snapshot))["artifact_content_sha256"])

    @property
    def evidence_tier(self) -> str:
        return as_string(as_object(loads(self._manifest_snapshot))["evidence_tier"])

    @property
    def integrity_scope(self) -> str:
        return as_string(as_object(loads(self._manifest_snapshot))["integrity_scope"])

    def manifest_to_dict(self) -> dict[str, Json]:
        """Return a detached copy of the validated ``manifest.json`` document."""
        return as_object(loads(self._manifest_snapshot))


def _wrap_projection(
    payload: Mapping[str, Json], *, limits: ReportingLimits
) -> ReportingProjection:
    raw_bytes = _check_canonical_reporting_budget(
        payload,
        "projection",
        max_bytes=limits.max_projection_json_bytes,
        max_depth=limits.max_depth,
        include_lf=True,
    )
    inst = object.__new__(ReportingProjection)
    object.__setattr__(inst, "_snapshot", raw_bytes[:-1].decode("utf-8"))
    return inst


def _wrap_comparison(payload: Mapping[str, Json], *, limits: ReportingLimits) -> ComparisonArtifact:
    raw_bytes = _check_canonical_reporting_budget(
        payload,
        "comparison",
        max_bytes=limits.max_artifact_bytes,
        max_depth=limits.max_depth,
        include_lf=True,
    )
    inst = object.__new__(ComparisonArtifact)
    object.__setattr__(inst, "_snapshot", raw_bytes[:-1].decode("utf-8"))
    return inst


def _wrap_verification(
    bundle_dir: Path, manifest_payload: Mapping[str, Json], *, limits: ReportingLimits
) -> BundleVerification:
    raw_bytes = _check_canonical_reporting_budget(
        manifest_payload,
        "manifest",
        max_bytes=limits.max_manifest_bytes,
        max_depth=limits.max_depth,
        include_lf=True,
    )
    inst = object.__new__(BundleVerification)
    object.__setattr__(inst, "_bundle_dir", bundle_dir)
    object.__setattr__(inst, "_manifest_snapshot", raw_bytes[:-1].decode("utf-8"))
    return inst


def _unwrap_projection(
    projection: ReportingProjection, *, limits: ReportingLimits = DEFAULT_LIMITS
) -> dict[str, Json]:
    if type(projection) is not ReportingProjection:
        raise ReportingError("projection: expected ReportingProjection instance")
    try:
        snap = object.__getattribute__(projection, "_snapshot")
    except AttributeError:
        raise ReportingError("projection: uninitialized ReportingProjection instance") from None
    if not isinstance(snap, str):
        raise ReportingError("projection: corrupted ReportingProjection snapshot")
    parsed = loads_bounded_reporting_json(snap.encode("utf-8"), stage="projection", limits=limits)
    return validate_projection_payload(parsed, limits=limits)


def _unwrap_comparison(
    comparison: ComparisonArtifact, *, limits: ReportingLimits = DEFAULT_LIMITS
) -> dict[str, Json]:
    if type(comparison) is not ComparisonArtifact:
        raise ReportingError("comparison: expected ComparisonArtifact instance")
    try:
        snap = object.__getattribute__(comparison, "_snapshot")
    except AttributeError:
        raise ReportingError("comparison: uninitialized ComparisonArtifact instance") from None
    if not isinstance(snap, str):
        raise ReportingError("comparison: corrupted ComparisonArtifact snapshot")
    parsed = loads_bounded_reporting_json(snap.encode("utf-8"), stage="comparison", limits=limits)
    return validate_comparison_payload(parsed, limits=limits)


def _read_regular_file_bytes(path: Path, stage: str, max_bytes: int) -> tuple[bytes, str]:
    try:
        raw = _read_bounded_bytes(path, stage, max_bytes, ReportingError)
    except AuthorizationError:
        raise
    except ReportingError:
        raise
    except OSError:
        raise ReportingError(f"{stage}: cannot read local file") from None
    return raw, sha256(raw).hexdigest()


def _parse_recorded_result_once(
    source_path: Path, limits: ReportingLimits
) -> tuple[ExperimentResult, str]:
    raw, raw_sha256 = _read_regular_file_bytes(source_path, "source", limits.max_source_bytes)
    try:
        parsed_result = _parse_result(raw.decode("utf-8", errors="strict"))
    except AuthorizationError:
        raise
    except (ResultError, UnicodeError, ValueError, KeyError, TypeError, OverflowError):
        raise ReportingError("source: invalid result artifact") from None
    return parsed_result, raw_sha256


def _write_snapshot_file(directory: Path, name: str, data: bytes) -> Path:
    path = directory / name
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        view = memoryview(data)
        written = 0
        while written < len(view):
            written += os.write(fd, view[written:])
    finally:
        os.close(fd)
    return path


def _project_run_with_limits(
    source: str | Path,
    *,
    dataset: Dataset | None = None,
    evaluator: str | None = None,
    profile: ReferenceProfile | None = None,
    evaluation: EvaluationArtifact | str | Path | None = None,
    pricing: PricingModel | None = None,
    economics: EconomicsArtifact | str | Path | None = None,
    limits: ReportingLimits = DEFAULT_LIMITS,
    _raw_source_bytes: tuple[bytes, str] | None = None,
) -> ReportingProjection:
    source_path = Path(source)

    if dataset is None:
        if any(x is not None for x in (evaluator, profile, evaluation, pricing, economics)):
            raise ReportingError(
                "join: dataset is required for verified evaluation or economics joins"
            )
        if _raw_source_bytes is not None:
            raw_src, source_sha256 = _raw_source_bytes
            if len(raw_src) > limits.max_source_bytes:
                raise ReportingError("source: file exceeds byte limit")
            try:
                parsed_res = _parse_result(raw_src.decode("utf-8", errors="strict"))
            except AuthorizationError:
                raise
            except (ResultError, UnicodeError, ValueError, KeyError, TypeError, OverflowError):
                raise ReportingError("source: invalid result artifact") from None
        else:
            parsed_res, source_sha256 = _parse_recorded_result_once(source_path, limits)
        raw_res_dict = parsed_res.to_dict()
        if raw_res_dict.get("schema") == RESULT_V5_SCHEMA:
            raise ReportingError(
                "source: contextra.result/5 is not supported by generic projection/export/compare; "
                "use native 'contextra report' or retrieval study summary"
            )
        payload = build_projection_payload(
            raw_res_dict,
            result_sha256=source_sha256,
            evidence_tier="recorded_inspection",
            limits=limits,
            dataset_kind="unverified_recorded",
        )
        return _wrap_projection(payload, limits=limits)

    if type(dataset) is not Dataset:
        raise ReportingError("dataset: expected validated Dataset instance")
    try:
        dataset.validate()
    except _JOIN_ERRORS:
        raise ReportingError("dataset: invalid dataset") from None

    effective_eval = "eval-v1" if evaluator is None else evaluator
    if effective_eval not in {"eval-v1", "eval-v2"}:
        raise ReportingError("evaluation: unsupported evaluator (expected eval-v1 or eval-v2)")
    if effective_eval == "eval-v1" and (profile is not None or evaluation is not None):
        raise ReportingError("evaluation: profile and evaluation require evaluator eval-v2")
    if effective_eval == "eval-v2" and (profile is None or evaluation is None):
        raise ReportingError(
            "evaluation: eval-v2 verified join requires both profile and evaluation"
        )
    if economics is not None and pricing is None:
        raise ReportingError("economics: persisted economics artifact requires pricing")

    if _raw_source_bytes is not None:
        raw_src, source_sha256 = _raw_source_bytes
        if len(raw_src) > limits.max_source_bytes:
            raise ReportingError("source: file exceeds byte limit")
    else:
        raw_src, source_sha256 = _read_regular_file_bytes(
            source_path, "source", limits.max_source_bytes
        )
    try:
        _, result_data = _read_replay_with_data(raw_src, dataset, economics_mode=False)
    except AuthorizationError:
        raise
    except _JOIN_ERRORS:
        raise ReportingError(
            "source: result does not match supplied verified dataset contract"
        ) from None
    if result_data.get("schema") == RESULT_V5_SCHEMA:
        raise ReportingError(
            "source: contextra.result/5 is not supported by generic projection/export/compare; "
            "use native 'contextra report' or retrieval study summary"
        )

    with tempfile.TemporaryDirectory() as snap_dir:
        snap_root = Path(snap_dir)
        snap_source = _write_snapshot_file(snap_root, "source.json", raw_src)

        eval_data: dict[str, Json] | None = None
        eval_sha256: str | None = None
        prof_data: dict[str, Json] | None = None
        eval_obj: EvaluationArtifact | None = None
        if effective_eval == "eval-v2":
            assert profile is not None and evaluation is not None
            try:
                validate_profile(profile, dataset)
                prof_data = {
                    "fingerprint": profile.fingerprint,
                    "profile_id": profile.profile_id,
                    "questions": [q.question_id for q in profile.questions],
                    "revision": profile.revision,
                }
                if isinstance(evaluation, (str, Path)):
                    raw_eval, eval_sha256 = _read_regular_file_bytes(
                        Path(evaluation), "evaluation", limits.max_artifact_bytes
                    )
                    snap_eval = _write_snapshot_file(snap_root, "evaluation.json", raw_eval)
                    eval_obj = load_evaluation(
                        snap_eval,
                        source=snap_source,
                        dataset=dataset,
                        profile=profile,
                        evaluator="eval-v2",
                    )
                elif type(evaluation) is EvaluationArtifact:
                    expected_eval = load_evaluation_from_obj(
                        evaluation, source=snap_source, dataset=dataset, profile=profile
                    )
                    eval_obj = expected_eval
                else:
                    raise ReportingError("evaluation: invalid evaluation artifact object")
                eval_data = eval_obj.to_dict()
            except AuthorizationError:
                raise
            except ReportingError:
                raise
            except _JOIN_ERRORS:
                raise ReportingError(
                    "evaluation: evaluation or reference-profile does not match verified source"
                ) from None

        pricing_data: dict[str, Json] | None = None
        econ_data: dict[str, Json] | None = None
        econ_sha256: str | None = None
        if pricing is not None:
            if type(pricing) is not PricingModel:
                raise ReportingError("pricing: expected validated PricingModel instance")
            try:
                validate_pricing(pricing)
                pricing_data = {**pricing.to_dict(), "fingerprint": pricing.fingerprint}
                if economics is not None:
                    if isinstance(economics, (str, Path)):
                        raw_econ, econ_sha256 = _read_regular_file_bytes(
                            Path(economics), "economics", limits.max_artifact_bytes
                        )
                        snap_econ = _write_snapshot_file(snap_root, "economics.json", raw_econ)
                        econ_obj = load_economics(
                            snap_econ,
                            source=snap_source,
                            dataset=dataset,
                            pricing=pricing,
                            evaluator=effective_eval,
                            profile=profile,
                            evaluation=eval_obj,
                        )
                    elif type(economics) is EconomicsArtifact:
                        derived = derive_economics(
                            snap_source,
                            dataset=dataset,
                            pricing=pricing,
                            evaluator=effective_eval,
                            profile=profile,
                            evaluation=eval_obj,
                        )
                        if canonical(as_object(loads(_econ_snapshot(economics)))) != _econ_snapshot(
                            derived
                        ):
                            raise ReportingError(
                                "economics: supplied economics artifact does not match"
                            )
                        econ_obj = derived
                    else:
                        raise ReportingError("economics: invalid economics artifact object")
                else:
                    econ_obj = derive_economics(
                        snap_source,
                        dataset=dataset,
                        pricing=pricing,
                        evaluator=effective_eval,
                        profile=profile,
                        evaluation=eval_obj,
                    )
                econ_data = econ_obj.to_dict()
            except AuthorizationError:
                raise
            except ReportingError:
                raise
            except _JOIN_ERRORS:
                raise ReportingError(
                    "economics: pricing or economics does not match verified source and bindings"
                ) from None

    ds_manifest = dataset.manifest.to_dict()
    ds_kind = "builtin" if ds_manifest["dataset_id"] in BUILTIN_DATASETS else "local_dataset"
    ans_map = {a.question_id: a.answerable for a in dataset.annotations}
    gold_passages = {
        a.question_id: {e.passage_id for e in a.evidence if e.passage_id is not None}
        for a in dataset.annotations
    }
    verified_emb_prep = _verified_emb_prep_hint(result_data)
    payload = build_projection_payload(
        result_data,
        result_sha256=source_sha256,
        evidence_tier="verified_join",
        limits=limits,
        dataset_kind=ds_kind,
        dataset_question_answerable=ans_map,
        dataset_gold_passages=gold_passages,
        evaluation_data=eval_data,
        evaluation_sha256=eval_sha256,
        economics_data=econ_data,
        economics_sha256=econ_sha256,
        profile_data=prof_data,
        pricing_data=pricing_data,
        verified_embedding_prep=verified_emb_prep,
    )
    return _wrap_projection(payload, limits=limits)


def load_evaluation_from_obj(
    artifact: EvaluationArtifact,
    *,
    source: Path,
    dataset: Dataset,
    profile: ReferenceProfile,
) -> EvaluationArtifact:
    from .replay import evaluate_result

    expected = evaluate_result(source, dataset=dataset, profile=profile, evaluator="eval-v2")
    if canonical(artifact.to_dict()) != _eval_snapshot(expected):
        raise ReportingError("evaluation: evaluation artifact does not match verified evaluation")
    return expected


def _verified_emb_prep_hint(result_data: Mapping[str, Json]) -> dict[str, Json] | None:
    prep = result_data.get("embedding_preparation")
    if not isinstance(prep, Mapping):
        return None
    tokens = prep.get("tokens")
    if isinstance(tokens, Mapping):
        return {"tokens": dict(tokens)}
    return None


def project_run(
    source: str | Path,
    *,
    dataset: Dataset | None = None,
    evaluator: str | None = None,
    profile: ReferenceProfile | None = None,
    evaluation: EvaluationArtifact | str | Path | None = None,
    pricing: PricingModel | None = None,
    economics: EconomicsArtifact | str | Path | None = None,
) -> ReportingProjection:
    """Create a validated allowlisted reporting projection at recorded or verified tier."""
    return _project_run_with_limits(
        source,
        dataset=dataset,
        evaluator=evaluator,
        profile=profile,
        evaluation=evaluation,
        pricing=pricing,
        economics=economics,
        limits=DEFAULT_LIMITS,
    )


def load_projection(
    path: str | Path,
    *,
    limits: ReportingLimits = DEFAULT_LIMITS,
) -> ReportingProjection:
    """Strictly load and validate a persisted ``contextra.reporting_projection/1`` file."""
    raw, _ = _read_regular_file_bytes(Path(path), "projection", limits.max_artifact_bytes)
    return _load_projection_bytes(raw, limits=limits)


def _load_projection_bytes(raw: bytes, *, limits: ReportingLimits) -> ReportingProjection:
    parsed = loads_bounded_reporting_json(
        raw, stage="projection", limits=limits, max_bytes=limits.max_projection_json_bytes
    )
    validated = validate_projection_payload(parsed, limits=limits)
    return _wrap_projection(validated, limits=limits)


def compare_runs(
    inputs: Sequence[ReportingProjection | str | Path],
    *,
    dataset: Dataset | None = None,
    evaluator: str | None = None,
    profile: ReferenceProfile | None = None,
    evaluation: EvaluationArtifact | str | Path | None = None,
    pricing: PricingModel | None = None,
    economics: EconomicsArtifact | str | Path | None = None,
    strategy_pairs: Sequence[tuple[str, str]] | None = None,
    limits: ReportingLimits = DEFAULT_LIMITS,
) -> ComparisonArtifact:
    """Compare 2..MAX_COMPARE_RUNS projections or runs with metric-level compatibility checks."""
    if not isinstance(inputs, Sequence) or isinstance(inputs, (str, bytes)):
        raise ReportingError("comparison: inputs must be a sequence of runs or projections")
    if len(inputs) < 2:
        raise ReportingError("comparison: at least 2 inputs are required")
    if len(inputs) > limits.max_compare_runs:
        raise ReportingError("comparison: number of inputs exceeds MAX_COMPARE_RUNS")

    has_join_args = any(
        x is not None for x in (dataset, evaluator, profile, evaluation, pricing, economics)
    )
    projected_dicts: list[dict[str, Json]] = []
    for item in inputs:
        if isinstance(item, ReportingProjection):
            if has_join_args:
                raise ReportingError(
                    "comparison: verified join flags cannot be combined with existing projections"
                )
            projected_dicts.append(_unwrap_projection(item, limits=limits))
        elif isinstance(item, (str, Path)):
            p = Path(item)
            raw, _ = _read_regular_file_bytes(p, "comparison", limits.max_artifact_bytes)
            head = loads_bounded_reporting_json(raw, stage="comparison", limits=limits)
            if head.get("schema") in PROJECTION_SCHEMAS:
                if has_join_args:
                    raise ReportingError(
                        "comparison: verified join flags cannot be combined with projection files"
                    )
                validated = validate_projection_payload(head, limits=limits)
                projected_dicts.append(validated)
            else:
                proj = _project_run_with_limits(
                    p,
                    dataset=dataset,
                    evaluator=evaluator,
                    profile=profile,
                    evaluation=evaluation,
                    pricing=pricing,
                    economics=economics,
                    limits=limits,
                    _raw_source_bytes=(raw, sha256(raw).hexdigest()),
                )
                projected_dicts.append(proj.to_dict())
        else:
            raise ReportingError("comparison: invalid input item type")

    payload = build_comparison_payload(
        projected_dicts, strategy_pairs=strategy_pairs, limits=limits
    )
    return _wrap_comparison(payload, limits=limits)


def load_comparison(
    path: str | Path,
    *,
    limits: ReportingLimits = DEFAULT_LIMITS,
) -> ComparisonArtifact:
    """Strictly load and validate a persisted ``contextra.comparison/1`` file."""
    raw, _ = _read_regular_file_bytes(Path(path), "comparison", limits.max_artifact_bytes)
    parsed = loads_bounded_reporting_json(raw, stage="comparison", limits=limits)
    validated = validate_comparison_payload(parsed, limits=limits)
    return _wrap_comparison(validated, limits=limits)


def render_projection_csv(projection: ReportingProjection) -> str:
    """Render validated ``ReportingProjection`` to formula-safe typed CSV string."""
    return render_projection_csv_payload(_unwrap_projection(projection))


def render_projection_markdown(projection: ReportingProjection) -> str:
    """Render validated ``ReportingProjection`` to safe Markdown string."""
    return render_projection_markdown_payload(_unwrap_projection(projection))


def render_projection_html(projection: ReportingProjection) -> str:
    """Render validated ``ReportingProjection`` to offline accessible static HTML5."""
    return render_projection_html_payload(_unwrap_projection(projection))


def render_comparison_csv(comparison: ComparisonArtifact) -> str:
    """Render validated ``ComparisonArtifact`` to formula-safe typed CSV string."""
    return render_comparison_csv_payload(_unwrap_comparison(comparison))


def render_comparison_markdown(comparison: ComparisonArtifact) -> str:
    """Render validated ``ComparisonArtifact`` to safe Markdown string."""
    return render_comparison_markdown_payload(_unwrap_comparison(comparison))


def render_comparison_html(comparison: ComparisonArtifact) -> str:
    """Render validated ``ComparisonArtifact`` to offline accessible static HTML5."""
    return render_comparison_html_payload(_unwrap_comparison(comparison))


# ---------------------------------------------------------------------------
# Exclusive POSIX Bundle Publication & Strict Verification (US3)
# ---------------------------------------------------------------------------


def _write_new(
    directory: int, name: str, data: bytes, *, return_identity: bool = False
) -> tuple[int, int] | None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(name, flags, 0o600, dir_fd=directory)
    try:
        view = memoryview(data)
        written = 0
        while written < len(view):
            written += os.write(fd, view[written:])
        os.fsync(fd)
        if not return_identity:
            return None
        st = os.fstat(fd)
        return st.st_dev, st.st_ino
    finally:
        os.close(fd)


def _is_ours(directory: int, name: str, identity: tuple[int, int]) -> bool:
    try:
        st = os.stat(name, dir_fd=directory, follow_symlinks=False)
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode) and (st.st_dev, st.st_ino) == identity


def _publish_bundle(
    artifact: ReportingProjection | ComparisonArtifact,
    output_dir: str | Path,
    *,
    limits: ReportingLimits = DEFAULT_LIMITS,
    _fault_hook: Callable[[str], None] | None = None,
) -> Path:
    hook = _fault_hook or (lambda _stage: None)
    if type(artifact) is ReportingProjection:
        doc = _unwrap_projection(artifact, limits=limits)
        schema = as_string(doc["schema"])
        tier = as_string(doc["evidence_tier"])
        json_bytes = _check_canonical_reporting_budget(
            doc, "bundle", max_bytes=limits.max_projection_json_bytes, max_depth=limits.max_depth
        )
        csv_bytes = render_projection_csv_payload(doc, limits=limits).encode("utf-8")
        md_bytes = render_projection_markdown_payload(doc, limits=limits).encode("utf-8")
        html_bytes = render_projection_html_payload(doc, limits=limits).encode("utf-8")
    elif type(artifact) is ComparisonArtifact:
        doc = _unwrap_comparison(artifact, limits=limits)
        schema = as_string(doc["schema"])
        tier = as_string(doc["classification"])
        json_bytes = _check_canonical_reporting_budget(
            doc, "bundle", max_bytes=limits.max_artifact_bytes, max_depth=limits.max_depth
        )
        csv_bytes = render_comparison_csv_payload(doc, limits=limits).encode("utf-8")
        md_bytes = render_comparison_markdown_payload(doc, limits=limits).encode("utf-8")
        html_bytes = render_comparison_html_payload(doc, limits=limits).encode("utf-8")
    else:
        raise ReportingError("bundle: expected ReportingProjection or ComparisonArtifact")

    member_bytes: dict[str, bytes] = {
        "report.csv": csv_bytes,
        "report.html": html_bytes,
        "report.json": json_bytes,
        "report.md": md_bytes,
    }
    manifest_doc = build_manifest_payload(
        schema, as_string(doc["content_sha256"]), tier, member_bytes, limits=limits
    )
    manifest_bytes = _check_canonical_reporting_budget(
        manifest_doc, "manifest", max_bytes=limits.max_manifest_bytes, max_depth=limits.max_depth
    )

    if not str(output_dir).strip():
        raise ReportingError("output: bundle destination path is empty")
    dest = Path(output_dir)
    if len(dest.name) > limits.max_path_component_chars:
        raise ReportingError("output: bundle directory name exceeds path limit")

    try:
        hook("before-reservation")
        with contextlib.suppress(FileNotFoundError):
            dest.lstat()
            raise ReportingError("output: bundle destination already exists")
        dest.mkdir(parents=True, exist_ok=False)
        hook("after-reservation")
        dir_flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
        dir_fd = os.open(dest, dir_flags)
    except ReportingError:
        raise
    except KeyboardInterrupt:
        raise _PublicationCancelled() from None
    except (OSError, NotImplementedError):
        raise ReportingError("output: cannot reserve portable bundle destination") from None

    staged_id: tuple[int, int] | None = None
    committed = False
    try:
        for name, stage in (
            ("report.csv", "csv-write"),
            ("report.md", "md-write"),
            ("report.html", "html-write"),
            ("report.json", "json-write"),
        ):
            hook(stage)
            _write_new(dir_fd, name, member_bytes[name])

        hook("before-manifest-tmp")
        staged_id = _write_new(dir_fd, _MANIFEST_TEMP, manifest_bytes, return_identity=True)
        assert staged_id is not None

        hook("before-link")
        try:
            hook("link-write")
            os.link(
                _MANIFEST_TEMP,
                _MANIFEST_FILE,
                src_dir_fd=dir_fd,
                dst_dir_fd=dir_fd,
                follow_symlinks=False,
            )
            committed = True
            hook("after-link")
        except BaseException as exc:
            if staged_id is not None and _is_ours(dir_fd, _MANIFEST_FILE, staged_id):
                committed = True
                if not isinstance(exc, (OSError, NotImplementedError, KeyboardInterrupt)):
                    raise
            elif isinstance(exc, KeyboardInterrupt):
                raise _PublicationCancelled() from None
            elif isinstance(exc, (OSError, NotImplementedError)):
                raise ReportingError("output: failed to commit bundle manifest") from None
            else:
                raise

        try:
            hook("cleanup")
            if staged_id is not None and _is_ours(dir_fd, _MANIFEST_TEMP, staged_id):
                os.unlink(_MANIFEST_TEMP, dir_fd=dir_fd)
            hook("cancel-cleanup")
        except KeyboardInterrupt:
            if staged_id is not None and _is_ours(dir_fd, _MANIFEST_TEMP, staged_id):
                with contextlib.suppress(OSError):
                    os.unlink(_MANIFEST_TEMP, dir_fd=dir_fd)
        except (OSError, NotImplementedError):
            if staged_id is not None and _is_ours(dir_fd, _MANIFEST_TEMP, staged_id):
                raise ReportingError(
                    "output: bundle cleanup incomplete; portable directory contains staging file"
                ) from None
    except ReportingError:
        if not committed:
            with contextlib.suppress(OSError):
                if staged_id is not None and _is_ours(dir_fd, _MANIFEST_TEMP, staged_id):
                    os.unlink(_MANIFEST_TEMP, dir_fd=dir_fd)
        raise
    except KeyboardInterrupt:
        if committed:
            with contextlib.suppress(BaseException):
                if staged_id is not None and _is_ours(dir_fd, _MANIFEST_TEMP, staged_id):
                    os.unlink(_MANIFEST_TEMP, dir_fd=dir_fd)
        else:
            with contextlib.suppress(OSError):
                if staged_id is not None and _is_ours(dir_fd, _MANIFEST_TEMP, staged_id):
                    os.unlink(_MANIFEST_TEMP, dir_fd=dir_fd)
            raise _PublicationCancelled() from None
    except (OSError, NotImplementedError):
        if not committed:
            with contextlib.suppress(OSError):
                if staged_id is not None and _is_ours(dir_fd, _MANIFEST_TEMP, staged_id):
                    os.unlink(_MANIFEST_TEMP, dir_fd=dir_fd)
            raise ReportingError("output: failed while writing bundle files") from None
    finally:
        with contextlib.suppress(OSError):
            os.close(dir_fd)

    if committed:
        verify_bundle(dest, limits=limits)
        return dest
    raise ReportingError("output: bundle publication did not commit")


def write_export_bundle(
    artifact: ReportingProjection | ComparisonArtifact,
    output_dir: str | Path,
) -> Path:
    """Atomically publish complete 5-file portable bundle to non-existing ``output_dir``."""
    return _publish_bundle(artifact, output_dir, limits=DEFAULT_LIMITS)


def _read_dir_member_bounded(
    dir_fd: int, name: str, *, max_bytes: int, stage: str = "bundle"
) -> bytes:
    flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW
    try:
        fd = os.open(name, flags, dir_fd=dir_fd)
    except OSError:
        raise ReportingError(f"{stage}: cannot safely open bundle member") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ReportingError(f"{stage}: member must be a regular file")
        if st.st_nlink != 1:
            raise ReportingError(f"{stage}: hardlink alias detected in bundle")
        if st.st_size > max_bytes:
            raise ReportingError(f"{stage}: member exceeds byte limit")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65_536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ReportingError(f"{stage}: member stream exceeds byte limit")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def verify_bundle(
    bundle_dir: str | Path,
    *,
    limits: ReportingLimits = DEFAULT_LIMITS,
) -> BundleVerification:
    """Strictly verify offline portable directory inventory, digests and JSON schemas."""
    if not isinstance(bundle_dir, (str, Path)):
        raise ReportingError("bundle: invalid bundle_dir type")
    root = Path(bundle_dir)
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
    try:
        dir_fd = os.open(root, dir_flags)
    except OSError:
        raise ReportingError("bundle: destination is missing, unreadable, or a symlink") from None

    try:
        entries = os.listdir(dir_fd)
        expected_entries = sorted([*BUNDLE_FILE_NAMES, _MANIFEST_FILE])
        if len(entries) != limits.max_bundle_files or sorted(entries) != expected_entries:
            raise ReportingError(
                "bundle: directory inventory must contain exact 5 portable bundle files only"
            )
        manifest_raw = _read_dir_member_bounded(
            dir_fd, _MANIFEST_FILE, max_bytes=limits.max_manifest_bytes
        )
        manifest_obj = loads_bounded_reporting_json(
            manifest_raw, stage="manifest", limits=limits, max_bytes=limits.max_manifest_bytes
        )
        validated_manifest = validate_manifest_payload(manifest_obj, limits=limits)

        budget_by_path = {
            "report.csv": limits.max_csv_bytes,
            "report.html": limits.max_html_bytes,
            "report.json": limits.max_artifact_bytes,
            "report.md": limits.max_markdown_bytes,
        }
        report_json_raw = b""
        for entry in as_array(validated_manifest["files"]):
            eo = as_object(entry)
            rel = as_string(eo["path"])
            raw_member = _read_dir_member_bounded(dir_fd, rel, max_bytes=budget_by_path[rel])
            if len(raw_member) != eo["size_bytes"]:
                raise ReportingError(f"bundle: size mismatch for {rel}")
            if sha256(raw_member).hexdigest() != eo["sha256"]:
                raise ReportingError(f"bundle: sha256 digest mismatch for {rel}")
            if rel == _REPORT_JSON:
                report_json_raw = raw_member

        parsed_doc = loads_bounded_reporting_json(
            report_json_raw, stage="bundle.report", limits=limits
        )
        art_schema = as_string(validated_manifest["artifact_schema"])
        if art_schema in PROJECTION_SCHEMAS:
            validated_doc = validate_projection_payload(parsed_doc, limits=limits)
            actual_tier = as_string(validated_doc["evidence_tier"])
        else:
            validated_doc = validate_comparison_payload(parsed_doc, limits=limits)
            actual_tier = as_string(validated_doc["classification"])
        if (
            validated_doc["schema"] != art_schema
            or validated_doc["content_sha256"] != validated_manifest["artifact_content_sha256"]
            or actual_tier != validated_manifest["evidence_tier"]
        ):
            raise ReportingError("bundle: manifest metadata mismatches report.json content")
        return _wrap_verification(root, validated_manifest, limits=limits)
    finally:
        with contextlib.suppress(OSError):
            os.close(dir_fd)
