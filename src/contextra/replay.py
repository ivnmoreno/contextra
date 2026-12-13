"""Source-bound evaluation and validation of independent artifacts."""

import os
from dataclasses import dataclass
from pathlib import Path

from .dataset import Dataset
from .expanded_metrics import (
    component_measure,
    retrieval_and_delivery,
    sufficiency_measure,
    summarize,
)
from .jsonio import (
    MAX_ECONOMIC_ID_CHARS,
    MAX_EVALUATION_BYTES,
    MAX_JSON_DEPTH,
    MAX_LEDGER_ENTRIES,
    EconomicsError,
    EvaluationError,
    Json,
    _check_economic_id,
    _loads_bounded_economics_json,
    as_array,
    as_object,
    canonical,
    evaluation_json,
    fingerprint,
    loads,
)
from .reference_profile import (
    PROFILE_SCHEMA_V2,
    DatasetIdentity,
    ReferenceProfile,
    validate_profile,
)
from .replay_source import ReplaySource, read_replay_source


def _verified_inputs(
    source: str | Path, dataset: Dataset, profile: ReferenceProfile, evaluator: str
) -> ReplaySource:
    if evaluator != "eval-v2":
        raise EvaluationError("evaluation: unsupported evaluator")
    validate_profile(profile, dataset)
    return read_replay_source(source, dataset)


def _answer_rows(replay: ReplaySource, profile: ReferenceProfile) -> list[dict[str, Json]]:
    components = {q.question_id: q.components for q in profile.questions}
    rows: list[dict[str, Json]] = []
    for obs in replay.observations:
        component, outcome = component_measure(
            obs.status, obs.answer, obs.annotation.answerable, components[obs.key[0]]
        )
        rows.append(
            {
                "question_id": obs.key[0],
                "strategy_id": obs.key[1],
                "status": obs.status,
                "request_attempted": obs.request_attempted,
                "effective_route": obs.effective_route,
                "legacy_outcome": obs.legacy_outcome,
                "outcome": outcome,
                "component": component,
            }
        )
    return rows


_SCHEMA = "contextra.evaluation/1"
_SCHEMA_V2 = "contextra.evaluation/2"
_SUPPORTED_SCHEMAS = (_SCHEMA, _SCHEMA_V2)
_METHODS: dict[str, Json] = {
    "evaluator": "eval-v2",
    "normalization": "norm-v1",
    "abstention": "sentinel-exact-v1",
    "ranking": "annotated-passage-ranking-v1",
    "evidence": "legacy-delivered-evidence-v1",
    "aggregation": "evaluation-populations-v1",
}
_METHODS_V2: dict[str, Json] = {
    **_METHODS,
    "sufficiency": "delivered-span-sufficiency-v1",
}
_LIMITATIONS = (
    "lexical_presence_only",
    "annotated_relevance_only",
    "historical_vectors_unavailable",
    "attempt_is_local",
    "attribution_unsupported",
    "scope_limited_to_source_workload",
)
_LIMITATIONS_V2 = (
    *_LIMITATIONS,
    "sufficiency_is_annotated_evidence_not_causality",
    "sufficiency_does_not_guarantee_answerability",
)


@dataclass(frozen=True, slots=True, init=False)
class EvaluationArtifact:
    """Immutable evaluation derived from, or checked against, validated source inputs."""

    _snapshot: str

    def __init__(self) -> None:
        raise TypeError("use evaluate_result or load_evaluation")

    def to_dict(self) -> dict[str, Json]:
        """Get a detached copy of the validated artifact."""
        return as_object(loads(self._snapshot))


def _snapshot(artifact: EvaluationArtifact) -> str:
    if type(artifact) is not EvaluationArtifact or not isinstance(
        getattr(artifact, "_snapshot", None), str
    ):
        raise EvaluationError("evaluation: expected a validated artifact")
    return artifact._snapshot


def _evaluate_replay(
    replay: ReplaySource,
    dataset: Dataset,
    profile: ReferenceProfile,
    evaluator: str,
) -> EvaluationArtifact:
    if evaluator != "eval-v2":
        raise EvaluationError("evaluation: unsupported evaluator")
    validate_profile(profile, dataset)
    if replay.dataset != DatasetIdentity.from_dataset(dataset):
        raise EvaluationError("source: invalid or inconsistent result")
    rows = _answer_rows(replay, profile)
    documents = {doc.id: doc.text for doc in dataset.corpus}
    is_v2 = profile.schema == PROFILE_SCHEMA_V2
    routes_by_q = {q.question_id: q.sufficient_routes for q in profile.questions} if is_v2 else {}
    for row, obs in zip(rows, replay.observations, strict=True):
        row.update(retrieval_and_delivery(obs, documents, replay.passages))
        if is_v2:
            row["sufficiency"] = sufficiency_measure(obs, routes_by_q.get(obs.key[0]))
    payload: dict[str, Json] = {
        "schema": _SCHEMA_V2 if is_v2 else _SCHEMA,
        "source": replay.identity.to_dict(),
        "dataset": replay.dataset.to_dict(),
        "profile": {
            "profile_id": profile.profile_id,
            "revision": profile.revision,
            "schema": profile.schema,
            "fingerprint": profile.fingerprint,
        },
        "methods": _METHODS_V2 if is_v2 else _METHODS,
        "rows": list[Json](rows),
        "summaries": summarize(
            rows,
            replay.strategies,
            {a.question_id for a in dataset.annotations if a.answerable},
            include_sufficiency=is_v2,
        ),
        "limitations": list[Json](_LIMITATIONS_V2 if is_v2 else _LIMITATIONS),
    }
    payload["content_sha256"] = fingerprint(payload)
    artifact = object.__new__(EvaluationArtifact)
    object.__setattr__(artifact, "_snapshot", canonical(payload))
    return artifact


def _validate_evaluation_payload(
    candidate: Json,
    replay: ReplaySource,
    dataset: Dataset,
    profile: ReferenceProfile,
    evaluator: str,
) -> EvaluationArtifact:
    if not isinstance(candidate, dict) or candidate.get("schema") not in _SUPPORTED_SCHEMAS:
        raise EvaluationError("artifact: unsupported schema or invalid input")
    digest = candidate.get("content_sha256")
    if digest != fingerprint({k: v for k, v in candidate.items() if k != "content_sha256"}):
        raise EvaluationError("artifact: content fingerprint mismatch")
    expected = _evaluate_replay(replay, dataset, profile, evaluator)
    if canonical(candidate) != _snapshot(expected):
        raise EvaluationError("artifact: contradicts bound evaluation inputs")
    return expected


def _validate_bounded_evaluation_artifact(
    artifact: EvaluationArtifact,
    *,
    max_bytes: int = MAX_EVALUATION_BYTES,
    max_depth: int = MAX_JSON_DEPTH,
    max_rows: int = MAX_LEDGER_ENTRIES,
    max_id_chars: int = MAX_ECONOMIC_ID_CHARS,
) -> dict[str, Json]:
    if type(artifact) is not EvaluationArtifact or not isinstance(
        getattr(artifact, "_snapshot", None), str
    ):
        raise EconomicsError("evaluation: expected a validated artifact")
    raw = artifact._snapshot.encode("utf-8")
    if len(raw) > max_bytes:
        raise EconomicsError("evaluation: input exceeds byte limit")
    data = as_object(
        _loads_bounded_economics_json(
            raw, "evaluation", max_depth=max_depth, max_array_len=max_rows
        )
    )
    if data.get("schema") not in _SUPPORTED_SCHEMAS:
        raise EconomicsError("evaluation: invalid input")
    try:
        rows = as_array(data["rows"])
        summaries = as_array(data["summaries"])
        if len(rows) > max_rows or len(summaries) > max_rows:
            raise EconomicsError("evaluation: invalid input")
        source_obj = as_object(data["source"])
        dataset_obj = as_object(data["dataset"])
        profile_obj = as_object(data["profile"])
        _check_economic_id(source_obj["run_id"], "evaluation", max_chars=max_id_chars)
        _check_economic_id(dataset_obj["dataset_id"], "evaluation", max_chars=max_id_chars)
        _check_economic_id(dataset_obj["version"], "evaluation", max_chars=max_id_chars)
        _check_economic_id(profile_obj["profile_id"], "evaluation", max_chars=max_id_chars)
    except EconomicsError:
        raise
    except (ValueError, KeyError, TypeError):
        raise EconomicsError("evaluation: invalid input") from None
    return data


def evaluate_result(
    source: str | Path,
    *,
    dataset: Dataset,
    profile: ReferenceProfile,
    evaluator: str,
) -> EvaluationArtifact:
    """Derive expanded evaluation from an exact saved result and original dataset."""
    replay = _verified_inputs(source, dataset, profile, evaluator)
    return _evaluate_replay(replay, dataset, profile, evaluator)


def load_evaluation(
    path: str | Path,
    *,
    source: str | Path,
    dataset: Dataset,
    profile: ReferenceProfile,
    evaluator: str,
) -> EvaluationArtifact:
    """Read an artifact only after independent, complete source-bound recomputation."""
    candidate = evaluation_json(path, "artifact")
    if not isinstance(candidate, dict) or candidate.get("schema") not in _SUPPORTED_SCHEMAS:
        raise EvaluationError("artifact: unsupported schema or invalid input")
    digest = candidate.get("content_sha256")
    if digest != fingerprint({k: v for k, v in candidate.items() if k != "content_sha256"}):
        raise EvaluationError("artifact: content fingerprint mismatch")
    replay = _verified_inputs(source, dataset, profile, evaluator)
    return _validate_evaluation_payload(candidate, replay, dataset, profile, evaluator)


_REPORT = "evaluation.md"
_OUTPUT = "evaluation.json"
_TEMP = ".evaluation.json.tmp"


@dataclass(slots=True)
class _Publication:
    """The confirmed outcome of one publication, shared with its caller."""

    committed_path: Path | None = None


class _PublicationCancelled(KeyboardInterrupt):
    """Cancellation after reserving a directory and before committing JSON."""


def _write_new(directory: int, name: str, data: bytes) -> tuple[int, int]:
    fd = os.open(name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=directory)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)
        info = os.fstat(stream.fileno())
    return info.st_dev, info.st_ino


def _is_ours(directory: int, name: str, identity: tuple[int, int]) -> bool:
    try:
        info = os.stat(name, dir_fd=directory, follow_symlinks=False)
        return (info.st_dev, info.st_ino) == identity
    except OSError:
        return False


def _finish_publication(
    directory: int,
    staged: tuple[int, int] | None,
    committed: bool,
) -> None:
    try:
        try:
            if staged is not None and _is_ours(directory, _TEMP, staged):
                os.unlink(_TEMP, dir_fd=directory)
        finally:
            os.close(directory)
    except OSError:
        pass
    except KeyboardInterrupt:
        if not committed:
            raise


def evaluation_serialized_bytes(artifact: EvaluationArtifact) -> int:
    """Return the exact UTF-8 byte length of ``evaluation.json`` plus ``evaluation.md``."""
    from .report import render_evaluation_report

    payload = (_snapshot(artifact) + "\n").encode()
    report = render_evaluation_report(artifact).encode()
    return len(payload) + len(report)


def write_evaluation(artifact: EvaluationArtifact, output_dir: str | Path) -> Path:
    """Publish the report and the complete canonical JSON in an exclusive new directory."""
    publication = _Publication()
    try:
        return _publish_evaluation(artifact, output_dir, publication)
    except KeyboardInterrupt:
        if publication.committed_path is None:
            raise
        return publication.committed_path


def _publish_evaluation(
    artifact: EvaluationArtifact, output_dir: str | Path, publication: _Publication
) -> Path:
    from .report import render_evaluation_report

    payload = (_snapshot(artifact) + "\n").encode()
    report = render_evaluation_report(artifact).encode()
    dest = Path(output_dir)
    target = dest / _OUTPUT
    try:
        dest.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError):
        raise EvaluationError("output: cannot reserve evaluation directory") from None
    directory = None
    staged = None
    try:
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        directory = os.open(dest, flags)
        _write_new(directory, _REPORT, report)
        staged = _write_new(directory, _TEMP, payload)
        os.link(_TEMP, _OUTPUT, src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False)
        publication.committed_path = target
    except KeyboardInterrupt:
        if directory is None or staged is None or not _is_ours(directory, _OUTPUT, staged):
            raise _PublicationCancelled from None
        publication.committed_path = target
    except (OSError, NotImplementedError):
        raise EvaluationError(
            "output: publication failed; reserved directory may contain evaluation.md "
            "or a temporary JSON file"
        ) from None
    finally:
        if directory is not None:
            _finish_publication(directory, staged, publication.committed_path is not None)
    return target
