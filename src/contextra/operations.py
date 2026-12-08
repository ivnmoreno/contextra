"""Public operational benchmarking API: plan loading, execution, verification, and publication."""

from __future__ import annotations

import ctypes
import errno
import hashlib
import math
import os
import platform
import secrets
import stat
import sys
import time
from collections.abc import Callable, Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import version as pkg_version
from importlib.resources import files
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import uuid4

from .cache import PrefixSimulator
from .code_report import (
    CodeProfile,
    _derive_code_report_from_bytes,
    _load_code_profile_bytes,
)
from .code_workload import MAX_CODE_PROFILE_BYTES
from .config import ExperimentConfig, resolve_embedding, resolve_provider
from .dataset import (
    Dataset,
    QuestionAnnotation,
    _load_dataset_from_member_bytes,
)
from .embeddings import EmbeddingProvider
from .evaluation import evaluate as eval_v1_score
from .expanded_metrics import component_measure
from .jsonio import (
    MAX_DATASET_MANIFEST_BYTES,
    MAX_JSON_DEPTH,
    Json,
    OperationsError,
    _loads_bounded_strict_json,
    _open_directory,
    as_array,
    as_object,
    canonical,
    fields,
    fingerprint,
    freeze_json,
    loads,
    thaw_json,
)
from .operational_metrics import is_quality_success
from .operational_model import (
    _PARTIAL_LOGICAL_REASONS,
    MANDATORY_STUDY_LIMITATIONS,
    MAX_ACTIVE_LANES,
    MAX_ADMITTED_SOURCE_BYTES,
    MAX_ATTEMPTS_PER_SLOT,
    MAX_CONDITIONS,
    MAX_EVENT_COUNT,
    MAX_GENERATION_ATTEMPTS,
    MAX_LANES_PER_CONDITION,
    MAX_LOGICAL_SLOTS,
    MAX_PLAN_BYTES,
    MAX_RETAINED_CHILD_BYTES,
    MAX_STUDY_BYTES,
    MAX_STUDY_DEADLINE_SECONDS,
    OPERATIONAL_PLAN_SCHEMA,
    OPERATIONAL_STUDY_SCHEMA,
    OPERATIONAL_WORKLOAD_MODEL,
    REBUILD_POLICY_ID,
    ConditionSpec,
    EpochStepSpec,
    ParsedOperationalPlan,
    _dataset_annotations_digest,
    _dataset_corpus_digest,
    _dataset_questions_digest,
    build_epoch_experiment_config,
    compute_snapshot_diff,
    derive_study_totals,
    parse_operational_plan_text,
    recompute_condition_summary_from_ledgers,
    safe_relative_posix_path,
    validate_external_authorizations,
    validate_loaded_plan_datasets_and_budgets,
    validate_operational_study_payload,
)
from .operational_transport import (
    RETRY_POLICY_NONE,
    RETRYABLE_CATEGORIES,
    OperationalAttemptHook,
    OperationalLimiter,
    ProviderCooldownRegistry,
    SlotCapture,
    StudyBudgets,
)
from .passages import segment
from .pricing import PricingModel, _load_pricing_bytes
from .providers import Provider
from .reference_profile import (
    ReferenceProfile,
    _bounded_reference_profile_bytes,
    _parse_profile,
)
from .replay import _evaluate_replay
from .replay_source import _read_replay
from .report_export import escape_markdown_cell
from .results import ExperimentResult, _parse_result
from .runner import run_experiment

__all__ = [
    "OPERATIONAL_PLAN_SCHEMA",
    "OPERATIONAL_STUDY_SCHEMA",
    "OperationalAuthorization",
    "OperationalPlan",
    "OperationalStudy",
    "OperationsError",
    "REBUILD_POLICY_ID",
    "load_operational_plan",
    "load_operational_study",
    "render_operational_study_markdown",
    "run_operational_study",
    "verify_operational_study",
    "write_operational_study",
]

_CONSTRUCT_SENTINEL = object()
_NS_PER_SECOND = 1_000_000_000
_NS_PER_MILLISECOND = 1_000_000
_PUBLICATION_MARKER_SCHEMA = "contextra.operational-publication/1"


@dataclass(frozen=True, slots=True)
class OperationalAuthorization:
    """Explicit runtime authorization flags required for external/injected execution."""

    authorize_external_requests: bool = False
    authorize_corpus_transmission: bool = False
    authorize_repeated_sends: bool = False
    authorize_loopback_http: bool = False
    authorize_injected_provider: bool = False


class OperationalPlan:
    """Immutable validated operational study plan."""

    __slots__ = ("_parsed",)

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError(
            "OperationalPlan cannot be constructed directly; use load_operational_plan()"
        )

    @classmethod
    def _from_parsed(cls, parsed: ParsedOperationalPlan) -> OperationalPlan:
        instance = object.__new__(cls)
        object.__setattr__(instance, "_parsed", parsed)
        return instance

    @property
    def schema(self) -> str:
        parsed: ParsedOperationalPlan = object.__getattribute__(self, "_parsed")
        return parsed.schema

    @property
    def plan_semantic_digest(self) -> str:
        parsed: ParsedOperationalPlan = object.__getattribute__(self, "_parsed")
        return parsed.plan_semantic_digest

    @property
    def workload_id(self) -> str:
        parsed: ParsedOperationalPlan = object.__getattribute__(self, "_parsed")
        return parsed.workload_id

    def to_dict(self) -> dict[str, Json]:
        parsed: ParsedOperationalPlan = object.__getattribute__(self, "_parsed")
        return parsed.to_dict()


class OperationalStudy:
    """Immutable content-hashed operational benchmark study artifact."""

    __slots__ = ("_child_snapshots", "_frozen", "_tier")

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError(
            "OperationalStudy cannot be constructed directly; use operational loader/runner APIs"
        )

    @classmethod
    def _from_payload(
        cls,
        payload: Mapping[str, Json],
        *,
        source_binding_tier: str,
        child_snapshots: Mapping[str, bytes] | None = None,
    ) -> OperationalStudy:
        instance = object.__new__(cls)
        updated = dict(payload)
        updated["source_binding_tier"] = source_binding_tier
        object.__setattr__(instance, "_frozen", freeze_json(updated))
        object.__setattr__(instance, "_tier", source_binding_tier)
        object.__setattr__(
            instance,
            "_child_snapshots",
            dict(child_snapshots) if child_snapshots is not None else None,
        )
        return instance

    @property
    def schema(self) -> str:
        return str(self.to_dict()["schema"])

    @property
    def study_id(self) -> str:
        return str(self.to_dict()["study_id"])

    @property
    def content_sha256(self) -> str:
        return str(self.to_dict()["content_sha256"])

    @property
    def plan_semantic_digest(self) -> str:
        return str(self.to_dict()["plan_semantic_digest"])

    @property
    def publication_state(self) -> str:
        return str(self.to_dict()["publication_state"])

    @property
    def source_binding_tier(self) -> str:
        tier: str = object.__getattribute__(self, "_tier")
        return tier

    def to_dict(self) -> dict[str, Json]:
        frozen = object.__getattribute__(self, "_frozen")
        return thaw_json(frozen)  # type: ignore[return-value]


def _read_regular_file_strict(path: Path, *, max_bytes: int, stage: str) -> bytes:
    if path.is_symlink():
        raise OperationsError(f"{stage}: symlinks are not permitted")
    parent = path.parent
    try:
        with _open_directory(parent, stage, OperationsError) as parent_fd:
            fd = os.open(
                path.name,
                os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                dir_fd=parent_fd,
            )
    except OperationsError:
        raise
    except OSError:
        raise OperationsError(f"{stage}: cannot safely open input file") from None
    except Exception as exc:
        raise OperationsError(
            f"{stage}: cannot open parent directory ({type(exc).__name__})"
        ) from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            os.close(fd)
            raise OperationsError(f"{stage}: input must be a regular file")
        if st.st_size > max_bytes:
            os.close(fd)
            raise OperationsError(f"{stage}: input exceeds max byte limit ({max_bytes})")
        chunks: list[bytes] = []
        total = 0
        with os.fdopen(fd, "rb") as stream:
            while True:
                chunk = stream.read(65_536)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise OperationsError(f"{stage}: input exceeds max byte limit ({max_bytes})")
                chunks.append(chunk)
        return b"".join(chunks)
    except OperationsError:
        raise
    except OSError:
        try:
            os.close(fd)
        except OSError:
            pass
        raise OperationsError(f"{stage}: unreadable regular file") from None


def _open_contained_dir_fd(root_fd: int, rel_posix: str, stage: str) -> tuple[int, list[int]]:
    safe_relative_posix_path(rel_posix, stage)
    parts = PurePosixPath(rel_posix).parts
    opened: list[int] = []
    cur = root_fd
    try:
        for seg in parts:
            nxt = os.open(
                seg,
                os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY,
                dir_fd=cur,
            )
            opened.append(nxt)
            cur = nxt
    except OSError:
        for dfd in reversed(opened):
            os.close(dfd)
        raise OperationsError(f"{stage}: unsafe or missing directory under root") from None
    return cur, opened


def _read_contained_regular_bytes(
    root_fd: int, rel_posix: str, *, max_bytes: int, stage: str
) -> bytes:
    safe_relative_posix_path(rel_posix, stage)
    parts = PurePosixPath(rel_posix).parts
    parent_parts, leaf = parts[:-1], parts[-1]
    opened: list[int] = []
    cur = root_fd
    try:
        for seg in parent_parts:
            nxt = os.open(
                seg,
                os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY,
                dir_fd=cur,
            )
            opened.append(nxt)
            cur = nxt
        fd = os.open(leaf, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=cur)
    except OSError:
        for dfd in reversed(opened):
            os.close(dfd)
        raise OperationsError(f"{stage}: unsafe or missing regular file under root") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            os.close(fd)
            raise OperationsError(f"{stage}: non-regular file rejected")
        if st.st_size > max_bytes:
            os.close(fd)
            raise OperationsError(f"{stage}: file exceeds max limit {max_bytes}")
        chunks: list[bytes] = []
        total = 0
        with os.fdopen(fd, "rb") as stream:
            while True:
                chunk = stream.read(65_536)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise OperationsError(f"{stage}: file exceeds max limit {max_bytes}")
                chunks.append(chunk)
        return b"".join(chunks)
    finally:
        for dfd in reversed(opened):
            os.close(dfd)


def _check_distinct_roots(source_root: Path, bundle_root: Path) -> None:
    if source_root.is_symlink() or bundle_root.is_symlink():
        raise OperationsError("source_root and study bundle root must not be symlinks")
    src_resolved = source_root.resolve(strict=False)
    dst_resolved = bundle_root.resolve(strict=False)
    if (
        src_resolved == dst_resolved
        or dst_resolved.is_relative_to(src_resolved)
        or src_resolved.is_relative_to(dst_resolved)
    ):
        raise OperationsError("source_root and study bundle output directory must be distinct")


def _read_fd_strict_budget(
    dir_fd: int, rel_posix: str, *, remaining: int, cap: int | None = None, stage: str
) -> bytes:
    limit = remaining if cap is None else min(remaining, cap)
    try:
        return _read_contained_regular_bytes(dir_fd, rel_posix, max_bytes=limit, stage=stage)
    except OperationsError as exc:
        if "max limit" in str(exc) and limit == remaining:
            raise OperationsError(
                "admitted source files exceed max_admitted_source_bytes"
            ) from None
        raise


def _read_builtin_bytes_strict(
    builtin_name: str, rel_file: str, *, remaining: int, cap: int | None = None, stage: str
) -> bytes:
    limit = remaining if cap is None else min(remaining, cap)
    resource = files("contextra").joinpath("data", builtin_name, rel_file)
    try:
        with resource.open("rb") as stream:
            data = stream.read(limit + 1)
    except OSError:
        raise OperationsError(f"{stage}: missing packaged source {rel_file!r}") from None
    if len(data) > limit:
        if limit == remaining:
            raise OperationsError("admitted source files exceed max_admitted_source_bytes")
        raise OperationsError(f"{stage}: packaged source exceeds byte limit ({limit})")
    return data


@dataclass(frozen=True, slots=True)
class _LoadedSources:
    datasets: dict[str, Dataset]
    ref_profiles: dict[str, ReferenceProfile]
    code_profiles: dict[str, CodeProfile]
    pricing: PricingModel | None
    admitted_bytes: int


def _load_plan_sources(parsed: ParsedOperationalPlan, source_root: Path) -> _LoadedSources:
    if source_root.is_symlink():
        raise OperationsError("source_root: symlinks are not permitted")

    max_bytes = min(parsed.budgets.max_admitted_source_bytes, MAX_ADMITTED_SOURCE_BYTES)
    remaining = max_bytes
    datasets: dict[str, Dataset] = {}
    ref_profiles: dict[str, ReferenceProfile] = {}
    code_profiles: dict[str, CodeProfile] = {}
    pricing: PricingModel | None = None

    def _consume(nbytes: int) -> None:
        nonlocal remaining
        if nbytes > remaining:
            raise OperationsError("admitted source files exceed max_admitted_source_bytes")
        remaining -= nbytes

    try:
        with _open_directory(source_root, "source_root", OperationsError) as root_fd:
            for snap in parsed.snapshots:
                if snap.source_kind == "builtin":
                    assert snap.builtin is not None
                    bname = snap.builtin
                    m_bytes = _read_builtin_bytes_strict(
                        bname,
                        "manifest.json",
                        remaining=remaining,
                        cap=MAX_DATASET_MANIFEST_BYTES,
                        stage=f"builtin {bname!r}",
                    )
                    _consume(len(m_bytes))

                    def _read_builtin_member(
                        fname: str, member_cap: int, *, _bname: str = bname
                    ) -> bytes:
                        raw = _read_builtin_bytes_strict(
                            _bname,
                            fname,
                            remaining=remaining,
                            cap=member_cap,
                            stage=f"builtin {_bname!r}",
                        )
                        _consume(len(raw))
                        return raw

                    ds, _ = _load_dataset_from_member_bytes(
                        m_bytes,
                        _read_builtin_member,
                        max_jsonl_bytes=remaining,
                    )
                    datasets[snap.snapshot_id] = ds
                else:
                    assert snap.path is not None
                    ds_fd, ds_opened = _open_contained_dir_fd(
                        root_fd, snap.path, f"snapshot {snap.snapshot_id!r}"
                    )
                    try:
                        m_bytes = _read_fd_strict_budget(
                            ds_fd,
                            "manifest.json",
                            remaining=remaining,
                            cap=MAX_DATASET_MANIFEST_BYTES,
                            stage=f"snapshot {snap.snapshot_id!r}",
                        )
                        _consume(len(m_bytes))

                        def _read_dir_member(
                            fname: str, member_cap: int, *, _ds_fd: int = ds_fd
                        ) -> bytes:
                            raw = _read_fd_strict_budget(
                                _ds_fd,
                                fname,
                                remaining=remaining,
                                cap=member_cap,
                                stage="dataset",
                            )
                            _consume(len(raw))
                            return raw

                        ds, _ = _load_dataset_from_member_bytes(
                            m_bytes,
                            _read_dir_member,
                            max_jsonl_bytes=remaining,
                        )
                    finally:
                        for dfd in reversed(ds_opened):
                            os.close(dfd)
                    datasets[snap.snapshot_id] = ds

                if snap.reference_profile_builtin is not None:
                    rp_name = snap.reference_profile_builtin
                    p_bytes = _read_builtin_bytes_strict(
                        rp_name,
                        "profile.json",
                        remaining=remaining,
                        stage=f"reference_profile {snap.snapshot_id!r}",
                    )
                    _consume(len(p_bytes))
                    profile = _bounded_reference_profile_bytes(p_bytes, dataset=ds)
                    documents = {doc.id: doc.text for doc in ds.corpus}
                    for ref in profile.questions:
                        for route in ref.sufficient_routes or ():
                            for group in route.groups:
                                for atom in group.atoms:
                                    doc_slice = documents[atom.document_id][
                                        atom.char_start : atom.char_end
                                    ]
                                    if atom.quote != doc_slice:
                                        raise OperationsError(
                                            "profile: packaged evidence quote must match span"
                                        )
                    ref_profiles[snap.snapshot_id] = profile
                elif snap.reference_profile_path is not None:
                    p_bytes = _read_fd_strict_budget(
                        root_fd,
                        snap.reference_profile_path,
                        remaining=remaining,
                        stage=f"reference_profile {snap.snapshot_id!r}",
                    )
                    _consume(len(p_bytes))
                    ref_profiles[snap.snapshot_id] = _bounded_reference_profile_bytes(
                        p_bytes, dataset=ds
                    )

                if snap.code_profile_builtin is not None:
                    if snap.snapshot_id not in ref_profiles:
                        raise OperationsError(
                            f"snapshot {snap.snapshot_id!r}: code_profile needs ref_profile"
                        )
                    cp_name = snap.code_profile_builtin
                    c_bytes = _read_builtin_bytes_strict(
                        cp_name,
                        "code-profile.json",
                        remaining=remaining,
                        cap=MAX_CODE_PROFILE_BYTES,
                        stage=f"code_profile {snap.snapshot_id!r}",
                    )
                    _consume(len(c_bytes))
                    code_profiles[snap.snapshot_id] = _load_code_profile_bytes(
                        c_bytes,
                        dataset=ds,
                        reference_profile=ref_profiles[snap.snapshot_id],
                    )
                elif snap.code_profile_path is not None:
                    c_bytes = _read_fd_strict_budget(
                        root_fd,
                        snap.code_profile_path,
                        remaining=remaining,
                        cap=MAX_CODE_PROFILE_BYTES,
                        stage=f"code_profile {snap.snapshot_id!r}",
                    )
                    _consume(len(c_bytes))
                    if snap.snapshot_id not in ref_profiles:
                        raise OperationsError(
                            f"snapshot {snap.snapshot_id!r}: code_profile needs ref_profile"
                        )
                    code_profiles[snap.snapshot_id] = _load_code_profile_bytes(
                        c_bytes,
                        dataset=ds,
                        reference_profile=ref_profiles[snap.snapshot_id],
                    )

            if parsed.pricing_path is not None:
                pr_bytes = _read_fd_strict_budget(
                    root_fd,
                    parsed.pricing_path,
                    remaining=remaining,
                    stage="pricing",
                )
                _consume(len(pr_bytes))
                pricing = _load_pricing_bytes(pr_bytes)
    except OperationsError:
        raise
    except Exception as exc:
        raise OperationsError(
            f"failed to load admitted source artifact ({type(exc).__name__})"
        ) from None

    return _LoadedSources(
        datasets=datasets,
        ref_profiles=ref_profiles,
        code_profiles=code_profiles,
        pricing=pricing,
        admitted_bytes=max_bytes - remaining,
    )


def load_operational_plan(path: str | Path) -> OperationalPlan:
    """Load, parse, and validate a closed ``contextra.operational-plan/1`` file."""
    target = Path(path)
    raw_bytes = _read_regular_file_strict(target, max_bytes=MAX_PLAN_BYTES, stage="plan")
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise OperationsError(f"plan UTF-8 decode error: {exc}") from None
    parsed = parse_operational_plan_text(text)
    return OperationalPlan._from_parsed(parsed)


def _endpoint_scope_for_condition(cfg: ExperimentConfig) -> str:
    if cfg.provider_identity.kind != "openai_compatible":
        return f"{cfg.provider_identity.kind}:{cfg.provider_identity.model}"
    base_url = str(cfg.provider_settings.get("base_url", ""))
    return f"openai_compatible:{base_url}"


def _build_schedule_batches(
    ep_ds: Dataset, cond: ConditionSpec
) -> tuple[list[tuple[list[tuple[int, str]], Dataset]], bool]:
    """Partition schedule into unique-question_id Dataset batches preserving slot ordinals."""
    ep_q_map = {q.id: q for q in ep_ds.questions}
    ep_ann_map = {a.question_id: a for a in ep_ds.annotations}
    schedule_ids = (
        [q.id for q in ep_ds.questions]
        if isinstance(cond.query_schedule, str)
        else list(cond.query_schedule)
    )
    if schedule_ids == [q.id for q in ep_ds.questions]:
        return [([(idx, qid) for idx, qid in enumerate(schedule_ids)], ep_ds)], True

    batches: list[tuple[list[tuple[int, str]], Dataset]] = []
    cur_items: list[tuple[int, str]] = []
    seen_in_batch: set[str] = set()

    def _flush() -> None:
        nonlocal cur_items, seen_in_batch
        if not cur_items:
            return
        qs = tuple(ep_q_map[qid] for _, qid in cur_items)
        anns = tuple(ep_ann_map[qid] for _, qid in cur_items)
        sub_ds = Dataset(
            manifest=ep_ds.manifest,
            corpus=ep_ds.corpus,
            questions=qs,
            annotations=anns,
        )
        batches.append((list(cur_items), sub_ds))
        cur_items = []
        seen_in_batch = set()

    for pos, qid in enumerate(schedule_ids):
        if qid in seen_in_batch:
            _flush()
        cur_items.append((pos, qid))
        seen_in_batch.add(qid)
    _flush()
    return batches, False


def _slice_ref_profile(full_profile: ReferenceProfile, slice_ds: Dataset) -> ReferenceProfile:
    raw_obj = as_object(loads(full_profile._snapshot))
    qmap = {str(as_object(q)["question_id"]): q for q in as_array(raw_obj["questions"])}
    raw_obj["questions"] = [qmap[q.id] for q in slice_ds.questions]
    raw_obj["dataset"] = {
        "dataset_id": str(slice_ds.manifest.to_dict()["dataset_id"]),
        "version": str(slice_ds.manifest.to_dict()["version"]),
        "fingerprint": slice_ds.fingerprint,
    }
    try:
        slice_ds.validate()
        return _parse_profile(raw_obj, slice_ds)
    except (ValueError, KeyError, TypeError, RecursionError, OverflowError):
        raise OperationsError("reference profile slice validation failed") from None


def _evaluate_child_observations(
    *,
    cond: ConditionSpec,
    ep_step: EpochStepSpec,
    slice_ds: Dataset,
    eval_ds: Dataset,
    sources: _LoadedSources,
    child_bytes: bytes,
    child_dict: Mapping[str, Json],
    matches_full_ds: bool,
) -> list[tuple[str, bool | None, str]]:
    """Evaluate every observation in one single-strategy child ExperimentResult."""
    observations = as_array(child_dict["observations"])
    if cond.evaluator == "none":
        return [("not_evaluated", None, "not_evaluated") for _ in observations]

    eval_snap_id = ep_step.eval_snapshot_id or ep_step.snapshot_id
    eval_same_snapshot = (eval_snap_id == ep_step.snapshot_id) and not ep_step.is_stale_control

    if cond.evaluator == "eval-v1":
        ann_map = {a.question_id: a for a in eval_ds.annotations}
        passages_map = {p.passage_id: p for p in segment(eval_ds.corpus)}
        out: list[tuple[str, bool | None, str]] = []
        for obs_obj in observations:
            obs = as_object(obs_obj)
            if obs["status"] != "completed":
                out.append(("not_evaluated", None, "not_evaluated"))
                continue
            qid = str(obs["question_id"])
            ann: QuestionAnnotation | None = ann_map.get(qid)
            if ann is None:
                out.append(("unavailable", None, "unavailable"))
                continue
            raw_ans = obs.get("answer")
            ev = eval_v1_score(
                str(obs["status"]),
                raw_ans if isinstance(raw_ans, str) else None,
                ann,
                (),
                bool(obs.get("request_attempted", False)),
                passages=passages_map,
            )
            outcome = str(ev["outcome"])
            out.append(("evaluated", is_quality_success("eval-v1", outcome), outcome))
        return out

    if cond.evaluator == "eval-v2":
        full_prof = sources.ref_profiles.get(eval_snap_id)
        if full_prof is None:
            return [("unavailable", None, "unavailable") for _ in observations]
        if not eval_same_snapshot:
            q_ref_map = {q.question_id: q for q in full_prof.questions}
            ann_map = {a.question_id: a for a in eval_ds.annotations}
            res_list: list[tuple[str, bool | None, str]] = []
            for obs_obj in observations:
                obs = as_object(obs_obj)
                if obs["status"] != "completed":
                    res_list.append(("not_evaluated", None, "not_evaluated"))
                    continue
                if not bool(obs.get("request_attempted", False)):
                    res_list.append(("not_evaluated", None, "not_evaluated"))
                    continue
                qid = str(obs["question_id"])
                q_ref = q_ref_map.get(qid)
                ann = ann_map.get(qid)
                raw_ans = obs.get("answer")
                if q_ref is None or ann is None or not isinstance(raw_ans, str):
                    res_list.append(("unavailable", None, "unavailable"))
                    continue
                _, outcome = component_measure(
                    str(obs["status"]),
                    raw_ans,
                    ann.answerable,
                    q_ref.components,
                )
                res_list.append(("evaluated", is_quality_success("eval-v2", outcome), outcome))
            return res_list

        target_prof = full_prof if matches_full_ds else _slice_ref_profile(full_prof, slice_ds)
        replay = _read_replay(child_bytes, slice_ds)
        ev_artifact = _evaluate_replay(replay, slice_ds, target_prof, "eval-v2").to_dict()
        ev_rows = [as_object(r) for r in as_array(ev_artifact["rows"])]
        out_v2: list[tuple[str, bool | None, str]] = []
        for obs_obj, row in zip(observations, ev_rows, strict=True):
            obs = as_object(obs_obj)
            if obs["status"] != "completed":
                out_v2.append(("not_evaluated", None, "not_evaluated"))
            else:
                outcome = str(row["outcome"])
                out_v2.append(("evaluated", is_quality_success("eval-v2", outcome), outcome))
        return out_v2

    if cond.evaluator == "code-exact-v1":
        ref_prof = sources.ref_profiles.get(eval_snap_id)
        code_prof = sources.code_profiles.get(eval_snap_id)
        if ref_prof is None or code_prof is None or not eval_same_snapshot or not matches_full_ds:
            return [("unavailable", None, "unavailable") for _ in observations]
        cr_dict = _derive_code_report_from_bytes(
            child_bytes, dataset=slice_ds, reference_profile=ref_prof, code_profile=code_prof
        ).to_dict()
        cr_rows = [as_object(r) for r in as_array(cr_dict["rows"])]
        out_code: list[tuple[str, bool | None, str]] = []
        for obs_obj, row in zip(observations, cr_rows, strict=True):
            obs = as_object(obs_obj)
            if obs["status"] != "completed":
                out_code.append(("not_evaluated", None, "not_evaluated"))
            else:
                outcome = str(row["code_outcome"])
                out_code.append(
                    ("evaluated", is_quality_success("code-exact-v1", outcome), outcome)
                )
        return out_code

    return [("unavailable", None, "unavailable") for _ in observations]


@dataclass(slots=True)
class _LaneRunOutcome:
    cond_idx: int
    ep_idx: int
    lane_index: int
    lane_record: dict[str, Json]
    bindings: list[dict[str, Json]]
    slot_records: list[dict[str, Json]]
    attempt_records: list[dict[str, Json]]
    child_bytes_map: dict[str, bytes]


def _extract_prep_info(
    strategy: str, child_dict: Mapping[str, Json]
) -> tuple[str, float | None, str, int | None, bool]:
    prep_map = as_object(child_dict["strategy_preparation_ms"])
    raw_prep = prep_map.get(strategy)
    if strategy in ("full_context", "cag"):
        return "not_applicable", None, "not_applicable", None, False

    if isinstance(raw_prep, Mapping) and "value" in raw_prep:
        prep_ms = float(raw_prep["value"])  # type: ignore[arg-type]
        prep_origin = str(raw_prep.get("origin", "measured"))
    else:
        prep_ms = None
        prep_origin = (
            str(as_object(raw_prep).get("origin", "unavailable")) if raw_prep else "unavailable"
        )

    obs_list = as_array(child_dict["observations"])
    prep_status = "completed"
    corp_tokens: int | None = None
    corp_unknown = False
    if obs_list:
        first_obs = as_object(obs_list[0])
        if first_obs.get("failure_stage") == "corpus_embedding":
            prep_status = "failed"
        elif first_obs.get("status") == "interrupted" and prep_ms is None:
            prep_status = "interrupted"
        elif prep_ms is None:
            prep_status = "interrupted"

    if strategy == "dense_rag":
        emb_prep = child_dict.get("embedding_preparation")
        if isinstance(emb_prep, Mapping):
            corpus_emb = emb_prep.get("tokens")
            if isinstance(corpus_emb, Mapping):
                raw_val = corpus_emb.get("value")
                if corpus_emb.get("completeness") == "complete" and type(raw_val) is int:
                    corp_tokens = raw_val
                elif emb_prep.get("attempted") is True:
                    corp_unknown = True
    return prep_status, prep_ms, prep_origin, corp_tokens, corp_unknown


def _execute_lane_epoch(
    *,
    cond_idx: int,
    cond_alias: str,
    cond: ConditionSpec,
    ep_idx: int,
    ep_alias: str,
    ep_step: EpochStepSpec,
    lane_index: int,
    sources: _LoadedSources,
    source_root: Path,
    question_aliases: Mapping[str, str],
    limiter: OperationalLimiter,
    budgets: StudyBudgets,
    cooldowns: ProviderCooldownRegistry,
    clock_fn: Callable[[], int],
    wait_fn: Callable[[int], None] | None,
    provider_factory: Callable[[ExperimentConfig], Provider] | None,
    embedding_factory: Callable[[ExperimentConfig], EmbeddingProvider] | None,
    persistent_sim_state: dict[str, Any] | None,
    is_injected_clock: bool,
) -> _LaneRunOutcome:
    """Execute one isolated lane across all repetitions in one epoch."""
    ep_ds = sources.datasets[ep_step.snapshot_id]
    eval_ds = sources.datasets[ep_step.eval_snapshot_id or ep_step.snapshot_id]

    batches, matches_full_ds = _build_schedule_batches(ep_ds, cond)

    # Keep dedicated virtual simulation clock purely for cache timing / TTL logic.
    step_list = (
        list(cond.cache_regime.inter_slot_step_seconds)
        if cond.cache_regime is not None and cond.cache_regime.inter_slot_step_seconds is not None
        else None
    )
    sched_len = (
        len(cond.query_schedule) if isinstance(cond.query_schedule, tuple) else len(ep_ds.questions)
    )
    cache_virtual_ns = (
        int(persistent_sim_state.get("cache_virtual_ns", 0))
        if persistent_sim_state is not None
        else 0
    )

    def _cache_clock() -> int:
        return cache_virtual_ns

    lane_admitted_ns = clock_fn()
    slot_records: list[dict[str, Json]] = []
    attempt_records: list[dict[str, Json]] = []
    bindings: list[dict[str, Json]] = []
    child_bytes_map: dict[str, bytes] = {}
    first_child_run_id: str | None = None
    first_child_relpath: str | None = None
    first_child_sha256: str | None = None
    lane_interrupted = False
    prep_runs = 0
    prep_completed = 0
    prep_failed = 0
    prep_interrupted = 0
    prep_not_applicable = 0
    prep_ms_samples: list[float] = []
    corp_tokens_sum = 0
    corp_tokens_seen = False
    corp_unknown_any = False

    # Prepare base ExperimentConfig once for this isolated lane.
    raw_cfg: dict[str, Json] = thaw_json(cond.config)  # type: ignore[assignment]
    raw_cfg["dataset"] = {"builtin": "reference-v1"}
    raw_cfg["strategies"] = {"enabled": [cond.strategy]}
    lane_cfg = ExperimentConfig.from_dict(raw_cfg)
    lane_provider: Provider = (
        provider_factory(lane_cfg)
        if provider_factory is not None
        else resolve_provider(lane_cfg, None)
    )
    lane_embedding: EmbeddingProvider | None = None
    if cond.strategy == "dense_rag":
        if embedding_factory is not None:
            lane_embedding = embedding_factory(lane_cfg)
        else:
            lane_embedding, _ = resolve_embedding(lane_cfg, None, None)

    attempt_origin_default = (
        "simulated_transport"
        if provider_factory is not None
        else (
            "endpoint"
            if lane_cfg.provider_identity.kind == "openai_compatible"
            else "offline_fixture"
        )
    )
    endpoint_scope = _endpoint_scope_for_condition(lane_cfg)
    retry_cfg = cond.retry.to_transport_config()

    global_slot_counter = 0
    for rep_idx in range(cond.repetitions):
        if (
            cond.strategy == "cag"
            and cond.cache_regime is not None
            and cond.cache_regime.mode == "cold_session"
            and persistent_sim_state is not None
        ):
            # Cold-session starts each cycle cleanly in a fresh PrefixSimulator.
            persistent_sim_state["simulator"] = PrefixSimulator()
            persistent_sim_state["prefix_attempts"] = {}
            persistent_sim_state["prev_cache_start_ns"] = None
            persistent_sim_state["session_reset_next"] = True

        for batch_idx, (batch_items, slice_ds) in enumerate(batches):
            if lane_interrupted or budgets.is_stop_requested():
                for _, qid in batch_items:
                    global_slot_counter += 1
                    stop_reason = budgets.stop_reason or "unstarted_after_stop"
                    slot_records.append(
                        {
                            "condition_idx": cond_idx,
                            "condition_alias": cond_alias,
                            "epoch_idx": ep_idx,
                            "epoch_alias": ep_alias,
                            "lane_index": lane_index,
                            "repetition_index": rep_idx,
                            "slot_ordinal": global_slot_counter,
                            "question_alias": question_aliases[qid],
                            "strategy": cond.strategy,
                            "logical_status": (
                                "skipped" if stop_reason == "fatal_abort" else "unstarted"
                            ),
                            "logical_reason": (
                                "fatal_abort"
                                if stop_reason == "fatal_abort"
                                else "unstarted_after_stop"
                            ),
                            "evaluation_status": "not_evaluated",
                            "quality_success": None,
                            "evaluation_outcome": "not_evaluated",
                            "attempt_count": 0,
                            "recovered_via_retry": False,
                            "admitted_ns": None,
                            "first_start_ns": None,
                            "finish_ns": None,
                            "logical_service_ns": None,
                        }
                    )
                continue
            child_relpath = (
                f"children/c{cond_idx + 1:03d}-e{ep_idx + 1:03d}-"
                f"l{lane_index:03d}-r{rep_idx:03d}-b{batch_idx:03d}/result.json"
            )
            step_base = global_slot_counter

            def _step_cb(local_q_idx: int, base: int = step_base) -> None:
                nonlocal cache_virtual_ns
                if step_list is None:
                    return
                global_idx = base + local_q_idx
                if len(step_list) == 1:
                    delta_s = step_list[0]
                elif len(step_list) == sched_len:
                    delta_s = step_list[global_idx % sched_len]
                else:
                    delta_s = step_list[global_idx % len(step_list)]
                delta_ns = int(round(delta_s * _NS_PER_SECOND))
                cache_virtual_ns += delta_ns

            hook = OperationalAttemptHook(
                limiter=limiter,
                budgets=budgets,
                retry_config=retry_cfg,
                cooldowns=cooldowns,
                endpoint_scope=endpoint_scope,
                attempt_origin_default=attempt_origin_default,
                clock=clock_fn,
                wait_fn=wait_fn,
                slot_step_callback=_step_cb if step_list is not None else None,
                persistent_simulator=(
                    persistent_sim_state["simulator"] if persistent_sim_state is not None else None
                ),
                persistent_prefix_attempts=(
                    persistent_sim_state["prefix_attempts"]
                    if persistent_sim_state is not None
                    else None
                ),
                previous_generation_start_ns=(
                    persistent_sim_state["prev_gen_start"]
                    if persistent_sim_state is not None
                    else None
                ),
                cache_clock=_cache_clock if step_list is not None else None,
                previous_cache_start_ns=(
                    persistent_sim_state["prev_cache_start_ns"]
                    if (persistent_sim_state is not None and step_list is not None)
                    else None
                ),
            )

            try:
                res_obj: ExperimentResult = run_experiment(
                    lane_cfg,
                    dataset=slice_ds,
                    provider=lane_provider,
                    embedding_provider=lane_embedding,
                    clock=clock_fn,
                    _operational_hook=hook,
                )
            except KeyboardInterrupt:
                budgets.trigger_stop("cooperative_interrupt")
                lane_interrupted = True
                # Fill uncaptured slots in batch cleanly as interrupted.
                for local_idx, (_, qid) in enumerate(batch_items):
                    cap = hook.slot_captures.get(local_idx)
                    slot_ordinal = step_base + local_idx + 1
                    slot_records.append(
                        _slot_record_dict(
                            cond_idx=cond_idx,
                            cond_alias=cond_alias,
                            ep_idx=ep_idx,
                            ep_alias=ep_alias,
                            lane_index=lane_index,
                            rep_idx=rep_idx,
                            slot_ordinal=slot_ordinal,
                            question_alias=question_aliases[qid],
                            strategy=cond.strategy,
                            cap=cap,
                            eval_tuple=("not_evaluated", None, "not_evaluated"),
                            cache_entry=None,
                            obs=None,
                        )
                    )
                    if cap is not None:
                        for att in cap.attempts:
                            attempt_records.append(
                                _attempt_record_dict(
                                    cond_alias=cond_alias,
                                    ep_idx=ep_idx,
                                    lane_index=lane_index,
                                    rep_idx=rep_idx,
                                    slot_ordinal=slot_ordinal,
                                    att=att,
                                )
                            )
                global_slot_counter += len(batch_items)
                break

            if persistent_sim_state is not None:
                persistent_sim_state["prev_gen_start"] = hook.previous_generation_start_ns
                persistent_sim_state["prev_cache_start_ns"] = hook.previous_cache_start_ns
                persistent_sim_state["cache_virtual_ns"] = cache_virtual_ns

            child_dict = res_obj.to_dict()
            child_bytes = (canonical(child_dict) + "\n").encode("utf-8")
            budgets.reserve_child_bytes(len(child_bytes))
            child_sha = hashlib.sha256(child_bytes).hexdigest()
            child_run_id = str(as_object(child_dict["run"])["run_id"])

            if first_child_run_id is None:
                first_child_run_id = child_run_id
                first_child_relpath = child_relpath
                first_child_sha256 = child_sha

            p_status, p_ms, p_origin, c_toks, c_unknown = _extract_prep_info(
                cond.strategy, child_dict
            )
            binding_rec: dict[str, Json] = {
                "condition_alias": cond_alias,
                "epoch_alias": ep_alias,
                "lane_index": lane_index,
                "repetition_index": rep_idx,
                "batch_index": batch_idx,
                "child_run_id": child_run_id,
                "child_relpath": child_relpath,
                "child_sha256": child_sha,
                "prep_status": p_status,
                "prep_ms": p_ms,
                "prep_origin": p_origin,
            }
            if c_toks is not None:
                binding_rec["corpus_embedding_tokens"] = c_toks
                corp_tokens_sum += c_toks
                corp_tokens_seen = True
            if c_unknown:
                binding_rec["corpus_embedding_cost_unknown"] = True
                corp_unknown_any = True
            bindings.append(binding_rec)
            child_bytes_map[child_relpath] = child_bytes

            if cond.strategy in ("full_context", "cag"):
                prep_not_applicable += 1
            else:
                prep_runs += 1
                if p_status == "completed":
                    prep_completed += 1
                    if p_ms is not None:
                        prep_ms_samples.append(p_ms)
                elif p_status == "failed":
                    prep_failed += 1
                else:
                    prep_interrupted += 1

            eval_tuples = _evaluate_child_observations(
                cond=cond,
                ep_step=ep_step,
                slice_ds=slice_ds,
                eval_ds=eval_ds,
                sources=sources,
                child_bytes=child_bytes,
                child_dict=child_dict,
                matches_full_ds=matches_full_ds,
            )
            observations = [as_object(o) for o in as_array(child_dict["observations"])]

            for local_idx, ((_, qid), obs, ev_tup) in enumerate(
                zip(batch_items, observations, eval_tuples, strict=True)
            ):
                slot_ordinal = global_slot_counter + 1
                global_slot_counter += 1
                cap_slot = hook.slot_captures.get(local_idx)
                session_reset = False
                if persistent_sim_state is not None and persistent_sim_state.get(
                    "session_reset_next", False
                ):
                    session_reset = True
                    persistent_sim_state["session_reset_next"] = False
                cache_entry = _extract_slot_cache(obs, session_reset=session_reset)
                slot_records.append(
                    _slot_record_dict(
                        cond_idx=cond_idx,
                        cond_alias=cond_alias,
                        ep_idx=ep_idx,
                        ep_alias=ep_alias,
                        lane_index=lane_index,
                        rep_idx=rep_idx,
                        slot_ordinal=slot_ordinal,
                        question_alias=question_aliases[qid],
                        strategy=cond.strategy,
                        cap=cap_slot,
                        eval_tuple=ev_tup,
                        cache_entry=cache_entry,
                        obs=obs,
                    )
                )
                if cap_slot is not None:
                    for att in cap_slot.attempts:
                        attempt_records.append(
                            _attempt_record_dict(
                                cond_alias=cond_alias,
                                ep_idx=ep_idx,
                                lane_index=lane_index,
                                rep_idx=rep_idx,
                                slot_ordinal=slot_ordinal,
                                att=att,
                            )
                        )
        if lane_interrupted or budgets.is_stop_requested():
            # Record any remaining unstarted repetitions cleanly in slot_ledger.
            for rem_rep in range(rep_idx + 1, cond.repetitions):
                for batch_items, _ in batches:
                    for _, qid in batch_items:
                        global_slot_counter += 1
                        stop_reason = budgets.stop_reason or "unstarted_after_stop"
                        slot_records.append(
                            {
                                "condition_idx": cond_idx,
                                "condition_alias": cond_alias,
                                "epoch_idx": ep_idx,
                                "epoch_alias": ep_alias,
                                "lane_index": lane_index,
                                "repetition_index": rem_rep,
                                "slot_ordinal": global_slot_counter,
                                "question_alias": question_aliases[qid],
                                "strategy": cond.strategy,
                                "logical_status": (
                                    "skipped" if stop_reason == "fatal_abort" else "unstarted"
                                ),
                                "logical_reason": (
                                    "fatal_abort"
                                    if stop_reason == "fatal_abort"
                                    else "unstarted_after_stop"
                                ),
                                "evaluation_status": "not_evaluated",
                                "quality_success": None,
                                "evaluation_outcome": "not_evaluated",
                                "attempt_count": 0,
                                "recovered_via_retry": False,
                                "admitted_ns": None,
                                "first_start_ns": None,
                                "finish_ns": None,
                                "logical_service_ns": None,
                            }
                        )
            break

    lane_finish_ns = clock_fn()
    if lane_finish_ns < lane_admitted_ns:
        lane_finish_ns = lane_admitted_ns
    if cond.strategy in ("full_context", "cag"):
        prep_status = "not_applicable"
        prep_ms: float | None = None
        prep_origin = "not_applicable"
    else:
        prep_ms = math.fsum(prep_ms_samples) if prep_ms_samples else None
        prep_origin = "measured" if prep_ms_samples else "unavailable"
        if prep_failed > 0:
            prep_status = "failed"
        elif prep_interrupted > 0 or lane_interrupted or budgets.is_stop_requested():
            prep_status = "interrupted" if prep_runs > 0 else "unstarted"
        elif prep_completed > 0:
            prep_status = "completed"
        else:
            prep_status = "interrupted"
    lane_status = (
        "interrupted"
        if (lane_interrupted or budgets.is_stop_requested())
        else ("failed" if prep_status == "failed" else "completed")
    )
    lane_rec: dict[str, Json] = {
        "condition_alias": cond_alias,
        "epoch_alias": ep_alias,
        "lane_index": lane_index,
        "child_run_id": first_child_run_id,
        "child_relpath": first_child_relpath,
        "child_sha256": first_child_sha256,
        "prep_status": prep_status,
        "prep_ms": prep_ms,
        "prep_origin": prep_origin,
        "preparation_runs": prep_runs,
        "preparation_ms_samples": list(prep_ms_samples),
        "preparations_completed": prep_completed,
        "preparations_failed": prep_failed,
        "preparations_interrupted": prep_interrupted,
        "preparations_not_applicable": prep_not_applicable,
        "status": lane_status,
        "admitted_ns": lane_admitted_ns,
        "finish_ns": lane_finish_ns,
    }
    if corp_tokens_seen:
        lane_rec["corpus_embedding_tokens"] = corp_tokens_sum
    if corp_unknown_any:
        lane_rec["corpus_embedding_cost_unknown"] = True

    return _LaneRunOutcome(
        cond_idx=cond_idx,
        ep_idx=ep_idx,
        lane_index=lane_index,
        lane_record=lane_rec,
        bindings=bindings,
        slot_records=slot_records,
        attempt_records=attempt_records,
        child_bytes_map=child_bytes_map,
    )


def _extract_slot_cache(obs: Mapping[str, Json], *, session_reset: bool) -> dict[str, Json] | None:
    raw_cache = obs.get("cache")
    if not isinstance(raw_cache, Mapping):
        return None
    out: dict[str, Json] = {
        "policy": str(raw_cache.get("policy", "not_requested")),
        "source": str(raw_cache.get("source", "simulated_prefix")),
        "prefix_sha256": raw_cache.get("prefix_sha256"),
        "attempt": raw_cache.get("attempt"),
        "activity": raw_cache.get("activity"),
        "usage": raw_cache.get("usage"),
        "session_reset": session_reset,
    }
    return out


def _slot_record_dict(
    *,
    cond_idx: int,
    cond_alias: str,
    ep_idx: int,
    ep_alias: str,
    lane_index: int,
    rep_idx: int,
    slot_ordinal: int,
    question_alias: str,
    strategy: str,
    cap: SlotCapture | None,
    eval_tuple: tuple[str, bool | None, str],
    cache_entry: dict[str, Json] | None,
    obs: Mapping[str, Json] | None,
) -> dict[str, Json]:
    eval_status, quality_ok, eval_outcome = eval_tuple
    if cap is None:
        rec: dict[str, Json] = {
            "condition_idx": cond_idx,
            "condition_alias": cond_alias,
            "epoch_idx": ep_idx,
            "epoch_alias": ep_alias,
            "lane_index": lane_index,
            "repetition_index": rep_idx,
            "slot_ordinal": slot_ordinal,
            "question_alias": question_alias,
            "strategy": strategy,
            "logical_status": "interrupted",
            "logical_reason": "cooperative_interrupt",
            "evaluation_status": eval_status,
            "quality_success": quality_ok,
            "evaluation_outcome": eval_outcome,
            "attempt_count": 0,
            "recovered_via_retry": False,
            "admitted_ns": None,
            "first_start_ns": None,
            "finish_ns": None,
            "logical_service_ns": None,
        }
    else:
        service_ns: int | None = None
        if (
            cap.logical_status == "completed"
            and cap.first_start_ns is not None
            and cap.finish_ns is not None
        ):
            service_ns = max(0, cap.finish_ns - cap.first_start_ns)
        rec = {
            "condition_idx": cond_idx,
            "condition_alias": cond_alias,
            "epoch_idx": ep_idx,
            "epoch_alias": ep_alias,
            "lane_index": lane_index,
            "repetition_index": rep_idx,
            "slot_ordinal": slot_ordinal,
            "question_alias": question_alias,
            "strategy": strategy,
            "logical_status": cap.logical_status,
            "logical_reason": cap.logical_reason,
            "evaluation_status": eval_status,
            "quality_success": quality_ok,
            "evaluation_outcome": eval_outcome,
            "attempt_count": cap.attempt_count,
            "recovered_via_retry": cap.recovered_via_retry,
            "admitted_ns": cap.admitted_ns,
            "first_start_ns": cap.first_start_ns,
            "finish_ns": cap.finish_ns,
            "logical_service_ns": service_ns,
        }
    if cache_entry is not None:
        rec["cache"] = cache_entry
    if strategy == "dense_rag" and obs is not None:
        emb = obs.get("embedding")
        if isinstance(emb, Mapping):
            toks = emb.get("tokens")
            if isinstance(toks, Mapping):
                raw_q_val = toks.get("value")
                if toks.get("completeness") == "complete" and type(raw_q_val) is int:
                    rec["query_embedding_tokens"] = raw_q_val
                elif emb.get("attempted") is True and obs.get("status") == "completed":
                    rec["query_embedding_cost_unknown"] = True
    return rec


def _attempt_record_dict(
    *,
    cond_alias: str,
    ep_idx: int,
    lane_index: int,
    rep_idx: int,
    slot_ordinal: int,
    att: Any,
) -> dict[str, Json]:
    usage_dict: dict[str, Json] | None = None
    if att.usage is not None:
        usage_dict = {
            "input_tokens": att.usage.input_tokens,
            "output_tokens": att.usage.output_tokens,
        }
    return {
        "condition_alias": cond_alias,
        "epoch_idx": ep_idx,
        "lane_index": lane_index,
        "repetition_index": rep_idx,
        "slot_ordinal": slot_ordinal,
        "attempt_ordinal": att.attempt_ordinal,
        "attempt_origin": att.attempt_origin,
        "permit_admitted_ns": att.permit_admitted_ns,
        "start_ns": att.start_ns,
        "finish_ns": att.finish_ns,
        "transport_entered": att.transport_entered,
        "requested_max_output_tokens": att.requested_max_output_tokens,
        "status": att.status,
        "failure_category": att.failure_category,
        "usage": usage_dict,
        "cache_usage": dict(att.cache_usage) if att.cache_usage is not None else None,
        "retry_after_status": att.retry_after_status,
        "retry_after_ns": att.retry_after_ns,
        "planned_backoff_ns": att.planned_backoff_ns,
        "observed_wait_ns": att.observed_wait_ns,
        "retry_decision": att.retry_decision,
        "exhaustion_reason": att.exhaustion_reason,
        "provider_invoked": att.provider_invoked,
    }


def run_operational_study(
    plan: OperationalPlan,
    *,
    source_root: str | Path,
    output_dir: str | Path | None = None,
    authorization: OperationalAuthorization | None = None,
    clock: Callable[[], int] | None = None,
    wait_fn: Callable[[int], None] | None = None,
    utc_now_fn: Callable[[], datetime] | None = None,
    provider_factory: Callable[[ExperimentConfig], Provider] | None = None,
    embedding_factory: Callable[[ExperimentConfig], EmbeddingProvider] | None = None,
) -> OperationalStudy:
    """Validate preflight, execute bounded operational conditions, and optionally publish bundle."""
    del utc_now_fn
    if not isinstance(plan, OperationalPlan):
        raise OperationsError("expected OperationalPlan instance")
    parsed: ParsedOperationalPlan = object.__getattribute__(plan, "_parsed")
    auth = authorization or OperationalAuthorization()
    src_path = Path(source_root)
    if output_dir is not None:
        out_path = Path(output_dir)
        _check_distinct_roots(src_path, out_path)
        if out_path.exists() or out_path.is_symlink():
            raise OperationsError("output_dir already exists or is a symlink")

    # 1. Preflight three-layer external/injected authorization BEFORE loading or spawning threads.
    validate_external_authorizations(
        parsed,
        authorize_external_requests=auth.authorize_external_requests,
        authorize_corpus_transmission=auth.authorize_corpus_transmission,
        authorize_repeated_sends=auth.authorize_repeated_sends,
        authorize_loopback_http=auth.authorize_loopback_http,
        authorize_injected_provider=auth.authorize_injected_provider,
        has_provider_factory=provider_factory is not None,
        has_embedding_factory=embedding_factory is not None,
    )

    # 2. Load & validate all source datasets, profiles, pricing, and cumulative bounds.
    sources = _load_plan_sources(parsed, src_path)
    validate_loaded_plan_datasets_and_budgets(parsed, sources.datasets)

    # 3. Assign deterministic safe aliases across snapshots, lineages, conditions, epochs, queries.
    snap_aliases = {s.snapshot_id: f"snap-{i + 1:03d}" for i, s in enumerate(parsed.snapshots)}
    lineage_aliases: dict[str, str] = {}
    for s in parsed.snapshots:
        if s.lineage_id not in lineage_aliases:
            lineage_aliases[s.lineage_id] = f"lin-{len(lineage_aliases) + 1:03d}"
    cond_aliases = {c.condition_id: f"cond-{i + 1:03d}" for i, c in enumerate(parsed.conditions)}
    question_aliases: dict[str, str] = {}
    for s in parsed.snapshots:
        for q in sources.datasets[s.snapshot_id].questions:
            if q.id not in question_aliases:
                question_aliases[q.id] = f"q-{len(question_aliases) + 1:03d}"

    safe_snapshots: list[dict[str, Json]] = []
    for s in parsed.snapshots:
        ds = sources.datasets[s.snapshot_id]
        ss: dict[str, Json] = {
            "snapshot_alias": snap_aliases[s.snapshot_id],
            "lineage_alias": lineage_aliases[s.lineage_id],
            "epoch": s.epoch,
            "corpus_sha256": _dataset_corpus_digest(ds),
            "questions_sha256": _dataset_questions_digest(ds),
            "annotations_sha256": _dataset_annotations_digest(ds),
            "dataset_sha256": ds.fingerprint,
            "schema_version": ds.manifest.to_dict()["schema_version"],
            "document_count": len(ds.corpus),
            "question_count": len(ds.questions),
        }
        if s.snapshot_id in sources.ref_profiles:
            ss["reference_profile_sha256"] = sources.ref_profiles[s.snapshot_id].fingerprint
        if s.snapshot_id in sources.code_profiles:
            ss["code_profile_sha256"] = sources.code_profiles[s.snapshot_id].fingerprint
        safe_snapshots.append(ss)

    epoch_diffs: list[dict[str, Json]] = []
    all_lanes: list[dict[str, Json]] = []
    all_slots: list[dict[str, Json]] = []
    all_attempts: list[dict[str, Json]] = []
    all_bindings: list[dict[str, Json]] = []
    all_child_bytes: dict[str, bytes] = {}
    retained_bytes_total = 0

    is_injected_clock = clock is not None
    clock_fn = clock or time.perf_counter_ns
    start_ns = clock_fn()
    deadline_ns = start_ns + int(round(parsed.budgets.max_study_deadline_seconds * _NS_PER_SECOND))
    budgets = StudyBudgets(
        max_logical_slots=parsed.budgets.max_logical_slots,
        max_generation_attempts=parsed.budgets.max_generation_attempts,
        deadline_ns=deadline_ns,
        max_retained_child_bytes=MAX_RETAINED_CHILD_BYTES,
        max_event_count=MAX_EVENT_COUNT,
    )
    cooldowns = ProviderCooldownRegistry()
    snap_by_id = {s.snapshot_id: s for s in parsed.snapshots}
    condition_summaries: list[dict[str, Json]] = []
    main_interrupted = False

    def _fill_unstarted_epoch(
        *,
        cond_idx: int,
        cond_alias: str,
        cond: ConditionSpec,
        ep_idx: int,
        ep_alias: str,
        ep_step: EpochStepSpec,
        lane_indices: list[int],
        reason_override: str | None = None,
    ) -> None:
        now = clock_fn()
        ep_ds = sources.datasets[ep_step.snapshot_id]
        sched = (
            [q.id for q in ep_ds.questions]
            if isinstance(cond.query_schedule, str)
            else list(cond.query_schedule)
        )
        stop_reason = reason_override or budgets.stop_reason or "unstarted_after_stop"
        l_status = "skipped" if stop_reason == "fatal_abort" else "unstarted"
        l_reason = "fatal_abort" if stop_reason == "fatal_abort" else "unstarted_after_stop"
        for l_idx in lane_indices:
            all_lanes.append(
                {
                    "condition_alias": cond_alias,
                    "epoch_alias": ep_alias,
                    "lane_index": l_idx,
                    "child_run_id": None,
                    "child_relpath": None,
                    "child_sha256": None,
                    "prep_status": (
                        "not_applicable" if cond.strategy in ("full_context", "cag") else l_status
                    ),
                    "prep_ms": None,
                    "prep_origin": "not_applicable",
                    "preparation_runs": 0,
                    "preparation_ms_samples": [],
                    "preparations_completed": 0,
                    "preparations_failed": 0,
                    "preparations_interrupted": 0,
                    "preparations_not_applicable": 0,
                    "status": l_status,
                    "admitted_ns": now,
                    "finish_ns": now,
                }
            )
            slot_ord = 0
            for rep_idx in range(cond.repetitions):
                for qid in sched:
                    slot_ord += 1
                    all_slots.append(
                        {
                            "condition_idx": cond_idx,
                            "condition_alias": cond_alias,
                            "epoch_idx": ep_idx,
                            "epoch_alias": ep_alias,
                            "lane_index": l_idx,
                            "repetition_index": rep_idx,
                            "slot_ordinal": slot_ord,
                            "question_alias": question_aliases[qid],
                            "strategy": cond.strategy,
                            "logical_status": l_status,
                            "logical_reason": l_reason,
                            "evaluation_status": "not_evaluated",
                            "quality_success": None,
                            "evaluation_outcome": "not_evaluated",
                            "attempt_count": 0,
                            "recovered_via_retry": False,
                            "admitted_ns": None,
                            "first_start_ns": None,
                            "finish_ns": None,
                            "logical_service_ns": None,
                        }
                    )

    for cond_idx, cond in enumerate(parsed.conditions):
        cond_alias = cond_aliases[cond.condition_id]
        ep0_cfg = build_epoch_experiment_config(cond, snap_by_id[cond.epochs[0].snapshot_id])
        ep_aliases = {ep.epoch_id: f"ep-{i + 1:03d}" for i, ep in enumerate(cond.epochs)}
        limiter = OperationalLimiter(
            min_inter_start_ns=cond.rate_limit.min_inter_start_ns,
            clock=clock_fn,
            wait_fn=wait_fn,
            cooldowns=cooldowns,
            endpoint_scope=_endpoint_scope_for_condition(ep0_cfg),
            budgets=budgets,
        )

        for idx_ep in range(1, len(cond.epochs)):
            prev_ep = cond.epochs[idx_ep - 1]
            curr_ep = cond.epochs[idx_ep]
            epoch_diffs.append(
                compute_snapshot_diff(
                    sources.datasets[prev_ep.snapshot_id],
                    sources.datasets[curr_ep.snapshot_id],
                    prev_alias=snap_aliases[prev_ep.snapshot_id],
                    curr_alias=snap_aliases[curr_ep.snapshot_id],
                    condition_alias=cond_alias,
                    prev_epoch_alias=ep_aliases[prev_ep.epoch_id],
                    curr_epoch_alias=ep_aliases[curr_ep.epoch_id],
                )
            )

        persistent_sim_state: dict[str, Any] | None = None
        if cond.strategy == "cag" and cond.cache_regime is not None:
            if cond.cache_regime.mode != "no_cache":
                persistent_sim_state = {
                    "simulator": PrefixSimulator(),
                    "prefix_attempts": {},
                    "prev_gen_start": None,
                    "prev_cache_start_ns": None,
                    "cache_virtual_ns": 0,
                    "session_reset_next": True,
                }

        for ep_idx, ep_step in enumerate(cond.epochs):
            ep_alias = ep_aliases[ep_step.epoch_id]
            if (
                persistent_sim_state is not None
                and ep_idx > 0
                and cond.cache_regime is not None
                and cond.cache_regime.split_sessions_on_epoch
            ):
                persistent_sim_state["simulator"] = PrefixSimulator()
                persistent_sim_state["prefix_attempts"] = {}
                persistent_sim_state["prev_cache_start_ns"] = None
                persistent_sim_state["session_reset_next"] = True

            if (
                budgets.is_stop_requested()
                or budgets.check_stop_or_deadline(clock_fn()) is not None
            ):
                _fill_unstarted_epoch(
                    cond_idx=cond_idx,
                    cond_alias=cond_alias,
                    cond=cond,
                    ep_idx=ep_idx,
                    ep_alias=ep_alias,
                    ep_step=ep_step,
                    lane_indices=list(range(cond.lanes)),
                )
                continue

            ep_outcomes: dict[int, _LaneRunOutcome] = {}
            next_lane = 0
            pending: dict[Future[_LaneRunOutcome], int] = {}
            worker_error: BaseException | None = None

            with ThreadPoolExecutor(max_workers=cond.max_active_lanes) as executor:
                try:
                    while next_lane < cond.lanes or pending:
                        while (
                            next_lane < cond.lanes
                            and len(pending) < cond.max_active_lanes
                            and not budgets.is_stop_requested()
                            and budgets.check_stop_or_deadline(clock_fn()) is None
                        ):
                            l_idx = next_lane
                            next_lane += 1
                            fut = executor.submit(
                                _execute_lane_epoch,
                                cond_idx=cond_idx,
                                cond_alias=cond_alias,
                                cond=cond,
                                ep_idx=ep_idx,
                                ep_alias=ep_alias,
                                ep_step=ep_step,
                                lane_index=l_idx,
                                sources=sources,
                                source_root=src_path,
                                question_aliases=question_aliases,
                                limiter=limiter,
                                budgets=budgets,
                                cooldowns=cooldowns,
                                clock_fn=clock_fn,
                                wait_fn=wait_fn,
                                provider_factory=provider_factory,
                                embedding_factory=embedding_factory,
                                persistent_sim_state=persistent_sim_state,
                                is_injected_clock=is_injected_clock,
                            )
                            pending[fut] = l_idx

                        if budgets.is_stop_requested() or (
                            budgets.check_stop_or_deadline(clock_fn()) is not None
                        ):
                            break
                        if not pending:
                            break
                        done, _ = wait(pending.keys(), timeout=0.05, return_when=FIRST_COMPLETED)
                        for fut in done:
                            l_idx = pending.pop(fut)
                            try:
                                ep_outcomes[l_idx] = fut.result()
                            except BaseException as exc:
                                worker_error = exc
                                budgets.trigger_stop("fatal_abort")
                except KeyboardInterrupt:
                    main_interrupted = True
                    budgets.trigger_stop("cooperative_interrupt")
                finally:
                    # Drain all already-submitted active futures before leaving executor block.
                    while pending:
                        done, _ = wait(pending.keys(), timeout=0.05, return_when=FIRST_COMPLETED)
                        for fut in done:
                            l_idx = pending.pop(fut)
                            try:
                                ep_outcomes[l_idx] = fut.result()
                            except BaseException as exc:
                                if worker_error is None:
                                    worker_error = exc

            if worker_error is not None:
                if isinstance(worker_error, (OperationsError, KeyboardInterrupt)):
                    raise worker_error
                raise OperationsError(
                    f"lane worker failed ({type(worker_error).__name__})"
                ) from None

            for l_idx in range(cond.lanes):
                if l_idx in ep_outcomes:
                    out_l = ep_outcomes[l_idx]
                    all_lanes.append(out_l.lane_record)
                    all_bindings.extend(out_l.bindings)
                    all_slots.extend(out_l.slot_records)
                    all_attempts.extend(out_l.attempt_records)
                    for relp, b_data in out_l.child_bytes_map.items():
                        retained_bytes_total += len(b_data)
                        if retained_bytes_total > MAX_RETAINED_CHILD_BYTES:
                            raise OperationsError("retained child bundle bytes exceed 64 MiB limit")
                        all_child_bytes[relp] = b_data
                else:
                    _fill_unstarted_epoch(
                        cond_idx=cond_idx,
                        cond_alias=cond_alias,
                        cond=cond,
                        ep_idx=ep_idx,
                        ep_alias=ep_alias,
                        ep_step=ep_step,
                        lane_indices=[l_idx],
                    )

        c_lanes = [ln for ln in all_lanes if ln["condition_alias"] == cond_alias]
        c_slots = [s for s in all_slots if s["condition_alias"] == cond_alias]
        c_atts = [a for a in all_attempts if a["condition_alias"] == cond_alias]
        provider_ident = (ep0_cfg.provider_identity.kind, ep0_cfg.provider_identity.model)
        emb_ident = (
            (ep0_cfg.embedding_identity.kind, ep0_cfg.embedding_identity.model)
            if cond.strategy == "dense_rag"
            else None
        )
        csum = recompute_condition_summary_from_ledgers(
            condition_alias=cond_alias,
            strategy=cond.strategy,
            evaluator=cond.evaluator,
            lanes_rows=c_lanes,
            slot_rows=c_slots,
            attempt_rows=c_atts,
            pricing=sources.pricing,
            provider_identity=provider_ident,
            embedding_identity=emb_ident,
        )
        csum["phase"] = cond.phase
        csum["strategy"] = cond.strategy
        csum["evaluator"] = cond.evaluator
        csum["lanes"] = cond.lanes
        csum["max_active_lanes"] = cond.max_active_lanes
        csum["repetitions"] = cond.repetitions
        csum["cache_regime_mode"] = (
            cond.cache_regime.mode if cond.cache_regime is not None else "no_cache"
        )
        condition_summaries.append(csum)

    # Canonical deterministic ordering regardless of worker completion order.
    all_slots.sort(
        key=lambda r: (
            int(r["condition_idx"]),  # type: ignore[arg-type]
            int(r["epoch_idx"]),  # type: ignore[arg-type]
            int(r["lane_index"]),  # type: ignore[arg-type]
            int(r["repetition_index"]),  # type: ignore[arg-type]
            int(r["slot_ordinal"]),  # type: ignore[arg-type]
        )
    )
    all_bindings.sort(
        key=lambda r: (
            str(r["condition_alias"]),
            str(r["epoch_alias"]),
            int(r["lane_index"]),  # type: ignore[arg-type]
            int(r.get("repetition_index", 0)),  # type: ignore[arg-type]
            int(r.get("batch_index", 0)),  # type: ignore[arg-type]
        )
    )
    all_lanes.sort(
        key=lambda r: (
            str(r["condition_alias"]),
            str(r["epoch_alias"]),
            int(r["lane_index"]),  # type: ignore[arg-type]
        )
    )
    all_attempts.sort(
        key=lambda r: (
            str(r["condition_alias"]),
            int(r["epoch_idx"]),  # type: ignore[arg-type]
            int(r["lane_index"]),  # type: ignore[arg-type]
            int(r["repetition_index"]),  # type: ignore[arg-type]
            int(r["slot_ordinal"]),  # type: ignore[arg-type]
            int(r["attempt_ordinal"]),  # type: ignore[arg-type]
        )
    )

    any_incomplete = (
        main_interrupted
        or budgets.stop_reason is not None
        or budgets.slot_budget_exhausted
        or budgets.attempt_budget_exhausted
        or any(
            s["logical_status"] in ("skipped", "interrupted", "unstarted")
            or s["logical_reason"] in _PARTIAL_LOGICAL_REASONS
            for s in all_slots
        )
        or any(
            ln["status"] in ("interrupted", "skipped", "unstarted")
            or ln["prep_status"] in ("failed", "interrupted", "skipped", "unstarted")
            for ln in all_lanes
        )
        or any(
            a["status"] == "interrupted" or not a.get("provider_invoked", True)
            for a in all_attempts
        )
    )
    pub_state = "valid_partial" if any_incomplete else "complete"
    study_totals = derive_study_totals(
        condition_summaries,
        lanes=all_lanes,
        budget_slot_exhausted=budgets.slot_budget_exhausted,
        budget_attempt_exhausted=budgets.attempt_budget_exhausted,
        stop_reason=budgets.stop_reason,
        max_logical_slots=parsed.budgets.max_logical_slots,
        max_generation_attempts=parsed.budgets.max_generation_attempts,
        max_study_deadline_seconds=parsed.budgets.max_study_deadline_seconds,
    )

    has_simulated_step = any(
        c.cache_regime is not None and c.cache_regime.inter_slot_step_seconds is not None
        for c in parsed.conditions
    )
    env_clock_kind = "injected_synthetic_clock" if is_injected_clock else "monotonic_ns"
    cache_clock_kind = "virtual_step_clock" if has_simulated_step else env_clock_kind
    base_payload: dict[str, Json] = {
        "schema": OPERATIONAL_STUDY_SCHEMA,
        "study_id": str(uuid4()),
        "plan_semantic_digest": parsed.plan_semantic_digest,
        "workload_model": OPERATIONAL_WORKLOAD_MODEL,
        "publication_state": pub_state,
        "source_binding_tier": "verified_original_sources",
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.system(),
            "contextra_version": pkg_version("contextra"),
            "clock_kind": env_clock_kind,
            "cache_clock_kind": cache_clock_kind,
            "limits": {
                "max_active_lanes": MAX_ACTIVE_LANES,
                "max_conditions": MAX_CONDITIONS,
                "max_lanes_per_condition": MAX_LANES_PER_CONDITION,
                "max_logical_slots": MAX_LOGICAL_SLOTS,
                "max_generation_attempts": MAX_GENERATION_ATTEMPTS,
                "max_attempts_per_slot": MAX_ATTEMPTS_PER_SLOT,
                "max_study_deadline_seconds": MAX_STUDY_DEADLINE_SECONDS,
                "max_admitted_source_bytes": MAX_ADMITTED_SOURCE_BYTES,
            },
        },
        "snapshots": list(safe_snapshots),
        "epoch_diffs": list(epoch_diffs),
        "lanes": list(all_lanes),
        "slot_ledger": list(all_slots),
        "attempt_ledger": list(all_attempts),
        "conditions": list(condition_summaries),
        "study_totals": study_totals,
        "child_bundle_bindings": list(all_bindings),
        "limitations": list(MANDATORY_STUDY_LIMITATIONS),
    }
    content_sha = fingerprint(
        {
            k: v
            for k, v in base_payload.items()
            if k not in ("content_sha256", "source_binding_tier")
        }
    )
    base_payload["content_sha256"] = content_sha
    study = OperationalStudy._from_payload(
        base_payload,
        source_binding_tier="verified_original_sources",
        child_snapshots=all_child_bytes,
    )
    if output_dir is not None:
        write_operational_study(study, output_dir)
    return study


def _is_owned(dir_fd: int, name: str, inode_id: tuple[int, int]) -> bool:
    try:
        st = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
        return (st.st_dev, st.st_ino) == inode_id
    except OSError:
        return False


def _exclusive_rename_dir(parent_dir_fd: int, src_name: str, dst_name: str) -> None:
    """Atomically promote a private staging directory to non-existing ``dst_name``.

    Uses OS-level exclusive directory rename primitives (Linux ``renameat2`` with
    ``RENAME_NOREPLACE``, macOS ``renameatx_np`` with ``RENAME_EXCL``) and fails closed
    rather than falling back to POSIX ``rename()``/``os.replace()`` which silently overwrite
    existing empty directories.
    """
    src_b = os.fsencode(src_name)
    dst_b = os.fsencode(dst_name)
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL(None, use_errno=True)
        fn: Any = getattr(libc, "renameat2", None)
        if fn is None:
            raise OperationsError(
                "exclusive non-overwriting directory publication unavailable (renameat2 missing)"
            )
        fn.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        fn.restype = ctypes.c_int
        ctypes.set_errno(0)
        rc = int(fn(parent_dir_fd, src_b, parent_dir_fd, dst_b, 1))
    elif sys.platform == "darwin":
        libc = ctypes.CDLL(None, use_errno=True)
        fn = getattr(libc, "renameatx_np", None)
        if fn is None:
            raise OperationsError(
                "exclusive non-overwriting directory publication unavailable (renameatx_np missing)"
            )
        fn.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        fn.restype = ctypes.c_int
        ctypes.set_errno(0)
        rc = int(fn(parent_dir_fd, src_b, parent_dir_fd, dst_b, 4))
    else:
        raise OperationsError(
            f"exclusive non-overwriting directory publication unsupported on {sys.platform!r}"
        )
    if rc == 0:
        return
    err = ctypes.get_errno()
    if err == errno.EEXIST:
        raise OperationsError(
            "output_dir already exists or appeared concurrently during publication"
        )
    msg = os.strerror(err) if err else "unknown error"
    raise OperationsError(f"exclusive bundle publication failed ({msg})")


def _open_private_staging_dir(
    parent_dir_fd: int, name: str, *, stage: str
) -> tuple[int, tuple[int, int]]:
    """Create and open a private ``0o700`` staging directory pinned under ``parent_dir_fd``.

    POSIX filesystem trust boundary: ``mkdirat()`` returns no file descriptor, so opening
    ``name`` afterwards cannot prevent or detect a cross-parent swap replaced with ``mode=0o700``
    by a concurrent same-UID or privileged actor with write permission in ``parent_dir_fd``.
    Accordingly, callers validate private ``0o700``/UID/empty/same-device invariants before
    staging any files, fail closed on mismatch, and never call ``os.rmdir()`` on uncertain
    ``mkdir``-opened directories during rollback (cleaning up only provably owned files).
    """
    try:
        parent_st = os.fstat(parent_dir_fd)
        os.mkdir(name, mode=0o700, dir_fd=parent_dir_fd)
    except OSError:
        raise OperationsError(f"cannot create private staging directory {stage!r}") from None

    dir_fd = -1
    try:
        dir_fd = os.open(
            name,
            os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY,
            dir_fd=parent_dir_fd,
        )
        st_dir = os.fstat(dir_fd)
        st_name = os.stat(name, dir_fd=parent_dir_fd, follow_symlinks=False)
        entries = os.listdir(dir_fd)
    except OSError:
        if dir_fd >= 0:
            try:
                os.close(dir_fd)
            except OSError:
                pass
        raise OperationsError(f"cannot safely open staging directory {stage!r}") from None

    safe_private = (
        stat.S_ISDIR(st_dir.st_mode)
        and (st_name.st_dev, st_name.st_ino) == (st_dir.st_dev, st_dir.st_ino)
        and st_dir.st_dev == parent_st.st_dev
        and st_dir.st_uid == os.geteuid()
        and stat.S_IMODE(st_dir.st_mode) == 0o700
        and entries == []
    )
    if not safe_private:
        try:
            os.close(dir_fd)
        except OSError:
            pass
        raise OperationsError(f"staging directory failed security checks for {stage!r}")
    return dir_fd, (st_dir.st_dev, st_dir.st_ino)


def write_operational_study(study: OperationalStudy, output_dir: str | Path) -> Path:
    """Stage bundle privately and atomically publish via exclusive non-overwriting rename.

    Trust boundary & cleanup model:
    - Regular files are created via atomic ``O_CREAT | O_EXCL | O_NOFOLLOW`` (``0o600``), which
      returns a descriptor pinned directly to the created inode (`fstat` dev/ino). Pre-publish
      rollback unlinks only regular files whose directory-relative `fstatat` identity still matches.
    - Public ``output_dir`` is never created directly during staging and never removed via
      ``os.rmdir()``. Final promotion uses OS exclusive rename (`RENAME_NOREPLACE`/`RENAME_EXCL`),
      preserving any pre-existing or concurrently created target untouched.
    - Because POSIX ``mkdirat()`` returns no descriptor, concurrent same-UID/privileged mutations
      inside ``output_dir.parent`` lie outside the POSIX directory-creation trust boundary; to
      ensure foreign replacement directories are never deleted, uncertain ``mkdir``-opened staging
      directories are preserved untouched on rollback once provably owned files are removed.
    - **Commit vs durability boundary**: exclusive directory promotion
      (``_exclusive_rename_dir``) is the irreversible publication commit point. Once promotion has
      occurred (or its outcome around promotion cannot be proved absent from ``output_dir``),
      pre-promotion rollback never dismantles the promoted bundle; any failure in post-promotion
      ``os.fsync(parent_fd)`` leaves the exposed bundle intact and reports durability uncertainty.
    """
    if not isinstance(study, OperationalStudy):
        raise OperationsError("expected OperationalStudy instance")
    child_snapshots: Mapping[str, bytes] | None = object.__getattribute__(study, "_child_snapshots")
    if child_snapshots is None:
        raise OperationsError(
            "cannot publish standalone-loaded study without bound child snapshots"
        )

    payload = study.to_dict()
    # On disk, persisted study records unverified self-tier until replay verification runs.
    persisted = dict(payload)
    persisted["source_binding_tier"] = "schema_digest_only_unverified"
    study_bytes = (canonical(persisted) + "\n").encode("utf-8")
    if len(study_bytes) > MAX_STUDY_BYTES:
        raise OperationsError("study payload exceeds 64 MiB publication limit")
    report_bytes = render_operational_study_markdown(study).encode("utf-8")

    marker_payload: dict[str, Json] = {
        "schema": _PUBLICATION_MARKER_SCHEMA,
        "study_id": persisted["study_id"],
        "content_sha256": persisted["content_sha256"],
        "publication_state": persisted["publication_state"],
        "children": {
            str(as_object(b)["child_relpath"]): str(as_object(b)["child_sha256"])
            for b in as_array(persisted["child_bundle_bindings"])
        },
    }
    marker_bytes = (canonical(marker_payload) + "\n").encode("utf-8")

    dest = Path(output_dir)
    if (
        not str(output_dir).strip()
        or not dest.name
        or dest.name in {".", ".."}
        or len(dest.name) > 255
    ):
        raise OperationsError("invalid output_dir")
    if dest.exists() or dest.is_symlink():
        raise OperationsError("output_dir already exists or is a symlink")

    stage_name = f".contextra-stage-{secrets.token_hex(16)}"
    stage_fd = -1
    stage_ino: tuple[int, int] | None = None
    created_files: list[tuple[int, str, tuple[int, int]]] = []
    staging_dirs: list[tuple[int, str, tuple[int, int], int]] = []
    dir_cache: dict[tuple[int, str], int] = {}
    promotion_attempted = False
    promoted = False

    with _open_directory(dest.parent, "output_dir", OperationsError) as parent_fd:
        try:
            try:
                os.stat(dest.name, dir_fd=parent_fd, follow_symlinks=False)
            except FileNotFoundError:
                pass
            except OSError:
                raise OperationsError("cannot inspect output_dir before publication") from None
            else:
                raise OperationsError("output_dir already exists or is a symlink")

            stage_fd, stage_ino = _open_private_staging_dir(
                parent_fd, stage_name, stage="staging_root"
            )

            def _write_file_in_fd(parent_dir_fd: int, name: str, data: bytes) -> tuple[int, int]:
                fd = os.open(
                    name,
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW,
                    0o600,
                    dir_fd=parent_dir_fd,
                )
                try:
                    st = os.fstat(fd)
                    ino_id = (st.st_dev, st.st_ino)
                except BaseException:
                    os.close(fd)
                    raise
                created_files.append((parent_dir_fd, name, ino_id))
                with os.fdopen(fd, "wb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                return ino_id

            for relpath, cbytes in sorted(child_snapshots.items()):
                safe_relative_posix_path(relpath, "child_relpath")
                parts = PurePosixPath(relpath).parts
                cur_fd = stage_fd
                for seg in parts[:-1]:
                    dkey = (cur_fd, seg)
                    if dkey not in dir_cache:
                        nxt_fd, did = _open_private_staging_dir(cur_fd, seg, stage=f"staging/{seg}")
                        dir_cache[dkey] = nxt_fd
                        staging_dirs.append((cur_fd, seg, did, nxt_fd))
                    cur_fd = dir_cache[dkey]
                _write_file_in_fd(cur_fd, parts[-1], cbytes)

            _write_file_in_fd(stage_fd, "study.md", report_bytes)
            tmp_fid = _write_file_in_fd(stage_fd, ".study.json.tmp", study_bytes)
            os.link(".study.json.tmp", "study.json", src_dir_fd=stage_fd, dst_dir_fd=stage_fd)
            st_final = os.stat("study.json", dir_fd=stage_fd, follow_symlinks=False)
            if (st_final.st_dev, st_final.st_ino) != tmp_fid:
                raise OperationsError("study.json inode mismatch during publication")
            created_files.append((stage_fd, "study.json", tmp_fid))
            tmp_idx = next(
                (idx for idx, (_, nm, _) in enumerate(created_files) if nm == ".study.json.tmp"),
                None,
            )
            if tmp_idx is not None:
                cfd, fnm, fid = created_files.pop(tmp_idx)
                if _is_owned(cfd, fnm, fid):
                    os.unlink(fnm, dir_fd=cfd)

            _write_file_in_fd(stage_fd, "publication_marker.json", marker_bytes)

            # Re-verify descriptor-pinned staging invariants and non-existence before commit.
            if not _is_owned(parent_fd, stage_name, stage_ino):
                raise OperationsError("staging root replaced before exclusive publication")
            for pfd, seg, did, dfd in staging_dirs:
                if not _is_owned(pfd, seg, did):
                    raise OperationsError("staging subdirectory replaced before publication")
                os.fsync(dfd)
            for cfd, fnm, fid in created_files:
                if not _is_owned(cfd, fnm, fid):
                    raise OperationsError("staged artifact replaced before publication")
            os.fsync(stage_fd)

            promotion_attempted = True
            _exclusive_rename_dir(parent_fd, stage_name, dest.name)
            promoted = True
            try:
                os.fsync(parent_fd)
            except OSError as sync_exc:
                raise OperationsError(
                    "study bundle was atomically promoted to output_dir, but post-promotion "
                    f"parent directory durability sync failed ({type(sync_exc).__name__}); "
                    "durability unconfirmed, published bundle preserved"
                ) from None
            return dest / "study.json"
        except BaseException as exc:
            if promoted:
                if isinstance(exc, (OperationsError, KeyboardInterrupt)):
                    raise
                raise OperationsError(
                    "study bundle was atomically promoted to output_dir, but post-promotion "
                    f"completion failed ({type(exc).__name__}); durability unconfirmed, "
                    "published bundle preserved"
                ) from None
            still_exclusively_staged = (not promotion_attempted) or (
                stage_ino is not None
                and _is_owned(parent_fd, stage_name, stage_ino)
                and not _is_owned(parent_fd, dest.name, stage_ino)
            )
            if still_exclusively_staged:
                for cfd, fnm, fid in reversed(created_files):
                    if _is_owned(cfd, fnm, fid):
                        try:
                            os.unlink(fnm, dir_fd=cfd)
                        except OSError:
                            pass
            elif isinstance(exc, KeyboardInterrupt):
                raise
            elif isinstance(exc, OperationsError):
                raise OperationsError(
                    f"{exc}; publication status uncertain, candidate bundle preserved"
                ) from None
            else:
                raise OperationsError(
                    "interruption or error around exclusive promotion "
                    f"({type(exc).__name__}); uncertain bundle preserved"
                ) from None
            if isinstance(exc, (OperationsError, KeyboardInterrupt)):
                raise
            raise OperationsError(f"study publication failed ({type(exc).__name__})") from None
        finally:
            for dfd in dir_cache.values():
                try:
                    os.close(dfd)
                except OSError:
                    pass
            if stage_fd >= 0:
                try:
                    os.close(stage_fd)
                except OSError:
                    pass


def load_operational_study(
    path: str | Path,
    *,
    plan: OperationalPlan | None = None,
    source_root: str | Path | None = None,
) -> OperationalStudy:
    """Load an operational study artifact; verify against plan/source_root when both provided."""
    if (plan is None) != (source_root is None):
        raise OperationsError("provide either both plan and source_root, or neither")
    if plan is not None and source_root is not None:
        return verify_operational_study(path, plan=plan, source_root=source_root)

    target = Path(path)
    raw = _read_regular_file_strict(target, max_bytes=MAX_STUDY_BYTES, stage="study")
    loaded = _loads_bounded_strict_json(
        raw,
        "study",
        max_bytes=MAX_STUDY_BYTES,
        max_depth=MAX_JSON_DEPTH,
        error_cls=OperationsError,
    )
    validated = validate_operational_study_payload(as_object(loaded))
    return OperationalStudy._from_payload(
        validated, source_binding_tier="schema_digest_only_unverified"
    )


def verify_operational_study(
    path: str | Path,
    *,
    plan: OperationalPlan,
    source_root: str | Path,
) -> OperationalStudy:
    """Re-read bundle, verify child SHA-256, usage & evaluations, and recompute from sources."""
    if not isinstance(plan, OperationalPlan):
        raise OperationsError("expected OperationalPlan instance")
    parsed: ParsedOperationalPlan = object.__getattribute__(plan, "_parsed")

    study_path = Path(path)
    if study_path.name != "study.json":
        raise OperationsError("verify_operational_study expects path to study.json")
    bundle_root = study_path.parent
    src_path = Path(source_root)
    _check_distinct_roots(src_path, bundle_root)

    if bundle_root.is_symlink() or study_path.is_symlink():
        raise OperationsError("study bundle root and study.json must not be symlinks")
    child_bytes_by_rel: dict[str, bytes] = {}
    try:
        with _open_directory(bundle_root, "bundle_root", OperationsError) as bundle_fd:
            raw_study = _read_contained_regular_bytes(
                bundle_fd, "study.json", max_bytes=MAX_STUDY_BYTES, stage="study"
            )
            loaded_obj = as_object(
                _loads_bounded_strict_json(
                    raw_study,
                    "study",
                    max_bytes=MAX_STUDY_BYTES,
                    max_depth=MAX_JSON_DEPTH,
                    error_cls=OperationsError,
                )
            )
            validated = validate_operational_study_payload(loaded_obj)
            if validated["plan_semantic_digest"] != parsed.plan_semantic_digest:
                raise OperationsError("study plan_semantic_digest does not match provided plan")

            marker_bytes = _read_contained_regular_bytes(
                bundle_fd, "publication_marker.json", max_bytes=MAX_STUDY_BYTES, stage="marker"
            )
            marker_obj = as_object(
                _loads_bounded_strict_json(
                    marker_bytes,
                    "marker",
                    max_bytes=MAX_STUDY_BYTES,
                    max_depth=MAX_JSON_DEPTH,
                    error_cls=OperationsError,
                )
            )
            fields(
                marker_obj,
                {"schema", "study_id", "content_sha256", "publication_state", "children"},
                set(),
            )
            if (
                marker_obj["schema"] != _PUBLICATION_MARKER_SCHEMA
                or marker_obj["study_id"] != validated["study_id"]
                or marker_obj["content_sha256"] != validated["content_sha256"]
                or marker_obj["publication_state"] != validated["publication_state"]
            ):
                raise OperationsError("publication_marker.json mismatch against study.json")
            marker_children = as_object(marker_obj["children"])

            bindings = [as_object(b) for b in as_array(validated["child_bundle_bindings"])]
            expected_children = {str(b["child_relpath"]): str(b["child_sha256"]) for b in bindings}
            if {str(k): str(v) for k, v in marker_children.items()} != expected_children:
                raise OperationsError("publication_marker children disagree with study bindings")

            retained_total = 0
            for relp, expected_sha in expected_children.items():
                cbytes = _read_contained_regular_bytes(
                    bundle_fd, relp, max_bytes=MAX_RETAINED_CHILD_BYTES, stage="child_result"
                )
                retained_total += len(cbytes)
                if retained_total > MAX_RETAINED_CHILD_BYTES:
                    raise OperationsError("retained child bundle bytes exceed 64 MiB limit")
                if hashlib.sha256(cbytes).hexdigest() != expected_sha:
                    raise OperationsError(f"child artifact digest mismatch: {relp}")
                child_bytes_by_rel[relp] = cbytes
    except OperationsError:
        raise
    except Exception as exc:
        raise OperationsError(f"study bundle verification failed ({type(exc).__name__})") from None

    # Re-admit original sources strictly from source_root and verify snapshot/diff integrity.
    sources = _load_plan_sources(parsed, src_path)
    validate_loaded_plan_datasets_and_budgets(parsed, sources.datasets)

    env_obj = as_object(validated["environment"])
    expected_limits: dict[str, Json] = {
        "max_active_lanes": MAX_ACTIVE_LANES,
        "max_conditions": MAX_CONDITIONS,
        "max_lanes_per_condition": MAX_LANES_PER_CONDITION,
        "max_logical_slots": MAX_LOGICAL_SLOTS,
        "max_generation_attempts": MAX_GENERATION_ATTEMPTS,
        "max_attempts_per_slot": MAX_ATTEMPTS_PER_SLOT,
        "max_study_deadline_seconds": MAX_STUDY_DEADLINE_SECONDS,
        "max_admitted_source_bytes": MAX_ADMITTED_SOURCE_BYTES,
    }
    if canonical(env_obj["limits"]) != canonical(expected_limits):
        raise OperationsError("study.environment.limits disagrees with framework limits")
    has_simulated_step = any(
        c.cache_regime is not None and c.cache_regime.inter_slot_step_seconds is not None
        for c in parsed.conditions
    )
    expected_cache_clock = (
        "virtual_step_clock" if has_simulated_step else str(env_obj["clock_kind"])
    )
    if env_obj["cache_clock_kind"] != expected_cache_clock:
        raise OperationsError("study.environment.cache_clock_kind disagrees with plan clocks")

    totals_obj = as_object(validated["study_totals"])
    if (
        totals_obj["max_logical_slots"] != parsed.budgets.max_logical_slots
        or totals_obj["max_generation_attempts"] != parsed.budgets.max_generation_attempts
        or float(totals_obj["max_study_deadline_seconds"])  # type: ignore[arg-type]
        != parsed.budgets.max_study_deadline_seconds
    ):
        raise OperationsError("study.study_totals budgets disagree with plan budgets")

    snap_aliases = {s.snapshot_id: f"snap-{i + 1:03d}" for i, s in enumerate(parsed.snapshots)}
    lineage_aliases: dict[str, str] = {}
    for s in parsed.snapshots:
        if s.lineage_id not in lineage_aliases:
            lineage_aliases[s.lineage_id] = f"lin-{len(lineage_aliases) + 1:03d}"
    cond_aliases = {c.condition_id: f"cond-{i + 1:03d}" for i, c in enumerate(parsed.conditions)}
    question_aliases: dict[str, str] = {}
    for s in parsed.snapshots:
        for q in sources.datasets[s.snapshot_id].questions:
            if q.id not in question_aliases:
                question_aliases[q.id] = f"q-{len(question_aliases) + 1:03d}"

    expected_snapshots: list[dict[str, Json]] = []
    for s in parsed.snapshots:
        ds = sources.datasets[s.snapshot_id]
        row: dict[str, Json] = {
            "snapshot_alias": snap_aliases[s.snapshot_id],
            "lineage_alias": lineage_aliases[s.lineage_id],
            "epoch": s.epoch,
            "corpus_sha256": _dataset_corpus_digest(ds),
            "questions_sha256": _dataset_questions_digest(ds),
            "annotations_sha256": _dataset_annotations_digest(ds),
            "dataset_sha256": ds.fingerprint,
            "schema_version": ds.manifest.to_dict()["schema_version"],
            "document_count": len(ds.corpus),
            "question_count": len(ds.questions),
        }
        if s.snapshot_id in sources.ref_profiles:
            row["reference_profile_sha256"] = sources.ref_profiles[s.snapshot_id].fingerprint
        if s.snapshot_id in sources.code_profiles:
            row["code_profile_sha256"] = sources.code_profiles[s.snapshot_id].fingerprint
        expected_snapshots.append(row)
    if canonical(validated["snapshots"]) != canonical(expected_snapshots):
        raise OperationsError("study snapshots disagree with original plan sources")

    expected_diffs: list[dict[str, Json]] = []
    for cond in parsed.conditions:
        cond_alias = cond_aliases[cond.condition_id]
        ep_aliases = {ep.epoch_id: f"ep-{i + 1:03d}" for i, ep in enumerate(cond.epochs)}
        for idx_ep in range(1, len(cond.epochs)):
            prev_ep = cond.epochs[idx_ep - 1]
            curr_ep = cond.epochs[idx_ep]
            expected_diffs.append(
                compute_snapshot_diff(
                    sources.datasets[prev_ep.snapshot_id],
                    sources.datasets[curr_ep.snapshot_id],
                    prev_alias=snap_aliases[prev_ep.snapshot_id],
                    curr_alias=snap_aliases[curr_ep.snapshot_id],
                    condition_alias=cond_alias,
                    prev_epoch_alias=ep_aliases[prev_ep.epoch_id],
                    curr_epoch_alias=ep_aliases[curr_ep.epoch_id],
                )
            )
    if canonical(validated["epoch_diffs"]) != canonical(expected_diffs):
        raise OperationsError("study epoch_diffs disagree with recomputed source diffs")

    bindings_by_key: dict[tuple[str, str, int, int, int], dict[str, Json]] = {}
    for b in as_array(validated["child_bundle_bindings"]):
        bo = as_object(b)
        bkey = (
            str(bo["condition_alias"]),
            str(bo["epoch_alias"]),
            int(bo["lane_index"]),  # type: ignore[arg-type]
            int(bo.get("repetition_index", 0)),  # type: ignore[arg-type]
            int(bo.get("batch_index", 0)),  # type: ignore[arg-type]
        )
        bindings_by_key[bkey] = bo

    slot_rows = [as_object(s) for s in as_array(validated["slot_ledger"])]
    lane_rows = [as_object(ln) for ln in as_array(validated["lanes"])]
    attempt_rows = [as_object(a) for a in as_array(validated["attempt_ledger"])]
    cond_objs = [as_object(c) for c in as_array(validated["conditions"])]
    if len(cond_objs) != len(parsed.conditions):
        raise OperationsError("study condition count disagrees with plan")
    for cond, co in zip(parsed.conditions, cond_objs, strict=True):
        expected_mode = cond.cache_regime.mode if cond.cache_regime is not None else "no_cache"
        if (
            co["condition_alias"] != cond_aliases[cond.condition_id]
            or co["phase"] != cond.phase
            or co["strategy"] != cond.strategy
            or co["evaluator"] != cond.evaluator
            or co["lanes"] != cond.lanes
            or co["max_active_lanes"] != cond.max_active_lanes
            or co["repetitions"] != cond.repetitions
            or co["cache_regime_mode"] != expected_mode
        ):
            raise OperationsError("study condition metadata disagrees with plan")

    attempts_by_slot: dict[tuple[str, int, int, int, int], list[dict[str, Json]]] = {}
    for ao in attempt_rows:
        ak = (
            str(ao["condition_alias"]),
            int(ao["epoch_idx"]),  # type: ignore[arg-type]
            int(ao["lane_index"]),  # type: ignore[arg-type]
            int(ao["repetition_index"]),  # type: ignore[arg-type]
            int(ao["slot_ordinal"]),  # type: ignore[arg-type]
        )
        attempts_by_slot.setdefault(ak, []).append(ao)

    # Reconstruct exact expected lane keys and logical slot grid from plan + datasets.
    expected_lane_keys: list[tuple[str, str, int]] = []
    expected_slot_grid: list[tuple[int, str, int, str, int, int, int, str, str]] = []
    valid_binding_keys: set[tuple[str, str, int, int, int]] = set()
    snap_by_id = {s.snapshot_id: s for s in parsed.snapshots}
    ann_cache_by_snap: dict[str, tuple[dict[str, QuestionAnnotation], dict[str, Any]]] = {}

    def _eval_v1_maps(snap_id: str) -> tuple[dict[str, QuestionAnnotation], dict[str, Any]]:
        cached = ann_cache_by_snap.get(snap_id)
        if cached is None:
            ds_e = sources.datasets[snap_id]
            cached = (
                {a.question_id: a for a in ds_e.annotations},
                {p.passage_id: p for p in segment(ds_e.corpus)},
            )
            ann_cache_by_snap[snap_id] = cached
        return cached

    # Decode each verified child bundle from memory (no path reopening) & reconcile evaluations.
    loaded_child_slots: dict[
        tuple[str, int, int, int, int],
        tuple[tuple[str, bool | None, str], dict[str, Json] | None, dict[str, Json]],
    ] = {}
    expected_lane_preps: dict[tuple[str, str, int], dict[str, Any]] = {}
    cond_epoch_cfg: dict[tuple[str, int], tuple[ConditionSpec, str, int, bool]] = {}

    for c_idx, cond in enumerate(parsed.conditions):
        calias = cond_aliases[cond.condition_id]
        ep_aliases = {ep.epoch_id: f"ep-{i + 1:03d}" for i, ep in enumerate(cond.epochs)}
        for ep_idx, ep_step in enumerate(cond.epochs):
            ep_alias = ep_aliases[ep_step.epoch_id]
            ep_ds = sources.datasets[ep_step.snapshot_id]
            eval_snap_id = ep_step.eval_snapshot_id or ep_step.snapshot_id
            eval_ds = sources.datasets[eval_snap_id]
            eval_same_snapshot = (
                eval_snap_id == ep_step.snapshot_id
            ) and not ep_step.is_stale_control
            batches, matches_full_ds = _build_schedule_batches(ep_ds, cond)
            expected_exp_cfg = build_epoch_experiment_config(cond, snap_by_id[ep_step.snapshot_id])
            expected_cfg_dict = as_object(loads(expected_exp_cfg.snapshot))
            exp_gen_cfg = as_object(expected_cfg_dict["generation"])
            exp_prov_kind = expected_exp_cfg.provider_identity.kind
            exp_prov_model = expected_exp_cfg.provider_identity.model
            exp_max_output_tokens = int(exp_gen_cfg["max_output_tokens"])  # type: ignore[arg-type]
            exp_authorize_injected = bool(
                expected_exp_cfg.table("provider").get("authorize_injected_provider", False)
            )
            cond_epoch_cfg[(calias, ep_idx)] = (
                cond,
                exp_prov_kind,
                exp_max_output_tokens,
                exp_authorize_injected,
            )

            for l_idx in range(cond.lanes):
                expected_lane_keys.append((calias, ep_alias, l_idx))
                lane_preps = expected_lane_preps.setdefault(
                    (calias, ep_alias, l_idx),
                    {
                        "strategy": cond.strategy,
                        "first_binding": None,
                        "runs": 0,
                        "completed": 0,
                        "failed": 0,
                        "interrupted": 0,
                        "not_applicable": 0,
                        "samples": [],
                        "corp_tokens_sum": 0,
                        "corp_tokens_seen": False,
                        "corp_unknown_any": False,
                    },
                )
                slot_ord = 0
                for rep_idx in range(cond.repetitions):
                    for batch_idx, (batch_items, slice_ds) in enumerate(batches):
                        bkey = (calias, ep_alias, l_idx, rep_idx, batch_idx)
                        valid_binding_keys.add(bkey)
                        batch_slot_start = slot_ord
                        for _, qid in batch_items:
                            slot_ord += 1
                            expected_slot_grid.append(
                                (
                                    c_idx,
                                    calias,
                                    ep_idx,
                                    ep_alias,
                                    l_idx,
                                    rep_idx,
                                    slot_ord,
                                    question_aliases[qid],
                                    cond.strategy,
                                )
                            )
                        if bkey not in bindings_by_key:
                            continue

                        bo = bindings_by_key[bkey]
                        if lane_preps["first_binding"] is None:
                            lane_preps["first_binding"] = bo
                        relp = str(bo["child_relpath"])
                        cbytes = child_bytes_by_rel[relp]
                        try:
                            text_child = cbytes.decode("utf-8")
                        except UnicodeDecodeError:
                            raise OperationsError(
                                f"child artifact {relp!r}: invalid UTF-8"
                            ) from None
                        child_res = _parse_result(text_child, raw_bytes_len=len(cbytes))
                        child_dict = child_res.to_dict()
                        if str(as_object(child_dict["run"])["run_id"]) != str(bo["child_run_id"]):
                            raise OperationsError(f"child_run_id mismatch in {relp}")

                        c_ds = as_object(child_dict["dataset"])
                        if c_ds["fingerprint"] != slice_ds.fingerprint or c_ds["question_ids"] != [
                            q.id for q in slice_ds.questions
                        ]:
                            raise OperationsError(
                                f"child dataset mismatch against plan slice in {relp}"
                            )
                        eff_cfg = as_object(as_object(child_dict["experiment"])["effective_config"])
                        c_prov = as_object(child_dict["provider"])
                        if (
                            c_prov.get("kind") != exp_prov_kind
                            or c_prov.get("model") != exp_prov_model
                        ):
                            raise OperationsError(
                                f"child provider identity disagrees with plan in {relp}"
                            )
                        for sec_cfg in (
                            "budget",
                            "embedding",
                            "generation",
                            "pricing",
                            "prompt",
                            "provider",
                            "rag",
                            "strategies",
                        ):
                            if canonical(eff_cfg.get(sec_cfg)) != canonical(
                                expected_cfg_dict.get(sec_cfg)
                            ):
                                raise OperationsError(
                                    f"child config section {sec_cfg!r} disagrees with plan"
                                )

                        observations = [as_object(o) for o in as_array(child_dict["observations"])]
                        if [str(o["strategy_id"]) for o in observations] != [cond.strategy] * len(
                            batch_items
                        ) or [str(o["question_id"]) for o in observations] != [
                            qid for _, qid in batch_items
                        ]:
                            raise OperationsError(
                                f"child observations disagree with plan schedule in {relp}"
                            )

                        p_status, p_ms, p_origin, c_toks, c_unk = _extract_prep_info(
                            cond.strategy, child_dict
                        )
                        if "prep_status" in bo and (
                            bo.get("prep_status") != p_status
                            or bo.get("prep_origin") != p_origin
                            or bo.get("prep_ms") != p_ms
                            or bo.get("corpus_embedding_tokens") != c_toks
                            or bool(bo.get("corpus_embedding_cost_unknown", False)) != c_unk
                        ):
                            raise OperationsError(
                                f"child binding preparation metadata disagrees with {relp}"
                            )
                        if cond.strategy in ("full_context", "cag"):
                            lane_preps["not_applicable"] += 1
                        else:
                            lane_preps["runs"] += 1
                            if p_status == "completed":
                                lane_preps["completed"] += 1
                                if p_ms is not None:
                                    lane_preps["samples"].append(p_ms)
                            elif p_status == "failed":
                                lane_preps["failed"] += 1
                            else:
                                lane_preps["interrupted"] += 1
                        if c_toks is not None:
                            lane_preps["corp_tokens_sum"] += c_toks
                            lane_preps["corp_tokens_seen"] = True
                        if c_unk:
                            lane_preps["corp_unknown_any"] = True

                        ev_tuples = _evaluate_child_observations(
                            cond=cond,
                            ep_step=ep_step,
                            slice_ds=slice_ds,
                            eval_ds=eval_ds,
                            sources=sources,
                            child_bytes=cbytes,
                            child_dict=child_dict,
                            matches_full_ds=matches_full_ds,
                        )
                        if cond.evaluator == "eval-v1" and eval_same_snapshot:
                            ev_rows_child = [
                                as_object(e) for e in as_array(child_dict["evaluation"])
                            ]
                            ann_map_s, pass_map_s = _eval_v1_maps(ep_step.snapshot_id)
                            for obs, ev_c, ev_tup in zip(
                                observations, ev_rows_child, ev_tuples, strict=True
                            ):
                                if obs["status"] == "completed":
                                    if str(ev_c["outcome"]) != ev_tup[2]:
                                        raise OperationsError(
                                            f"child eval outcome disagrees with eval-v1 in {relp}"
                                        )
                                else:
                                    raw_a = obs.get("answer")
                                    recomputed_c = eval_v1_score(
                                        str(obs["status"]),
                                        raw_a if isinstance(raw_a, str) else None,
                                        ann_map_s[str(obs["question_id"])],
                                        (),
                                        bool(obs.get("request_attempted", False)),
                                        passages=pass_map_s,
                                    )
                                    if str(ev_c["outcome"]) != str(recomputed_c["outcome"]):
                                        raise OperationsError(
                                            f"child evaluation outcome disagrees in {relp}"
                                        )

                        for child_slot_ord, (obs, ev_tup) in enumerate(
                            zip(observations, ev_tuples, strict=True), start=batch_slot_start + 1
                        ):
                            loaded_child_slots[(calias, ep_idx, l_idx, rep_idx, child_slot_ord)] = (
                                ev_tup,
                                _extract_slot_cache(obs, session_reset=False),
                                obs,
                            )

    if not set(bindings_by_key.keys()).issubset(valid_binding_keys):
        raise OperationsError("child_bundle_bindings contains keys absent from plan grid")
    if (
        validated["publication_state"] == "complete"
        and set(bindings_by_key.keys()) != valid_binding_keys
    ):
        raise OperationsError("complete study missing expected child_bundle_bindings")

    expected_lane_keys.sort()
    actual_lane_keys = [
        (str(ln["condition_alias"]), str(ln["epoch_alias"]), int(ln["lane_index"]))  # type: ignore[arg-type]
        for ln in lane_rows
    ]
    if actual_lane_keys != expected_lane_keys:
        raise OperationsError("study.lanes disagrees with expected plan condition/epoch/lane grid")

    actual_slot_grid = [
        (
            int(so["condition_idx"]),  # type: ignore[arg-type]
            str(so["condition_alias"]),
            int(so["epoch_idx"]),  # type: ignore[arg-type]
            str(so["epoch_alias"]),
            int(so["lane_index"]),  # type: ignore[arg-type]
            int(so["repetition_index"]),  # type: ignore[arg-type]
            int(so["slot_ordinal"]),  # type: ignore[arg-type]
            str(so["question_alias"]),
            str(so["strategy"]),
        )
        for so in slot_rows
    ]
    if actual_slot_grid != expected_slot_grid:
        raise OperationsError("study.slot_ledger disagrees with expected plan schedule grid")

    for lrow in lane_rows:
        lkey = (
            str(lrow["condition_alias"]),
            str(lrow["epoch_alias"]),
            int(lrow["lane_index"]),  # type: ignore[arg-type]
        )
        lp = expected_lane_preps[lkey]
        fb = lp["first_binding"]
        if fb is None:
            if (
                lrow["child_run_id"] is not None
                or lrow["child_relpath"] is not None
                or lrow["child_sha256"] is not None
            ):
                raise OperationsError("unexecuted lane unexpectedly references a child artifact")
        else:
            if (
                lrow["child_run_id"] != fb["child_run_id"]
                or lrow["child_relpath"] != fb["child_relpath"]
                or lrow["child_sha256"] != fb["child_sha256"]
            ):
                raise OperationsError("lane child binding reference disagrees with first child")
            if lp["strategy"] not in ("full_context", "cag"):
                exp_samples: list[float] = list(lp["samples"])
                exp_prep_ms = math.fsum(exp_samples) if exp_samples else None
                if lrow.get("preparation_runs") != lp["runs"]:
                    raise OperationsError("lane preparation_runs disagrees with child bindings")
                if (
                    lrow.get("preparations_completed") != lp["completed"]
                    or lrow.get("preparations_failed") != lp["failed"]
                    or lrow.get("preparations_interrupted") != lp["interrupted"]
                    or lrow.get("preparations_not_applicable") != lp["not_applicable"]
                ):
                    raise OperationsError("lane preparation counts disagree with child bindings")
                if canonical(lrow.get("preparation_ms_samples")) != canonical(exp_samples):
                    raise OperationsError(
                        "lane preparation_ms_samples disagree with child bindings"
                    )
                if lrow["prep_ms"] is None:
                    if exp_prep_ms is not None:
                        raise OperationsError("lane missing expected prep_ms from children")
                elif exp_prep_ms is None or not math.isclose(
                    float(lrow["prep_ms"]),  # type: ignore[arg-type]
                    exp_prep_ms,
                    rel_tol=1e-9,
                    abs_tol=1e-9,
                ):
                    raise OperationsError("lane prep_ms disagrees with sum of child preparations")
                if lp["corp_tokens_seen"]:
                    if lrow.get("corpus_embedding_tokens") != lp["corp_tokens_sum"]:
                        raise OperationsError(
                            "lane corpus_embedding_tokens disagrees with child bindings"
                        )
                elif lrow.get("corpus_embedding_tokens") is not None:
                    raise OperationsError("unexpected lane corpus_embedding_tokens")
                if bool(lrow.get("corpus_embedding_cost_unknown", False)) != bool(
                    lp["corp_unknown_any"]
                ):
                    raise OperationsError(
                        "lane corpus_embedding_cost_unknown disagrees with child bindings"
                    )

    for so in slot_rows:
        skey = (
            str(so["condition_alias"]),
            int(so["epoch_idx"]),  # type: ignore[arg-type]
            int(so["lane_index"]),  # type: ignore[arg-type]
            int(so["repetition_index"]),  # type: ignore[arg-type]
            int(so["slot_ordinal"]),  # type: ignore[arg-type]
        )
        expected = loaded_child_slots.get(skey)
        slot_atts = attempts_by_slot.get(skey, [])
        if expected is None:
            raw_att_cnt = so["attempt_count"]
            if so["logical_status"] in ("completed", "incompatible") or (
                type(raw_att_cnt) is int and raw_att_cnt > 0
            ):
                raise OperationsError("completed/attempted slot missing child bundle verification")
            continue

        (e_status, e_ok, e_outcome), e_cache, obs = expected
        if (
            so["evaluation_status"] != e_status
            or so["quality_success"] != e_ok
            or so["evaluation_outcome"] != e_outcome
        ):
            raise OperationsError("slot evaluation disagrees with recomputed source evaluation")
        if e_cache is not None:
            rec_cache = so.get("cache")
            if not isinstance(rec_cache, Mapping):
                raise OperationsError("missing expected SlotRecord.cache evidence")
            for ck in ("policy", "source", "prefix_sha256", "attempt", "activity", "usage"):
                if canonical(rec_cache.get(ck)) != canonical(e_cache.get(ck)):
                    raise OperationsError(f"slot cache.{ck} disagrees with child result.json")
        if str(so["strategy"]) == "dense_rag":
            emb_o = obs.get("embedding")
            exp_qt: int | None = None
            exp_qu = False
            if isinstance(emb_o, Mapping):
                toks_o = emb_o.get("tokens")
                if isinstance(toks_o, Mapping):
                    raw_qv = toks_o.get("value")
                    if toks_o.get("completeness") == "complete" and type(raw_qv) is int:
                        exp_qt = raw_qv
                    elif emb_o.get("attempted") is True and obs.get("status") == "completed":
                        exp_qu = True
            if (
                so.get("query_embedding_tokens") != exp_qt
                or bool(so.get("query_embedding_cost_unknown", False)) != exp_qu
            ):
                raise OperationsError("slot query embedding metadata disagrees with child")

        invoked_atts = [a for a in slot_atts if a.get("provider_invoked", True) is True]
        obs_status = str(obs["status"])
        tokens_o = as_object(obs["tokens"])
        prompt_m = as_object(tokens_o["prompt"])
        comp_m = as_object(tokens_o["completion"])
        has_reported_usage = (
            prompt_m.get("origin") == "provider_reported"
            and comp_m.get("origin") == "provider_reported"
        )
        if obs_status == "completed":
            if (
                so["logical_status"] != "completed"
                or not invoked_atts
                or invoked_atts[-1]["status"] != "completed"
            ):
                raise OperationsError(
                    "completed child observation disagrees with slot/terminal attempt status"
                )
            term = invoked_atts[-1]
            expected_usage: Json = (
                {"input_tokens": prompt_m["value"], "output_tokens": comp_m["value"]}
                if has_reported_usage
                else None
            )
            if canonical(term["usage"]) != canonical(expected_usage):
                raise OperationsError("terminal attempt usage disagrees with child result.json")
            if (
                e_cache is not None
                and e_cache.get("policy") == "explicit_prefix"
                and has_reported_usage
            ):
                obs_cu = as_object(e_cache["usage"])
                exp_cu = {k: v for k, v in obs_cu.items() if v is not None}
                if canonical(term["cache_usage"]) != canonical(exp_cu or None):
                    raise OperationsError(
                        "terminal attempt cache_usage disagrees with child result.json"
                    )
            timings_o = as_object(obs["timings"])
            gen_m = timings_o.get("generation_ms")
            if isinstance(gen_m, Mapping) and gen_m.get("origin") == "measured":
                raw_gen_val = gen_m.get("value")
                att_ms = max(0, int(term["finish_ns"]) - int(term["start_ns"])) / 1_000_000  # type: ignore[arg-type]
                if (
                    isinstance(raw_gen_val, bool)
                    or not isinstance(raw_gen_val, (int, float))
                    or not math.isclose(
                        float(raw_gen_val),
                        att_ms,
                        rel_tol=1e-9,
                        abs_tol=1e-9,
                    )
                ):
                    raise OperationsError(
                        "terminal attempt generation_ms disagrees with child result.json"
                    )
        elif obs_status == "incompatible":
            if so["logical_status"] != "incompatible" or invoked_atts:
                raise OperationsError("incompatible child observation disagrees with slot/attempts")
        elif obs_status == "failed" and so["logical_status"] == "failed" and invoked_atts:
            term = invoked_atts[-1]
            if has_reported_usage:
                expected_fail_u = {
                    "input_tokens": prompt_m["value"],
                    "output_tokens": comp_m["value"],
                }
                if canonical(term["usage"]) != canonical(expected_fail_u):
                    raise OperationsError(
                        "failed terminal attempt usage disagrees with child result.json"
                    )
            elif term["attempt_origin"] != "local_pre_send" and so["logical_reason"] in (
                "provider_failure",
                "ambiguous_timeout",
                "fatal_abort",
                "retry_exhausted",
            ):
                if term["usage"] is not None:
                    raise OperationsError(
                        "unreported failed terminal attempt disagrees with child result.json"
                    )

    for ao in attempt_rows:
        calias = str(ao["condition_alias"])
        ep_idx = int(ao["epoch_idx"])  # type: ignore[arg-type]
        cond_c, exp_prov_kind, exp_max_out, exp_authorize_injected = cond_epoch_cfg[
            (calias, ep_idx)
        ]
        att_ord = int(ao["attempt_ordinal"])  # type: ignore[arg-type]
        if att_ord > cond_c.retry.max_attempts_per_slot:
            raise OperationsError("attempt_ordinal exceeds condition retry max_attempts_per_slot")
        if ao["requested_max_output_tokens"] != exp_max_out:
            raise OperationsError(
                "attempt requested_max_output_tokens disagrees with condition effective_config"
            )
        origin = str(ao["attempt_origin"])
        t_entered = bool(ao["transport_entered"])
        p_invoked = ao.get("provider_invoked", True) is True
        if exp_prov_kind == "offline":
            if origin == "endpoint" or t_entered:
                raise OperationsError("offline condition cannot record endpoint/transport attempt")
            if p_invoked:
                allowed_origins: tuple[str, ...] = (
                    ("offline_fixture", "simulated_transport")
                    if exp_authorize_injected
                    else ("offline_fixture",)
                )
                if origin not in allowed_origins:
                    raise OperationsError(
                        f"offline condition attempt_origin {origin!r} disallowed for authorization"
                    )
        else:
            if origin == "offline_fixture":
                raise OperationsError("openai_compatible condition cannot record offline_fixture")
            if p_invoked and not exp_authorize_injected:
                if origin not in ("endpoint", "local_pre_send"):
                    raise OperationsError(
                        f"unauthorized injected attempt_origin {origin!r} on openai_compatible"
                    )

        rdecision = str(ao["retry_decision"])
        if cond_c.retry.policy == RETRY_POLICY_NONE:
            if rdecision in (
                "retry_scheduled",
                "declined_exhausted",
                "declined_exceeds_cap",
                "declined_exceeds_deadline",
            ):
                raise OperationsError("attempt retry_decision contradicts retry policy 'none'")
        elif (
            p_invoked
            and ao["status"] == "failed"
            and ao["failure_category"] in RETRYABLE_CATEGORIES
        ):
            base_d = cond_c.retry.base_delay_ms * _NS_PER_MILLISECOND
            max_d = cond_c.retry.max_delay_ms * _NS_PER_MILLISECOND
            policy_backoff = min(max_d, base_d * (1 << max(0, att_ord - 1)))
            ra_raw = ao["retry_after_ns"]
            eff_delay = max(policy_backoff, 0 if ra_raw is None else int(ra_raw))  # type: ignore[arg-type]
            if rdecision == "retry_scheduled":
                if (
                    att_ord >= cond_c.retry.max_attempts_per_slot
                    or eff_delay > max_d
                    or ao["planned_backoff_ns"] != eff_delay
                ):
                    raise OperationsError("attempt retry_scheduled backoff/ceiling violates plan")
            elif rdecision == "declined_exhausted":
                if att_ord != cond_c.retry.max_attempts_per_slot:
                    raise OperationsError(
                        "declined_exhausted occurred before max_attempts_per_slot"
                    )
            elif rdecision == "declined_exceeds_cap":
                if att_ord >= cond_c.retry.max_attempts_per_slot or eff_delay <= max_d:
                    raise OperationsError("declined_exceeds_cap contradicts condition cap/ordinal")
            elif rdecision == "declined_exceeds_deadline":
                if att_ord >= cond_c.retry.max_attempts_per_slot or eff_delay > max_d:
                    raise OperationsError("declined_exceeds_deadline contradicts condition policy")

    for cond, cond_obj in zip(parsed.conditions, cond_objs, strict=True):
        calias = cond_aliases[cond.condition_id]
        cfg = build_epoch_experiment_config(cond, snap_by_id[cond.epochs[0].snapshot_id])
        c_slots = [s for s in slot_rows if s["condition_alias"] == calias]
        c_lanes = [ln for ln in lane_rows if ln["condition_alias"] == calias]
        c_atts = [a for a in attempt_rows if a["condition_alias"] == calias]
        recomputed = recompute_condition_summary_from_ledgers(
            condition_alias=calias,
            strategy=cond.strategy,
            evaluator=cond.evaluator,
            lanes_rows=c_lanes,
            slot_rows=c_slots,
            attempt_rows=c_atts,
            pricing=sources.pricing,
            provider_identity=(cfg.provider_identity.kind, cfg.provider_identity.model),
            embedding_identity=(
                (cfg.embedding_identity.kind, cfg.embedding_identity.model)
                if cond.strategy == "dense_rag"
                else None
            ),
        )
        for sec in (
            "counts",
            "timing",
            "concurrency",
            "preparation",
            "distributions",
            "economics",
            "cache",
        ):
            if canonical(cond_obj[sec]) != canonical(recomputed[sec]):
                raise OperationsError(f"source verification mismatch on condition {calias!r}.{sec}")

    return OperationalStudy._from_payload(
        validated,
        source_binding_tier="verified_original_sources",
        child_snapshots=child_bytes_by_rel,
    )


def render_operational_study_markdown(study: OperationalStudy) -> str:
    """Render a deterministic context-escaped Markdown summary of an OperationalStudy."""
    if not isinstance(study, OperationalStudy):
        raise OperationsError("expected OperationalStudy instance")
    data = study.to_dict()
    env = as_object(data["environment"])
    totals = as_object(data["study_totals"])
    diffs = [as_object(d) for d in as_array(data["epoch_diffs"])]
    conditions = [as_object(c) for c in as_array(data["conditions"])]
    limitations = [str(x) for x in as_array(data["limitations"])]

    lines: list[str] = [
        f"# Contextra Operational Study (`{escape_markdown_cell(str(data['study_id']))}`)",
        "",
        f"- **Schema**: `{escape_markdown_cell(str(data['schema']))}`",
        f"- **Workload model**: `{escape_markdown_cell(str(data['workload_model']))}`",
        f"- **Publication state**: `{escape_markdown_cell(str(data['publication_state']))}`",
        f"- **Verification tier**: `{escape_markdown_cell(study.source_binding_tier)}`",
        f"- **Plan semantic digest**: `{escape_markdown_cell(str(data['plan_semantic_digest']))}`",
        f"- **Study content SHA-256**: `{escape_markdown_cell(str(data['content_sha256']))}`",
        f"- **Clock**: `{escape_markdown_cell(str(env['clock_kind']))}`",
        (
            f"- **Totals**: scheduled={totals['scheduled_slots']}, "
            f"completed={totals['completed_slots']}, failed={totals['failed_slots']}, "
            f"attempts={totals['total_physical_attempts']}, stop_reason={totals['stop_reason']}"
        ),
        "",
        "## Snapshot Epoch Diffs",
        "",
    ]
    if not diffs:
        lines.append("No multi-epoch transitions recorded.")
    else:
        lines.extend(
            [
                "| Condition | Transition | Added | Removed | Changed "
                "| Unchanged | Content Changed | Annotations Only |",
                "|---|---|---:|---:|---:|---:|---|---|",
            ]
        )
        for d in diffs:
            from_ep = escape_markdown_cell(str(d["from_epoch_alias"]))
            to_ep = escape_markdown_cell(str(d["to_epoch_alias"]))
            lines.append(
                f"| {escape_markdown_cell(str(d['condition_alias']))} "
                f"| {from_ep} -> {to_ep} "
                f"| {d['added_doc_count']} | {d['removed_doc_count']} "
                f"| {d['changed_content_doc_count']} | {d['unchanged_doc_count']} "
                f"| {d['corpus_content_changed']} | {d['annotations_only_changed']} |"
            )

    lines.extend(
        [
            "",
            "## Conditions Summary",
            "",
            "| Condition | Phase | Strategy | Lanes (C) | Completed/Sched | Attempts "
            "| Makespan (s) | Throughput (/s) | Goodput (/s) "
            "| p95 Service (ms) | Total Cost | CPS |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for c in conditions:
        cnt = as_object(c["counts"])
        tim = as_object(c["timing"])
        dist = as_object(as_object(c["distributions"])["logical_service_ms"])
        econ = as_object(c["economics"])
        cps = as_object(econ["cost_per_success"])
        tp = tim["completion_throughput_per_s"]
        gp = tim["goodput_per_s"]
        p95 = dist["p95"]
        lines.append(
            f"| {escape_markdown_cell(str(c['condition_alias']))} "
            f"| {escape_markdown_cell(str(c['phase']))} "
            f"| {escape_markdown_cell(str(c['strategy']))} "
            f"| {c['lanes']} ({c['max_active_lanes']}) "
            f"| {cnt['completed_slots']}/{cnt['scheduled_slots']} "
            f"| {cnt['total_physical_attempts']} "
            f"| {tim['phase_makespan_s']:.6f} "
            f"| {f'{tp:.3f}' if isinstance(tp, (int, float)) else 'unavailable'} "
            f"| {f'{gp:.3f}' if isinstance(gp, (int, float)) else 'unavailable'} "
            f"| {f'{p95:.3f}' if isinstance(p95, (int, float)) else 'unavailable'} "
            f"| {escape_markdown_cell(str(econ.get('complete_total') or econ['state']))} "
            f"| {escape_markdown_cell(str(cps.get('value') or cps['state']))} |"
        )

    lines.extend(["", "## Limitations & Methodological Scope", ""])
    for lim in limitations:
        lines.append(f"- {escape_markdown_cell(lim)}")
    return "\n".join(lines) + "\n"
