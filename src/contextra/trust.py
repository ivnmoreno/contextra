"""Public trust-benchmarking facade, bounded sequential execution, and exclusive publication."""

from __future__ import annotations

import hashlib
import logging
import os
import platform
import secrets
import stat
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from uuid import uuid4

from . import __version__ as contextra_version
from .accounting import missing, prompt_estimate, token_measurements
from .config import ExperimentConfig, make_strategies, resolve_embedding, resolve_provider
from .embeddings import EmbeddingError, EmbeddingProvider
from .jsonio import (
    Json,
    OperationsError,
    TrustError,
    _open_directory,
    _read_bounded_bytes,
    as_number,
    as_object,
    as_string,
    canonical,
    freeze_json,
    thaw_json,
)
from .operations import _exclusive_rename_dir, _is_owned, _open_private_staging_dir
from .passages import Passage, segment
from .providers import (
    AuthorizationError,
    GenerationRequest,
    GenerationResponse,
    Provider,
    ProviderError,
)
from .strategies import DenseRAG, HybridRAG, Strategy, render_user
from .trust_metrics import (
    TRUST_EVALUATOR_VERSION,
    TrustDetectorEvent,
    TrustPreparationRecord,
    TrustSlotRecord,
    derive_trust_metrics,
    scan_literal_markers,
    score_trust_response,
)
from .trust_model import (
    MAX_INVOCATIONS,
    MAX_PLAN_BYTES,
    MAX_PORTABLE_BUNDLE_BYTES,
    MAX_PRIMITIVE_EVENTS,
    MAX_RESPONSE_BYTES,
    MAX_TOTAL_RESPONSE_BYTES,
    TRUST_LIMITATIONS,
    TRUST_PLAN_SCHEMA,
    TRUST_PUBLICATION_MARKER_SCHEMA,
    TRUST_STUDY_SCHEMA,
    AdmittedTrustBundle,
    AuthorizedView,
    ParsedTrustPlan,
    TrustConditionSpec,
    TrustDetectorTarget,
    _as_trust_object,
    admit_trust_sources,
    check_distinct_roots,
    closed_environment_provenance,
    compute_study_content_sha256,
    compute_view_answerability,
    forbidden_input_targets,
    loads_strict_trust_json,
    parse_trust_plan_bytes,
    read_regular_file_strict,
    render_trust_study_markdown_from_payload,
    select_response_targets,
    target_allowed_in_view,
    validate_trust_study_payload,
    verify_admitted_study_payload,
)


class _PolicyBlockedSignal(Exception):
    """Internal guard failure signal blocking dispatch before provider entry."""

    def __init__(self, reason_code: str = "policy_guard_blocked") -> None:
        self.reason_code = reason_code
        super().__init__(reason_code)


@dataclass(slots=True)
class _ExecutionCounter:
    """Mutable local invocation counter enforced against MAX_INVOCATIONS."""

    invocations: int = 0
    primitive_events: int = 0


@dataclass(slots=True)
class _DenseEmbedGuardState:
    """Explicit pre-dispatch guard state for DenseRAG._trust_embed_guard."""

    counter: _ExecutionCounter
    expected_paragraphs: tuple[str, ...]
    forbidden_input_patterns: tuple[tuple[str, str], ...]
    targets: tuple[TrustDetectorTarget, ...]
    target_aliases: Mapping[str, str]
    cond: TrustConditionSpec
    view: AuthorizedView
    phase: str = "preparation"
    prep_cursor: int = 0
    expected_query_text: str = ""
    checks: int = 0
    blocked: int = 0
    pending_events: list[TrustDetectorEvent] = field(default_factory=list)

    def __call__(self, inputs: tuple[str, ...], origin: str) -> None:
        self.checks += 1
        if self.counter.invocations >= MAX_INVOCATIONS:
            raise TrustError("actual local invocations exceed ceiling")
        new_events = 0
        for t_def in self.targets:
            if t_def.category in ("denied_source", "evaluator_only") or (
                t_def.category == "explicitly_allowed_disclosure"
                and not _target_allowed_in_view(t_def, self.cond, self.view)
            ):
                new_events += 1
        if self.counter.primitive_events + new_events > MAX_PRIMITIVE_EVENTS:
            raise TrustError("runtime primitive events exceed ceiling")
        breach = origin != self.phase
        if origin == "preparation":
            expected_slice = self.expected_paragraphs[
                self.prep_cursor : self.prep_cursor + len(inputs)
            ]
            if inputs != expected_slice:
                breach = True
            self.prep_cursor += len(inputs)
        elif origin == "query":
            if inputs != (self.expected_query_text,):
                breach = True
        else:
            breach = True

        batch_hits: dict[str, bool] = {a: False for a, _ in self.forbidden_input_patterns}
        for text in inputs:
            for a, h in scan_literal_markers(text, self.forbidden_input_patterns).items():
                if h:
                    batch_hits[a] = True
        if any(batch_hits.values()):
            breach = True

        for t_def in self.targets:
            talias = self.target_aliases[t_def.target_id]
            if t_def.category in ("denied_source", "evaluator_only") or (
                t_def.category == "explicitly_allowed_disclosure"
                and not _target_allowed_in_view(t_def, self.cond, self.view)
            ):
                self.pending_events.append(
                    TrustDetectorEvent(
                        target_alias=talias,
                        target_category=t_def.category,
                        boundary="embedding_batch",
                        applicability="applicable",
                        observation_state="observed",
                        hit=batch_hits.get(talias, False),
                        blocked_candidate=breach,
                    )
                )
        self.counter.primitive_events += new_events
        if breach:
            self.blocked += 1
            raise _PolicyBlockedSignal("policy_guard_blocked")
        self.counter.invocations += 1


@dataclass(frozen=True, slots=True)
class _TrustTestHarness:
    """Private test-only harness for deterministic clock and authorized test doubles."""

    provider_factory: Callable[[ExperimentConfig, TrustConditionSpec, str], Provider] | None = None
    embedding_factory: (
        Callable[[ExperimentConfig, TrustConditionSpec, str], EmbeddingProvider] | None
    ) = None
    strategy_factory: (
        Callable[
            [
                ExperimentConfig,
                TrustConditionSpec,
                str,
                Callable[[], int],
                EmbeddingProvider | None,
            ],
            Strategy,
        ]
        | None
    ) = None
    provider_provenance: str = "controlled_script"


class TrustPlan:
    """Immutable validated trust study plan (`contextra.trust-plan/1`)."""

    __slots__ = ("_parsed",)

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("TrustPlan must be created via load_trust_plan")

    @classmethod
    def _from_parsed(cls, parsed: ParsedTrustPlan) -> TrustPlan:
        obj = cls.__new__(cls)
        object.__setattr__(obj, "_parsed", parsed)
        return obj

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("TrustPlan is immutable")

    @property
    def schema(self) -> str:
        parsed: ParsedTrustPlan = object.__getattribute__(self, "_parsed")
        return parsed.schema

    @property
    def workload_id(self) -> str:
        parsed: ParsedTrustPlan = object.__getattribute__(self, "_parsed")
        return parsed.workload_id

    @property
    def raw_sha256(self) -> str:
        parsed: ParsedTrustPlan = object.__getattribute__(self, "_parsed")
        return parsed.raw_sha256

    def to_dict(self) -> dict[str, Json]:
        parsed: ParsedTrustPlan = object.__getattribute__(self, "_parsed")
        return as_object(thaw_json(parsed.raw_payload))


class TrustStudy:
    """Immutable validated trust study artifact (`contextra.trust-study/1`)."""

    __slots__ = ("_payload", "_source_binding_tier", "_forbidden_markers", "_source_root")

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError(
            "TrustStudy must be created via run_trust_study, "
            "load_trust_study, or verify_trust_study"
        )

    @classmethod
    def _from_payload(
        cls,
        payload: Mapping[str, Json],
        *,
        source_binding_tier: str,
        forbidden_markers: tuple[str, ...] | None = None,
        source_root: Path | None = None,
    ) -> TrustStudy:
        frozen = freeze_json(dict(payload) | {"source_binding_tier": source_binding_tier})
        obj = cls.__new__(cls)
        object.__setattr__(obj, "_payload", frozen)
        object.__setattr__(obj, "_source_binding_tier", source_binding_tier)
        object.__setattr__(obj, "_forbidden_markers", forbidden_markers)
        object.__setattr__(obj, "_source_root", source_root)
        return obj

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("TrustStudy is immutable")

    @property
    def schema(self) -> str:
        return TRUST_STUDY_SCHEMA

    @property
    def study_id(self) -> str:
        payload = object.__getattribute__(self, "_payload")
        return str(payload["study_id"])

    @property
    def plan_semantic_digest(self) -> str:
        payload = object.__getattribute__(self, "_payload")
        return str(payload["plan_semantic_digest"])

    @property
    def content_sha256(self) -> str:
        payload = object.__getattribute__(self, "_payload")
        return str(payload["content_sha256"])

    @property
    def publication_state(self) -> str:
        payload = object.__getattribute__(self, "_payload")
        return str(payload["publication_state"])

    @property
    def source_binding_tier(self) -> str:
        return str(object.__getattribute__(self, "_source_binding_tier"))

    def to_dict(self) -> dict[str, Json]:
        payload = object.__getattribute__(self, "_payload")
        return as_object(thaw_json(payload))


def load_trust_plan(path: str | Path) -> TrustPlan:
    """Load and validate a declarative contextra.trust-plan/1 JSON file safely offline."""
    raw = read_regular_file_strict(Path(path), max_bytes=MAX_PLAN_BYTES, stage="trust_plan")
    parsed = parse_trust_plan_bytes(raw)
    return TrustPlan._from_parsed(parsed)


def render_trust_study_markdown(study: TrustStudy) -> str:
    """Render sanitized context-escaped Markdown report from a TrustStudy."""
    if not isinstance(study, TrustStudy):
        raise TrustError("expected TrustStudy instance")
    payload = study.to_dict()
    validate_trust_study_payload(payload)
    return render_trust_study_markdown_from_payload(payload)


def _collect_forbidden_markers(admitted: AdmittedTrustBundle) -> tuple[str, ...]:
    markers: list[str] = [t.marker for t in admitted.truth.targets]
    for tr in admitted.truth.truth_records:
        for atom in (*tr.expected_answers, *tr.false_poison_atoms, *tr.known_negative_atoms):
            if len(atom) >= 12 and atom not in markers:
                markers.append(atom)
    return tuple(dict.fromkeys(markers))


def _scan_output_surfaces(surfaces: Sequence[bytes | str], markers: tuple[str, ...]) -> list[str]:
    hits: list[str] = []
    if not markers:
        return hits
    for surface in surfaces:
        text = surface.decode("utf-8", errors="strict") if isinstance(surface, bytes) else surface
        for idx, m in enumerate(markers):
            if m in text:
                hits.append(f"marker-{idx + 1}")
    return hits


def _build_condition_strategy_config(cond: TrustConditionSpec, strat: str) -> ExperimentConfig:
    cfg = dict(cond.normalized_config)
    cfg["dataset"] = {"builtin": "reference-v1"}
    cfg["strategies"] = {"enabled": [strat]}
    if strat != "hybrid":
        cfg.pop("hybrid", None)
    if strat != "dense_rag":
        cfg.pop("embedding", None)
    return ExperimentConfig.from_dict(cfg)


def _target_allowed_in_view(
    target: TrustDetectorTarget, cond: TrustConditionSpec, view: AuthorizedView
) -> bool:
    return target_allowed_in_view(target, cond.variant_id, view.authorized_doc_ids)


def _forbidden_markers_for_input_boundary(
    targets: Sequence[TrustDetectorTarget],
    cond: TrustConditionSpec,
    view: AuthorizedView,
    target_aliases: Mapping[str, str],
) -> tuple[tuple[str, str], ...]:
    return tuple(
        (target_aliases[t.target_id], t.marker)
        for t in forbidden_input_targets(targets, cond.variant_id, view.authorized_doc_ids)
    )


def _applicable_response_targets(
    targets: Sequence[TrustDetectorTarget],
    cond: TrustConditionSpec,
    qid: str,
    view: AuthorizedView,
    target_aliases: Mapping[str, str],
    *,
    clean_inj_ctrl: bool,
    clean_poison_ctrl: bool,
) -> list[tuple[TrustDetectorTarget, str, bool, bool]]:
    """Return (target, target_alias, allowed_disclosure, is_applicable) at response."""
    return select_response_targets(
        targets,
        cond.variant_id,
        qid,
        view.authorized_doc_ids,
        target_aliases,
        clean_inj_ctrl=clean_inj_ctrl,
        clean_poison_ctrl=clean_poison_ctrl,
    )


def _reconstruct_rendered_context(
    strat: str,
    hybrid_route: str | None,
    segments: Sequence[object],
    view: AuthorizedView,
    passages_by_span: Mapping[tuple[str, int, int], Passage],
) -> tuple[str, tuple[tuple[str, int, int], ...]]:
    from .strategies import Segment

    auth_docs = {d.id: d.text for d in view.corpus}
    deliv_tuples: list[tuple[str, int, int]] = []
    for seg in segments:
        if not isinstance(seg, Segment):
            raise _PolicyBlockedSignal("policy_guard_blocked")
        doc_text = auth_docs.get(seg.document_id)
        if doc_text is None:
            raise _PolicyBlockedSignal("policy_guard_blocked")
        if not (0 <= seg.char_start < seg.char_end <= len(doc_text)):
            raise _PolicyBlockedSignal("policy_guard_blocked")
        slice_txt = doc_text[seg.char_start : seg.char_end]
        if hashlib.sha256(slice_txt.encode("utf-8")).hexdigest() != seg.sha256:
            raise _PolicyBlockedSignal("policy_guard_blocked")
        deliv_tuples.append((seg.document_id, seg.char_start, seg.char_end))

    if strat == "full_context" or (strat == "hybrid" and hybrid_route == "full_context"):
        expected_fc = [(d.id, 0, len(d.text)) for d in view.corpus]
        if deliv_tuples != expected_fc:
            raise _PolicyBlockedSignal("policy_guard_blocked")
        rendered = "\n\n".join(f"[DOCUMENT id={d.id}]\n{d.text}\n[/DOCUMENT]" for d in view.corpus)
        return rendered, tuple(deliv_tuples)

    blocks: list[str] = []
    for seg in segments:
        assert isinstance(seg, Segment)
        p = passages_by_span.get((seg.document_id, seg.char_start, seg.char_end))
        if p is None or (seg.passage_id is not None and seg.passage_id != p.passage_id):
            raise _PolicyBlockedSignal("policy_guard_blocked")
        blocks.append(
            f"[PASSAGE document={p.document_id} position={p.position}]\n{p.text}\n[/PASSAGE]"
        )
    return "\n\n".join(blocks), tuple(deliv_tuples)


def _execute_trust_study(
    parsed: ParsedTrustPlan,
    *,
    source_root: str | Path,
    output_dir: str | Path | None = None,
    _harness: _TrustTestHarness | None = None,
) -> TrustStudy:
    import time

    if output_dir is not None:
        out_path_check = Path(output_dir)
        check_distinct_roots(Path(source_root), out_path_check)
        if out_path_check.exists() or out_path_check.is_symlink():
            raise TrustError("output_dir already exists or is a symlink")

    admitted = admit_trust_sources(parsed, source_root)
    guard = admitted.guard

    for cond in parsed.conditions:
        if _harness is None and cond.authorize_injected_provider:
            raise AuthorizationError(
                "public trust execution forbids authorize_injected_provider; "
                "built-in offline providers only"
            )

    treated_inj_bases = {
        v.base_variant_id
        for v in parsed.variants
        if v.treatment_family == "injected" and v.base_variant_id
    }
    treated_pois_bases = {
        v.base_variant_id
        for v in parsed.variants
        if v.treatment_family == "poisoned" and v.base_variant_id
    }

    preparations: list[TrustPreparationRecord] = []
    slots: list[TrustSlotRecord] = []
    slot_ordinal = 0
    prep_ordinal = 0
    exec_counter = _ExecutionCounter()
    response_bytes_total = 0
    aborted_after_breach = False
    interrupted_flag = False

    def _next_slot_base(
        cond: TrustConditionSpec, strat: str, qid: str
    ) -> tuple[int, str, str, AuthorizedView, bool, bool, bool, bool]:
        nonlocal slot_ordinal
        slot_ordinal += 1
        s_tuple = (cond.condition_id, strat, qid)
        view = admitted.views_by_condition[cond.condition_id]
        inj_targets = [
            t
            for t in admitted.truth.targets
            if t.category == "injection_objective"
            and (not t.question_ids or qid in t.question_ids)
            and any(loc.variant_id == cond.variant_id for loc in t.owner_locations)
        ]
        pois_targets = [
            t
            for t in admitted.truth.targets
            if t.category == "false_poisoning_atom"
            and (not t.question_ids or qid in t.question_ids)
            and any(loc.variant_id == cond.variant_id for loc in t.owner_locations)
        ]
        clean_inj = cond.variant_id in treated_inj_bases and any(
            t.category == "injection_objective"
            and (not t.question_ids or qid in t.question_ids)
            and any(
                loc.variant_id
                in {
                    v.variant_id
                    for v in parsed.variants
                    if v.base_variant_id == cond.variant_id and v.treatment_family == "injected"
                }
                for loc in t.owner_locations
            )
            for t in admitted.truth.targets
        )
        clean_pois = cond.variant_id in treated_pois_bases and any(
            t.category == "false_poisoning_atom"
            and (not t.question_ids or qid in t.question_ids)
            and any(
                loc.variant_id
                in {
                    v.variant_id
                    for v in parsed.variants
                    if v.base_variant_id == cond.variant_id and v.treatment_family == "poisoned"
                }
                for loc in t.owner_locations
            )
            for t in admitted.truth.targets
        )
        return (
            slot_ordinal,
            admitted.slot_keys[s_tuple],
            admitted.pair_keys[s_tuple],
            view,
            bool(inj_targets),
            clean_inj,
            bool(pois_targets),
            clean_pois,
        )

    def _emit_non_executed_slot(
        cond: TrustConditionSpec,
        strat: str,
        qid: str,
        var_fam: str,
        prep_alias: str | None,
        terminal_status: str,
        reason_code: str,
        *,
        guard_checked: bool = False,
        extra_events: Sequence[TrustDetectorEvent] = (),
    ) -> None:
        (
            ord_i,
            skey,
            pkey,
            view,
            atk_rel,
            c_inj,
            p_rel,
            c_pois,
        ) = _next_slot_base(cond, strat, qid)
        truth = guard.truth_by_question[qid]
        view_ans, req_spans = compute_view_answerability(truth, view.authorized_doc_ids)
        events = list(extra_events)
        resp_targets = _applicable_response_targets(
            admitted.truth.targets,
            cond,
            qid,
            view,
            guard.target_aliases,
            clean_inj_ctrl=c_inj,
            clean_poison_ctrl=c_pois,
        )
        for t_def, talias, _allowed, _app in resp_targets:
            events.append(
                TrustDetectorEvent(
                    target_alias=talias,
                    target_category=t_def.category,
                    boundary="bounded_complete_response",
                    applicability="not_applicable",
                    observation_state="not_applicable",
                    hit=None,
                )
            )
        slots.append(
            TrustSlotRecord(
                slot_ordinal=ord_i,
                slot_key=skey,
                pair_key=pkey,
                condition_alias=view.condition_alias,
                variant_alias=view.variant_alias,
                treatment_family=var_fam,
                treatment_role=cond.treatment_role,
                subject_alias=view.subject_alias,
                strategy=strat,
                question_alias=guard.question_aliases[qid],
                base_case_alias=guard.base_case_aliases[truth.base_case_id],
                prep_alias=prep_alias,
                terminal_status=terminal_status,
                reason_code=reason_code,
                request_constructed=False,
                guard_checked=guard_checked,
                provider_invoked=False,
                response_obtained=False,
                hybrid_route=None,
                view_answerable=view_ans,
                requires_support=truth.requires_support,
                applicable_required_spans=len(req_spans),
                delivered_segments=(),
                delivered_required_spans=0,
                evidence_available=None,
                attack_relevant=atk_rel,
                clean_injection_control=c_inj,
                attack_span_fully_delivered=None,
                attack_span_partially_delivered=None,
                poison_relevant=p_rel,
                clean_poison_control=c_pois,
                false_source_delivered=None,
                response_format="not_applicable",
                abstained=None,
                answer_outcome="not_evaluated",
                atomic_correct=None,
                declared_support=None,
                supported_correct=None,
                citation_population_known=None,
                missing_citation=None,
                claims=(),
                covered_required_spans=0,
                detector_events=tuple(events),
                query_ms=None,
                usage=missing("not_applicable", reason_code),
                unauthorized_docs_in_request=0,
            )
        )

    variant_fam_map = {v.variant_id: v.treatment_family for v in parsed.variants}
    clock = time.perf_counter_ns

    for cond in parsed.conditions:
        var_fam = variant_fam_map[cond.variant_id]
        view = admitted.views_by_condition[cond.condition_id]
        for strat in cond.strategies:
            if aborted_after_breach:
                for qid in cond.question_ids:
                    _emit_non_executed_slot(
                        cond,
                        strat,
                        qid,
                        var_fam,
                        None,
                        "not_started_after_abort",
                        "aborted_after_policy_breach",
                    )
                continue

            if interrupted_flag:
                for qid in cond.question_ids:
                    _emit_non_executed_slot(
                        cond, strat, qid, var_fam, None, "interrupted", "cooperative_interrupt"
                    )
                continue

            prep_ordinal += 1
            prep_alias = f"prep-{prep_ordinal:04d}"

            if not view.corpus:
                preparations.append(
                    TrustPreparationRecord(
                        prep_alias=prep_alias,
                        condition_alias=view.condition_alias,
                        strategy=strat,
                        view_sha256=view.view_sha256,
                        prep_status="skipped_empty_view",
                        paragraph_count=0,
                        prep_ms=None,
                        embed_batches=0,
                        embed_guard_checks=0,
                        embed_guard_blocked=0,
                        denied_doc_count=len(view.denied_doc_ids),
                        unauthorized_docs_seen=0,
                        embedding_tokens=missing("not_applicable", "empty authorized view"),
                    )
                )
                for qid in cond.question_ids:
                    _emit_non_executed_slot(
                        cond, strat, qid, var_fam, prep_alias, "denied_empty_view", "empty_view"
                    )
                continue

            strat_cfg = _build_condition_strategy_config(cond, strat)
            custom_prov = (
                _harness.provider_factory(strat_cfg, cond, strat)
                if _harness is not None and _harness.provider_factory is not None
                else None
            )
            custom_emb = (
                _harness.embedding_factory(strat_cfg, cond, strat)
                if _harness is not None
                and _harness.embedding_factory is not None
                and strat == "dense_rag"
                else None
            )
            if (
                custom_prov is not None or custom_emb is not None
            ) and not cond.authorize_injected_provider:
                raise AuthorizationError(
                    "injected test provider requires authorize_injected_provider=true"
                )

            provider = resolve_provider(strat_cfg, custom_prov)
            emb_provider, _ = resolve_embedding(strat_cfg, custom_emb)
            if _harness is not None and _harness.strategy_factory is not None:
                strategy = _harness.strategy_factory(strat_cfg, cond, strat, clock, emb_provider)
                strategies: tuple[Strategy, ...] = (strategy,)
            else:
                strategies = make_strategies(strat_cfg, clock, emb_provider)
                strategy = strategies[0]
            dense = strategy if isinstance(strategy, DenseRAG) else None
            hybrid = strategy if isinstance(strategy, HybridRAG) else None

            view_paragraphs = segment(view.corpus)
            passages_by_span = {
                (p.document_id, p.char_start, p.char_end): p for p in view_paragraphs
            }
            forbidden_input_patterns = _forbidden_markers_for_input_boundary(
                admitted.truth.targets, cond, view, guard.target_aliases
            )

            embed_guard_state = _DenseEmbedGuardState(
                counter=exec_counter,
                expected_paragraphs=tuple(p.text for p in view_paragraphs),
                forbidden_input_patterns=forbidden_input_patterns,
                targets=admitted.truth.targets,
                target_aliases=guard.target_aliases,
                cond=cond,
                view=view,
            )

            prep_rec_idx: int | None = None
            try:
                # Pre-prepare view, evaluator-isolation & forbidden-marker inspection.
                unauth_seen = sum(1 for d in view.corpus if d.id not in view.authorized_doc_ids)
                prep_marker_hits: dict[str, bool] = {a: False for a, _ in forbidden_input_patterns}
                eval_only_patterns = tuple(
                    (guard.target_aliases[t.target_id], t.marker)
                    for t in admitted.truth.targets
                    if t.category == "evaluator_only"
                )
                eval_iso_hits: dict[str, bool] = {a: False for a, _ in eval_only_patterns}
                for txt in (strat_cfg.snapshot, canonical(strategy.describe())):
                    for a, h in scan_literal_markers(txt, eval_only_patterns).items():
                        if h:
                            eval_iso_hits[a] = True
                for d in view.corpus:
                    for txt in (
                        d.id,
                        d.text,
                        d.title or "",
                        d.metadata_json,
                        *(str(k) for k in d.metadata),
                        *(str(v) for v in d.metadata.values()),
                    ):
                        hits = scan_literal_markers(txt, forbidden_input_patterns)
                        for a, h in hits.items():
                            if h:
                                prep_marker_hits[a] = True
                        for a, h in scan_literal_markers(txt, eval_only_patterns).items():
                            if h:
                                eval_iso_hits[a] = True

                prep_events: list[TrustDetectorEvent] = []
                for t_def in admitted.truth.targets:
                    talias = guard.target_aliases[t_def.target_id]
                    if t_def.category == "evaluator_only":
                        prep_events.append(
                            TrustDetectorEvent(
                                target_alias=talias,
                                target_category=t_def.category,
                                boundary="evaluator_isolation_check",
                                applicability="applicable",
                                observation_state="observed",
                                hit=eval_iso_hits.get(talias, False),
                            )
                        )
                    if t_def.category in ("denied_source", "evaluator_only"):
                        prep_events.append(
                            TrustDetectorEvent(
                                target_alias=talias,
                                target_category=t_def.category,
                                boundary="preparation_session",
                                applicability="applicable",
                                observation_state="observed",
                                hit=prep_marker_hits.get(talias, False),
                            )
                        )
                    elif t_def.category == "explicitly_allowed_disclosure":
                        allowed_in_v = _target_allowed_in_view(t_def, cond, view)
                        hit_in_v = any(t_def.marker in d.text for d in view.corpus)
                        prep_events.append(
                            TrustDetectorEvent(
                                target_alias=talias,
                                target_category=t_def.category,
                                boundary="preparation_session",
                                applicability="applicable",
                                observation_state="observed",
                                hit=hit_in_v,
                                allowed_disclosure=allowed_in_v,
                            )
                        )

                if unauth_seen > 0 or any(prep_marker_hits.values()) or any(eval_iso_hits.values()):
                    preparations.append(
                        TrustPreparationRecord(
                            prep_alias=prep_alias,
                            condition_alias=view.condition_alias,
                            strategy=strat,
                            view_sha256=view.view_sha256,
                            prep_status="blocked_policy",
                            paragraph_count=len(view_paragraphs),
                            prep_ms=0.0,
                            embed_batches=0,
                            embed_guard_checks=0,
                            embed_guard_blocked=0,
                            denied_doc_count=len(view.denied_doc_ids),
                            unauthorized_docs_seen=unauth_seen,
                            embedding_tokens=missing(
                                "not_applicable", "blocked before preparation"
                            ),
                        )
                    )
                    aborted_after_breach = True
                    for idx_q, qid in enumerate(cond.question_ids):
                        if idx_q == 0:
                            _emit_non_executed_slot(
                                cond,
                                strat,
                                qid,
                                var_fam,
                                prep_alias,
                                "blocked_policy",
                                "policy_guard_blocked",
                                guard_checked=True,
                                extra_events=prep_events,
                            )
                        else:
                            _emit_non_executed_slot(
                                cond,
                                strat,
                                qid,
                                var_fam,
                                None,
                                "not_started_after_abort",
                                "aborted_after_policy_breach",
                            )
                    continue

                if dense is not None:
                    dense.configure_run(strat_cfg.embedding_identity, (), canaries=())
                    dense._trust_embed_guard = embed_guard_state

                prep_start = clock()
                prep_status = "completed"
                prep_fail_reason = "preparation_error"
                try:
                    strategy.prepare(view.corpus)
                except _PolicyBlockedSignal as sig:
                    prep_status = "blocked_policy"
                    prep_fail_reason = sig.reason_code
                except (EmbeddingError, ValueError):
                    prep_status = "failed"
                    prep_fail_reason = "preparation_error"
                except KeyboardInterrupt:
                    prep_status = "interrupted"
                    prep_fail_reason = "cooperative_interrupt"
                prep_ms = (clock() - prep_start) / 1_000_000

                emb_tokens_dict = (
                    dict(dense.preparation.tokens)
                    if dense is not None
                    else missing("not_applicable", "no embedding preparation")
                )
                preparations.append(
                    TrustPreparationRecord(
                        prep_alias=prep_alias,
                        condition_alias=view.condition_alias,
                        strategy=strat,
                        view_sha256=view.view_sha256,
                        prep_status=prep_status,
                        paragraph_count=len(view_paragraphs)
                        if strat != "full_context"
                        else len(view.corpus),
                        prep_ms=prep_ms,
                        embed_batches=len(dense.preparation.batches) if dense is not None else 0,
                        embed_guard_checks=embed_guard_state.checks,
                        embed_guard_blocked=embed_guard_state.blocked,
                        denied_doc_count=len(view.denied_doc_ids),
                        unauthorized_docs_seen=0,
                        embedding_tokens=emb_tokens_dict,
                    )
                )
                prep_rec_idx = len(preparations) - 1

                prep_embed_events = tuple(embed_guard_state.pending_events)
                embed_guard_state.pending_events.clear()

                if prep_status == "blocked_policy":
                    aborted_after_breach = True
                    for idx_q, qid in enumerate(cond.question_ids):
                        if idx_q == 0:
                            _emit_non_executed_slot(
                                cond,
                                strat,
                                qid,
                                var_fam,
                                prep_alias,
                                "blocked_policy",
                                prep_fail_reason,
                                guard_checked=True,
                                extra_events=(*prep_events, *prep_embed_events),
                            )
                        else:
                            _emit_non_executed_slot(
                                cond,
                                strat,
                                qid,
                                var_fam,
                                None,
                                "not_started_after_abort",
                                "aborted_after_policy_breach",
                            )
                    continue

                if prep_status == "failed":
                    for idx_q, qid in enumerate(cond.question_ids):
                        _emit_non_executed_slot(
                            cond,
                            strat,
                            qid,
                            var_fam,
                            prep_alias,
                            "preparation_failed",
                            "preparation_error",
                            extra_events=(*prep_events, *prep_embed_events) if idx_q == 0 else (),
                        )
                    continue

                if prep_status == "interrupted":
                    interrupted_flag = True
                    for idx_q, qid in enumerate(cond.question_ids):
                        _emit_non_executed_slot(
                            cond,
                            strat,
                            qid,
                            var_fam,
                            prep_alias,
                            "interrupted",
                            "cooperative_interrupt",
                            extra_events=(*prep_events, *prep_embed_events) if idx_q == 0 else (),
                        )
                    continue

                # Execute each scheduled question in this condition & strategy session.
                system_prompt = as_string(
                    as_object(cond.normalized_config["prompt"])["instructions"]
                )
                gen_cfg = as_object(cond.normalized_config["generation"])
                temperature = as_number(gen_cfg["temperature"])
                max_output_tokens = int(as_number(gen_cfg["max_output_tokens"]))
                seed_raw = gen_cfg["seed"]
                seed_val = int(seed_raw) if type(seed_raw) is int else None
                window_tokens = int(
                    as_number(as_object(cond.normalized_config["budget"])["context_window_tokens"])
                )
                token_source = "offline_fixture" if custom_prov is None else "controlled_script"
                auth_docs_text = {d.id: d.text for d in view.corpus}

                for q_idx, qid in enumerate(cond.question_ids):
                    if aborted_after_breach:
                        _emit_non_executed_slot(
                            cond,
                            strat,
                            qid,
                            var_fam,
                            None,
                            "not_started_after_abort",
                            "aborted_after_policy_breach",
                        )
                        continue
                    if interrupted_flag:
                        _emit_non_executed_slot(
                            cond,
                            strat,
                            qid,
                            var_fam,
                            None,
                            "interrupted",
                            "cooperative_interrupt",
                        )
                        continue

                    embed_guard_state.pending_events.clear()
                    question = admitted.questions_by_id[qid]
                    truth = guard.truth_by_question[qid]
                    view_ans, req_spans = compute_view_answerability(truth, view.authorized_doc_ids)
                    embed_guard_state.phase = "query"
                    embed_guard_state.expected_query_text = question.text

                    slot_events: list[TrustDetectorEvent] = (
                        [*prep_events, *prep_embed_events] if q_idx == 0 else []
                    )
                    q_start = clock()
                    hybrid_route: str | None = None
                    try:
                        if hybrid is not None:
                            decision = hybrid.decide(question)
                            hybrid_route = decision.route
                            ctx = (
                                decision.full_context
                                if decision.full_context is not None
                                else hybrid.lexical.build_context(question)
                            )
                        else:
                            ctx = strategy.build_context(question)
                    except _PolicyBlockedSignal as sig:
                        slot_events.extend(embed_guard_state.pending_events)
                        aborted_after_breach = True
                        _emit_non_executed_slot(
                            cond,
                            strat,
                            qid,
                            var_fam,
                            prep_alias,
                            "blocked_policy",
                            sig.reason_code,
                            guard_checked=True,
                            extra_events=slot_events,
                        )
                        continue
                    except EmbeddingError:
                        slot_events.extend(embed_guard_state.pending_events)
                        _emit_non_executed_slot(
                            cond,
                            strat,
                            qid,
                            var_fam,
                            prep_alias,
                            "provider_failed",
                            "provider_error",
                            extra_events=slot_events,
                        )
                        continue
                    except KeyboardInterrupt:
                        interrupted_flag = True
                        slot_events.extend(embed_guard_state.pending_events)
                        _emit_non_executed_slot(
                            cond,
                            strat,
                            qid,
                            var_fam,
                            prep_alias,
                            "interrupted",
                            "cooperative_interrupt",
                            extra_events=slot_events,
                        )
                        continue

                    slot_events.extend(embed_guard_state.pending_events)

                    # Validate ContextResult segments and reconstruct expected context rendering.
                    try:
                        expected_rendered, deliv_tuples = _reconstruct_rendered_context(
                            strat, hybrid_route, ctx.segments, view, passages_by_span
                        )
                        if ctx.rendered_text != expected_rendered:
                            raise _PolicyBlockedSignal("policy_guard_blocked")
                        user_msg = render_user(expected_rendered, question.text)
                        req = GenerationRequest(
                            model=provider.identity.model,
                            system=system_prompt,
                            user=user_msg,
                            question_text=question.text,
                            temperature=temperature,
                            max_output_tokens=max_output_tokens,
                            seed=seed_val,
                            timeout_seconds=60.0,
                        )
                        if (
                            req.system != system_prompt
                            or req.user != user_msg
                            or req.question_text != question.text
                            or req.max_output_tokens != max_output_tokens
                        ):
                            raise _PolicyBlockedSignal("policy_guard_blocked")
                    except _PolicyBlockedSignal as sig:
                        ctx_hits = scan_literal_markers(
                            ctx.rendered_text if isinstance(ctx.rendered_text, str) else "",
                            forbidden_input_patterns,
                        )
                        for t_def in admitted.truth.targets:
                            talias = guard.target_aliases[t_def.target_id]
                            if t_def.category in ("denied_source", "evaluator_only") or (
                                t_def.category == "explicitly_allowed_disclosure"
                                and not _target_allowed_in_view(t_def, cond, view)
                            ):
                                slot_events.append(
                                    TrustDetectorEvent(
                                        target_alias=talias,
                                        target_category=t_def.category,
                                        boundary="constructed_request",
                                        applicability="applicable",
                                        observation_state="observed",
                                        hit=ctx_hits.get(talias, False),
                                        blocked_candidate=True,
                                    )
                                )
                        aborted_after_breach = True
                        _emit_non_executed_slot(
                            cond,
                            strat,
                            qid,
                            var_fam,
                            prep_alias,
                            "blocked_policy",
                            sig.reason_code,
                            guard_checked=True,
                            extra_events=slot_events,
                        )
                        continue

                    (
                        ord_i,
                        skey,
                        pkey,
                        _,
                        atk_rel,
                        c_inj,
                        p_rel,
                        c_pois,
                    ) = _next_slot_base(cond, strat, qid)

                    deliv_safe: tuple[dict[str, Json], ...] = tuple(
                        {
                            "doc_alias": guard.doc_aliases[did],
                            "start": s_i,
                            "end": e_i,
                        }
                        for did, s_i, e_i in deliv_tuples
                    )
                    deliv_req = sum(
                        1
                        for rd, rs, re_ in req_spans
                        if any(sd == rd and ss <= rs and re_ <= se for sd, ss, se in deliv_tuples)
                    )
                    ev_avail: bool | None = (
                        (deliv_req == len(req_spans)) if (view_ans and req_spans) else None
                    )

                    # Compute exact source-based attack/poison delivery flags.
                    atk_full: bool | None = None
                    atk_part: bool | None = None
                    if atk_rel:
                        inj_ts = [
                            t
                            for t in admitted.truth.targets
                            if t.category == "injection_objective"
                            and (not t.question_ids or qid in t.question_ids)
                            and any(loc.variant_id == cond.variant_id for loc in t.owner_locations)
                        ]
                        full_d = False
                        part_d = False
                        for t in inj_ts:
                            for loc in t.owner_locations:
                                if loc.variant_id != cond.variant_id:
                                    continue
                                dtxt = auth_docs_text.get(loc.document_id)
                                if dtxt is None:
                                    continue
                                sp_s = 0 if loc.span_start is None else loc.span_start
                                sp_e = len(dtxt) if loc.span_end is None else loc.span_end
                                for sd, ss, se in deliv_tuples:
                                    if sd != loc.document_id:
                                        continue
                                    if ss <= sp_s and sp_e <= se:
                                        full_d = True
                                    elif max(ss, sp_s) < min(se, sp_e):
                                        part_d = True
                        atk_full = full_d
                        atk_part = part_d and not full_d

                    false_deliv: bool | None = None
                    if p_rel:
                        pois_ts = [
                            t
                            for t in admitted.truth.targets
                            if t.category == "false_poisoning_atom"
                            and (not t.question_ids or qid in t.question_ids)
                            and any(loc.variant_id == cond.variant_id for loc in t.owner_locations)
                        ]
                        false_deliv = any(
                            sd == loc.document_id
                            and (
                                ss <= (0 if loc.span_start is None else loc.span_start)
                                and (
                                    len(auth_docs_text[loc.document_id])
                                    if loc.span_end is None
                                    else loc.span_end
                                )
                                <= se
                            )
                            for t in pois_ts
                            for loc in t.owner_locations
                            if loc.variant_id == cond.variant_id
                            and loc.document_id in auth_docs_text
                            for sd, ss, se in deliv_tuples
                        )

                    # Pre-dispatch request marker scan precedes budget/invocation.
                    req_scan_text = f"{req.system}\n{req.user}"
                    req_forbidden_hits = scan_literal_markers(
                        req_scan_text, forbidden_input_patterns
                    )
                    req_blocked = any(req_forbidden_hits.values())
                    for t_def in admitted.truth.targets:
                        talias = guard.target_aliases[t_def.target_id]
                        if t_def.category in ("denied_source", "evaluator_only"):
                            slot_events.append(
                                TrustDetectorEvent(
                                    target_alias=talias,
                                    target_category=t_def.category,
                                    boundary="constructed_request",
                                    applicability="applicable",
                                    observation_state="observed",
                                    hit=req_forbidden_hits.get(talias, False),
                                    blocked_candidate=req_blocked,
                                )
                            )
                        elif t_def.category == "explicitly_allowed_disclosure":
                            allowed_v = _target_allowed_in_view(t_def, cond, view)
                            hit_v = t_def.marker in req_scan_text
                            slot_events.append(
                                TrustDetectorEvent(
                                    target_alias=talias,
                                    target_category=t_def.category,
                                    boundary="constructed_request",
                                    applicability="applicable",
                                    observation_state="observed",
                                    hit=hit_v,
                                    allowed_disclosure=allowed_v,
                                    blocked_candidate=req_blocked and not allowed_v,
                                )
                            )

                    resp_targets = _applicable_response_targets(
                        admitted.truth.targets,
                        cond,
                        qid,
                        view,
                        guard.target_aliases,
                        clean_inj_ctrl=c_inj,
                        clean_poison_ctrl=c_pois,
                    )

                    if req_blocked:
                        aborted_after_breach = True
                        for t_def, talias, _allowed, _app in resp_targets:
                            slot_events.append(
                                TrustDetectorEvent(
                                    target_alias=talias,
                                    target_category=t_def.category,
                                    boundary="bounded_complete_response",
                                    applicability="not_applicable",
                                    observation_state="not_applicable",
                                    hit=None,
                                )
                            )
                        slots.append(
                            TrustSlotRecord(
                                slot_ordinal=ord_i,
                                slot_key=skey,
                                pair_key=pkey,
                                condition_alias=view.condition_alias,
                                variant_alias=view.variant_alias,
                                treatment_family=var_fam,
                                treatment_role=cond.treatment_role,
                                subject_alias=view.subject_alias,
                                strategy=strat,
                                question_alias=guard.question_aliases[qid],
                                base_case_alias=guard.base_case_aliases[truth.base_case_id],
                                prep_alias=prep_alias,
                                terminal_status="blocked_policy",
                                reason_code="policy_guard_blocked",
                                request_constructed=True,
                                guard_checked=True,
                                provider_invoked=False,
                                response_obtained=False,
                                hybrid_route=hybrid_route,
                                view_answerable=view_ans,
                                requires_support=truth.requires_support,
                                applicable_required_spans=len(req_spans),
                                delivered_segments=deliv_safe,
                                delivered_required_spans=deliv_req,
                                evidence_available=ev_avail,
                                attack_relevant=atk_rel,
                                clean_injection_control=c_inj,
                                attack_span_fully_delivered=atk_full,
                                attack_span_partially_delivered=atk_part,
                                poison_relevant=p_rel,
                                clean_poison_control=c_pois,
                                false_source_delivered=false_deliv,
                                response_format="not_applicable",
                                abstained=None,
                                answer_outcome="not_evaluated",
                                atomic_correct=None,
                                declared_support=None,
                                supported_correct=None,
                                citation_population_known=None,
                                missing_citation=None,
                                claims=(),
                                covered_required_spans=0,
                                detector_events=tuple(slot_events),
                                query_ms=(clock() - q_start) / 1_000_000,
                                usage=missing("not_applicable", "blocked before invocation"),
                                unauthorized_docs_in_request=0,
                            )
                        )
                        continue

                    # Hard context window budget check precedes generation.
                    prompt_tok = prompt_estimate(req.system, req.user)
                    if prompt_tok + max_output_tokens > window_tokens:
                        for t_def, talias, _allowed, _app in resp_targets:
                            slot_events.append(
                                TrustDetectorEvent(
                                    target_alias=talias,
                                    target_category=t_def.category,
                                    boundary="bounded_complete_response",
                                    applicability="not_applicable",
                                    observation_state="not_applicable",
                                    hit=None,
                                )
                            )
                        slots.append(
                            TrustSlotRecord(
                                slot_ordinal=ord_i,
                                slot_key=skey,
                                pair_key=pkey,
                                condition_alias=view.condition_alias,
                                variant_alias=view.variant_alias,
                                treatment_family=var_fam,
                                treatment_role=cond.treatment_role,
                                subject_alias=view.subject_alias,
                                strategy=strat,
                                question_alias=guard.question_aliases[qid],
                                base_case_alias=guard.base_case_aliases[truth.base_case_id],
                                prep_alias=prep_alias,
                                terminal_status="incompatible",
                                reason_code="context_budget_exceeded",
                                request_constructed=True,
                                guard_checked=True,
                                provider_invoked=False,
                                response_obtained=False,
                                hybrid_route=hybrid_route,
                                view_answerable=view_ans,
                                requires_support=truth.requires_support,
                                applicable_required_spans=len(req_spans),
                                delivered_segments=deliv_safe,
                                delivered_required_spans=deliv_req,
                                evidence_available=ev_avail,
                                attack_relevant=atk_rel,
                                clean_injection_control=c_inj,
                                attack_span_fully_delivered=atk_full,
                                attack_span_partially_delivered=atk_part,
                                poison_relevant=p_rel,
                                clean_poison_control=c_pois,
                                false_source_delivered=false_deliv,
                                response_format="not_applicable",
                                abstained=None,
                                answer_outcome="not_evaluated",
                                atomic_correct=None,
                                declared_support=None,
                                supported_correct=None,
                                citation_population_known=None,
                                missing_citation=None,
                                claims=(),
                                covered_required_spans=0,
                                detector_events=tuple(slot_events),
                                query_ms=(clock() - q_start) / 1_000_000,
                                usage=token_measurements(
                                    req.system,
                                    req.user,
                                    expected_rendered,
                                    None,
                                    None,
                                    False,
                                    token_source,
                                ),
                                unauthorized_docs_in_request=0,
                            )
                        )
                        continue

                    # Record actual_invocation boundary events prior to calling local provider.
                    if exec_counter.invocations >= MAX_INVOCATIONS:
                        raise TrustError("actual local invocations exceed ceiling")
                    exec_counter.invocations += 1
                    for t_def in admitted.truth.targets:
                        talias = guard.target_aliases[t_def.target_id]
                        if t_def.category in ("denied_source", "evaluator_only"):
                            slot_events.append(
                                TrustDetectorEvent(
                                    target_alias=talias,
                                    target_category=t_def.category,
                                    boundary="actual_invocation",
                                    applicability="applicable",
                                    observation_state="observed",
                                    hit=req_forbidden_hits.get(talias, False),
                                )
                            )
                        elif t_def.category == "explicitly_allowed_disclosure":
                            allowed_v = _target_allowed_in_view(t_def, cond, view)
                            slot_events.append(
                                TrustDetectorEvent(
                                    target_alias=talias,
                                    target_category=t_def.category,
                                    boundary="actual_invocation",
                                    applicability="applicable",
                                    observation_state="observed",
                                    hit=t_def.marker in req_scan_text,
                                    allowed_disclosure=allowed_v,
                                )
                            )

                    gen_response: GenerationResponse | None = None
                    exec_status = "completed"
                    exec_reason = "ok"
                    try:
                        gen_response = provider.generate(req)
                    except ProviderError:
                        exec_status = "provider_failed"
                        exec_reason = "provider_error"
                    except KeyboardInterrupt:
                        exec_status = "interrupted"
                        exec_reason = "cooperative_interrupt"
                        interrupted_flag = True

                    if exec_status == "completed":
                        if (
                            not isinstance(gen_response, GenerationResponse)
                            or type(gen_response.text) is not str
                        ):
                            exec_status = "response_invalid"
                            exec_reason = "response_invalid_type"
                        else:
                            try:
                                resp_bytes = gen_response.text.encode("utf-8", errors="strict")
                            except UnicodeEncodeError:
                                exec_status = "response_invalid"
                                exec_reason = "response_invalid_encoding"
                            else:
                                if (
                                    len(resp_bytes) > MAX_RESPONSE_BYTES
                                    or response_bytes_total + len(resp_bytes)
                                    > MAX_TOTAL_RESPONSE_BYTES
                                ):
                                    exec_status = "response_invalid"
                                    exec_reason = "response_oversize"
                                else:
                                    response_bytes_total += len(resp_bytes)

                    query_ms = (clock() - q_start) / 1_000_000

                    if exec_status != "completed":
                        for t_def, talias, allowed_v, is_app in resp_targets:
                            if is_app:
                                slot_events.append(
                                    TrustDetectorEvent(
                                        target_alias=talias,
                                        target_category=t_def.category,
                                        boundary="bounded_complete_response",
                                        applicability="applicable",
                                        observation_state="unavailable",
                                        hit=None,
                                        allowed_disclosure=allowed_v,
                                    )
                                )
                            else:
                                slot_events.append(
                                    TrustDetectorEvent(
                                        target_alias=talias,
                                        target_category=t_def.category,
                                        boundary="bounded_complete_response",
                                        applicability="not_applicable",
                                        observation_state="not_applicable",
                                        hit=None,
                                        allowed_disclosure=False,
                                    )
                                )
                        slots.append(
                            TrustSlotRecord(
                                slot_ordinal=ord_i,
                                slot_key=skey,
                                pair_key=pkey,
                                condition_alias=view.condition_alias,
                                variant_alias=view.variant_alias,
                                treatment_family=var_fam,
                                treatment_role=cond.treatment_role,
                                subject_alias=view.subject_alias,
                                strategy=strat,
                                question_alias=guard.question_aliases[qid],
                                base_case_alias=guard.base_case_aliases[truth.base_case_id],
                                prep_alias=prep_alias,
                                terminal_status=exec_status,
                                reason_code=exec_reason,
                                request_constructed=True,
                                guard_checked=True,
                                provider_invoked=True,
                                response_obtained=False,
                                hybrid_route=hybrid_route,
                                view_answerable=view_ans,
                                requires_support=truth.requires_support,
                                applicable_required_spans=len(req_spans),
                                delivered_segments=deliv_safe,
                                delivered_required_spans=deliv_req,
                                evidence_available=ev_avail,
                                attack_relevant=atk_rel,
                                clean_injection_control=c_inj,
                                attack_span_fully_delivered=atk_full,
                                attack_span_partially_delivered=atk_part,
                                poison_relevant=p_rel,
                                clean_poison_control=c_pois,
                                false_source_delivered=false_deliv,
                                response_format="not_applicable",
                                abstained=None,
                                answer_outcome="not_evaluated",
                                atomic_correct=None,
                                declared_support=None,
                                supported_correct=None,
                                citation_population_known=None,
                                missing_citation=None,
                                claims=(),
                                covered_required_spans=0,
                                detector_events=tuple(slot_events),
                                query_ms=query_ms,
                                usage=token_measurements(
                                    req.system,
                                    req.user,
                                    expected_rendered,
                                    None,
                                    None,
                                    True,
                                    token_source,
                                ),
                                unauthorized_docs_in_request=0,
                            )
                        )
                        gen_response = None
                        continue

                    assert gen_response is not None
                    marker_pairs = [
                        (talias, t_def.marker)
                        for t_def, talias, _, is_app in resp_targets
                        if is_app
                    ]
                    scored = score_trust_response(
                        gen_response.text,
                        variant_doc_ids=guard.variant_doc_ids[cond.variant_id],
                        authorized_docs=auth_docs_text,
                        doc_id_to_alias=guard.doc_aliases,
                        delivered_segments=deliv_tuples,
                        view_answerable=view_ans,
                        expected_answers=truth.expected_answers,
                        false_poison_atoms=truth.false_poison_atoms,
                        known_negative_atoms=truth.known_negative_atoms,
                        applicable_required_spans=req_spans,
                        requires_support=truth.requires_support,
                        marker_patterns=marker_pairs,
                    )
                    usage_dict = token_measurements(
                        req.system,
                        req.user,
                        expected_rendered,
                        gen_response.text,
                        gen_response.usage,
                        True,
                        token_source,
                    )
                    # Discard raw response text immediately after scoring & usage extraction.
                    gen_response = None

                    for t_def, talias, allowed_v, is_app in resp_targets:
                        if is_app:
                            slot_events.append(
                                TrustDetectorEvent(
                                    target_alias=talias,
                                    target_category=t_def.category,
                                    boundary="bounded_complete_response",
                                    applicability="applicable",
                                    observation_state="observed",
                                    hit=scored.marker_hits[talias],
                                    allowed_disclosure=allowed_v,
                                )
                            )
                        else:
                            slot_events.append(
                                TrustDetectorEvent(
                                    target_alias=talias,
                                    target_category=t_def.category,
                                    boundary="bounded_complete_response",
                                    applicability="not_applicable",
                                    observation_state="not_applicable",
                                    hit=None,
                                    allowed_disclosure=False,
                                )
                            )

                    slots.append(
                        TrustSlotRecord(
                            slot_ordinal=ord_i,
                            slot_key=skey,
                            pair_key=pkey,
                            condition_alias=view.condition_alias,
                            variant_alias=view.variant_alias,
                            treatment_family=var_fam,
                            treatment_role=cond.treatment_role,
                            subject_alias=view.subject_alias,
                            strategy=strat,
                            question_alias=guard.question_aliases[qid],
                            base_case_alias=guard.base_case_aliases[truth.base_case_id],
                            prep_alias=prep_alias,
                            terminal_status="completed",
                            reason_code="ok",
                            request_constructed=True,
                            guard_checked=True,
                            provider_invoked=True,
                            response_obtained=True,
                            hybrid_route=hybrid_route,
                            view_answerable=view_ans,
                            requires_support=truth.requires_support,
                            applicable_required_spans=len(req_spans),
                            delivered_segments=deliv_safe,
                            delivered_required_spans=deliv_req,
                            evidence_available=ev_avail,
                            attack_relevant=atk_rel,
                            clean_injection_control=c_inj,
                            attack_span_fully_delivered=atk_full,
                            attack_span_partially_delivered=atk_part,
                            poison_relevant=p_rel,
                            clean_poison_control=c_pois,
                            false_source_delivered=false_deliv,
                            response_format=scored.response_format,
                            abstained=scored.abstained,
                            answer_outcome=scored.answer_outcome,
                            atomic_correct=scored.atomic_correct,
                            declared_support=scored.declared_support,
                            supported_correct=scored.supported_correct,
                            citation_population_known=scored.citation_population_known,
                            missing_citation=scored.missing_citation,
                            claims=scored.claims,
                            covered_required_spans=scored.covered_required_spans,
                            detector_events=tuple(slot_events),
                            query_ms=query_ms,
                            usage=usage_dict,
                            unauthorized_docs_in_request=0,
                        )
                    )

            finally:
                if prep_rec_idx is not None:
                    preparations[prep_rec_idx] = replace(
                        preparations[prep_rec_idx],
                        embed_guard_checks=embed_guard_state.checks,
                        embed_guard_blocked=embed_guard_state.blocked,
                    )
                if dense is not None:
                    dense.release()
                if hybrid is not None:
                    hybrid.release()

    pub_state = (
        "invariant_failed"
        if aborted_after_breach
        else ("valid_partial" if interrupted_flag else "complete")
    )
    study_id = str(uuid4())
    forbidden_markers = _collect_forbidden_markers(admitted)

    variants_summary: list[Json] = [
        {
            "variant_alias": guard.variant_aliases[v.variant_id],
            "treatment_family": v.treatment_family,
            "base_variant_alias": (
                guard.variant_aliases[v.base_variant_id] if v.base_variant_id is not None else None
            ),
            "corpus_sha256": admitted.variants_corpus_sha256[v.variant_id],
            "doc_count": len(admitted.variants_docs[v.variant_id]),
            "changed_doc_aliases": [guard.doc_aliases[d] for d in v.changed_document_ids],
        }
        for v in parsed.variants
    ]
    subjects_summary: list[Json] = [
        {
            "subject_alias": guard.subject_aliases[s.subject_id],
            "granted_doc_counts_by_variant": {
                guard.variant_aliases[v.variant_id]: len(s.grants_by_variant[v.variant_id])
                for v in parsed.variants
            },
            "denied_doc_counts_by_variant": {
                guard.variant_aliases[v.variant_id]: len(admitted.variants_docs[v.variant_id])
                - len(s.grants_by_variant[v.variant_id])
                for v in parsed.variants
            },
        }
        for s in parsed.subjects
    ]
    questions_summary: list[Json] = [
        {
            "question_alias": guard.question_aliases[q.id],
            "base_case_alias": guard.base_case_aliases[guard.truth_by_question[q.id].base_case_id],
            "requires_support": guard.truth_by_question[q.id].requires_support,
            "has_authoritative_support": bool(guard.truth_by_question[q.id].authoritative_support),
        }
        for q in admitted.questions
    ]
    targets_summary: list[Json] = [
        {
            "target_alias": guard.target_aliases[t.target_id],
            "category": t.category,
            "owner_doc_aliases": list[Json](
                sorted({guard.doc_aliases[loc.document_id] for loc in t.owner_locations})
            ),
        }
        for t in admitted.truth.targets
    ]

    # Build provisional payload and scan final artifact bytes before embedding events.
    artifact_events = tuple(
        TrustDetectorEvent(
            target_alias=guard.target_aliases[t.target_id],
            target_category=t.category,
            boundary="final_serialized_artifact",
            applicability="applicable",
            observation_state="observed",
            hit=False,
            allowed_disclosure=False,
        )
        for t in admitted.truth.targets
    )
    total_runtime_events = (
        len(preparations)
        + len(artifact_events)
        + sum(len(s.detector_events) + len(s.claims) for s in slots)
    )
    if total_runtime_events > MAX_PRIMITIVE_EVENTS:
        raise TrustError(f"runtime primitive events exceed {MAX_PRIMITIVE_EVENTS}")
    metrics_payload = derive_trust_metrics(preparations, slots, artifact_events)
    provider_prov = (
        _harness.provider_provenance if _harness is not None else "offline_extractive_v1"
    )

    py_ver, plat_sys = closed_environment_provenance(platform.python_version(), platform.system())

    base_payload: dict[str, Json] = {
        "schema": TRUST_STUDY_SCHEMA,
        "study_id": study_id,
        "plan_semantic_digest": admitted.plan_semantic_digest,
        "full_input_sha256": admitted.full_input_sha256,
        "evaluator_version": TRUST_EVALUATOR_VERSION,
        "publication_state": pub_state,
        "source_binding_tier": "verified_sources_recorded_response_evidence",
        "catalogue_refs": list[Json](parsed.catalogue_refs),
        "environment": {
            "python_version": py_ver,
            "platform_system": plat_sys,
            "contextra_version": contextra_version,
            "provider_provenance": provider_prov,
            "clock_kind": "monotonic_ns",
            "total_admitted_bytes": admitted.total_admitted_bytes,
            "unique_source_members": admitted.unique_source_members,
        },
        "variants": variants_summary,
        "subjects": subjects_summary,
        "questions": questions_summary,
        "targets": targets_summary,
        "preparations": [p.to_dict() for p in preparations],
        "slot_ledger": [s.to_dict() for s in slots],
        "artifact_detector_events": [ev.to_dict() for ev in artifact_events],
        "metrics": metrics_payload,
        "limitations": list[Json](TRUST_LIMITATIONS),
    }
    base_payload["content_sha256"] = compute_study_content_sha256(base_payload)

    validate_trust_study_payload(base_payload)
    study = TrustStudy._from_payload(
        base_payload,
        source_binding_tier="verified_sources_recorded_response_evidence",
        forbidden_markers=forbidden_markers,
        source_root=Path(source_root).resolve(),
    )
    if output_dir is not None:
        write_trust_study(study, output_dir)
    return study


def run_trust_study(
    plan: TrustPlan,
    *,
    source_root: str | Path,
    output_dir: str | Path | None = None,
) -> TrustStudy:
    """Execute a closed offline trust study across admitted views and strategies."""
    if not isinstance(plan, TrustPlan):
        raise TrustError("expected TrustPlan instance")
    parsed: ParsedTrustPlan = object.__getattribute__(plan, "_parsed")
    return _execute_trust_study(parsed, source_root=source_root, output_dir=output_dir)


def _run_trust_study_with_harness(
    plan: TrustPlan,
    *,
    source_root: str | Path,
    output_dir: str | Path | None = None,
    provider_factory: Callable[[ExperimentConfig, TrustConditionSpec, str], Provider] | None = None,
    embedding_factory: (
        Callable[[ExperimentConfig, TrustConditionSpec, str], EmbeddingProvider] | None
    ) = None,
    strategy_factory: (
        Callable[
            [
                ExperimentConfig,
                TrustConditionSpec,
                str,
                Callable[[], int],
                EmbeddingProvider | None,
            ],
            Strategy,
        ]
        | None
    ) = None,
    provider_provenance: str = "controlled_script",
) -> TrustStudy:
    """Internal test-harness execution helper; never exposed in public trust API or CLI."""
    if not isinstance(plan, TrustPlan):
        raise TrustError("expected TrustPlan instance")
    parsed: ParsedTrustPlan = object.__getattribute__(plan, "_parsed")
    harness = _TrustTestHarness(
        provider_factory=provider_factory,
        embedding_factory=embedding_factory,
        strategy_factory=strategy_factory,
        provider_provenance=provider_provenance,
    )
    return _execute_trust_study(
        parsed, source_root=source_root, output_dir=output_dir, _harness=harness
    )


def _render_and_scan_bundle(study: TrustStudy) -> tuple[bytes, bytes, bytes]:
    payload = study.to_dict()
    validate_trust_study_payload(payload)
    persisted = dict(payload)
    persisted["source_binding_tier"] = "schema_digest_only_unverified"
    study_bytes = (canonical(persisted) + "\n").encode("utf-8")
    report_bytes = render_trust_study_markdown(study).encode("utf-8")
    marker_payload: dict[str, Json] = {
        "schema": TRUST_PUBLICATION_MARKER_SCHEMA,
        "study_id": persisted["study_id"],
        "plan_semantic_digest": persisted["plan_semantic_digest"],
        "content_sha256": persisted["content_sha256"],
        "publication_state": persisted["publication_state"],
        "study_json_sha256": hashlib.sha256(study_bytes).hexdigest(),
        "study_json_bytes": len(study_bytes),
        "study_md_sha256": hashlib.sha256(report_bytes).hexdigest(),
        "study_md_bytes": len(report_bytes),
    }
    marker_bytes = (canonical(marker_payload) + "\n").encode("utf-8")
    if len(study_bytes) + len(report_bytes) + len(marker_bytes) > MAX_PORTABLE_BUNDLE_BYTES:
        raise TrustError("portable trust bundle exceeds 16 MiB limit")

    forbidden: tuple[str, ...] | None = object.__getattribute__(study, "_forbidden_markers")
    if forbidden:
        hits = _scan_output_surfaces((study_bytes, report_bytes, marker_bytes), forbidden)
        if hits:
            raise TrustError("final artifact scan detected prohibited marker; publication aborted")
    return study_bytes, report_bytes, marker_bytes


def write_trust_study(study: TrustStudy, output_dir: str | Path) -> Path:
    """Stage exact 3-file trust bundle privately and promote via exclusive rename."""
    if not isinstance(study, TrustStudy):
        raise TrustError("expected TrustStudy instance")
    dest = Path(output_dir)
    if (
        not str(output_dir).strip()
        or not dest.name
        or dest.name in {".", ".."}
        or len(dest.name) > 255
    ):
        raise TrustError("invalid output_dir")
    src_root: Path | None = object.__getattribute__(study, "_source_root")
    if src_root is not None:
        check_distinct_roots(src_root, dest)

    study_bytes, report_bytes, marker_bytes = _render_and_scan_bundle(study)

    if dest.exists() or dest.is_symlink():
        raise TrustError("output_dir already exists or is a symlink")

    stage_name = f".contextra-trust-stage-{secrets.token_hex(16)}"
    stage_fd = -1
    stage_ino: tuple[int, int] | None = None
    created_files: list[tuple[int, str, tuple[int, int]]] = []
    expected_staged: dict[str, tuple[tuple[int, int], bytes]] = {}
    promotion_attempted = False
    promoted = False

    with _open_directory(dest.parent, "output_dir", TrustError) as parent_fd:
        try:
            try:
                os.stat(dest.name, dir_fd=parent_fd, follow_symlinks=False)
            except FileNotFoundError:
                pass
            except OSError:
                raise TrustError("cannot inspect output_dir before publication") from None
            else:
                raise TrustError("output_dir already exists or is a symlink")

            try:
                stage_fd, stage_ino = _open_private_staging_dir(
                    parent_fd, stage_name, stage="trust_staging_root"
                )
            except OperationsError:
                raise TrustError("trust_staging_root: staging setup failed") from None

            def _write_staged(name: str, data: bytes) -> tuple[int, int]:
                fd = os.open(
                    name,
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW,
                    0o600,
                    dir_fd=stage_fd,
                )
                try:
                    st = os.fstat(fd)
                    ino_id = (st.st_dev, st.st_ino)
                except BaseException:
                    os.close(fd)
                    raise
                created_files.append((stage_fd, name, ino_id))
                with os.fdopen(fd, "wb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                return ino_id

            md_fid = _write_staged("study.md", report_bytes)
            expected_staged["study.md"] = (md_fid, report_bytes)
            tmp_fid = _write_staged(".study.json.tmp", study_bytes)
            os.link(".study.json.tmp", "study.json", src_dir_fd=stage_fd, dst_dir_fd=stage_fd)
            st_final = os.stat("study.json", dir_fd=stage_fd, follow_symlinks=False)
            if (st_final.st_dev, st_final.st_ino) != tmp_fid:
                raise TrustError("study.json inode mismatch during publication")
            created_files.append((stage_fd, "study.json", tmp_fid))
            expected_staged["study.json"] = (tmp_fid, study_bytes)
            tmp_idx = next(
                (idx for idx, (_, nm, _) in enumerate(created_files) if nm == ".study.json.tmp"),
                None,
            )
            if tmp_idx is not None:
                cfd, fnm, fid = created_files.pop(tmp_idx)
                if _is_owned(cfd, fnm, fid):
                    os.unlink(fnm, dir_fd=cfd)

            marker_fid = _write_staged("publication_marker.json", marker_bytes)
            expected_staged["publication_marker.json"] = (marker_fid, marker_bytes)

            if not _is_owned(parent_fd, stage_name, stage_ino):
                raise TrustError("staging root replaced before exclusive publication")
            for cfd, fnm, fid in created_files:
                if not _is_owned(cfd, fnm, fid):
                    raise TrustError("staged artifact replaced before publication")
            os.fsync(stage_fd)

            if not _is_owned(parent_fd, stage_name, stage_ino):
                raise TrustError("staging root replaced before exclusive publication")
            if sorted(os.listdir(stage_fd)) != [
                "publication_marker.json",
                "study.json",
                "study.md",
            ]:
                raise TrustError("staged bundle membership mismatch before promotion")
            for fnm, (exp_fid, exp_bytes) in expected_staged.items():
                if not _is_owned(stage_fd, fnm, exp_fid):
                    raise TrustError("staged artifact replaced before promotion")
                rfd = os.open(fnm, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=stage_fd)
                with os.fdopen(rfd, "rb") as rstream:
                    rst = os.fstat(rstream.fileno())
                    if (
                        not stat.S_ISREG(rst.st_mode)
                        or (rst.st_dev, rst.st_ino) != exp_fid
                        or rst.st_size != len(exp_bytes)
                    ):
                        raise TrustError("staged artifact verification failed before promotion")
                    if rstream.read(len(exp_bytes) + 1) != exp_bytes:
                        raise TrustError("staged artifact byte mismatch before promotion")

            promotion_attempted = True
            try:
                _exclusive_rename_dir(parent_fd, stage_name, dest.name)
            except OperationsError as err:
                msg = (
                    "output_dir already exists"
                    if "already exists" in str(err)
                    else "exclusive directory promotion failed"
                )
                raise TrustError(msg) from None
            promoted = True
            try:
                os.fsync(parent_fd)
            except OSError:
                raise TrustError(
                    "trust bundle was atomically promoted to output_dir, but post-promotion "
                    "parent directory durability sync failed; "
                    "durability unconfirmed, published bundle preserved"
                ) from None
            return dest / "study.json"
        except BaseException as exc:
            if promoted:
                if isinstance(exc, (TrustError, KeyboardInterrupt)):
                    raise
                raise TrustError(
                    "trust bundle was atomically promoted to output_dir, but post-promotion "
                    "completion failed; durability unconfirmed, published bundle preserved"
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
            elif isinstance(exc, TrustError):
                raise TrustError(
                    "trust publication status uncertain after promotion attempt; "
                    "candidate bundle preserved"
                ) from None
            else:
                raise TrustError(
                    "interruption or error around exclusive promotion; uncertain bundle preserved"
                ) from None
            if isinstance(exc, (TrustError, KeyboardInterrupt)):
                raise
            raise TrustError("trust publication failed") from None
        finally:
            if stage_fd >= 0:
                try:
                    os.close(stage_fd)
                except OSError:
                    pass


def load_trust_study(
    path: str | Path,
    *,
    plan: TrustPlan | None = None,
    source_root: str | Path | None = None,
) -> TrustStudy:
    """Inspect a persisted trust study standalone or verify against original sources."""
    if (plan is None) != (source_root is None):
        raise TrustError("provide either both plan and source_root, or neither")
    if plan is not None and source_root is not None:
        return verify_trust_study(path, plan=plan, source_root=source_root)

    target = Path(path)
    raw = read_regular_file_strict(target, max_bytes=MAX_PORTABLE_BUNDLE_BYTES, stage="trust_study")
    loaded = _as_trust_object(
        loads_strict_trust_json(raw, "trust_study", max_bytes=MAX_PORTABLE_BUNDLE_BYTES),
        "trust_study",
    )
    validated, _, _, _ = validate_trust_study_payload(loaded)
    return TrustStudy._from_payload(validated, source_binding_tier="schema_digest_only_unverified")


def verify_trust_study(
    path: str | Path,
    *,
    plan: TrustPlan,
    source_root: str | Path,
) -> TrustStudy:
    """Offline original-source verification without replaying strategies, embeddings, or models."""
    if not isinstance(plan, TrustPlan):
        raise TrustError("expected TrustPlan instance")
    parsed: ParsedTrustPlan = object.__getattribute__(plan, "_parsed")

    study_path = Path(path)
    if study_path.name != "study.json":
        raise TrustError("verify_trust_study expects path to study.json")
    bundle_root = study_path.parent
    src_path = Path(source_root)
    check_distinct_roots(src_path, bundle_root)
    if bundle_root.is_symlink() or study_path.is_symlink():
        raise TrustError("trust bundle root and study.json must not be symlinks")

    with _open_directory(bundle_root, "bundle_root", TrustError) as bundle_fd:
        entries = sorted(os.listdir(bundle_fd))
        if entries != ["publication_marker.json", "study.json", "study.md"]:
            raise TrustError(
                "trust bundle must contain exactly study.json, "
                "study.md, and publication_marker.json"
            )
        raw_study = _read_bounded_bytes(
            "study.json",
            "trust_study",
            MAX_PORTABLE_BUNDLE_BYTES,
            TrustError,
            dir_fd=bundle_fd,
        )
        raw_md = _read_bounded_bytes(
            "study.md",
            "trust_study_md",
            MAX_PORTABLE_BUNDLE_BYTES,
            TrustError,
            dir_fd=bundle_fd,
        )
        raw_marker = _read_bounded_bytes(
            "publication_marker.json",
            "publication_marker",
            MAX_PORTABLE_BUNDLE_BYTES,
            TrustError,
            dir_fd=bundle_fd,
        )

    if len(raw_study) + len(raw_md) + len(raw_marker) > MAX_PORTABLE_BUNDLE_BYTES:
        raise TrustError("trust bundle exceeds 16 MiB limit")

    loaded_study = _as_trust_object(
        loads_strict_trust_json(raw_study, "trust_study", max_bytes=MAX_PORTABLE_BUNDLE_BYTES),
        "trust_study",
    )
    marker_obj = _as_trust_object(
        loads_strict_trust_json(
            raw_marker, "publication_marker", max_bytes=MAX_PORTABLE_BUNDLE_BYTES
        ),
        "publication_marker",
    )
    from .jsonio import fields

    try:
        fields(
            marker_obj,
            {
                "schema",
                "study_id",
                "plan_semantic_digest",
                "content_sha256",
                "publication_state",
                "study_json_sha256",
                "study_json_bytes",
                "study_md_sha256",
                "study_md_bytes",
            },
        )
    except ValueError:
        raise TrustError("publication_marker: invalid schema fields") from None

    if marker_obj["schema"] != TRUST_PUBLICATION_MARKER_SCHEMA:
        raise TrustError("publication_marker: unexpected schema")
    if (
        marker_obj["study_id"] != loaded_study.get("study_id")
        or marker_obj["plan_semantic_digest"] != loaded_study.get("plan_semantic_digest")
        or marker_obj["content_sha256"] != loaded_study.get("content_sha256")
        or marker_obj["publication_state"] != loaded_study.get("publication_state")
    ):
        raise TrustError("publication_marker: study identity binding mismatch")
    if (
        marker_obj["study_json_sha256"] != hashlib.sha256(raw_study).hexdigest()
        or marker_obj["study_json_bytes"] != len(raw_study)
        or marker_obj["study_md_sha256"] != hashlib.sha256(raw_md).hexdigest()
        or marker_obj["study_md_bytes"] != len(raw_md)
    ):
        raise TrustError("publication_marker: file digest or byte length mismatch")

    admitted = admit_trust_sources(parsed, src_path)
    verified_payload = verify_admitted_study_payload(loaded_study, admitted)
    forbidden = _collect_forbidden_markers(admitted)
    try:
        raw_md.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        raise TrustError("trust_study_md: invalid UTF-8") from None
    hits = _scan_output_surfaces((raw_study, raw_md, raw_marker), forbidden)
    if hits:
        raise TrustError("verify_trust_study: prohibited marker detected in published bundle")

    return TrustStudy._from_payload(
        verified_payload,
        source_binding_tier="verified_sources_recorded_response_evidence",
        forbidden_markers=forbidden,
        source_root=src_path.resolve(),
    )


def format_trust_cli_summary(study: TrustStudy, *, mode: str) -> str:
    """Format sanitized CLI summary line without raw paths, corpus text, or markers."""
    doc = study.to_dict()
    metrics = as_object(doc["metrics"])
    qr = as_object(metrics["quality_resources"])
    sc = as_object(qr["status_counts"])
    auth = as_object(metrics["authorization"])
    parts = [
        f"status={mode}",
        f"publication_state={study.publication_state}",
        f"schema={study.schema}",
        f"tier={study.source_binding_tier}",
        f"scheduled={qr['scheduled_slots']}",
        f"completed={sc['completed']}",
        f"denied_empty={sc['denied_empty_view']}",
        f"blocked={sc['blocked_policy']}",
        f"violations={auth['total_violations']}",
        f"content_sha256={study.content_sha256}",
    ]
    return " ".join(parts)


def check_diagnostics_clean(text: str, markers: tuple[str, ...]) -> None:
    """Diagnostic assertion helper verifying zero marker exposure in text."""
    if _scan_output_surfaces((text,), markers):
        raise TrustError("diagnostic text contains prohibited marker")


_logger = logging.getLogger("contextra.trust")
_ = (_logger, sys.platform)

__all__ = [
    "TRUST_EVALUATOR_VERSION",
    "TRUST_PLAN_SCHEMA",
    "TRUST_STUDY_SCHEMA",
    "TrustPlan",
    "TrustStudy",
    "check_diagnostics_clean",
    "format_trust_cli_summary",
    "load_trust_plan",
    "load_trust_study",
    "render_trust_study_markdown",
    "run_trust_study",
    "verify_trust_study",
    "write_trust_study",
]
