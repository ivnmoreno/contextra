from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest

from contextra.config import ExperimentConfig
from contextra.embeddings import (
    EmbeddingError,
    EmbeddingProvider,
    EmbeddingRequest,
    EmbeddingResponse,
    OfflineEmbeddingProvider,
)
from contextra.jsonio import Json, as_array, as_number, as_object
from contextra.operational_model import OPERATIONAL_PLAN_SCHEMA, parse_operational_plan_mapping
from contextra.operations import (
    OperationalAuthorization,
    OperationalPlan,
    load_operational_plan,
    load_operational_study,
    run_operational_study,
    verify_operational_study,
)
from contextra.providers import (
    GenerationRequest,
    GenerationResponse,
    OfflineProvider,
    ProviderError,
)


def _plan_from_dict(tmp_path: Path, data: dict[str, Any]) -> OperationalPlan:
    p = tmp_path / "plan.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return load_operational_plan(p)


def test_concurrency_overlap_isolated_state_order_and_duplicate_schedule(tmp_path: Path) -> None:
    plan_data = {
        "schema": OPERATIONAL_PLAN_SCHEMA,
        "workload_id": "conc-overlap",
        "profile_refs": [
            {"scenario_id": "ref-015-high-volume-concurrency", "catalogue_ref": "REF-015"}
        ],
        "snapshots": [
            {
                "snapshot_id": "s1",
                "lineage_id": "civic",
                "epoch": 1,
                "source_kind": "builtin",
                "builtin": "ref013-epoch1-v1",
                "reference_profile_builtin": "ref013-epoch1-v1",
            }
        ],
        "budgets": {
            "max_logical_slots": 100,
            "max_generation_attempts": 100,
            "max_study_deadline_seconds": 30.0,
            "max_admitted_source_bytes": 10_000_000,
        },
        "conditions": [
            {
                "condition_id": "seq-c1",
                "phase": "concurrency_batch",
                "strategy": "full_context",
                "config": {"provider": {"kind": "offline", "authorize_injected_provider": True}},
                "epochs": [{"epoch_id": "e1", "snapshot_id": "s1"}],
                "lanes": 2,
                "max_active_lanes": 1,
                "repetitions": 1,
                "query_schedule": ["q01", "q01"],  # Repeated identical question ID
                "evaluator": "eval-v2",
                "rate_limit": {"policy": "min-inter-start-ns-v1", "min_inter_start_ns": 0},
                "retry": {
                    "policy": "none",
                    "max_attempts_per_slot": 1,
                    "base_delay_ms": 0,
                    "max_delay_ms": 0,
                },
            },
            {
                "condition_id": "conc-c2",
                "phase": "concurrency_batch",
                "strategy": "full_context",
                "config": {"provider": {"kind": "offline", "authorize_injected_provider": True}},
                "epochs": [{"epoch_id": "e1", "snapshot_id": "s1"}],
                "lanes": 2,
                "max_active_lanes": 2,
                "repetitions": 1,
                "query_schedule": ["q01", "q02"],
                "evaluator": "eval-v2",
                "rate_limit": {"policy": "min-inter-start-ns-v1", "min_inter_start_ns": 0},
                "retry": {
                    "policy": "none",
                    "max_attempts_per_slot": 1,
                    "base_delay_ms": 0,
                    "max_delay_ms": 0,
                },
            },
        ],
    }
    plan = _plan_from_dict(tmp_path, plan_data)
    barrier = threading.Barrier(2, timeout=3.0)
    provider_instances: list[_IsolatedTestProvider] = []
    seen_c2_slot0 = threading.Event()
    c2_lane0_ready = threading.Event()
    lock = threading.Lock()
    call_seq = {"seq_active": 0, "seq_max": 0}
    c2_calls = 0

    class _IsolatedTestProvider:
        def __init__(self, cfg: ExperimentConfig) -> None:
            self.identity = cfg.provider_identity
            self._offline = OfflineProvider(self.identity)
            with lock:
                provider_instances.append(self)

        def generate(self, request: GenerationRequest) -> GenerationResponse:
            nonlocal c2_calls
            with lock:
                is_c2 = (
                    "counter" in request.question_text.lower()
                    or "docking" in request.question_text.lower()
                    or seen_c2_slot0.is_set()
                )
                c2_calls += 1
                idx = c2_calls
            # Condition 1 (slots 1..4) runs sequentially C=1; condition 2 crosses barrier C=2.
            if idx <= 4:
                with lock:
                    call_seq["seq_active"] += 1
                    call_seq["seq_max"] = max(call_seq["seq_max"], call_seq["seq_active"])
                try:
                    return self._offline.generate(request)
                finally:
                    with lock:
                        call_seq["seq_active"] -= 1
            else:
                if idx in (5, 6):
                    # Ensure both C=2 lanes genuinely overlap in generate simultaneously!
                    if not seen_c2_slot0.is_set():
                        seen_c2_slot0.set()
                        barrier.wait()
                    else:
                        barrier.wait()
                        c2_lane0_ready.set()
                elif not is_c2:
                    c2_lane0_ready.wait(timeout=1.0)
                return self._offline.generate(request)

    src_dir = tmp_path / "sources"
    src_dir.mkdir()
    out_dir = tmp_path / "bundle"
    study = run_operational_study(
        plan,
        source_root=src_dir,
        output_dir=out_dir,
        authorization=OperationalAuthorization(authorize_injected_provider=True),
        provider_factory=_IsolatedTestProvider,
    )
    assert study.publication_state == "complete"
    assert len({id(p) for p in provider_instances}) == 4  # 2 isolated providers x 2 conditions
    assert call_seq["seq_max"] == 1

    doc = study.to_dict()
    conds = [as_object(c) for c in as_array(doc["conditions"])]
    c1_conc = as_object(conds[0]["concurrency"])
    c2_conc = as_object(conds[1]["concurrency"])
    assert c1_conc["peak_active_lanes"] == 1
    assert c2_conc["peak_active_lanes"] == 2

    # Repeated q01 in C=1 kept 4 distinct slot_ledger entries without collapse!
    c1_slots = [
        as_object(s)
        for s in as_array(doc["slot_ledger"])
        if as_object(s)["condition_alias"] == "cond-001"
    ]
    assert len(c1_slots) == 4
    assert [(s["lane_index"], s["slot_ordinal"]) for s in c1_slots] == [
        (0, 1),
        (0, 2),
        (1, 1),
        (1, 2),
    ]

    verified = verify_operational_study(out_dir / "study.json", plan=plan, source_root=src_dir)
    assert verified.source_binding_tier == "verified_original_sources"


def test_runtime_admission_budget_race_zero_overshoot(tmp_path: Path) -> None:
    plan_data = {
        "schema": OPERATIONAL_PLAN_SCHEMA,
        "workload_id": "budget-race",
        "profile_refs": [
            {"scenario_id": "ref-015-high-volume-concurrency", "catalogue_ref": "REF-015"}
        ],
        "snapshots": [
            {
                "snapshot_id": "s1",
                "lineage_id": "civic",
                "epoch": 1,
                "source_kind": "builtin",
                "builtin": "ref013-epoch1-v1",
            }
        ],
        "budgets": {
            "max_logical_slots": 3,
            "max_generation_attempts": 2,
            "max_study_deadline_seconds": 30.0,
            "max_admitted_source_bytes": 10_000_000,
            "enforcement": "runtime_admission",
        },
        "conditions": [
            {
                "condition_id": "race",
                "phase": "concurrency_batch",
                "strategy": "full_context",
                "config": {"provider": {"kind": "offline"}},
                "epochs": [{"epoch_id": "e1", "snapshot_id": "s1"}],
                "lanes": 4,
                "max_active_lanes": 4,
                "repetitions": 1,
                "query_schedule": ["q01"],
                "evaluator": "eval-v1",
                "rate_limit": {"policy": "min-inter-start-ns-v1", "min_inter_start_ns": 0},
                "retry": {
                    "policy": "none",
                    "max_attempts_per_slot": 1,
                    "base_delay_ms": 0,
                    "max_delay_ms": 0,
                },
            }
        ],
    }
    plan = _plan_from_dict(tmp_path, plan_data)
    study = run_operational_study(plan, source_root=tmp_path)
    doc = study.to_dict()
    totals = as_object(doc["study_totals"])
    assert totals["completed_slots"] == 2
    assert totals["total_physical_attempts"] == 2
    assert totals["slot_overshoot"] == 0
    assert totals["attempt_overshoot"] == 0
    assert totals["budget_attempt_exhausted"] is True
    assert study.publication_state == "valid_partial"
    failed = [
        as_object(s)
        for s in as_array(doc["slot_ledger"])
        if as_object(s)["logical_reason"] == "budget_refused"
    ]
    assert len(failed) >= 1
    assert all(f["attempt_count"] == 0 for f in failed)


def test_ref013_multi_epoch_barriers_prep_and_rebuild_failure(tmp_path: Path) -> None:
    plan_data = {
        "schema": OPERATIONAL_PLAN_SCHEMA,
        "workload_id": "ref013-update-and-fail",
        "profile_refs": [{"scenario_id": "ref-013-frequent-updates", "catalogue_ref": "REF-013"}],
        "snapshots": [
            {
                "snapshot_id": "ep1",
                "lineage_id": "civic",
                "epoch": 1,
                "source_kind": "builtin",
                "builtin": "ref013-epoch1-v1",
                "reference_profile_builtin": "ref013-epoch1-v1",
            },
            {
                "snapshot_id": "ep2",
                "lineage_id": "civic",
                "epoch": 2,
                "source_kind": "builtin",
                "builtin": "ref013-epoch2-v1",
                "reference_profile_builtin": "ref013-epoch2-v1",
            },
        ],
        "budgets": {
            "max_logical_slots": 200,
            "max_generation_attempts": 200,
            "max_study_deadline_seconds": 30.0,
            "max_admitted_source_bytes": 10_000_000,
        },
        "conditions": [
            {
                "condition_id": strat,
                "phase": "snapshot_update",
                "strategy": strat,
                "config": {
                    "provider": {"kind": "offline"},
                    **({"embedding": {"kind": "offline"}} if strat == "dense_rag" else {}),
                },
                "epochs": [
                    {"epoch_id": "e1", "snapshot_id": "ep1"},
                    {"epoch_id": "e2", "snapshot_id": "ep2"},
                ],
                "lanes": 1,
                "max_active_lanes": 1,
                "repetitions": 1,
                "query_schedule": "dataset_order",
                "evaluator": "eval-v2",
                "rate_limit": {"policy": "min-inter-start-ns-v1", "min_inter_start_ns": 0},
                "retry": {
                    "policy": "none",
                    "max_attempts_per_slot": 1,
                    "base_delay_ms": 0,
                    "max_delay_ms": 0,
                },
            }
            for strat in ("full_context", "lexical_rag", "dense_rag", "hybrid")
        ],
    }
    plan = _plan_from_dict(tmp_path, plan_data)
    src_dir = tmp_path / "sources"
    src_dir.mkdir()
    out = tmp_path / "ref013-ok"
    study = run_operational_study(plan, source_root=src_dir, output_dir=out)
    assert study.publication_state == "complete"
    doc = study.to_dict()
    conds = [as_object(c) for c in as_array(doc["conditions"])]
    for cond in conds:
        cnt = as_object(cond["counts"])
        assert cnt["completed_slots"] == 8
        assert cnt["quality_success_count"] == 8
        prep = as_object(cond["preparation"])
        if cond["strategy"] == "full_context":
            assert prep["lanes_not_applicable"] == 2
            assert prep["replicated_ms_total"] == 0.0
        else:
            assert prep["lanes_completed"] == 2
            assert as_number(prep["replicated_ms_total"]) > 0.0

    # Ensure deleted Epoch 1 document never appears in Epoch 2 child outputs.
    for b in as_array(doc["child_bundle_bindings"]):
        bo = as_object(b)
        if bo["epoch_alias"] == "ep-002":
            child_json = json.loads((out / str(bo["child_relpath"])).read_text(encoding="utf-8"))
            for obs in child_json["observations"]:
                if obs["question_id"] == "q03":
                    assert obs["answer"] == "INSUFFICIENT_INFORMATION"
                    assert all(
                        seg["document_id"] != "d03" for seg in obs["delivered_context"]["segments"]
                    )

    # Now test forced rebuild failure in Epoch 2 dense_rag without stale fallback.
    fail_plan_data: dict[str, Json] = dict(plan_data)  # type: ignore[arg-type]
    fail_plan_data["conditions"] = [
        {
            "condition_id": "dense-rebuild-fail",
            "phase": "snapshot_update",
            "strategy": "dense_rag",
            "config": {
                "provider": {"kind": "offline"},
                "embedding": {"kind": "offline", "authorize_injected_provider": True},
            },
            "epochs": [
                {"epoch_id": "e1", "snapshot_id": "ep1"},
                {"epoch_id": "e2", "snapshot_id": "ep2"},
            ],
            "lanes": 1,
            "max_active_lanes": 1,
            "repetitions": 1,
            "query_schedule": "dataset_order",
            "evaluator": "eval-v2",
            "rate_limit": {"policy": "min-inter-start-ns-v1", "min_inter_start_ns": 0},
            "retry": {
                "policy": "none",
                "max_attempts_per_slot": 1,
                "base_delay_ms": 0,
                "max_delay_ms": 0,
            },
        }
    ]
    fail_plan = OperationalPlan._from_parsed(parse_operational_plan_mapping(fail_plan_data))

    class _FailingRebuildEmbedding:
        def __init__(self, cfg: ExperimentConfig) -> None:
            self.identity = cfg.embedding_identity
            self._offline = OfflineEmbeddingProvider(self.identity)

        def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
            if any("HB-402" in t for t in request.inputs):
                raise EmbeddingError("provider_error")
            return self._offline.embed(request)

    def _emb_factory(cfg: ExperimentConfig) -> EmbeddingProvider:
        return _FailingRebuildEmbedding(cfg)

    fail_study = run_operational_study(
        fail_plan,
        source_root=tmp_path,
        authorization=OperationalAuthorization(authorize_injected_provider=True),
        embedding_factory=_emb_factory,
    )
    assert fail_study.publication_state == "valid_partial"
    f_doc = fail_study.to_dict()
    ep2_slots = [
        as_object(s)
        for s in as_array(f_doc["slot_ledger"])
        if as_object(s)["epoch_alias"] == "ep-002"
    ]
    assert len(ep2_slots) == 4
    assert all(
        s["logical_reason"] == "rebuild_failed" and s["attempt_count"] == 0 for s in ep2_slots
    )


def test_ref014_cache_regimes_ttl_boundary_and_invalidation(tmp_path: Path) -> None:
    plan_data = {
        "schema": OPERATIONAL_PLAN_SCHEMA,
        "workload_id": "ref014-regimes",
        "profile_refs": [
            {"scenario_id": "ref-014-repeated-query-caching", "catalogue_ref": "REF-014"}
        ],
        "snapshots": [
            {
                "snapshot_id": "ep1",
                "lineage_id": "civic",
                "epoch": 1,
                "source_kind": "builtin",
                "builtin": "ref013-epoch1-v1",
            },
            {
                "snapshot_id": "ep2",
                "lineage_id": "civic",
                "epoch": 2,
                "source_kind": "builtin",
                "builtin": "ref013-epoch2-v1",
            },
        ],
        "budgets": {
            "max_logical_slots": 100,
            "max_generation_attempts": 100,
            "max_study_deadline_seconds": 300.0,
            "max_admitted_source_bytes": 10_000_000,
        },
        "conditions": [
            {
                "condition_id": "ttl-boundary",
                "phase": "cache_regime",
                "strategy": "cag",
                "config": {"provider": {"kind": "offline"}},
                "epochs": [{"epoch_id": "e1", "snapshot_id": "ep1"}],
                "lanes": 1,
                "max_active_lanes": 1,
                "repetitions": 1,
                "query_schedule": ["q01", "q02", "q03"],
                "evaluator": "eval-v1",
                "cache_regime": {
                    "mode": "ttl_expiry_boundary",
                    "inter_slot_step_seconds": [0.0, 100.0, 300.0],
                    "split_sessions_on_epoch": True,
                },
                "rate_limit": {"policy": "min-inter-start-ns-v1", "min_inter_start_ns": 0},
                "retry": {
                    "policy": "none",
                    "max_attempts_per_slot": 1,
                    "base_delay_ms": 0,
                    "max_delay_ms": 0,
                },
            },
            {
                "condition_id": "same-sim-invalidation",
                "phase": "cache_regime",
                "strategy": "cag",
                "config": {"provider": {"kind": "offline"}},
                "epochs": [
                    {"epoch_id": "e1", "snapshot_id": "ep1"},
                    {"epoch_id": "e2", "snapshot_id": "ep2"},
                ],
                "lanes": 1,
                "max_active_lanes": 1,
                "repetitions": 1,
                "query_schedule": ["q01"],
                "evaluator": "eval-v1",
                "cache_regime": {
                    "mode": "prefix_invalidation",
                    "inter_slot_step_seconds": [0.0, 10.0],
                    "split_sessions_on_epoch": False,
                },
                "rate_limit": {"policy": "min-inter-start-ns-v1", "min_inter_start_ns": 0},
                "retry": {
                    "policy": "none",
                    "max_attempts_per_slot": 1,
                    "base_delay_ms": 0,
                    "max_delay_ms": 0,
                },
            },
            {
                "condition_id": "fresh-session-split",
                "phase": "cache_regime",
                "strategy": "cag",
                "config": {"provider": {"kind": "offline"}},
                "epochs": [
                    {"epoch_id": "e1", "snapshot_id": "ep1"},
                    {"epoch_id": "e2", "snapshot_id": "ep2"},
                ],
                "lanes": 1,
                "max_active_lanes": 1,
                "repetitions": 1,
                "query_schedule": ["q01"],
                "evaluator": "eval-v1",
                "cache_regime": {
                    "mode": "cold_session",
                    "inter_slot_step_seconds": [0.0, 10.0],
                    "split_sessions_on_epoch": True,
                },
                "rate_limit": {"policy": "min-inter-start-ns-v1", "min_inter_start_ns": 0},
                "retry": {
                    "policy": "none",
                    "max_attempts_per_slot": 1,
                    "base_delay_ms": 0,
                    "max_delay_ms": 0,
                },
            },
        ],
    }
    plan = _plan_from_dict(tmp_path, plan_data)
    study = run_operational_study(plan, source_root=tmp_path)
    doc = study.to_dict()
    slots = [as_object(s) for s in as_array(doc["slot_ledger"])]

    ttl_slots = [s for s in slots if s["condition_alias"] == "cond-001"]
    assert len(ttl_slots) == 3
    c0 = as_object(ttl_slots[0]["cache"])
    c1 = as_object(ttl_slots[1]["cache"])
    c2 = as_object(ttl_slots[2]["cache"])
    u0 = as_object(c0["usage"])
    u1 = as_object(c1["usage"])
    u2 = as_object(c2["usage"])
    assert c0["attempt"] == 1 and int(u0["write"]) > 0  # type: ignore[arg-type]
    assert c1["attempt"] == 2 and int(u1["read"]) > 0  # type: ignore[arg-type]
    # At +100 +300 = +400s >= 400s exact TTL deadline -> expires and rewrites.
    assert c2["attempt"] == 3 and int(u2["write"]) > 0 and u2["read"] == 0  # type: ignore[arg-type]

    inv_slots = [s for s in slots if s["condition_alias"] == "cond-002"]
    assert as_object(inv_slots[0]["cache"])["session_reset"] is True
    assert as_object(inv_slots[1]["cache"])["session_reset"] is False
    inv1_u = as_object(as_object(inv_slots[1]["cache"])["usage"])
    assert int(inv1_u["write"]) > 0  # type: ignore[arg-type]
    assert (
        as_object(inv_slots[0]["cache"])["prefix_sha256"]
        != as_object(inv_slots[1]["cache"])["prefix_sha256"]
    )

    split_slots = [s for s in slots if s["condition_alias"] == "cond-003"]
    assert as_object(split_slots[0]["cache"])["session_reset"] is True
    assert as_object(split_slots[1]["cache"])["session_reset"] is True


def test_retries_fatal_barrier_interruption_and_deadline_drain(tmp_path: Path) -> None:
    now_ns = [1_000_000_000]
    clock_lock = threading.Lock()

    def clock() -> int:
        with clock_lock:
            return now_ns[0]

    def wait_fn(ns: int) -> None:
        with clock_lock:
            now_ns[0] += ns

    base_cond = {
        "phase": "reliability_recovery",
        "strategy": "full_context",
        "config": {"provider": {"kind": "offline", "authorize_injected_provider": True}},
        "epochs": [{"epoch_id": "e1", "snapshot_id": "s1"}],
        "lanes": 1,
        "max_active_lanes": 1,
        "repetitions": 1,
        "evaluator": "eval-v1",
        "rate_limit": {"policy": "min-inter-start-ns-v1", "min_inter_start_ns": 0},
    }
    plan = _plan_from_dict(
        tmp_path,
        {
            "schema": OPERATIONAL_PLAN_SCHEMA,
            "workload_id": "ref015-reliability",
            "profile_refs": [
                {"scenario_id": "ref-015-high-volume-concurrency", "catalogue_ref": "REF-015"}
            ],
            "snapshots": [
                {
                    "snapshot_id": "s1",
                    "lineage_id": "ref",
                    "epoch": 1,
                    "source_kind": "builtin",
                    "builtin": "ref013-epoch1-v1",
                }
            ],
            "budgets": {
                "max_logical_slots": 50,
                "max_generation_attempts": 50,
                "max_study_deadline_seconds": 100.0,
                "max_admitted_source_bytes": 10_000_000,
            },
            "conditions": [
                base_cond
                | {
                    "condition_id": "retry-recover",
                    "query_schedule": ["q01", "q02"],
                    "retry": {
                        "policy": "capped-exponential-backoff-v1",
                        "max_attempts_per_slot": 3,
                        "base_delay_ms": 50,
                        "max_delay_ms": 200,
                    },
                },
                base_cond
                | {
                    "condition_id": "non-retry-timeout-and-interrupt",
                    "query_schedule": ["q01", "q02", "q03"],
                    "retry": {
                        "policy": "capped-exponential-backoff-v1",
                        "max_attempts_per_slot": 3,
                        "base_delay_ms": 10,
                        "max_delay_ms": 50,
                    },
                },
            ],
        },
    )
    attempts_by_q: dict[str, int] = {}
    q_lock = threading.Lock()

    class _ReliabilityProvider:
        def __init__(self, cfg: ExperimentConfig) -> None:
            self.identity = cfg.provider_identity
            self._offline = OfflineProvider(self.identity)

        def generate(self, request: GenerationRequest) -> GenerationResponse:
            with q_lock:
                k = request.question_text[:25]
                attempts_by_q[k] = attempts_by_q.get(k, 0) + 1
                cnt = attempts_by_q[k]
            wait_fn(5_000_000)  # 5ms attempt execution
            # Condition 1 q01: 429 on first attempt -> succeed on second!
            if "fuel valve" in request.question_text.lower() and cnt == 1:
                raise ProviderError(
                    "rate_limit", retry_after_ns=0, retry_after_status="valid_delta"
                )
            # Condition 2 q01: timeout -> never retried!
            if "fuel valve" in request.question_text.lower() and cnt >= 3:
                raise ProviderError("timeout")
            # Condition 2 q02: KeyboardInterrupt mid-study!
            if "docking permits" in request.question_text.lower() and cnt >= 2:
                raise KeyboardInterrupt
            return self._offline.generate(request)

    study = run_operational_study(
        plan,
        source_root=tmp_path,
        authorization=OperationalAuthorization(authorize_injected_provider=True),
        clock=clock,
        wait_fn=wait_fn,
        provider_factory=lambda cfg: _ReliabilityProvider(cfg),
    )
    assert study.publication_state == "valid_partial"
    doc = study.to_dict()
    totals = as_object(doc["study_totals"])
    assert totals["stop_reason"] == "cooperative_interrupt"
    assert totals["recovered_via_retry_slots"] == 1

    slots = [as_object(s) for s in as_array(doc["slot_ledger"])]
    assert slots[0]["logical_status"] == "completed"
    assert slots[0]["recovered_via_retry"] is True
    assert slots[0]["attempt_count"] == 2
    assert int(slots[0]["logical_service_ns"]) >= 55_000_000  # type: ignore[arg-type]

    # Condition 2 q01 timed out (no retry), q02 interrupted, q03 stopped cleanly.
    c2 = [s for s in slots if s["condition_alias"] == "cond-002"]
    assert c2[0]["logical_status"] == "failed"
    assert c2[0]["logical_reason"] == "ambiguous_timeout"
    assert c2[0]["attempt_count"] == 1
    assert c2[1]["logical_status"] == "interrupted"
    assert c2[2]["logical_status"] in ("interrupted", "unstarted")


def test_fatal_auth_cross_lane_barrier_and_retry_exhaustion_and_deadline(tmp_path: Path) -> None:
    # 1. Cross-lane fatal auth stop barrier + retry exhaustion.
    plan = _plan_from_dict(
        tmp_path,
        {
            "schema": OPERATIONAL_PLAN_SCHEMA,
            "workload_id": "fatal-and-exhaust",
            "profile_refs": [
                {"scenario_id": "ref-015-high-volume-concurrency", "catalogue_ref": "REF-015"}
            ],
            "snapshots": [
                {
                    "snapshot_id": "s1",
                    "lineage_id": "ref",
                    "epoch": 1,
                    "source_kind": "builtin",
                    "builtin": "ref013-epoch1-v1",
                }
            ],
            "budgets": {
                "max_logical_slots": 50,
                "max_generation_attempts": 50,
                "max_study_deadline_seconds": 5.0,
                "max_admitted_source_bytes": 10_000_000,
            },
            "conditions": [
                {
                    "condition_id": "exhaust",
                    "phase": "reliability_recovery",
                    "strategy": "full_context",
                    "config": {
                        "provider": {"kind": "offline", "authorize_injected_provider": True}
                    },
                    "epochs": [{"epoch_id": "e1", "snapshot_id": "s1"}],
                    "lanes": 1,
                    "max_active_lanes": 1,
                    "repetitions": 1,
                    "query_schedule": ["q01"],
                    "evaluator": "eval-v1",
                    "rate_limit": {"policy": "min-inter-start-ns-v1", "min_inter_start_ns": 0},
                    "retry": {
                        "policy": "capped-exponential-backoff-v1",
                        "max_attempts_per_slot": 3,
                        "base_delay_ms": 1,
                        "max_delay_ms": 10,
                    },
                },
                {
                    "condition_id": "fatal-stop",
                    "phase": "reliability_recovery",
                    "strategy": "full_context",
                    "config": {
                        "provider": {"kind": "offline", "authorize_injected_provider": True}
                    },
                    "epochs": [{"epoch_id": "e1", "snapshot_id": "s1"}],
                    "lanes": 3,
                    "max_active_lanes": 1,
                    "repetitions": 1,
                    "query_schedule": ["q01", "q02"],
                    "evaluator": "eval-v1",
                    "rate_limit": {"policy": "min-inter-start-ns-v1", "min_inter_start_ns": 0},
                    "retry": {
                        "policy": "none",
                        "max_attempts_per_slot": 1,
                        "base_delay_ms": 0,
                        "max_delay_ms": 0,
                    },
                },
            ],
        },
    )

    shared_calls = {"n": 0}
    call_lock = threading.Lock()

    class _ExhaustAndAuthProvider:
        def __init__(self, cfg: ExperimentConfig) -> None:
            self.identity = cfg.provider_identity

        def generate(self, request: GenerationRequest) -> GenerationResponse:
            with call_lock:
                shared_calls["n"] += 1
                n = shared_calls["n"]
            if n <= 3:
                raise ProviderError(
                    "rate_limit", retry_after_ns=0, retry_after_status="valid_delta"
                )
            raise ProviderError("authentication")

    now_ns = [0]
    study = run_operational_study(
        plan,
        source_root=tmp_path,
        authorization=OperationalAuthorization(authorize_injected_provider=True),
        clock=lambda: now_ns[0],
        wait_fn=lambda ns: now_ns.__setitem__(0, now_ns[0] + ns),
        provider_factory=lambda cfg: _ExhaustAndAuthProvider(cfg),
    )
    assert study.publication_state == "valid_partial"
    doc = study.to_dict()
    totals = as_object(doc["study_totals"])
    assert totals["stop_reason"] == "fatal_abort"
    slots = [as_object(s) for s in as_array(doc["slot_ledger"])]
    assert slots[0]["logical_reason"] == "retry_exhausted"
    assert slots[0]["attempt_count"] == 3
    # Subsequent unstarted lanes in fatal-stop are skipped due to fatal barrier.
    c2_unstarted = [s for s in slots if s["condition_alias"] == "cond-002" and s["lane_index"] == 2]
    assert all(
        s["logical_status"] == "skipped" and s["logical_reason"] == "fatal_abort"
        for s in c2_unstarted
    )


def test_stale_control_cross_snapshot_and_code_exact_v1_operational(tmp_path: Path) -> None:
    plan = _plan_from_dict(
        tmp_path,
        {
            "schema": OPERATIONAL_PLAN_SCHEMA,
            "workload_id": "stale-and-code-plan",
            "profile_refs": [
                {"scenario_id": "ref-013-frequent-updates", "catalogue_ref": "REF-013"}
            ],
            "snapshots": [
                {
                    "snapshot_id": "ep1",
                    "lineage_id": "civic",
                    "epoch": 1,
                    "source_kind": "builtin",
                    "builtin": "ref013-epoch1-v1",
                    "reference_profile_builtin": "ref013-epoch1-v1",
                },
                {
                    "snapshot_id": "ep2",
                    "lineage_id": "civic",
                    "epoch": 2,
                    "source_kind": "builtin",
                    "builtin": "ref013-epoch2-v1",
                    "reference_profile_builtin": "ref013-epoch2-v1",
                },
                {
                    "snapshot_id": "code1",
                    "lineage_id": "py",
                    "epoch": 1,
                    "source_kind": "builtin",
                    "builtin": "ref007-python-r1-v1",
                    "reference_profile_builtin": "ref007-python-r1-v1",
                    "code_profile_builtin": "ref007-python-r1-v1",
                },
            ],
            "budgets": {
                "max_study_deadline_seconds": 30.0,
                "max_logical_slots": 40,
                "max_generation_attempts": 40,
                "max_admitted_source_bytes": 1048576,
            },
            "conditions": [
                {
                    "condition_id": "stale-v2",
                    "phase": "snapshot_update",
                    "strategy": "full_context",
                    "config": {"provider": {"kind": "offline"}},
                    "epochs": [
                        {"epoch_id": "e1", "snapshot_id": "ep1"},
                        {
                            "epoch_id": "e2-stale",
                            "snapshot_id": "ep1",
                            "eval_snapshot_id": "ep2",
                            "is_stale_control": True,
                        },
                    ],
                    "lanes": 1,
                    "max_active_lanes": 1,
                    "repetitions": 1,
                    "query_schedule": ["q01", "q02"],
                    "evaluator": "eval-v2",
                    "rate_limit": {"policy": "min-inter-start-ns-v1", "min_inter_start_ns": 0},
                    "retry": {
                        "policy": "none",
                        "max_attempts_per_slot": 1,
                        "base_delay_ms": 0,
                        "max_delay_ms": 0,
                    },
                },
                {
                    "condition_id": "stale-v1",
                    "phase": "snapshot_update",
                    "strategy": "full_context",
                    "config": {"provider": {"kind": "offline"}},
                    "epochs": [
                        {
                            "epoch_id": "e1-stale",
                            "snapshot_id": "ep1",
                            "eval_snapshot_id": "ep2",
                            "is_stale_control": True,
                        }
                    ],
                    "lanes": 1,
                    "max_active_lanes": 1,
                    "repetitions": 1,
                    "query_schedule": ["q01", "q04"],
                    "evaluator": "eval-v1",
                    "rate_limit": {"policy": "min-inter-start-ns-v1", "min_inter_start_ns": 0},
                    "retry": {
                        "policy": "none",
                        "max_attempts_per_slot": 1,
                        "base_delay_ms": 0,
                        "max_delay_ms": 0,
                    },
                },
                {
                    "condition_id": "code-cond",
                    "phase": "concurrency_batch",
                    "strategy": "full_context",
                    "config": {"provider": {"kind": "offline"}},
                    "epochs": [{"epoch_id": "c1", "snapshot_id": "code1"}],
                    "lanes": 1,
                    "max_active_lanes": 1,
                    "repetitions": 1,
                    "query_schedule": "dataset_order",
                    "evaluator": "code-exact-v1",
                    "rate_limit": {"policy": "min-inter-start-ns-v1", "min_inter_start_ns": 0},
                    "retry": {
                        "policy": "none",
                        "max_attempts_per_slot": 1,
                        "base_delay_ms": 0,
                        "max_delay_ms": 0,
                    },
                },
            ],
        },
    )
    src_root = tmp_path / "src"
    src_root.mkdir()
    out_dir = tmp_path / "out-stale-code"
    run_operational_study(plan, source_root=src_root, output_dir=out_dir)
    verified = verify_operational_study(out_dir / "study.json", plan=plan, source_root=src_root)
    assert verified.source_binding_tier == "verified_original_sources"
    slots = [as_object(s) for s in as_array(verified.to_dict()["slot_ledger"])]
    assert any(s["evaluation_status"] == "evaluated" for s in slots)


def test_deadline_exceeded_partial_drain_and_retry_attempt_budget_refusal(tmp_path: Path) -> None:
    # Condition schedules 5 slots with synthetic 2s steps against a 4.5s max_wall_seconds.
    plan = _plan_from_dict(
        tmp_path,
        {
            "schema": OPERATIONAL_PLAN_SCHEMA,
            "workload_id": "deadline-drain",
            "profile_refs": [
                {"scenario_id": "ref-015-high-volume-concurrency", "catalogue_ref": "REF-015"}
            ],
            "snapshots": [
                {
                    "snapshot_id": "s1",
                    "lineage_id": "civic",
                    "epoch": 1,
                    "source_kind": "builtin",
                    "builtin": "ref013-epoch1-v1",
                    "reference_profile_builtin": "ref013-epoch1-v1",
                }
            ],
            "budgets": {
                "max_study_deadline_seconds": 4.5,
                "max_logical_slots": 20,
                "max_generation_attempts": 3,
                "max_admitted_source_bytes": 1048576,
                "enforcement": "runtime_admission",
            },
            "conditions": [
                {
                    "condition_id": "deadline-cond",
                    "phase": "concurrency_batch",
                    "strategy": "full_context",
                    "config": {
                        "provider": {"kind": "offline", "authorize_injected_provider": True}
                    },
                    "epochs": [{"epoch_id": "e1", "snapshot_id": "s1"}],
                    "lanes": 1,
                    "max_active_lanes": 1,
                    "repetitions": 1,
                    "query_schedule": ["q01", "q02", "q03", "q04", "q01"],
                    "cache_regime": {
                        "mode": "warm_within_ttl",
                        "inter_slot_step_seconds": [2.0, 2.0, 2.0, 2.0, 2.0],
                    },
                    "evaluator": "eval-v1",
                    "rate_limit": {"policy": "min-inter-start-ns-v1", "min_inter_start_ns": 0},
                    "retry": {
                        "policy": "capped-exponential-backoff-v1",
                        "max_attempts_per_slot": 3,
                        "base_delay_ms": 1,
                        "max_delay_ms": 5,
                    },
                }
            ],
        },
    )

    calls = {"n": 0}
    now_ns = {"t": 1_000_000_000}

    def _op_clock() -> int:
        return now_ns["t"]

    def _op_wait(delta_ns: int) -> None:
        now_ns["t"] += max(0, delta_ns)

    class _RateThenFail:
        def __init__(self, cfg: ExperimentConfig) -> None:
            self.identity = cfg.provider_identity

        def generate(self, request: GenerationRequest) -> GenerationResponse:
            calls["n"] += 1
            # Advance operational clock past max_study_deadline_seconds while retrying.
            now_ns["t"] += 2_000_000_000
            if calls["n"] <= 2:
                raise ProviderError(
                    "rate_limit", retry_after_ns=0, retry_after_status="valid_delta"
                )
            return GenerationResponse(text="ok")

    study = run_operational_study(
        plan,
        source_root=tmp_path,
        authorization=OperationalAuthorization(authorize_injected_provider=True),
        clock=_op_clock,
        wait_fn=_op_wait,
        provider_factory=lambda cfg: _RateThenFail(cfg),
    )
    assert study.publication_state == "valid_partial"
    doc = study.to_dict()
    totals = as_object(doc["study_totals"])
    assert totals["stop_reason"] == "deadline_exceeded"
    conds = [as_object(c) for c in as_array(doc["conditions"])]
    cond0_counts = as_object(conds[0]["counts"])
    assert cond0_counts["completed_slots"] == 1
    assert (
        int(as_number(cond0_counts["interrupted_slots"]))
        + int(as_number(cond0_counts["unstarted_slots"]))
        == 4
    )


def test_cache_clock_isolation_multi_batch_prep_and_child_byte_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contextra.operations as ops_mod
    from contextra.jsonio import OperationsError, canonical, fingerprint

    plan = _plan_from_dict(
        tmp_path,
        {
            "schema": OPERATIONAL_PLAN_SCHEMA,
            "workload_id": "clock-and-multi-prep",
            "profile_refs": [
                {"scenario_id": "ref-014-repeated-query-caching", "catalogue_ref": "REF-014"},
                {"scenario_id": "ref-013-frequent-updates", "catalogue_ref": "REF-013"},
            ],
            "snapshots": [
                {
                    "snapshot_id": "ep1",
                    "lineage_id": "civic",
                    "epoch": 1,
                    "source_kind": "builtin",
                    "builtin": "ref013-epoch1-v1",
                    "reference_profile_builtin": "ref013-epoch1-v1",
                }
            ],
            "budgets": {
                "max_logical_slots": 20,
                "max_generation_attempts": 20,
                "max_study_deadline_seconds": 30.0,
                "max_admitted_source_bytes": 2_000_000,
            },
            "conditions": [
                {
                    "condition_id": "cag-virtual-cache",
                    "phase": "cache_regime",
                    "strategy": "cag",
                    "config": {"provider": {"kind": "offline"}},
                    "epochs": [{"epoch_id": "e1", "snapshot_id": "ep1"}],
                    "lanes": 1,
                    "max_active_lanes": 1,
                    "repetitions": 1,
                    "query_schedule": ["q01", "q02"],
                    "evaluator": "eval-v2",
                    "cache_regime": {
                        "mode": "ttl_expiry_boundary",
                        "inter_slot_step_seconds": [0.0, 400.0],
                        "split_sessions_on_epoch": True,
                    },
                    "rate_limit": {"policy": "min-inter-start-ns-v1", "min_inter_start_ns": 0},
                    "retry": {
                        "policy": "none",
                        "max_attempts_per_slot": 1,
                        "base_delay_ms": 0,
                        "max_delay_ms": 0,
                    },
                },
                {
                    "condition_id": "lexical-multi-batch",
                    "phase": "snapshot_update",
                    "strategy": "lexical_rag",
                    "config": {"provider": {"kind": "offline"}, "rag": {"top_k": 2}},
                    "epochs": [{"epoch_id": "e1", "snapshot_id": "ep1"}],
                    "lanes": 1,
                    "max_active_lanes": 1,
                    "repetitions": 2,
                    "query_schedule": ["q01", "q02", "q01"],
                    "evaluator": "eval-v2",
                    "rate_limit": {"policy": "min-inter-start-ns-v1", "min_inter_start_ns": 0},
                    "retry": {
                        "policy": "none",
                        "max_attempts_per_slot": 1,
                        "base_delay_ms": 0,
                        "max_delay_ms": 0,
                    },
                },
            ],
        },
    )

    src_root = tmp_path / "sources"
    src_root.mkdir()
    out_dir = tmp_path / "study-out"
    study = run_operational_study(plan, source_root=src_root, output_dir=out_dir)
    doc = study.to_dict()
    env = as_object(doc["environment"])
    assert env["clock_kind"] == "monotonic_ns"
    assert env["cache_clock_kind"] == "virtual_step_clock"

    conds = [as_object(c) for c in as_array(doc["conditions"])]
    c0_timing = as_object(conds[0]["timing"])
    # Operational clock did not absorb 400s virtual cache step!
    assert float(as_number(c0_timing["phase_makespan_s"])) < 10.0
    slots_c0 = [
        as_object(s)
        for s in as_array(doc["slot_ledger"])
        if as_object(s)["condition_alias"] == "cond-001"
    ]
    assert as_object(slots_c0[0]["cache"])["activity"] == "write"
    assert as_object(slots_c0[1]["cache"])["activity"] == "write"

    # Every repetition * batch rebuild (2 * 2 = 4) accounted!
    bindings_c1 = [
        as_object(b)
        for b in as_array(doc["child_bundle_bindings"])
        if as_object(b)["condition_alias"] == "cond-002"
    ]
    assert len(bindings_c1) == 4
    lanes_c1 = [
        as_object(ln)
        for ln in as_array(doc["lanes"])
        if as_object(ln)["condition_alias"] == "cond-002"
    ]
    assert lanes_c1[0]["preparation_runs"] == 4
    c1_prep = as_object(conds[1]["preparation"])
    assert c1_prep["preparation_events_started"] == 4
    assert c1_prep["preparations_completed"] == 4

    # Tampering binding preparation metadata and rehashing fails verify_operational_study.
    tamper_dir = tmp_path / "study-tamper-prep"
    import shutil

    shutil.copytree(out_dir, tamper_dir)
    t_json: dict[str, Any] = json.loads((tamper_dir / "study.json").read_text(encoding="utf-8"))
    t_json["child_bundle_bindings"][-1]["prep_ms"] = 999.0
    t_json["content_sha256"] = fingerprint(
        {k: v for k, v in t_json.items() if k not in ("content_sha256", "source_binding_tier")}
    )
    (tamper_dir / "study.json").write_text(canonical(t_json) + "\n", encoding="utf-8")
    m_json: dict[str, Any] = json.loads(
        (tamper_dir / "publication_marker.json").read_text(encoding="utf-8")
    )
    m_json["content_sha256"] = t_json["content_sha256"]
    (tamper_dir / "publication_marker.json").write_text(canonical(m_json), encoding="utf-8")
    with pytest.raises(OperationsError, match="binding preparation"):
        verify_operational_study(tamper_dir / "study.json", plan=plan, source_root=src_root)

    # Retained child byte limit enforced inside worker threads during execution.
    monkeypatch.setattr(ops_mod, "MAX_RETAINED_CHILD_BYTES", 200)
    with pytest.raises(OperationsError, match="retained child bundle bytes"):
        run_operational_study(plan, source_root=src_root)


def test_soft_deadline_overshoot_drain_valid_partial_accepted_while_hard_budget_blocked(
    tmp_path: Path,
) -> None:
    plan = _plan_from_dict(
        tmp_path,
        {
            "schema": OPERATIONAL_PLAN_SCHEMA,
            "workload_id": "soft-deadline-drain",
            "profile_refs": [
                {"scenario_id": "ref-014-repeated-query-caching", "catalogue_ref": "REF-014"}
            ],
            "snapshots": [
                {
                    "snapshot_id": "ep1",
                    "lineage_id": "civic",
                    "epoch": 1,
                    "source_kind": "builtin",
                    "builtin": "ref013-epoch1-v1",
                }
            ],
            "budgets": {
                "max_logical_slots": 20,
                "max_generation_attempts": 20,
                "max_study_deadline_seconds": 1.0,
                "max_admitted_source_bytes": 1_000_000,
            },
            "conditions": [
                {
                    "condition_id": "c-slow-drain",
                    "phase": "reliability_recovery",
                    "strategy": "full_context",
                    "config": {
                        "strategies": {"enabled": ["full_context"]},
                        "provider": {
                            "kind": "offline",
                            "authorize_injected_provider": True,
                        },
                        "generation": {"temperature": 0.0, "max_output_tokens": 64},
                    },
                    "epochs": [{"epoch_id": "ep1", "snapshot_id": "ep1"}],
                    "lanes": 1,
                    "max_active_lanes": 1,
                    "repetitions": 1,
                    "query_schedule": ["q01", "q02"],
                    "evaluator": "eval-v1",
                    "rate_limit": {"policy": "min-inter-start-ns-v1", "min_inter_start_ns": 0},
                    "retry": {
                        "policy": "none",
                        "max_attempts_per_slot": 1,
                        "base_delay_ms": 0,
                        "max_delay_ms": 0,
                    },
                }
            ],
        },
    )

    now_ns = [0]

    class _SlowFirstSlotProvider:
        def __init__(self, cfg: ExperimentConfig) -> None:
            self.identity = cfg.provider_identity
            self._offline = OfflineProvider(cfg.provider_identity)

        def generate(self, request: GenerationRequest) -> GenerationResponse:
            now_ns[0] += 1_500_000_000
            return self._offline.generate(request)

    src_root = tmp_path / "src"
    src_root.mkdir()
    out_dir = tmp_path / "soft-drain-out"
    study = run_operational_study(
        plan,
        source_root=src_root,
        output_dir=out_dir,
        authorization=OperationalAuthorization(authorize_injected_provider=True),
        clock=lambda: now_ns[0],
        wait_fn=lambda ns: now_ns.__setitem__(0, now_ns[0] + ns),
        provider_factory=lambda cfg: _SlowFirstSlotProvider(cfg),
    )
    assert study.publication_state == "valid_partial"
    totals = as_object(study.to_dict()["study_totals"])
    assert totals["stop_reason"] == "deadline_exceeded"
    assert int(as_number(totals["deadline_overshoot_ns"])) > 0
    assert totals["slot_overshoot"] == 0
    assert totals["attempt_overshoot"] == 0

    standalone = load_operational_study(out_dir / "study.json")
    verified = verify_operational_study(out_dir / "study.json", plan=plan, source_root=src_root)
    assert standalone.publication_state == "valid_partial"
    assert verified.publication_state == "valid_partial"
