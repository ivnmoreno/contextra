from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from contextra.dataset import (
    Dataset,
    Document,
    QuestionAnnotation,
    load_builtin_dataset,
)
from contextra.jsonio import OperationsError, fingerprint
from contextra.operational_model import (
    OPERATIONAL_PLAN_SCHEMA,
    compute_snapshot_diff,
    parse_operational_plan_mapping,
    parse_operational_plan_text,
    validate_external_authorizations,
    validate_operational_study_payload,
)
from contextra.operations import (
    OPERATIONAL_STUDY_SCHEMA,
    load_operational_plan,
    run_operational_study,
)
from contextra.providers import AuthorizationError


def _valid_plan_dict(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema": OPERATIONAL_PLAN_SCHEMA,
        "workload_id": "op-unit-plan",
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
            "max_logical_slots": 100,
            "max_generation_attempts": 200,
            "max_study_deadline_seconds": 60.0,
            "max_admitted_source_bytes": 10_000_000,
            "enforcement": "preflight_and_admission",
        },
        "conditions": [
            {
                "condition_id": "c-fc",
                "phase": "snapshot_update",
                "strategy": "full_context",
                "config": {"provider": {"kind": "offline"}},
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
        ],
    }
    base.update(overrides)
    return base


def test_plan_schema_strict_json_ceilings_and_compatibility_matrix() -> None:
    parsed = parse_operational_plan_text(json.dumps(_valid_plan_dict()))
    assert parsed.schema == OPERATIONAL_PLAN_SCHEMA

    # Unknown keys, duplicate keys, NaN, bool-as-int, secret keys, traversal paths.
    bad_unknown = _valid_plan_dict(unexpected="x")
    with pytest.raises(OperationsError):
        parse_operational_plan_mapping(bad_unknown)

    dup_text = '{"schema":"contextra.operational-plan/1","schema":"contextra.operational-plan/1"}'
    with pytest.raises(OperationsError):
        parse_operational_plan_text(dup_text)

    with pytest.raises(OperationsError):
        parse_operational_plan_text('{"schema": NaN}')

    bad_bool_int = _valid_plan_dict()
    bad_bool_int["conditions"][0]["lanes"] = True
    with pytest.raises(OperationsError):
        parse_operational_plan_mapping(bad_bool_int)

    bad_secret = _valid_plan_dict()
    bad_secret["conditions"][0]["config"] = {"provider": {"kind": "offline"}, "api_key": "SECRET"}
    with pytest.raises(OperationsError):
        parse_operational_plan_mapping(bad_secret)

    bad_traversal = _valid_plan_dict(pricing_path="../outside.json")
    with pytest.raises(OperationsError):
        parse_operational_plan_mapping(bad_traversal)

    # Arithmetic overflow / cumulative product ceilings (> 10_000 scheduled slots).
    huge_sched = _valid_plan_dict()
    huge_sched["budgets"]["enforcement"] = "preflight_and_admission"
    huge_sched["budgets"]["max_logical_slots"] = 10_000
    huge_sched["budgets"]["max_generation_attempts"] = 30_000
    huge_sched["conditions"][0]["lanes"] = 100
    huge_sched["conditions"][0]["max_active_lanes"] = 16
    huge_sched["conditions"][0]["repetitions"] = 64
    huge_sched["conditions"][0]["query_schedule"] = ["q01", "q02"]  # 100*2*64*2 = 25_600 > 10_000
    with pytest.raises(OperationsError):
        parse_operational_plan_mapping(huge_sched)

    # Compatibility exclusions:
    # 1. schema_version == 2 (result/5).
    p_v5 = _valid_plan_dict()
    p_v5["conditions"][0]["config"] = {"schema_version": 2, "provider": {"kind": "offline"}}
    with pytest.raises(OperationsError, match="schema_version 2"):
        parse_operational_plan_mapping(p_v5)

    # 2. Retry-enabled CAG.
    p_cag_retry = _valid_plan_dict()
    p_cag_retry["conditions"][0]["strategy"] = "cag"
    p_cag_retry["conditions"][0]["retry"] = {
        "policy": "capped-exponential-backoff-v1",
        "max_attempts_per_slot": 2,
        "base_delay_ms": 10,
        "max_delay_ms": 100,
    }
    with pytest.raises(OperationsError, match="CAG"):
        parse_operational_plan_mapping(p_cag_retry)

    # 3. Concurrent CAG.
    p_cag_conc = _valid_plan_dict()
    p_cag_conc["conditions"][0]["strategy"] = "cag"
    p_cag_conc["conditions"][0]["lanes"] = 2
    p_cag_conc["conditions"][0]["max_active_lanes"] = 2
    with pytest.raises(OperationsError, match="CAG"):
        parse_operational_plan_mapping(p_cag_conc)

    # 4. External anthropic provider.
    p_anth = _valid_plan_dict()
    p_anth["conditions"][0]["config"] = {
        "provider": {
            "kind": "anthropic",
            "anthropic": {
                "model": "claude-sonnet-5-5",
                "api_key_env": "ANTHROPIC_API_KEY",
                "authorize_external_requests": False,
            },
        }
    }
    with pytest.raises(OperationsError, match="anthropic"):
        parse_operational_plan_mapping(p_anth)

    # 5. Remote embeddings in dense_rag.
    p_emb = _valid_plan_dict()
    p_emb["conditions"][0]["strategy"] = "dense_rag"
    p_emb["conditions"][0]["config"] = {
        "provider": {"kind": "offline"},
        "embedding": {
            "kind": "openai_compatible",
            "openai_compatible": {"base_url": "https://emb.example/v1", "model": "text-emb"},
        },
    }
    with pytest.raises(OperationsError, match="remote embeddings"):
        parse_operational_plan_mapping(p_emb)


def test_external_auth_preflight_blocks_calls_when_any_layer_missing() -> None:
    ext_plan = parse_operational_plan_mapping(
        {
            "schema": OPERATIONAL_PLAN_SCHEMA,
            "workload_id": "op-ext-check",
            "profile_refs": [
                {"scenario_id": "ref-015-high-volume-concurrency", "catalogue_ref": "REF-015"}
            ],
            "snapshots": [
                {
                    "snapshot_id": "s1",
                    "lineage_id": "base",
                    "epoch": 1,
                    "source_kind": "builtin",
                    "builtin": "reference-v1",
                }
            ],
            "budgets": {
                "max_logical_slots": 10,
                "max_generation_attempts": 20,
                "max_study_deadline_seconds": 30.0,
                "max_admitted_source_bytes": 1_000_000,
            },
            "conditions": [
                {
                    "condition_id": "ext",
                    "phase": "reliability_recovery",
                    "strategy": "full_context",
                    "config": {
                        "provider": {
                            "kind": "openai_compatible",
                            "openai_compatible": {
                                "base_url": "http://127.0.0.1:9999/v1/chat/completions",
                                "model": "m",
                                "authorize_external_requests": True,
                                "authorize_loopback_http": True,
                            },
                        }
                    },
                    "epochs": [{"epoch_id": "e1", "snapshot_id": "s1"}],
                    "lanes": 1,
                    "max_active_lanes": 1,
                    "repetitions": 1,
                    "query_schedule": "dataset_order",
                    "evaluator": "eval-v1",
                    "rate_limit": {"policy": "min-inter-start-ns-v1", "min_inter_start_ns": 0},
                    "retry": {
                        "policy": "capped-exponential-backoff-v1",
                        "max_attempts_per_slot": 2,
                        "base_delay_ms": 1,
                        "max_delay_ms": 10,
                    },
                    "external_disclosure": {
                        "authorize_external_requests": True,
                        "authorize_corpus_transmission": True,
                        "authorize_repeated_sends": True,
                        "authorize_loopback_http": True,
                    },
                }
            ],
        }
    )

    with pytest.raises(AuthorizationError):
        validate_external_authorizations(
            ext_plan,
            authorize_external_requests=False,
            authorize_corpus_transmission=True,
            authorize_repeated_sends=True,
            authorize_loopback_http=True,
            authorize_injected_provider=False,
            has_provider_factory=False,
            has_embedding_factory=False,
        )
    with pytest.raises(AuthorizationError):
        validate_external_authorizations(
            ext_plan,
            authorize_external_requests=True,
            authorize_corpus_transmission=True,
            authorize_repeated_sends=False,
            authorize_loopback_http=True,
            authorize_injected_provider=False,
            has_provider_factory=False,
            has_embedding_factory=False,
        )
    with pytest.raises(AuthorizationError):
        validate_external_authorizations(
            ext_plan,
            authorize_external_requests=True,
            authorize_corpus_transmission=True,
            authorize_repeated_sends=True,
            authorize_loopback_http=False,
            authorize_injected_provider=False,
            has_provider_factory=False,
            has_embedding_factory=False,
        )


def test_snapshot_diff_add_mod_del_metadata_order_annotations_and_swapped(tmp_path: Path) -> None:
    d1 = load_builtin_dataset("ref013-epoch1-v1")
    d2 = load_builtin_dataset("ref013-epoch2-v1")
    diff = compute_snapshot_diff(
        d1,
        d2,
        prev_alias="snap-001",
        curr_alias="snap-002",
        condition_alias="cond-001",
        prev_epoch_alias="ep-001",
        curr_epoch_alias="ep-002",
    )
    assert diff["added_doc_count"] == 1
    assert diff["removed_doc_count"] == 1
    assert diff["changed_content_doc_count"] == 1
    assert diff["unchanged_doc_count"] == 2
    assert diff["corpus_content_changed"] is True
    assert diff["annotations_only_changed"] is False

    # Same snapshot no-change control.
    same = compute_snapshot_diff(
        d1,
        d1,
        prev_alias="snap-001",
        curr_alias="snap-001",
        condition_alias="cond-001",
        prev_epoch_alias="ep-001",
        curr_epoch_alias="ep-002",
    )
    assert same["corpus_content_changed"] is False
    assert same["corpus_order_changed"] is False
    assert same["annotations_only_changed"] is False

    # Order-only change.
    d1_reordered = Dataset(
        manifest=d1.manifest,
        corpus=tuple(reversed(d1.corpus)),
        questions=d1.questions,
        annotations=d1.annotations,
    )
    ord_diff = compute_snapshot_diff(
        d1,
        d1_reordered,
        prev_alias="snap-001",
        curr_alias="snap-002",
        condition_alias="cond-001",
        prev_epoch_alias="ep-001",
        curr_epoch_alias="ep-002",
    )
    assert ord_diff["corpus_order_changed"] is True
    assert ord_diff["corpus_content_changed"] is False
    assert ord_diff["unchanged_doc_count"] == 4

    # Metadata-only change.
    doc0 = d1.corpus[0]
    mod_meta_doc = Document(
        id=doc0.id,
        text=doc0.text,
        title=doc0.title,
        metadata_json='{"rev": 2}',
        _metadata_supplied=True,
    )
    d1_meta = Dataset(
        manifest=d1.manifest,
        corpus=(mod_meta_doc, *d1.corpus[1:]),
        questions=d1.questions,
        annotations=d1.annotations,
    )
    meta_diff = compute_snapshot_diff(
        d1,
        d1_meta,
        prev_alias="snap-001",
        curr_alias="snap-002",
        condition_alias="cond-001",
        prev_epoch_alias="ep-001",
        curr_epoch_alias="ep-002",
    )
    assert meta_diff["changed_metadata_only_doc_count"] == 1
    assert meta_diff["corpus_metadata_changed"] is True
    assert meta_diff["corpus_content_changed"] is False

    # Annotation-only change.
    ann0 = d1.annotations[0]
    mod_ann = QuestionAnnotation(
        question_id=ann0.question_id,
        answerable=ann0.answerable,
        expected_answers=("grey binder", "main binder"),
        evidence=ann0.evidence,
        category=ann0.category,
    )
    d1_ann = Dataset(
        manifest=d1.manifest,
        corpus=d1.corpus,
        questions=d1.questions,
        annotations=(mod_ann, *d1.annotations[1:]),
    )
    ann_diff = compute_snapshot_diff(
        d1,
        d1_ann,
        prev_alias="snap-001",
        curr_alias="snap-002",
        condition_alias="cond-001",
        prev_epoch_alias="ep-001",
        curr_epoch_alias="ep-002",
    )
    assert ann_diff["annotations_only_changed"] is True
    assert ann_diff["corpus_content_changed"] is False

    # Swapped snapshot progression without is_stale_control=True is rejected.
    swapped = _valid_plan_dict()
    swapped["conditions"][0]["epochs"] = [
        {"epoch_id": "e1", "snapshot_id": "ep2"},
        {"epoch_id": "e2", "snapshot_id": "ep1"},
    ]
    with pytest.raises(OperationsError, match="regressed"):
        parse_operational_plan_mapping(swapped)

    swapped["conditions"][0]["epochs"][1]["is_stale_control"] = True
    assert parse_operational_plan_mapping(swapped).workload_id == "op-unit-plan"


def test_coherent_rehash_tamper_rejected_standalone(tmp_path: Path) -> None:
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(_valid_plan_dict()), encoding="utf-8")
    plan = load_operational_plan(plan_file)
    study = run_operational_study(plan, source_root=tmp_path)

    payload = study.to_dict()
    assert payload["schema"] == OPERATIONAL_STUDY_SCHEMA
    validate_operational_study_payload(payload)

    # Tamper a derived metric AND coherently recompute content_sha256 -> still rejected!
    tampered: dict[str, Any] = copy.deepcopy(payload)
    tampered["conditions"][0]["counts"]["completed_slots"] = 999
    tampered["content_sha256"] = fingerprint(
        {k: v for k, v in tampered.items() if k not in ("content_sha256", "source_binding_tier")}
    )
    with pytest.raises(OperationsError, match="disagrees with ledger recomputation"):
        validate_operational_study_payload(tampered)


def test_operational_plan_validation_matrix_and_authorizations() -> None:
    with pytest.raises(OperationsError):
        parse_operational_plan_text("[]")
    with pytest.raises(OperationsError):
        parse_operational_plan_text('{"schema": "bad"}')

    # Invalid extra key, missing pricing, bad limits, invalid provider compatibility.
    bad_extra = _valid_plan_dict(unexpected_top_key=1)
    with pytest.raises(OperationsError):
        parse_operational_plan_mapping(bad_extra)

    bad_cag_retry = _valid_plan_dict()
    bad_cag_retry["conditions"][0]["strategy"] = "cag"
    bad_cag_retry["conditions"][0]["retry"] = {
        "policy": "capped-exponential-backoff-v1",
        "max_attempts_per_slot": 2,
        "base_delay_ms": 1,
        "max_delay_ms": 10,
    }
    with pytest.raises(OperationsError, match="CAG"):
        parse_operational_plan_mapping(bad_cag_retry)

    bad_cag_conc = _valid_plan_dict()
    bad_cag_conc["conditions"][0]["strategy"] = "cag"
    bad_cag_conc["conditions"][0]["lanes"] = 2
    bad_cag_conc["conditions"][0]["max_active_lanes"] = 2
    with pytest.raises(OperationsError, match="concurrent CAG excluded"):
        parse_operational_plan_mapping(bad_cag_conc)

    bad_anthropic = _valid_plan_dict()
    bad_anthropic["conditions"][0]["config"] = {"provider": {"kind": "anthropic"}}
    with pytest.raises(OperationsError, match="anthropic"):
        parse_operational_plan_mapping(bad_anthropic)

    bad_remote_emb = _valid_plan_dict()
    bad_remote_emb["conditions"][0]["strategy"] = "dense_rag"
    bad_remote_emb["conditions"][0]["config"] = {
        "provider": {"kind": "offline"},
        "embedding": {"kind": "openai_compatible", "base_url": "https://api.example.com/v1"},
    }
    with pytest.raises(OperationsError, match="remote embeddings"):
        parse_operational_plan_mapping(bad_remote_emb)

    bad_eval_snap = _valid_plan_dict()
    bad_eval_snap["conditions"][0]["epochs"][0]["eval_snapshot_id"] = "does_not_exist"
    with pytest.raises(OperationsError, match="eval_snapshot_id"):
        parse_operational_plan_mapping(bad_eval_snap)

    # Loopback IPv6/localhost URL authorization vs HTTPS external authorization.
    parsed_loop = parse_operational_plan_mapping(
        _valid_plan_dict(
            conditions=[
                {
                    "condition_id": "loop",
                    "phase": "concurrency_batch",
                    "strategy": "full_context",
                    "config": {
                        "provider": {
                            "kind": "openai_compatible",
                            "openai_compatible": {
                                "base_url": "http://[::1]:8080/v1/chat/completions",
                                "model": "demo-model",
                                "authorize_external_requests": True,
                                "authorize_loopback_http": True,
                            },
                        }
                    },
                    "epochs": [{"epoch_id": "e1", "snapshot_id": "ep1"}],
                    "lanes": 1,
                    "max_active_lanes": 1,
                    "repetitions": 1,
                    "query_schedule": ["q01", "q01"],
                    "evaluator": "eval-v1",
                    "rate_limit": {"policy": "min-inter-start-ns-v1", "min_inter_start_ns": 0},
                    "retry": {
                        "policy": "capped-exponential-backoff-v1",
                        "max_attempts_per_slot": 2,
                        "base_delay_ms": 0,
                        "max_delay_ms": 10,
                    },
                    "external_disclosure": {
                        "authorize_external_requests": True,
                        "authorize_corpus_transmission": True,
                        "authorize_repeated_sends": True,
                        "authorize_loopback_http": True,
                    },
                }
            ]
        )
    )
    with pytest.raises(AuthorizationError):
        validate_external_authorizations(
            parsed_loop,
            authorize_external_requests=False,
            authorize_corpus_transmission=False,
            authorize_repeated_sends=False,
            authorize_loopback_http=False,
            authorize_injected_provider=False,
            has_provider_factory=False,
            has_embedding_factory=False,
        )
    with pytest.raises(AuthorizationError):
        validate_external_authorizations(
            parsed_loop,
            authorize_external_requests=True,
            authorize_loopback_http=False,
            authorize_corpus_transmission=True,
            authorize_repeated_sends=True,
            authorize_injected_provider=False,
            has_provider_factory=False,
            has_embedding_factory=False,
        )
    validate_external_authorizations(
        parsed_loop,
        authorize_external_requests=True,
        authorize_loopback_http=True,
        authorize_corpus_transmission=True,
        authorize_repeated_sends=True,
        authorize_injected_provider=False,
        has_provider_factory=False,
        has_embedding_factory=False,
    )
    with pytest.raises(AuthorizationError):
        validate_external_authorizations(
            parsed_loop,
            authorize_external_requests=True,
            authorize_loopback_http=True,
            authorize_corpus_transmission=False,
            authorize_repeated_sends=True,
            authorize_injected_provider=False,
            has_provider_factory=False,
            has_embedding_factory=False,
        )
    with pytest.raises(AuthorizationError):
        validate_external_authorizations(
            parsed_loop,
            authorize_external_requests=True,
            authorize_loopback_http=True,
            authorize_corpus_transmission=True,
            authorize_repeated_sends=False,
            authorize_injected_provider=False,
            has_provider_factory=False,
            has_embedding_factory=False,
        )


def test_compute_snapshot_diff_unchanged_and_study_tamper_modes(tmp_path: Path) -> None:
    d1 = load_builtin_dataset("ref013-epoch1-v1")
    same_diff = compute_snapshot_diff(
        d1,
        d1,
        prev_alias="snap-001",
        curr_alias="snap-001",
        condition_alias="cond-001",
        prev_epoch_alias="ep-001",
        curr_epoch_alias="ep-002",
    )
    assert same_diff["unchanged_doc_count"] == len(d1.corpus)
    assert same_diff["corpus_content_changed"] is False

    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(_valid_plan_dict()), encoding="utf-8")
    study = run_operational_study(load_operational_plan(plan_file), source_root=tmp_path)
    payload = study.to_dict()

    bad_totals: dict[str, Any] = copy.deepcopy(payload)
    bad_totals["study_totals"]["completed_slots"] = 999
    with pytest.raises(OperationsError, match="content_sha256"):
        validate_operational_study_payload(bad_totals)

    bad_hash: dict[str, Any] = copy.deepcopy(payload)
    bad_hash["content_sha256"] = "0" * 64
    with pytest.raises(OperationsError, match="content_sha256"):
        validate_operational_study_payload(bad_hash)


def test_rehashed_study_validation_rejects_domain_order_interval_usage_and_economics(
    tmp_path: Path,
) -> None:
    from contextra.jsonio import canonical

    def _rehash(doc: dict[str, Any]) -> dict[str, Any]:
        out = copy.deepcopy(doc)
        out["content_sha256"] = fingerprint(
            {k: v for k, v in out.items() if k not in ("content_sha256", "source_binding_tier")}
        )
        canonical(out)
        return out

    plan_obj = _valid_plan_dict()
    plan_obj["conditions"][0]["lanes"] = 2
    plan_obj["conditions"][0]["max_active_lanes"] = 2
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(plan_obj), encoding="utf-8")
    base: Any = run_operational_study(
        load_operational_plan(plan_file), source_root=tmp_path
    ).to_dict()

    # 1. Non-canonical slot_ledger order even after rehash.
    tamper_order = copy.deepcopy(base)
    tamper_order["slot_ledger"][0], tamper_order["slot_ledger"][1] = (
        tamper_order["slot_ledger"][1],
        tamper_order["slot_ledger"][0],
    )
    with pytest.raises(OperationsError):
        validate_operational_study_payload(_rehash(tamper_order))

    # 2. Invalid environment types (boolean limit and wrong cache_clock_kind).
    tamper_env = copy.deepcopy(base)
    tamper_env["environment"]["limits"]["max_active_lanes"] = True
    with pytest.raises(OperationsError):
        validate_operational_study_payload(_rehash(tamper_env))

    tamper_cclk = copy.deepcopy(base)
    tamper_cclk["environment"]["cache_clock_kind"] = "bogus_clock"
    with pytest.raises(OperationsError):
        validate_operational_study_payload(_rehash(tamper_cclk))

    # 3. Attempt outside lane interval & malformed usage object.
    tamper_ts = copy.deepcopy(base)
    tamper_ts["attempt_ledger"][0]["finish_ns"] = tamper_ts["lanes"][0]["finish_ns"] + 1_000_000
    with pytest.raises(OperationsError):
        validate_operational_study_payload(_rehash(tamper_ts))

    tamper_usage = copy.deepcopy(base)
    tamper_usage["attempt_ledger"][0]["usage"] = {"input_tokens": -1, "output_tokens": 5}
    with pytest.raises(OperationsError):
        validate_operational_study_payload(_rehash(tamper_usage))

    # 4. Cross-lane question alias mismatch & quality_success contradicting evaluator outcome.
    tamper_q = copy.deepcopy(base)
    for row in tamper_q["slot_ledger"]:
        if row["lane_index"] == 1:
            row["question_alias"] = "q-004"
            break
    with pytest.raises(OperationsError):
        validate_operational_study_payload(_rehash(tamper_q))

    tamper_eval = copy.deepcopy(base)
    tamper_eval["slot_ledger"][0]["quality_success"] = not bool(
        tamper_eval["slot_ledger"][0]["quality_success"]
    )
    with pytest.raises(OperationsError):
        validate_operational_study_payload(_rehash(tamper_eval))

    # 5. Offline attempt falsely claiming transport_entered=True.
    tamper_http = copy.deepcopy(base)
    tamper_http["attempt_ledger"][0]["transport_entered"] = True
    with pytest.raises(OperationsError):
        validate_operational_study_payload(_rehash(tamper_http))

    # 6. Economics tampering even without pricing: corrupt components sum vs known_subtotal.
    pricing_file = tmp_path / "pricing.json"
    pricing_file.write_text(
        json.dumps(
            {
                "schema": "contextra.pricing/2",
                "pricing_id": "unit-p",
                "version": "1.0.0",
                "effective_date": "2026-12-08",
                "currency": "USD",
                "basis_kind": "uniform_hypothetical",
                "basis_description": "Unit economics tamper check",
                "excluded_categories": [],
                "excluded_triggers": ["query_started", "configured_strategy_workload"],
                "token_rates": {
                    "corpus_embeddings": {
                        "unit": "per_million_tokens",
                        "state": "known",
                        "rate": "0.10",
                    },
                    "query_embeddings": {
                        "unit": "per_million_tokens",
                        "state": "known",
                        "rate": "0.10",
                    },
                    "generation_input": {
                        "unit": "per_million_tokens",
                        "state": "known",
                        "rate": "1.00",
                    },
                    "generation_output": {
                        "unit": "per_million_tokens",
                        "state": "known",
                        "rate": "2.00",
                    },
                    "generation_cache_write": {
                        "unit": "per_million_tokens",
                        "state": "known",
                        "rate": "2.5",
                    },
                    "generation_cache_read": {
                        "unit": "per_million_tokens",
                        "state": "known",
                        "rate": "0.25",
                    },
                },
                "fixed_charges": [],
            }
        ),
        encoding="utf-8",
    )
    pplan = _valid_plan_dict()
    pplan["pricing_path"] = "pricing.json"
    pfile = tmp_path / "pplan.json"
    pfile.write_text(json.dumps(pplan), encoding="utf-8")
    priced_doc: Any = run_operational_study(
        load_operational_plan(pfile), source_root=tmp_path
    ).to_dict()
    tamper_econ = copy.deepcopy(priced_doc)
    tamper_econ["conditions"][0]["economics"]["components"]["generation_ordinary"] = "9.999"
    with pytest.raises(OperationsError, match="components sum"):
        validate_operational_study_payload(_rehash(tamper_econ))


def test_attempt_lifecycle_closed_vocabs_and_budget_publication_invariants(tmp_path: Path) -> None:
    from contextra.operational_model import (
        derive_study_totals,
        recompute_condition_summary_from_ledgers,
    )

    def _recompute_rehash(
        doc: dict[str, Any],
        *,
        keep_max_slots: int | None = None,
        keep_max_attempts: int | None = None,
    ) -> dict[str, Any]:
        out = copy.deepcopy(doc)
        cond0 = out["conditions"][0]
        recomp = recompute_condition_summary_from_ledgers(
            condition_alias=cond0["condition_alias"],
            strategy=cond0["strategy"],
            evaluator=cond0["evaluator"],
            lanes_rows=out["lanes"],
            slot_rows=out["slot_ledger"],
            attempt_rows=out["attempt_ledger"],
            pricing=None,
            provider_identity=None,
            embedding_identity=None,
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
            cond0[sec] = recomp[sec]
        tot = out["study_totals"]
        out["study_totals"] = derive_study_totals(
            out["conditions"],
            lanes=out["lanes"],
            budget_slot_exhausted=tot["budget_slot_exhausted"],
            budget_attempt_exhausted=tot["budget_attempt_exhausted"],
            stop_reason=tot["stop_reason"],
            max_logical_slots=keep_max_slots or tot["max_logical_slots"],
            max_generation_attempts=keep_max_attempts or tot["max_generation_attempts"],
            max_study_deadline_seconds=tot["max_study_deadline_seconds"],
        )
        out["content_sha256"] = fingerprint(
            {k: v for k, v in out.items() if k not in ("content_sha256", "source_binding_tier")}
        )
        return out

    plan_obj = _valid_plan_dict()
    plan_file = tmp_path / "plan-round2-unit.json"
    plan_file.write_text(json.dumps(plan_obj), encoding="utf-8")
    base: Any = run_operational_study(
        load_operational_plan(plan_file), source_root=tmp_path
    ).to_dict()

    # Completed attempt cannot carry any failure/retry metadata or arbitrary values.
    attempt_mutations: list[tuple[dict[str, Any], str]] = [
        ({"failure_category": "PRIVATE_CANARY"}, "failure_category"),
        ({"failure_category": "timeout"}, "failure"),
        ({"exhaustion_reason": "CUSTOM_EXHAUSTION"}, "exhaustion_reason"),
        ({"retry_decision": "declined_not_retryable"}, "failure or retry metadata"),
        ({"planned_backoff_ns": 100}, "failure or retry metadata"),
        ({"retry_after_status": "valid_delta", "retry_after_ns": 0}, "failure or retry metadata"),
        (
            {"attempt_origin": "local_pre_send", "usage": None, "cache_usage": None},
            "local_pre_send",
        ),
        ({"transport_entered": True}, "transport_entered"),
        ({"provider_invoked": False}, "non-invoked"),
        ({"status": "failed", "failure_category": None}, "requires failure_category"),
        (
            {
                "status": "failed",
                "failure_category": "rate_limit",
                "retry_decision": "not_applicable",
            },
            "not_applicable",
        ),
        (
            {
                "status": "failed",
                "failure_category": "timeout",
                "retry_decision": "declined_exhausted",
                "exhaustion_reason": "declined_exhausted",
            },
            "retryable",
        ),
        (
            {
                "status": "failed",
                "failure_category": "rate_limit",
                "retry_after_status": "absent",
                "retry_after_ns": 5,
                "retry_decision": "declined_not_retryable",
            },
            "retry_after_ns",
        ),
        (
            {
                "status": "interrupted",
                "failure_category": "timeout",
                "usage": None,
                "cache_usage": None,
                "retry_decision": "declined_stop_requested",
                "exhaustion_reason": "declined_stop_requested",
            },
            "interrupted",
        ),
    ]
    for patch_dict, err_match in attempt_mutations:
        mut = copy.deepcopy(base)
        mut["attempt_ledger"][0].update(patch_dict)
        if patch_dict.get("status") == "interrupted":
            mut["slot_ledger"][0]["logical_status"] = "interrupted"
            mut["slot_ledger"][0]["logical_reason"] = "cooperative_interrupt"
            mut["slot_ledger"][0]["logical_service_ns"] = None
            mut["publication_state"] = "valid_partial"
        elif patch_dict.get("status") == "failed":
            mut["slot_ledger"][0]["logical_status"] = "failed"
            mut["slot_ledger"][0]["logical_reason"] = "provider_failure"
            mut["slot_ledger"][0]["logical_service_ns"] = None
        with pytest.raises(OperationsError, match=err_match):
            validate_operational_study_payload(_recompute_rehash(mut))

    # Closed vocabularies in environment, limitations, and evaluation_outcome.
    for field_name, bad_val in (
        ("python_version", "CANARY_PY"),
        ("platform", "PRIVATE_OS"),
        ("contextra_version", "SECRET_VER"),
    ):
        env_mut = copy.deepcopy(base)
        env_mut["environment"][field_name] = bad_val
        with pytest.raises(OperationsError, match=field_name):
            validate_operational_study_payload(_recompute_rehash(env_mut))

    lim_mut = copy.deepcopy(base)
    lim_mut["limitations"].append("INJECTED_LIMITATION")
    with pytest.raises(OperationsError, match="limitations"):
        validate_operational_study_payload(_recompute_rehash(lim_mut))

    eval_mut = copy.deepcopy(base)
    eval_mut["slot_ledger"][0]["evaluation_outcome"] = "partial_component_match"
    with pytest.raises(OperationsError, match="quality_success"):
        validate_operational_study_payload(_recompute_rehash(eval_mut))

    # Publication state and stop/budget invariants.
    complete_fatal = copy.deepcopy(base)
    complete_fatal["study_totals"]["stop_reason"] = "fatal_abort"
    with pytest.raises(OperationsError, match="fatal_abort|complete"):
        validate_operational_study_payload(_recompute_rehash(complete_fatal))

    spurious_partial = copy.deepcopy(base)
    spurious_partial["publication_state"] = "valid_partial"
    with pytest.raises(OperationsError, match="valid_partial"):
        validate_operational_study_payload(_recompute_rehash(spurious_partial))

    hard_att_over = _recompute_rehash(base, keep_max_attempts=1)
    assert hard_att_over["study_totals"]["consumed_attempt_permits"] > 1
    assert hard_att_over["study_totals"]["attempt_overshoot"] > 0
    with pytest.raises(OperationsError, match="hard generation attempt budget overshoot"):
        validate_operational_study_payload(hard_att_over)

    hard_slot_over = _recompute_rehash(base, keep_max_slots=1)
    assert hard_slot_over["study_totals"]["admitted_slots"] > 1
    assert hard_slot_over["study_totals"]["slot_overshoot"] > 0
    with pytest.raises(OperationsError, match="hard logical slot budget overshoot"):
        validate_operational_study_payload(hard_slot_over)

    premature_ex = copy.deepcopy(base)
    premature_ex["study_totals"]["budget_attempt_exhausted"] = True
    premature_ex["publication_state"] = "valid_partial"
    with pytest.raises(OperationsError, match="budget_attempt_exhausted"):
        validate_operational_study_payload(_recompute_rehash(premature_ex))

    premature_slot_ex = copy.deepcopy(base)
    premature_slot_ex["study_totals"]["budget_slot_exhausted"] = True
    premature_slot_ex["publication_state"] = "valid_partial"
    with pytest.raises(OperationsError, match="budget_slot_exhausted"):
        validate_operational_study_payload(_recompute_rehash(premature_slot_ex))

    # Additional failed-attempt & slot-lifecycle mismatch checks.
    bad_ra_non_rl = copy.deepcopy(base)
    bad_ra_non_rl["attempt_ledger"][0].update(
        status="failed",
        failure_category="timeout",
        retry_after_status="valid_delta",
        retry_after_ns=0,
        retry_decision="declined_not_retryable",
    )
    bad_ra_non_rl["slot_ledger"][0].update(
        logical_status="failed", logical_reason="ambiguous_timeout", logical_service_ns=None
    )
    with pytest.raises(OperationsError, match="non-rate-limit"):
        validate_operational_study_payload(_recompute_rehash(bad_ra_non_rl))

    bad_ra_missing_ns = copy.deepcopy(base)
    bad_ra_missing_ns["attempt_ledger"][0].update(
        status="failed",
        failure_category="rate_limit",
        retry_after_status="valid_delta",
        retry_after_ns=None,
        retry_decision="declined_not_retryable",
    )
    bad_ra_missing_ns["slot_ledger"][0].update(
        logical_status="failed", logical_reason="provider_failure", logical_service_ns=None
    )
    with pytest.raises(OperationsError, match="requires retry_after_ns"):
        validate_operational_study_payload(_recompute_rehash(bad_ra_missing_ns))

    bad_backoff = copy.deepcopy(base)
    bad_backoff["attempt_ledger"][0].update(
        status="failed",
        failure_category="rate_limit",
        retry_decision="declined_not_retryable",
        planned_backoff_ns=10,
    )
    bad_backoff["slot_ledger"][0].update(
        logical_status="failed", logical_reason="provider_failure", logical_service_ns=None
    )
    with pytest.raises(OperationsError, match="invalid backoff"):
        validate_operational_study_payload(_recompute_rehash(bad_backoff))

    bad_sched_backoff = copy.deepcopy(base)
    bad_sched_backoff["attempt_ledger"][0].update(
        status="failed",
        failure_category="rate_limit",
        retry_after_status="valid_delta",
        retry_after_ns=100,
        planned_backoff_ns=50,
        retry_decision="retry_scheduled",
    )
    bad_sched_backoff["slot_ledger"][0].update(
        logical_status="failed", logical_reason="fatal_abort", logical_service_ns=None
    )
    with pytest.raises(OperationsError, match="retry_scheduled inconsistent"):
        validate_operational_study_payload(_recompute_rehash(bad_sched_backoff))

    bad_unstarted = copy.deepcopy(base)
    bad_unstarted["attempt_ledger"] = []
    bad_unstarted["slot_ledger"][0].update(
        logical_status="unstarted",
        logical_reason="ok",
        attempt_count=0,
        admitted_ns=None,
        first_start_ns=None,
        finish_ns=None,
        logical_service_ns=None,
    )
    bad_unstarted["publication_state"] = "valid_partial"
    with pytest.raises(OperationsError, match="unstarted"):
        validate_operational_study_payload(_recompute_rehash(bad_unstarted))

    bad_skipped = copy.deepcopy(base)
    bad_skipped["attempt_ledger"] = []
    bad_skipped["slot_ledger"][0].update(
        logical_status="skipped",
        logical_reason="provider_failure",
        attempt_count=0,
        first_start_ns=None,
        logical_service_ns=None,
    )
    bad_skipped["publication_state"] = "valid_partial"
    with pytest.raises(OperationsError, match="skipped slot"):
        validate_operational_study_payload(_recompute_rehash(bad_skipped))

    bad_interrupted = copy.deepcopy(base)
    bad_interrupted["slot_ledger"][0].update(
        logical_status="interrupted",
        logical_reason="ok",
        logical_service_ns=None,
    )
    bad_interrupted["publication_state"] = "valid_partial"
    with pytest.raises(OperationsError, match="interrupted slot invalid"):
        validate_operational_study_payload(_recompute_rehash(bad_interrupted))

    bad_failed_timeout = copy.deepcopy(base)
    bad_failed_timeout["attempt_ledger"][0].update(
        status="failed",
        failure_category="provider_error",
        retry_decision="declined_not_retryable",
    )
    bad_failed_timeout["slot_ledger"][0].update(
        logical_status="failed", logical_reason="ambiguous_timeout", logical_service_ns=None
    )
    with pytest.raises(OperationsError, match="timeout failure_category"):
        validate_operational_study_payload(_recompute_rehash(bad_failed_timeout))

    bad_fatal_no_evidence = copy.deepcopy(base)
    bad_fatal_no_evidence["publication_state"] = "valid_partial"
    bad_fatal_no_evidence["study_totals"]["stop_reason"] = "fatal_abort"
    with pytest.raises(OperationsError, match="fatal_abort"):
        validate_operational_study_payload(_recompute_rehash(bad_fatal_no_evidence))

    bad_term_sched_nostop = copy.deepcopy(base)
    bad_term_sched_nostop["attempt_ledger"][0].update(
        status="failed",
        failure_category="rate_limit",
        planned_backoff_ns=0,
        retry_decision="retry_scheduled",
    )
    bad_term_sched_nostop["slot_ledger"][0].update(
        logical_status="interrupted",
        logical_reason="cooperative_interrupt",
        logical_service_ns=None,
    )
    bad_term_sched_nostop["publication_state"] = "valid_partial"
    with pytest.raises(OperationsError, match="terminal retry_scheduled"):
        validate_operational_study_payload(_recompute_rehash(bad_term_sched_nostop))

    ceil_over = _recompute_rehash(base, keep_max_attempts=100)
    ceil_over["environment"]["limits"]["max_generation_attempts"] = 10
    ceil_over["content_sha256"] = fingerprint(
        {k: v for k, v in ceil_over.items() if k not in ("content_sha256", "source_binding_tier")}
    )
    with pytest.raises(OperationsError, match="ceilings exceed"):
        validate_operational_study_payload(ceil_over)
