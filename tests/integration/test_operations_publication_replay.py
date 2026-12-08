from __future__ import annotations

import copy
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from contextra.dataset import load_dataset
from contextra.jsonio import Json, OperationsError, canonical, fingerprint
from contextra.operational_model import OPERATIONAL_PLAN_SCHEMA
from contextra.operations import (
    OperationalAuthorization,
    load_operational_plan,
    load_operational_study,
    render_operational_study_markdown,
    run_operational_study,
    verify_operational_study,
    write_operational_study,
)
from contextra.providers import AuthorizationError


def _write_local_canary_dataset(source_root: Path, canary: str) -> Path:
    ds_dir = source_root / "ds-ep1"
    ds_dir.mkdir(parents=True, exist_ok=True)
    doc_text = f"Archive locker code is ALFA-77 near {canary} vault."
    q_text = f"What is the archive locker code mentioning {canary}?"
    (ds_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "dataset_id": "local-canary-ep1",
                "version": "1.0.0",
                "title": f"Local {canary}",
                "description": "Local operational test dataset",
                "language": "en",
                "license": "Apache-2.0",
                "provenance": "local test fixture",
                "files": {
                    "documents": "documents.jsonl",
                    "questions": "questions.jsonl",
                    "annotations": "annotations.jsonl",
                },
            }
        ),
        encoding="utf-8",
    )
    (ds_dir / "documents.jsonl").write_text(
        json.dumps({"id": "d01", "text": doc_text}) + "\n", encoding="utf-8"
    )
    (ds_dir / "questions.jsonl").write_text(
        json.dumps({"id": "q01", "text": q_text}) + "\n", encoding="utf-8"
    )
    (ds_dir / "annotations.jsonl").write_text(
        json.dumps(
            {
                "question_id": "q01",
                "category": "reference",
                "answerable": True,
                "expected_answers": ["ALFA-77"],
                "evidence": [{"document_id": "d01", "passage_id": "d01#1", "quote": doc_text}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ds = load_dataset(ds_dir)
    ds.validate()
    (ds_dir / "profile.json").write_text(
        json.dumps(
            {
                "schema": "contextra.reference-profile/2",
                "profile_id": "local-canary-ep1",
                "revision": 1,
                "provenance": {"author": "test", "basis": "fixture"},
                "dataset": {
                    "dataset_id": "local-canary-ep1",
                    "version": "1.0.0",
                    "fingerprint": ds.fingerprint,
                },
                "questions": [
                    {
                        "question_id": "q01",
                        "components": [
                            {"component_id": "p01", "gold_refs": [1], "variants": ["ALFA-77"]}
                        ],
                        "sufficient_routes": [
                            {
                                "route_id": "r01",
                                "groups": [
                                    {
                                        "group_id": "g01",
                                        "atoms": [
                                            {
                                                "atom_id": "a01",
                                                "document_id": "d01",
                                                "passage_id": "d01#1",
                                                "char_start": 0,
                                                "char_end": len(doc_text),
                                                "quote": doc_text,
                                            }
                                        ],
                                    }
                                ],
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return ds_dir


def test_loopback_http_429_auth_gates_and_no_header_canary_leakage(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []
    call_lock = threading.Lock()

    class _LoopbackHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            with call_lock:
                calls.append({"path": self.path})
                idx = len(calls)
            if idx == 1:
                body = json.dumps({"error": {"message": "HTTP_BODY_CANARY_SECRET_99"}}).encode(
                    "utf-8"
                )
                self.send_response(429)
                self.send_header("Content-Type", "application/json")
                self.send_header("Retry-After", "0")
                self.send_header("X-Debug-Secret", "HTTP_HEADER_CANARY_SECRET_99")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                body = json.dumps(
                    {
                        "model": "gpt-loopback-v1",
                        "choices": [{"message": {"content": "ALFA-77"}}],
                        "usage": {"prompt_tokens": 120, "completion_tokens": 6},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _LoopbackHandler)
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    try:
        port = server.server_address[1]
        src_root = tmp_path / "sources"
        src_root.mkdir()
        canary = "LOCAL_CORPUS_CANARY_8877"
        _write_local_canary_dataset(src_root, canary)

        plan_file = tmp_path / "ext_plan.json"
        plan_file.write_text(
            json.dumps(
                {
                    "schema": OPERATIONAL_PLAN_SCHEMA,
                    "workload_id": "loopback-429-test",
                    "profile_refs": [
                        {
                            "scenario_id": "ref-015-high-volume-concurrency",
                            "catalogue_ref": "REF-015",
                        }
                    ],
                    "snapshots": [
                        {
                            "snapshot_id": "local-s1",
                            "lineage_id": "local",
                            "epoch": 1,
                            "source_kind": "directory",
                            "path": "ds-ep1",
                            "reference_profile_path": "ds-ep1/profile.json",
                        }
                    ],
                    "budgets": {
                        "max_logical_slots": 10,
                        "max_generation_attempts": 10,
                        "max_study_deadline_seconds": 30.0,
                        "max_admitted_source_bytes": 1_000_000,
                    },
                    "conditions": [
                        {
                            "condition_id": "loopback-retry",
                            "phase": "reliability_recovery",
                            "strategy": "full_context",
                            "config": {
                                "provider": {
                                    "kind": "openai_compatible",
                                    "openai_compatible": {
                                        "base_url": f"http://127.0.0.1:{port}/v1/chat/completions",
                                        "model": "gpt-loopback-v1",
                                        "authorize_external_requests": True,
                                        "authorize_loopback_http": True,
                                        "timeout_seconds": 5.0,
                                    },
                                }
                            },
                            "epochs": [{"epoch_id": "e1", "snapshot_id": "local-s1"}],
                            "lanes": 1,
                            "max_active_lanes": 1,
                            "repetitions": 1,
                            "query_schedule": "dataset_order",
                            "evaluator": "eval-v2",
                            "rate_limit": {
                                "policy": "min-inter-start-ns-v1",
                                "min_inter_start_ns": 0,
                            },
                            "retry": {
                                "policy": "capped-exponential-backoff-v1",
                                "max_attempts_per_slot": 2,
                                "base_delay_ms": 0,
                                "max_delay_ms": 50,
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
            ),
            encoding="utf-8",
        )
        plan = load_operational_plan(plan_file)

        # Missing ANY single authorization flag must block with 0 HTTP server requests.
        missing_cases = [
            OperationalAuthorization(
                authorize_external_requests=False,
                authorize_corpus_transmission=True,
                authorize_repeated_sends=True,
                authorize_loopback_http=True,
            ),
            OperationalAuthorization(
                authorize_external_requests=True,
                authorize_corpus_transmission=False,
                authorize_repeated_sends=True,
                authorize_loopback_http=True,
            ),
            OperationalAuthorization(
                authorize_external_requests=True,
                authorize_corpus_transmission=True,
                authorize_repeated_sends=False,
                authorize_loopback_http=True,
            ),
            OperationalAuthorization(
                authorize_external_requests=True,
                authorize_corpus_transmission=True,
                authorize_repeated_sends=True,
                authorize_loopback_http=False,
            ),
        ]
        for bad_auth in missing_cases:
            with pytest.raises(AuthorizationError):
                run_operational_study(plan, source_root=src_root, authorization=bad_auth)
            assert len(calls) == 0

        full_auth = OperationalAuthorization(
            authorize_external_requests=True,
            authorize_corpus_transmission=True,
            authorize_repeated_sends=True,
            authorize_loopback_http=True,
        )
        out_dir = tmp_path / "loopback-bundle"
        study = run_operational_study(
            plan, source_root=src_root, output_dir=out_dir, authorization=full_auth
        )
        assert len(calls) == 2
        assert study.publication_state == "complete"
        doc = study.to_dict()
        atts = [as_object_safe(a) for a in as_array_safe(doc["attempt_ledger"])]
        assert len(atts) == 2
        assert atts[0]["attempt_origin"] == "endpoint"
        assert atts[0]["transport_entered"] is True
        assert atts[0]["failure_category"] == "rate_limit"
        assert atts[0]["retry_after_status"] == "valid_delta"
        assert atts[0]["retry_after_ns"] == 0
        assert atts[1]["status"] == "completed"

        # Verify zero canary/header/body leakage in study JSON or Markdown.
        rendered_md = render_operational_study_markdown(study)
        serialized_json = canonical(doc)
        for secret in (
            canary,
            "HTTP_HEADER_CANARY_SECRET_99",
            "HTTP_BODY_CANARY_SECRET_99",
            "local-s1",
        ):
            assert secret not in serialized_json
            assert secret not in rendered_md
    finally:
        server.shutdown()
        server.server_close()


def as_object_safe(val: Json) -> dict[str, Json]:
    assert isinstance(val, dict)
    return val


def as_array_safe(val: Json) -> list[Json]:
    assert isinstance(val, list)
    return val


def test_source_replay_tamper_symlinks_fifo_and_atomic_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_root = tmp_path / "sources"
    src_root.mkdir()
    canary = "CORPUS_SECRET_CANARY_XYZ"
    ds_dir = _write_local_canary_dataset(src_root, canary)
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(
        json.dumps(
            {
                "schema": OPERATIONAL_PLAN_SCHEMA,
                "workload_id": "replay-sec",
                "profile_refs": [
                    {"scenario_id": "ref-013-frequent-updates", "catalogue_ref": "REF-013"}
                ],
                "snapshots": [
                    {
                        "snapshot_id": "loc1",
                        "lineage_id": "local",
                        "epoch": 1,
                        "source_kind": "directory",
                        "path": "ds-ep1",
                        "reference_profile_path": "ds-ep1/profile.json",
                    }
                ],
                "budgets": {
                    "max_logical_slots": 20,
                    "max_generation_attempts": 20,
                    "max_study_deadline_seconds": 30.0,
                    "max_admitted_source_bytes": 1_000_000,
                },
                "conditions": [
                    {
                        "condition_id": "c1",
                        "phase": "snapshot_update",
                        "strategy": "full_context",
                        "config": {"provider": {"kind": "offline"}},
                        "epochs": [{"epoch_id": "e1", "snapshot_id": "loc1"}],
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
        ),
        encoding="utf-8",
    )
    plan = load_operational_plan(plan_file)
    study = run_operational_study(plan, source_root=src_root)
    assert study.source_binding_tier == "verified_original_sources"

    bundle_dir = tmp_path / "bundle-ok"
    study_path = write_operational_study(study, bundle_dir)
    standalone = load_operational_study(study_path)
    assert standalone.source_binding_tier == "schema_digest_only_unverified"
    # Cannot write_operational_study from standalone (no bound children in memory).
    with pytest.raises(OperationsError):
        write_operational_study(standalone, tmp_path / "repub")

    verified = verify_operational_study(study_path, plan=plan, source_root=src_root)
    assert verified.source_binding_tier == "verified_original_sources"

    # Tamper marker -> rejected.
    bad_bundle = tmp_path / "bundle-tampered"
    write_operational_study(study, bad_bundle)
    marker_path = bad_bundle / "publication_marker.json"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["publication_state"] = "valid_partial"
    marker_path.write_text(json.dumps(marker), encoding="utf-8")
    with pytest.raises(OperationsError, match="publication_marker"):
        verify_operational_study(bad_bundle / "study.json", plan=plan, source_root=src_root)

    # Remove child binding AND coherently rehash study.json & marker -> still rejected!
    rehash_bundle = tmp_path / "bundle-rehash"
    write_operational_study(study, rehash_bundle)
    sdata: dict[str, Any] = json.loads((rehash_bundle / "study.json").read_text(encoding="utf-8"))
    sdata["child_bundle_bindings"] = []
    sdata["content_sha256"] = fingerprint(
        {k: v for k, v in sdata.items() if k not in ("content_sha256", "source_binding_tier")}
    )
    (rehash_bundle / "study.json").write_text(canonical(sdata) + "\n", encoding="utf-8")
    mdata = copy.deepcopy(json.loads((rehash_bundle / "publication_marker.json").read_text()))
    mdata["children"] = {}
    mdata["content_sha256"] = sdata["content_sha256"]
    (rehash_bundle / "publication_marker.json").write_text(canonical(mdata), encoding="utf-8")
    with pytest.raises(OperationsError):
        verify_operational_study(rehash_bundle / "study.json", plan=plan, source_root=src_root)

    # Symlink & FIFO input containment checks.
    sym_plan = tmp_path / "sym_plan.json"
    sym_plan.symlink_to(plan_file)
    with pytest.raises(OperationsError, match="symlink"):
        load_operational_plan(sym_plan)

    fifo_plan = tmp_path / "fifo_plan.json"
    os.mkfifo(fifo_plan)
    with pytest.raises(OperationsError):
        load_operational_plan(fifo_plan)

    # Reject reading study inside source_root cleanly.
    src_inside_bundle = src_root / "nested" / "study.json"
    src_inside_bundle.parent.mkdir()
    src_inside_bundle.write_text("{}", encoding="utf-8")
    with pytest.raises(OperationsError, match="distinct"):
        verify_operational_study(src_inside_bundle, plan=plan, source_root=src_root)

    # Source modification after study execution triggers verify failure.
    modified_src = tmp_path / "sources_mod"
    modified_ds = modified_src / "ds-ep1"
    modified_ds.mkdir(parents=True)
    for item in ds_dir.iterdir():
        (modified_ds / item.name).write_bytes(item.read_bytes())
    (modified_ds / "documents.jsonl").write_text(
        json.dumps({"id": "d01", "text": "Substituted text."}) + "\n", encoding="utf-8"
    )
    with pytest.raises(OperationsError):
        verify_operational_study(study_path, plan=plan, source_root=modified_src)

    # Atomic pre-commit publication rollback preserves foreign sibling file!
    sibling_file = tmp_path / "foreign_keep.txt"
    sibling_file.write_text("do not delete me", encoding="utf-8")
    rollback_dir = tmp_path / "bundle-rollback"

    def _fail_link(*_args: object, **_kwargs: object) -> None:
        raise OSError("injected link failure")

    monkeypatch.setattr(os, "link", _fail_link)
    with pytest.raises(OperationsError, match="publication failed"):
        write_operational_study(study, rollback_dir)
    assert not rollback_dir.exists()
    assert sibling_file.read_text(encoding="utf-8") == "do not delete me"


def test_verification_tamper_edges_and_directory_snapshot_with_pricing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    src_root = tmp_path / "sources"
    ds_dir = _write_local_canary_dataset(src_root, "DELTA-DIR-1")
    pricing_path = src_root / "pricing.json"
    pricing_path.write_text(
        json.dumps(
            {
                "schema": "contextra.pricing/2",
                "pricing_id": "dir-pricing",
                "version": "1.0.0",
                "effective_date": "2026-12-08",
                "currency": "USD",
                "basis_kind": "uniform_hypothetical",
                "basis_description": "Directory snapshot pricing test",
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
                },
                "fixed_charges": [],
            }
        ),
        encoding="utf-8",
    )

    plan_file = tmp_path / "dir_plan.json"
    plan_file.write_text(
        json.dumps(
            {
                "schema": OPERATIONAL_PLAN_SCHEMA,
                "workload_id": "dir-pricing-plan",
                "profile_refs": [
                    {"scenario_id": "ref-015-high-volume-concurrency", "catalogue_ref": "REF-015"}
                ],
                "snapshots": [
                    {
                        "snapshot_id": "d1",
                        "lineage_id": "local",
                        "epoch": 1,
                        "source_kind": "directory",
                        "path": "ds-ep1",
                    }
                ],
                "pricing_path": "pricing.json",
                "budgets": {
                    "max_study_deadline_seconds": 30.0,
                    "max_logical_slots": 20,
                    "max_generation_attempts": 20,
                    "max_admitted_source_bytes": 1048576,
                },
                "conditions": [
                    {
                        "condition_id": "dir-cond",
                        "phase": "concurrency_batch",
                        "strategy": "full_context",
                        "config": {"provider": {"kind": "offline"}},
                        "epochs": [{"epoch_id": "e1", "snapshot_id": "d1"}],
                        "lanes": 1,
                        "max_active_lanes": 1,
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
        ),
        encoding="utf-8",
    )
    plan = load_operational_plan(plan_file)
    out_dir = tmp_path / "dir-out"
    study = run_operational_study(plan, source_root=src_root, output_dir=out_dir)
    md = render_operational_study_markdown(study)
    assert "No multi-epoch transitions recorded." in md and "contextra.operational-study/1" in md

    # Verify load arg errors, existing dir error, wrong filename, and digest mismatch.
    with pytest.raises(OperationsError, match="both plan and source_root"):
        load_operational_study(out_dir / "study.json", plan=plan)
    with pytest.raises(OperationsError, match="already exists"):
        write_operational_study(study, out_dir)
    with pytest.raises(OperationsError, match="study.json"):
        verify_operational_study(out_dir / "study.md", plan=plan, source_root=src_root)

    other_plan_file = tmp_path / "other_plan.json"
    other_plan_obj = json.loads(plan_file.read_text(encoding="utf-8"))
    other_plan_obj["workload_id"] = "other-plan"
    other_plan_file.write_text(json.dumps(other_plan_obj), encoding="utf-8")
    with pytest.raises(OperationsError, match="plan_semantic_digest"):
        verify_operational_study(
            out_dir / "study.json",
            plan=load_operational_plan(other_plan_file),
            source_root=src_root,
        )

    # Corrupt child result file on disk -> child artifact digest mismatch!
    corrupt_dir = tmp_path / "corrupt-child"
    shutil.copytree(out_dir, corrupt_dir)
    child_path = next((corrupt_dir / "children").rglob("result.json"))
    child_path.write_text("{}\n", encoding="utf-8")
    with pytest.raises(OperationsError, match="digest mismatch"):
        verify_operational_study(corrupt_dir / "study.json", plan=plan, source_root=src_root)

    # Tamper slot evaluation outcome & coherently rehash study/marker -> caught by source replay!
    eval_tamper_dir = tmp_path / "corrupt-eval"
    shutil.copytree(out_dir, eval_tamper_dir)
    s_json: dict[str, Json] = json.loads(
        (eval_tamper_dir / "study.json").read_text(encoding="utf-8")
    )
    slots_arr = list(s_json["slot_ledger"])  # type: ignore[arg-type]
    s0 = dict(slots_arr[0])  # type: ignore[arg-type]
    s0["evaluation_outcome"] = "tampered_outcome"
    slots_arr[0] = s0
    s_json["slot_ledger"] = slots_arr
    s_json["content_sha256"] = fingerprint(
        {k: v for k, v in s_json.items() if k not in ("content_sha256", "source_binding_tier")}
    )
    (eval_tamper_dir / "study.json").write_text(canonical(s_json) + "\n", encoding="utf-8")
    m_json = json.loads((eval_tamper_dir / "publication_marker.json").read_text(encoding="utf-8"))
    m_json["content_sha256"] = s_json["content_sha256"]
    (eval_tamper_dir / "publication_marker.json").write_text(canonical(m_json), encoding="utf-8")
    with pytest.raises(OperationsError):
        verify_operational_study(eval_tamper_dir / "study.json", plan=plan, source_root=src_root)

    # Keep flake8/mypy clean with ds_dir reference.
    assert ds_dir.is_dir()


def test_source_admission_substitution_terminal_usage_and_foreign_inode_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    src_root = tmp_path / "sources"
    ds_dir = _write_local_canary_dataset(src_root, "INODE-KEEP")
    assert ds_dir.is_dir()
    pricing_path = src_root / "pricing.json"
    pricing_path.write_text(
        json.dumps(
            {
                "schema": "contextra.pricing/2",
                "pricing_id": "admit-p",
                "version": "1.0.0",
                "effective_date": "2026-12-08",
                "currency": "USD",
                "basis_kind": "uniform_hypothetical",
                "basis_description": "Admitted source & rollback regression",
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

    # Tight budget rejects builtin inputs exceeding max_admitted_source_bytes.
    tight_builtin = tmp_path / "tight_builtin.json"
    tight_builtin.write_text(
        json.dumps(
            {
                "schema": OPERATIONAL_PLAN_SCHEMA,
                "workload_id": "tight-builtin",
                "profile_refs": [
                    {"scenario_id": "ref-013-frequent-updates", "catalogue_ref": "REF-013"}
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
                    "max_logical_slots": 10,
                    "max_generation_attempts": 10,
                    "max_study_deadline_seconds": 30.0,
                    "max_admitted_source_bytes": 256,
                },
                "conditions": [
                    {
                        "condition_id": "c1",
                        "phase": "snapshot_update",
                        "strategy": "full_context",
                        "config": {"provider": {"kind": "offline"}},
                        "epochs": [{"epoch_id": "e1", "snapshot_id": "s1"}],
                        "lanes": 1,
                        "max_active_lanes": 1,
                        "repetitions": 1,
                        "query_schedule": ["q01"],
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
        ),
        encoding="utf-8",
    )
    with pytest.raises(OperationsError, match="max_admitted_source_bytes"):
        run_operational_study(load_operational_plan(tight_builtin), source_root=src_root)

    # Symlinked ancestor directory in source_root rejected during admission.
    real_parent = tmp_path / "real_parent"
    real_parent.mkdir()
    sym_root = real_parent / "sym_link"
    sym_root.symlink_to(src_root)
    plan_file = tmp_path / "dir_plan.json"
    plan_file.write_text(
        json.dumps(
            {
                "schema": OPERATIONAL_PLAN_SCHEMA,
                "workload_id": "dir-admit-plan",
                "profile_refs": [
                    {"scenario_id": "ref-013-frequent-updates", "catalogue_ref": "REF-013"}
                ],
                "snapshots": [
                    {
                        "snapshot_id": "s1",
                        "lineage_id": "civic",
                        "epoch": 1,
                        "source_kind": "directory",
                        "path": "ds-ep1",
                    }
                ],
                "pricing_path": "pricing.json",
                "budgets": {
                    "max_logical_slots": 10,
                    "max_generation_attempts": 10,
                    "max_study_deadline_seconds": 30.0,
                    "max_admitted_source_bytes": 1_000_000,
                },
                "conditions": [
                    {
                        "condition_id": "c1",
                        "phase": "snapshot_update",
                        "strategy": "full_context",
                        "config": {"provider": {"kind": "offline"}},
                        "epochs": [{"epoch_id": "e1", "snapshot_id": "s1"}],
                        "lanes": 1,
                        "max_active_lanes": 1,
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
        ),
        encoding="utf-8",
    )
    plan = load_operational_plan(plan_file)
    with pytest.raises(OperationsError, match="symlink"):
        run_operational_study(plan, source_root=sym_root)

    out_dir = tmp_path / "valid-out"
    study = run_operational_study(plan, source_root=src_root, output_dir=out_dir)

    # Rehashed attempt usage mismatch vs child observation must fail verification.
    from contextra.operational_model import (
        derive_study_totals,
        recompute_condition_summary_from_ledgers,
    )
    from contextra.pricing import load_pricing

    tamper_u_dir = tmp_path / "tamper-usage"
    shutil.copytree(out_dir, tamper_u_dir)
    u_doc: dict[str, Any] = json.loads((tamper_u_dir / "study.json").read_text(encoding="utf-8"))
    u_doc["attempt_ledger"][0]["usage"]["output_tokens"] += 1
    recomp = recompute_condition_summary_from_ledgers(
        condition_alias="cond-001",
        strategy="full_context",
        evaluator="eval-v1",
        lanes_rows=u_doc["lanes"],
        slot_rows=u_doc["slot_ledger"],
        attempt_rows=u_doc["attempt_ledger"],
        pricing=load_pricing(pricing_path),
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
        u_doc["conditions"][0][sec] = recomp[sec]
    u_doc["study_totals"] = derive_study_totals(
        u_doc["conditions"],
        lanes=u_doc["lanes"],
        budget_slot_exhausted=u_doc["study_totals"]["budget_slot_exhausted"],
        budget_attempt_exhausted=u_doc["study_totals"]["budget_attempt_exhausted"],
        stop_reason=u_doc["study_totals"]["stop_reason"],
        max_logical_slots=u_doc["study_totals"]["max_logical_slots"],
        max_generation_attempts=u_doc["study_totals"]["max_generation_attempts"],
        max_study_deadline_seconds=u_doc["study_totals"]["max_study_deadline_seconds"],
    )
    u_doc["content_sha256"] = fingerprint(
        {k: v for k, v in u_doc.items() if k not in ("content_sha256", "source_binding_tier")}
    )
    (tamper_u_dir / "study.json").write_text(canonical(u_doc) + "\n", encoding="utf-8")
    m_u: dict[str, Any] = json.loads(
        (tamper_u_dir / "publication_marker.json").read_text(encoding="utf-8")
    )
    m_u["content_sha256"] = u_doc["content_sha256"]
    (tamper_u_dir / "publication_marker.json").write_text(canonical(m_u), encoding="utf-8")
    with pytest.raises(OperationsError, match="terminal attempt usage"):
        verify_operational_study(tamper_u_dir / "study.json", plan=plan, source_root=src_root)

    # Rollback when publication_marker fails preserves foreign replacement inode & unlinks owned.
    rb_dir = tmp_path / "rb-foreign-inode"
    orig_fdopen = os.fdopen
    foreign_ino: dict[str, Any] = {}

    def _replace_study_md_then_fail(fd: int, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        st_f = os.fstat(fd)
        for sdir in tmp_path.glob(".contextra-stage-*"):
            if (sdir / "study.json").exists() and (sdir / "study.md").exists():
                st_md = os.stat(sdir / "study.md", follow_symlinks=False)
                if st_f.st_ino != st_md.st_ino and "stage_dir" not in foreign_ino:
                    # Opening publication_marker.json; swap study.md with a foreign inode.
                    foreign = tmp_path / "foreign_src.md"
                    foreign.write_text("foreign-replacement", encoding="utf-8")
                    os.replace(foreign, sdir / "study.md")
                    foreign_ino["stage_dir"] = sdir
                    foreign_ino["ino"] = os.stat(sdir / "study.md", follow_symlinks=False).st_ino
                    orig_fdopen(fd, mode, *args, **kwargs).close()
                    raise OSError("injected marker write failure")
        return orig_fdopen(fd, mode, *args, **kwargs)

    monkeypatch.setattr(os, "fdopen", _replace_study_md_then_fail)
    with pytest.raises(OperationsError, match="publication failed"):
        write_operational_study(study, rb_dir)
    assert "ino" in foreign_ino
    assert not rb_dir.exists()
    sdir_used: Path = foreign_ino["stage_dir"]
    assert (sdir_used / "study.md").read_text(encoding="utf-8") == "foreign-replacement"
    assert os.stat(sdir_used / "study.md", follow_symlinks=False).st_ino == foreign_ino["ino"]
    assert not (sdir_used / "study.json").exists()
    assert not list(sdir_used.rglob("result.json"))


def test_source_attempt_origin_output_reservation_retry_and_dir_ownership_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    from contextra.operational_model import (
        derive_study_totals,
        recompute_condition_summary_from_ledgers,
    )

    def _recompute_bundle(bundle_dir: Path, mutator: Any) -> None:
        doc: dict[str, Any] = json.loads((bundle_dir / "study.json").read_text(encoding="utf-8"))
        mutator(doc)
        cond0 = doc["conditions"][0]
        recomp = recompute_condition_summary_from_ledgers(
            condition_alias=cond0["condition_alias"],
            strategy=cond0["strategy"],
            evaluator=cond0["evaluator"],
            lanes_rows=doc["lanes"],
            slot_rows=doc["slot_ledger"],
            attempt_rows=doc["attempt_ledger"],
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
        tot = doc["study_totals"]
        doc["study_totals"] = derive_study_totals(
            doc["conditions"],
            lanes=doc["lanes"],
            budget_slot_exhausted=tot["budget_slot_exhausted"],
            budget_attempt_exhausted=tot["budget_attempt_exhausted"],
            stop_reason=tot["stop_reason"],
            max_logical_slots=tot["max_logical_slots"],
            max_generation_attempts=tot["max_generation_attempts"],
            max_study_deadline_seconds=tot["max_study_deadline_seconds"],
        )
        doc["content_sha256"] = fingerprint(
            {k: v for k, v in doc.items() if k not in ("content_sha256", "source_binding_tier")}
        )
        (bundle_dir / "study.json").write_text(canonical(doc) + "\n", encoding="utf-8")
        marker: dict[str, Any] = json.loads(
            (bundle_dir / "publication_marker.json").read_text(encoding="utf-8")
        )
        marker["content_sha256"] = doc["content_sha256"]
        (bundle_dir / "publication_marker.json").write_text(canonical(marker), encoding="utf-8")

    src_root = tmp_path / "sources"
    src_root.mkdir()
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(
        json.dumps(
            {
                "schema": OPERATIONAL_PLAN_SCHEMA,
                "workload_id": "replay-round2-reg",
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
                    "max_generation_attempts": 40,
                    "max_study_deadline_seconds": 60,
                    "max_admitted_source_bytes": 1_000_000,
                },
                "conditions": [
                    {
                        "condition_id": "c-offline",
                        "phase": "cache_regime",
                        "strategy": "full_context",
                        "config": {
                            "strategies": {"enabled": ["full_context"]},
                            "provider": {"kind": "offline"},
                            "generation": {"temperature": 0.0, "max_output_tokens": 64},
                        },
                        "epochs": [{"epoch_id": "ep1", "snapshot_id": "ep1"}],
                        "lanes": 1,
                        "max_active_lanes": 1,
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
        ),
        encoding="utf-8",
    )
    plan = load_operational_plan(plan_file)
    out_dir = tmp_path / "clean-out"
    study = run_operational_study(plan, source_root=src_root, output_dir=out_dir)

    # 1. Offline condition cannot claim endpoint + transport_entered=True.
    ep_dir = tmp_path / "tamper-endpoint"
    shutil.copytree(out_dir, ep_dir)
    _recompute_bundle(
        ep_dir,
        lambda d: d["attempt_ledger"][0].update(attempt_origin="endpoint", transport_entered=True),
    )
    with pytest.raises(OperationsError, match="offline condition"):
        verify_operational_study(ep_dir / "study.json", plan=plan, source_root=src_root)

    # 2. requested_max_output_tokens must match plan generation.max_output_tokens.
    tok_dir = tmp_path / "tamper-max-out"
    shutil.copytree(out_dir, tok_dir)
    _recompute_bundle(
        tok_dir,
        lambda d: d["attempt_ledger"][0].__setitem__("requested_max_output_tokens", 65),
    )
    with pytest.raises(OperationsError, match="requested_max_output_tokens"):
        verify_operational_study(tok_dir / "study.json", plan=plan, source_root=src_root)

    # 3. Unauthorized simulated_transport on offline condition without authorize_injected_provider.
    sim_dir = tmp_path / "tamper-sim"
    shutil.copytree(out_dir, sim_dir)
    _recompute_bundle(
        sim_dir,
        lambda d: d["attempt_ledger"][0].__setitem__("attempt_origin", "simulated_transport"),
    )
    with pytest.raises(OperationsError, match="disallowed for authorization"):
        verify_operational_study(sim_dir / "study.json", plan=plan, source_root=src_root)

    # 4. Retry backoff violating plan policy on source replay (after passing standalone load).
    retry_plan_file = tmp_path / "retry-plan.json"
    retry_plan_file.write_text(
        json.dumps(
            {
                "schema": OPERATIONAL_PLAN_SCHEMA,
                "workload_id": "replay-round2-retry",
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
                    "max_generation_attempts": 40,
                    "max_study_deadline_seconds": 60,
                    "max_admitted_source_bytes": 1_000_000,
                },
                "conditions": [
                    {
                        "condition_id": "c-retry",
                        "phase": "reliability_recovery",
                        "strategy": "full_context",
                        "config": {
                            "strategies": {"enabled": ["full_context"]},
                            "provider": {"kind": "offline", "authorize_injected_provider": True},
                            "generation": {"temperature": 0.0, "max_output_tokens": 64},
                        },
                        "epochs": [{"epoch_id": "ep1", "snapshot_id": "ep1"}],
                        "lanes": 1,
                        "max_active_lanes": 1,
                        "repetitions": 1,
                        "query_schedule": ["q01"],
                        "evaluator": "eval-v1",
                        "rate_limit": {"policy": "min-inter-start-ns-v1", "min_inter_start_ns": 0},
                        "retry": {
                            "policy": "capped-exponential-backoff-v1",
                            "max_attempts_per_slot": 2,
                            "base_delay_ms": 10,
                            "max_delay_ms": 50,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    retry_plan = load_operational_plan(retry_plan_file)
    from contextra.config import ExperimentConfig
    from contextra.providers import (
        GenerationRequest,
        GenerationResponse,
        OfflineProvider,
        ProviderError,
    )

    calls_r = [0]
    clk_r = [0]

    class _TransientRateLimit:
        def __init__(self, cfg: ExperimentConfig) -> None:
            self.identity = cfg.provider_identity
            self._offline = OfflineProvider(cfg.provider_identity)

        def generate(self, request: GenerationRequest) -> GenerationResponse:
            calls_r[0] += 1
            if calls_r[0] == 1:
                raise ProviderError("rate_limit")
            return self._offline.generate(request)

    retry_out = tmp_path / "retry-out"
    run_operational_study(
        retry_plan,
        source_root=src_root,
        output_dir=retry_out,
        authorization=OperationalAuthorization(authorize_injected_provider=True),
        clock=lambda: clk_r[0],
        wait_fn=lambda ns: clk_r.__setitem__(0, clk_r[0] + ns),
        provider_factory=lambda cfg: _TransientRateLimit(cfg),
    )
    bad_backoff_dir = tmp_path / "tamper-backoff"
    shutil.copytree(retry_out, bad_backoff_dir)
    _recompute_bundle(
        bad_backoff_dir,
        lambda d: d["attempt_ledger"][0].__setitem__("planned_backoff_ns", 1),
    )
    assert load_operational_study(bad_backoff_dir / "study.json").publication_state == "complete"
    with pytest.raises(OperationsError, match="backoff/ceiling violates plan"):
        verify_operational_study(
            bad_backoff_dir / "study.json", plan=retry_plan, source_root=src_root
        )

    # 4a. Failed child bundle rejects inconsistent retry_decision vs plan policy/cap/deadline.
    class _AlwaysRateLimit:
        def __init__(self, cfg: ExperimentConfig) -> None:
            self.identity = cfg.provider_identity
            self._offline = OfflineProvider(cfg.provider_identity)

        def generate(self, request: GenerationRequest) -> GenerationResponse:
            raise ProviderError(
                "rate_limit", retry_after_ns=90_000_000, retry_after_status="valid_delta"
            )

    fail_out = tmp_path / "retry-fail-out"
    run_operational_study(
        retry_plan,
        source_root=src_root,
        output_dir=fail_out,
        authorization=OperationalAuthorization(authorize_injected_provider=True),
        clock=lambda: clk_r[0],
        wait_fn=lambda ns: clk_r.__setitem__(0, clk_r[0] + ns),
        provider_factory=lambda cfg: _AlwaysRateLimit(cfg),
    )

    def _mutate_failed_decision(bdir: Path, decision: str, ra_ns: int | None) -> None:
        _recompute_bundle(
            bdir,
            lambda d: d["attempt_ledger"][0].update(
                retry_after_status="valid_delta" if ra_ns is not None else None,
                retry_after_ns=ra_ns,
                retry_decision=decision,
                exhaustion_reason=decision,
            ),
        )

    bad_ex_dir = tmp_path / "tamper-exhausted-early"
    shutil.copytree(fail_out, bad_ex_dir)
    _mutate_failed_decision(bad_ex_dir, "declined_exhausted", None)
    with pytest.raises(OperationsError, match="declined_exhausted"):
        verify_operational_study(bad_ex_dir / "study.json", plan=retry_plan, source_root=src_root)

    bad_cap_dir = tmp_path / "tamper-cap"
    shutil.copytree(fail_out, bad_cap_dir)
    _mutate_failed_decision(bad_cap_dir, "declined_exceeds_cap", None)
    with pytest.raises(OperationsError, match="declined_exceeds_cap"):
        verify_operational_study(bad_cap_dir / "study.json", plan=retry_plan, source_root=src_root)

    bad_dl_dir = tmp_path / "tamper-deadline-decision"
    shutil.copytree(fail_out, bad_dl_dir)
    _mutate_failed_decision(bad_dl_dir, "declined_exceeds_deadline", 90_000_000)
    with pytest.raises(OperationsError, match="declined_exceeds_deadline"):
        verify_operational_study(bad_dl_dir / "study.json", plan=retry_plan, source_root=src_root)

    # 4b. complete study cannot carry stop_reason == fatal_abort on source replay.
    cf_dir = tmp_path / "tamper-complete-fatal"
    shutil.copytree(out_dir, cf_dir)
    _recompute_bundle(
        cf_dir,
        lambda d: d["study_totals"].__setitem__("stop_reason", "fatal_abort"),
    )
    with pytest.raises(OperationsError, match="fatal_abort|complete"):
        verify_operational_study(cf_dir / "study.json", plan=plan, source_root=src_root)

    # 5. Cross-parent 0o700 swap on private staging root fails closed and preserves foreign dir.
    pub_parent = tmp_path / "pub-parent"
    pub_parent.mkdir()
    elsewhere = tmp_path / "pub-elsewhere"
    elsewhere.mkdir()
    root_swap_dest = pub_parent / "root-swap-dest"
    orig_mkdir = os.mkdir
    orig_open = os.open
    root_foreign: list[tuple[Path, int]] = []

    def _swap_stage_cross_parent(path: Any, *args: Any, **kwargs: Any) -> None:
        orig_mkdir(path, *args, **kwargs)
        if (
            isinstance(path, str)
            and path.startswith(".contextra-stage-")
            and kwargs.get("dir_fd") is not None
            and not root_foreign
        ):
            stage_p = pub_parent / path
            stage_p.rename(elsewhere / "moved-stage-root")
            orig_mkdir(stage_p, mode=0o700)
            root_foreign.append((stage_p, stage_p.stat().st_ino))

    def _fail_creat_after_swap(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if root_foreign and (flags & os.O_CREAT):
            raise OSError("injected write failure")
        return orig_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "mkdir", _swap_stage_cross_parent)
    monkeypatch.setattr(os, "open", _fail_creat_after_swap)
    with pytest.raises(OperationsError, match="publication failed"):
        write_operational_study(study, root_swap_dest)
    assert root_foreign
    swapped_stage, swapped_ino = root_foreign[0]
    assert swapped_stage.is_dir() and swapped_stage.stat().st_ino == swapped_ino
    assert not root_swap_dest.exists()

    # 6. Cross-parent 0o700 swap on nested staging dir fails closed without deleting foreign dir.
    monkeypatch.undo()
    nested_parent = tmp_path / "nested-parent"
    nested_parent.mkdir()
    nested_dest = nested_parent / "nested-swap-dest"
    nested_foreign: list[tuple[Path, int]] = []

    def _swap_nested_children(path: Any, *args: Any, **kwargs: Any) -> None:
        orig_mkdir(path, *args, **kwargs)
        if path == "children" and kwargs.get("dir_fd") is not None and not nested_foreign:
            sdir = next(nested_parent.glob(".contextra-stage-*"))
            children_path = sdir / "children"
            children_path.rename(elsewhere / "moved-children")
            orig_mkdir(children_path, mode=0o700)
            nested_foreign.append((children_path, children_path.stat().st_ino))

    def _fail_nested_creat(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if nested_foreign and (flags & os.O_CREAT):
            raise OSError("injected nested write failure")
        return orig_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "mkdir", _swap_nested_children)
    monkeypatch.setattr(os, "open", _fail_nested_creat)
    with pytest.raises(OperationsError, match="publication failed"):
        write_operational_study(study, nested_dest)
    assert nested_foreign
    ch_path, ch_ino = nested_foreign[0]
    assert ch_path.is_dir() and ch_path.stat().st_ino == ch_ino
    assert not nested_dest.exists()

    # 7. Concurrent creation of foreign 0o700 output_dir before exclusive rename preserves dest
    #    and cleans up all provably owned regular files from staging.
    monkeypatch.undo()
    race_parent = tmp_path / "race-parent"
    race_parent.mkdir()
    race_dest = race_parent / "race-dest"
    orig_fsync = os.fsync
    created_concurrent_dest: list[int] = []

    def _race_create_dest_before_publish(fd: int) -> None:
        orig_fsync(fd)
        st_f = os.fstat(fd)
        sdirs = list(race_parent.glob(".contextra-stage-*"))
        if sdirs and not created_concurrent_dest:
            s_st = sdirs[0].stat()
            if (st_f.st_dev, st_f.st_ino) == (s_st.st_dev, s_st.st_ino):
                orig_mkdir(race_dest, mode=0o700)
                created_concurrent_dest.append(race_dest.stat().st_ino)

    monkeypatch.setattr(os, "fsync", _race_create_dest_before_publish)
    with pytest.raises(OperationsError, match="already exists or appeared concurrently"):
        write_operational_study(study, race_dest)
    assert created_concurrent_dest
    assert race_dest.is_dir() and race_dest.stat().st_ino == created_concurrent_dest[0]
    leftover_stages = list(race_parent.glob(".contextra-stage-*"))
    assert leftover_stages
    assert [p for p in leftover_stages[0].rglob("*") if p.is_file()] == []

    # 8. Insecure 0o755 replacement staging dir fails security checks immediately.
    monkeypatch.undo()
    mode_parent = tmp_path / "mode-parent"
    mode_parent.mkdir()
    mode_dest = mode_parent / "mode-dest"
    mode_foreign: list[tuple[Path, int]] = []

    def _swap_stage_bad_mode(path: Any, *args: Any, **kwargs: Any) -> None:
        orig_mkdir(path, *args, **kwargs)
        if (
            isinstance(path, str)
            and path.startswith(".contextra-stage-")
            and kwargs.get("dir_fd") is not None
            and not mode_foreign
        ):
            stage_p = mode_parent / path
            stage_p.rename(elsewhere / "moved-bad-mode")
            orig_mkdir(stage_p, mode=0o755)
            os.chmod(stage_p, 0o755)
            mode_foreign.append((stage_p, stage_p.stat().st_ino))

    monkeypatch.setattr(os, "mkdir", _swap_stage_bad_mode)
    with pytest.raises(OperationsError, match="failed security checks"):
        write_operational_study(study, mode_dest)
    assert mode_foreign
    assert mode_foreign[0][0].is_dir() and mode_foreign[0][0].stat().st_ino == mode_foreign[0][1]
    assert not mode_dest.exists()

    # 9. Pre-commit staging root swap after marker write fails closed & cleans moved owned files.
    monkeypatch.undo()
    pre_parent = tmp_path / "pre-parent"
    pre_parent.mkdir()
    pre_dest = pre_parent / "pre-dest"
    orig_fdopen_2 = os.fdopen
    swapped_pre: dict[str, Any] = {}

    def _swap_root_before_publish(fd: int, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        stream = orig_fdopen_2(fd, mode, *args, **kwargs)
        sdirs = list(pre_parent.glob(".contextra-stage-*"))
        if sdirs and (sdirs[0] / "study.json").exists() and "ino" not in swapped_pre:
            st_f = os.fstat(fd)
            st_j = os.stat(sdirs[0] / "study.json", follow_symlinks=False)
            if st_f.st_ino != st_j.st_ino:

                class _WrapStream:
                    def __init__(self, inner: Any, sdir: Path) -> None:
                        self._inner = inner
                        self._sdir = sdir

                    def __enter__(self) -> Any:
                        self._inner.__enter__()
                        return self

                    def __exit__(self, *a: Any) -> Any:
                        res = self._inner.__exit__(*a)
                        moved_orig = elsewhere / "moved-pre-commit-root"
                        self._sdir.rename(moved_orig)
                        orig_mkdir(self._sdir, mode=0o700)
                        swapped_pre["moved"] = moved_orig
                        swapped_pre["foreign"] = self._sdir
                        swapped_pre["ino"] = self._sdir.stat().st_ino
                        return res

                    def write(self, data: bytes) -> int:
                        return int(self._inner.write(data))

                    def flush(self) -> None:
                        self._inner.flush()

                    def fileno(self) -> int:
                        return int(self._inner.fileno())

                return _WrapStream(stream, sdirs[0])
        return stream

    monkeypatch.setattr(os, "fdopen", _swap_root_before_publish)
    with pytest.raises(OperationsError, match="staging root replaced"):
        write_operational_study(study, pre_dest)
    assert "ino" in swapped_pre
    assert swapped_pre["foreign"].is_dir()
    assert swapped_pre["foreign"].stat().st_ino == swapped_pre["ino"]
    assert not pre_dest.exists()
    assert [p for p in swapped_pre["moved"].rglob("*") if p.is_file()] == []

    # 10. Pre-commit staged artifact replacement detected and preserved without touching dest.
    monkeypatch.undo()
    art_parent = tmp_path / "art-parent"
    art_parent.mkdir()
    art_dest = art_parent / "art-dest"
    art_replaced: dict[str, Any] = {}

    def _replace_study_md_before_rename(fd: int) -> None:
        orig_fsync(fd)
        st_f = os.fstat(fd)
        sdirs = list(art_parent.glob(".contextra-stage-*"))
        if sdirs and (sdirs[0] / "publication_marker.json").exists() and not art_replaced:
            m_st = (sdirs[0] / "publication_marker.json").stat()
            if (st_f.st_dev, st_f.st_ino) == (m_st.st_dev, m_st.st_ino):
                rep_src = tmp_path / "art-foreign.md"
                rep_src.write_text("art-foreign-keep", encoding="utf-8")
                os.replace(rep_src, sdirs[0] / "study.md")
                art_replaced["path"] = sdirs[0] / "study.md"
                art_replaced["ino"] = (sdirs[0] / "study.md").stat().st_ino

    monkeypatch.setattr(os, "fsync", _replace_study_md_before_rename)
    with pytest.raises(OperationsError, match="staged artifact replaced"):
        write_operational_study(study, art_dest)
    assert art_replaced
    assert not art_dest.exists()
    assert art_replaced["path"].read_text(encoding="utf-8") == "art-foreign-keep"
    assert art_replaced["path"].stat().st_ino == art_replaced["ino"]

    # 11. Commit boundary: failures or interruptions AFTER exclusive rename never dismantle
    #     the already promoted bundle, and parent fsync failure reports durability uncertainty.
    monkeypatch.undo()
    import contextra.operations as ops_mod

    orig_promote = ops_mod._exclusive_rename_dir

    sync_parent = tmp_path / "sync-fail-parent"
    sync_parent.mkdir()
    sync_dest = sync_parent / "bundle"
    sync_parent_st = sync_parent.stat()
    sync_triggered: list[bool] = []

    def _fail_parent_fsync_after_promote(fd: int) -> None:
        st_f = os.fstat(fd)
        if (
            not sync_triggered
            and sync_dest.is_dir()
            and (st_f.st_dev, st_f.st_ino) == (sync_parent_st.st_dev, sync_parent_st.st_ino)
        ):
            sync_triggered.append(True)
            raise OSError("post-promotion parent fsync failure")
        orig_fsync(fd)

    monkeypatch.setattr(os, "fsync", _fail_parent_fsync_after_promote)
    with pytest.raises(OperationsError, match="durability sync failed"):
        write_operational_study(study, sync_dest)
    assert sync_triggered
    assert (sync_dest / "study.json").is_file()
    assert (sync_dest / "publication_marker.json").is_file()
    assert (
        verify_operational_study(
            sync_dest / "study.json", plan=plan, source_root=src_root
        ).content_sha256
        == study.content_sha256
    )

    # Interruption or unexpected error inside/right after _exclusive_rename_dir leaves promoted
    # bundle intact and does not trigger pre-promotion unlink against promoted files.
    monkeypatch.undo()
    for exc_to_raise, expect_cls in (
        (KeyboardInterrupt, KeyboardInterrupt),
        (OSError, OperationsError),
    ):
        int_parent = tmp_path / f"post-int-{exc_to_raise.__name__}"
        int_parent.mkdir()
        int_dest = int_parent / "bundle"
        fired: list[bool] = []

        def _raise_after_promote(
            parent_dir_fd: int,
            src_name: str,
            dst_name: str,
            *,
            _exc: type[BaseException] = exc_to_raise,
            _dest: Path = int_dest,
            _fired: list[bool] = fired,
        ) -> None:
            orig_promote(parent_dir_fd, src_name, dst_name)
            assert (_dest / "publication_marker.json").is_file()
            _fired.append(True)
            raise _exc("post-promotion interruption or fault")

        monkeypatch.setattr(ops_mod, "_exclusive_rename_dir", _raise_after_promote)
        with pytest.raises(expect_cls):
            write_operational_study(study, int_dest)
        assert fired
        assert (int_dest / "study.json").is_file()
        assert (int_dest / "publication_marker.json").is_file()
        assert (
            verify_operational_study(
                int_dest / "study.json", plan=plan, source_root=src_root
            ).content_sha256
            == study.content_sha256
        )
        monkeypatch.undo()

    # Pre-rename error inside _exclusive_rename_dir STILL cleans up provably owned staged files.
    pre_err_parent = tmp_path / "pre-rename-fail-parent"
    pre_err_parent.mkdir()
    pre_err_dest = pre_err_parent / "bundle"

    def _fail_before_rename(parent_dir_fd: int, src_name: str, dst_name: str) -> None:
        raise OSError("pre-rename syscall failure")

    monkeypatch.setattr(ops_mod, "_exclusive_rename_dir", _fail_before_rename)
    with pytest.raises(OperationsError, match="study publication failed"):
        write_operational_study(study, pre_err_dest)
    assert not pre_err_dest.exists()
    stages_left = list(pre_err_parent.glob(".contextra-stage-*"))
    assert stages_left
    assert [p for p in stages_left[0].rglob("*") if p.is_file()] == []
