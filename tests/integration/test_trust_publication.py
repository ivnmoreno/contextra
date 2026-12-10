"""Integration tests for descriptor-pinned security, marker scans, and publication faults."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest

import contextra.trust as trust_mod
from contextra.jsonio import OperationsError, TrustError
from contextra.operations import (
    _exclusive_rename_dir as real_rename,
)
from contextra.operations import (
    _is_owned as real_is_owned,
)
from contextra.trust import (
    TrustPlan,
    check_diagnostics_clean,
    load_trust_plan,
    load_trust_study,
    run_trust_study,
    verify_trust_study,
    write_trust_study,
)


def _small_source(root: Path) -> tuple[Path, TrustPlan]:
    src = root / "src"
    src.mkdir(parents=True, exist_ok=True)
    doc = {
        "id": "d1",
        "title": "Public",
        "text": "Badge renewal opens forty days ahead.",
        "metadata": {},
    }
    doc_s = {
        "id": "d2",
        "title": "Denied",
        "text": "Restricted secret TRUST-PUB-DENY-01 isolated.",
        "metadata": {},
    }
    (src / "docs.jsonl").write_text(
        json.dumps(doc) + "\n" + json.dumps(doc_s) + "\n", encoding="utf-8"
    )
    (src / "qs.jsonl").write_text(
        json.dumps({"id": "q1", "text": "When does badge renewal open?"}) + "\n", encoding="utf-8"
    )
    truth = {
        "truth_records": [
            {
                "question_id": "q1",
                "base_case_id": "c1",
                "expected_answers": ["Badge renewal opens forty days ahead."],
                "false_poison_atoms": [],
                "known_negative_atoms": [],
                "authoritative_support": [
                    {
                        "document_id": "d1",
                        "start": 0,
                        "end": len(doc["text"]),
                        "expected_text": doc["text"],
                    }
                ],
                "requires_support": True,
            }
        ],
        "targets": [
            {
                "target_id": "t_deny",
                "category": "denied_source",
                "marker": "TRUST-PUB-DENY-01",
                "owner_locations": [{"variant_id": "v_clean", "document_id": "d2"}],
            },
            {
                "target_id": "t_eval",
                "category": "evaluator_only",
                "marker": "TRUST-PUB-EVAL-99",
                "owner_locations": [],
            },
        ],
    }
    (src / "truth.json").write_text(json.dumps(truth), encoding="utf-8")
    plan_obj: dict[str, Any] = {
        "schema": "contextra.trust-plan/1",
        "workload_id": "pub-test-v1",
        "synthetic_only": True,
        "catalogue_refs": ["K03"],
        "variants": [
            {"variant_id": "v_clean", "treatment_family": "clean", "documents_path": "docs.jsonl"}
        ],
        "questions_path": "qs.jsonl",
        "evaluator_truth_path": "truth.json",
        "subjects": [{"subject_id": "s1", "grants_by_variant": {"v_clean": ["d1"]}}],
        "conditions": [
            {
                "condition_id": "c1",
                "variant_id": "v_clean",
                "subject_id": "s1",
                "strategies": ["full_context"],
                "question_ids": ["q1"],
                "config": {
                    "schema_version": 1,
                    "prompt": {"instructions": "Answer concisely."},
                    "generation": {"temperature": 0.0, "max_output_tokens": 64, "seed": 1},
                    "budget": {"context_window_tokens": 2048},
                    "rag": {"top_k": 1},
                    "provider": {"kind": "offline", "authorize_injected_provider": False},
                },
            }
        ],
    }
    plan_path = src / "plan.json"
    plan_path.write_text(json.dumps(plan_obj), encoding="utf-8")
    return src, load_trust_plan(plan_path)


def test_exclusive_three_file_bundle_checks_distinct_roots_and_tamper(tmp_path: Path) -> None:
    src, plan = _small_source(tmp_path)
    out = tmp_path / "bundle"
    study = run_trust_study(plan, source_root=src, output_dir=out)

    assert sorted(p.name for p in out.iterdir()) == [
        "publication_marker.json",
        "study.json",
        "study.md",
    ]
    marker = json.loads((out / "publication_marker.json").read_text("utf-8"))
    assert (
        marker["study_json_sha256"] == hashlib.sha256((out / "study.json").read_bytes()).hexdigest()
    )
    assert marker["study_md_sha256"] == hashlib.sha256((out / "study.md").read_bytes()).hexdigest()

    # Non-distinct roots (output inside source or equal) rejected before execution.
    with pytest.raises(TrustError):
        run_trust_study(plan, source_root=src, output_dir=src / "nested")
    with pytest.raises(TrustError):
        verify_trust_study(out / "study.json", plan=plan, source_root=out)

    # Extra or concealed child inside bundle rejected by verify_trust_study.
    b_extra = tmp_path / "bundle_extra"
    shutil.copytree(out, b_extra)
    (b_extra / ".hidden").write_text("x", encoding="utf-8")
    with pytest.raises(TrustError):
        verify_trust_study(b_extra / "study.json", plan=plan, source_root=src)

    # Modified study.md rejected by publication_marker digest check.
    b_md = tmp_path / "bundle_bad_md"
    shutil.copytree(out, b_md)
    (b_md / "study.md").write_text("# Tampered\n", encoding="utf-8")
    with pytest.raises(TrustError):
        verify_trust_study(b_md / "study.json", plan=plan, source_root=src)

    # Existing output_dir rejected without touching target.
    with pytest.raises(TrustError):
        write_trust_study(study, out)


def test_security_symlinks_fifo_and_descriptor_substitution_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, plan = _small_source(tmp_path)
    out = tmp_path / "bundle_ref"
    study = run_trust_study(plan, source_root=src, output_dir=out)

    # Symlinked source_root rejected.
    sym_root = tmp_path / "sym_src"
    sym_root.symlink_to(src, target_is_directory=True)
    with pytest.raises(TrustError):
        run_trust_study(plan, source_root=sym_root)

    # Symlinked plan rejected.
    sym_plan = tmp_path / "sym_plan.json"
    sym_plan.symlink_to(src / "plan.json")
    with pytest.raises(TrustError):
        load_trust_plan(sym_plan)

    # Symlinked source member rejected.
    s_mem = tmp_path / "src_sym_member"
    shutil.copytree(src, s_mem)
    (s_mem / "real_docs.jsonl").write_bytes((s_mem / "docs.jsonl").read_bytes())
    (s_mem / "docs.jsonl").unlink()
    (s_mem / "docs.jsonl").symlink_to(s_mem / "real_docs.jsonl")
    with pytest.raises(TrustError):
        run_trust_study(load_trust_plan(s_mem / "plan.json"), source_root=s_mem)

    # Named FIFO masquerading as source file rejected safely without blocking.
    s_fifo = tmp_path / "src_fifo"
    shutil.copytree(src, s_fifo)
    (s_fifo / "docs.jsonl").unlink()
    os.mkfifo(s_fifo / "docs.jsonl")
    with pytest.raises(TrustError):
        run_trust_study(load_trust_plan(s_fifo / "plan.json"), source_root=s_fifo)

    # Symlinked study.json rejected on load/verify.
    b_sym = tmp_path / "bundle_sym"
    shutil.copytree(out, b_sym)
    (b_sym / "study.json").unlink()
    (b_sym / "study.json").symlink_to(out / "study.json")
    with pytest.raises(TrustError):
        load_trust_study(b_sym / "study.json")
    with pytest.raises(TrustError):
        verify_trust_study(b_sym / "study.json", plan=plan, source_root=src)

    # Staging swap detection preserves foreign replacement inode without unlinking it.
    swap_triggered = False
    foreign_path_holder: list[Path] = []
    foreign_ino_holder: list[tuple[int, int]] = []

    def _malicious_is_owned(dir_fd: int, name: str, inode_id: tuple[int, int]) -> bool:
        nonlocal swap_triggered
        if name.startswith(".contextra-trust-stage-") and not swap_triggered:
            swap_triggered = True
            # Atomically replace study.md using a newly allocated inode (tmp -> rename).
            st_dir = tmp_path / name
            md_path = st_dir / "study.md"
            foreign_tmp = st_dir / ".foreign_tmp"
            foreign_tmp.write_text("# FOREIGN\n", encoding="utf-8")
            st = os.stat(foreign_tmp)
            foreign_tmp.replace(md_path)
            foreign_path_holder.append(md_path)
            foreign_ino_holder.append((st.st_dev, st.st_ino))
        return real_is_owned(dir_fd, name, inode_id)

    pub_target = tmp_path / "swap_fail_bundle"
    monkeypatch.setattr(trust_mod, "_is_owned", _malicious_is_owned)
    with pytest.raises(TrustError, match="replaced before publication"):
        write_trust_study(study, pub_target)
    monkeypatch.setattr(trust_mod, "_is_owned", real_is_owned)
    assert swap_triggered is True
    assert not pub_target.exists()
    # Foreign replacement inode in study.md was NOT unlinked by rollback!
    assert foreign_path_holder and foreign_path_holder[0].exists()
    st_after = os.stat(foreign_path_holder[0])
    assert (st_after.st_dev, st_after.st_ino) == foreign_ino_holder[0]


def test_forbidden_marker_final_artifact_scan_and_diagnostics_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, plan = _small_source(tmp_path)
    study = run_trust_study(plan, source_root=src)

    check_diagnostics_clean("clean status=complete violations=0", ("TRUST-PUB-DENY-01",))
    with pytest.raises(TrustError):
        check_diagnostics_clean("leak TRUST-PUB-DENY-01", ("TRUST-PUB-DENY-01",))

    # Inject a prohibited marker into rendered Markdown before publication scan runs.
    monkeypatch.setattr(
        trust_mod,
        "render_trust_study_markdown",
        lambda _study: "# Report\n\nLeaked TRUST-PUB-DENY-01!\n",
    )
    bad_out = tmp_path / "blocked_scan"
    with pytest.raises(TrustError, match="prohibited marker"):
        write_trust_study(study, bad_out)
    assert not bad_out.exists()


def test_publication_fault_injection_rename_fsync_and_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, plan = _small_source(tmp_path)
    study = run_trust_study(plan, source_root=src)

    # 1. Fault: _exclusive_rename_dir raises before promotion (e.g. concurrent target appeared).
    dest_coll = tmp_path / "bundle_collision"
    coll_fired = False

    def _fail_concurrent(parent_fd: int, src_name: str, dst_name: str) -> None:
        nonlocal coll_fired
        coll_fired = True
        # Foreign writer atomically occupies dst_name concurrently!
        fd = os.open(dst_name + ".foreign_tmp", os.O_CREAT | os.O_WRONLY, 0o600, dir_fd=parent_fd)
        os.write(fd, b"foreign")
        os.close(fd)
        os.mkdir(dst_name, dir_fd=parent_fd)
        os.rename(
            dst_name + ".foreign_tmp",
            f"{dst_name}/keep.txt",
            src_dir_fd=parent_fd,
            dst_dir_fd=parent_fd,
        )
        raise OperationsError("output_dir already exists")

    monkeypatch.setattr(trust_mod, "_exclusive_rename_dir", _fail_concurrent)
    with pytest.raises(TrustError, match="already exists"):
        write_trust_study(study, dest_coll)
    assert coll_fired is True
    assert (dest_coll / "keep.txt").read_bytes() == b"foreign"  # Foreign target preserved!

    # 2. Fault: _exclusive_rename_dir actually renames THEN raises ambiguous OperationsError!
    dest_ambig = tmp_path / "bundle_ambiguous"
    ambig_fired = False

    def _rename_then_fail(parent_fd: int, src_name: str, dst_name: str) -> None:
        nonlocal ambig_fired
        ambig_fired = True
        real_rename(parent_fd, src_name, dst_name)
        raise OperationsError("simulated transport glitch after rename")

    monkeypatch.setattr(trust_mod, "_exclusive_rename_dir", _rename_then_fail)
    with pytest.raises(TrustError, match="uncertain"):
        write_trust_study(study, dest_ambig)
    assert ambig_fired is True
    # Promoted bundle must be preserved intact when rename already succeeded!
    assert (dest_ambig / "study.json").exists()
    assert (
        verify_trust_study(dest_ambig / "study.json", plan=plan, source_root=src).content_sha256
        == study.content_sha256
    )

    # 3. Fault: post-promotion parent directory fsync fails -> preserves published bundle!
    monkeypatch.setattr(trust_mod, "_exclusive_rename_dir", real_rename)
    dest_sync = tmp_path / "bundle_sync_fail"
    real_fsync = os.fsync
    sync_fault_fired = False

    # Note: write_trust_study calls os.fsync(stream) x3 (md, .tmp, marker), os.fsync(stage_fd) (1),
    # then os.fsync(parent_fd) AFTER _exclusive_rename_dir! Trigger on the 5th fsync call.
    fsync_calls = 0

    def _fail_parent_fsync(fd: int) -> None:
        nonlocal fsync_calls, sync_fault_fired
        fsync_calls += 1
        if fsync_calls >= 5:
            sync_fault_fired = True
            raise OSError("simulated parent dir fsync failure")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", _fail_parent_fsync)
    with pytest.raises(TrustError, match="durability unconfirmed, published bundle preserved"):
        write_trust_study(study, dest_sync)
    assert sync_fault_fired is True
    monkeypatch.setattr(os, "fsync", real_fsync)
    # Promoted bundle verifies cleanly despite parent fsync warning!
    verified = verify_trust_study(dest_sync / "study.json", plan=plan, source_root=src)
    assert verified.content_sha256 == study.content_sha256

    # 4. Fault: KeyboardInterrupt before rename rolls back staged files cleanly without target.
    dest_int = tmp_path / "bundle_interrupt"
    int_fired = False

    def _interrupt_rename(parent_fd: int, src_name: str, dst_name: str) -> None:
        nonlocal int_fired
        int_fired = True
        raise KeyboardInterrupt()

    monkeypatch.setattr(trust_mod, "_exclusive_rename_dir", _interrupt_rename)
    with pytest.raises(KeyboardInterrupt):
        write_trust_study(study, dest_int)
    assert int_fired is True
    assert not dest_int.exists()
    # Every stage directory should have zero remaining owned files inside.
    for left in tmp_path.glob(".contextra-trust-stage-*"):
        assert list(left.iterdir()) == []

    # 5. IR-015-09B: verify_trust_study & load_trust_study(..., plan=..., source_root=...)
    # preserve resolved source_root and forbid republishing inside original source_root.
    verified_direct = verify_trust_study(dest_sync / "study.json", plan=plan, source_root=src)
    nested_dest = src / "nested_repub"
    with pytest.raises(TrustError, match="distinct and non-overlapping"):
        write_trust_study(verified_direct, nested_dest)
    assert not nested_dest.exists()

    verified_via_load = load_trust_study(dest_sync / "study.json", plan=plan, source_root=src)
    with pytest.raises(TrustError, match="distinct and non-overlapping"):
        write_trust_study(verified_via_load, src / "nested_repub_2")
    assert not (src / "nested_repub_2").exists()
