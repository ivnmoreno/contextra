"""Integration tests for exclusive 5-file bundle publication, verification, and faults."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from contextra.jsonio import ReportingError, as_array, as_object, canonical
from contextra.reporting import (
    BundleVerification,
    _publish_bundle,
    project_run,
    verify_bundle,
    write_export_bundle,
)
from contextra.reporting_model import BUNDLE_INTEGRITY_SCOPE

ROOT = Path(__file__).parents[2]
M1_PIN = ROOT / "tests/fixtures/results/m1-offline-v1.json"


def test_bundle_roundtrip_and_verification_scope(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        BundleVerification()

    proj = project_run(M1_PIN)
    dest = tmp_path / "bundle-m1"
    out = write_export_bundle(proj, dest)
    assert out == dest
    assert sorted(p.name for p in dest.iterdir()) == [
        "manifest.json",
        "report.csv",
        "report.html",
        "report.json",
        "report.md",
    ]
    verified = verify_bundle(dest)
    assert verified.artifact_schema == "contextra.reporting_projection/1"
    assert verified.artifact_content_sha256 == proj.content_sha256
    assert verified.evidence_tier == "recorded_inspection"
    assert verified.integrity_scope == BUNDLE_INTEGRITY_SCOPE

    # Missing, extra, tampered, symlink, traversal, and hardlink alias all reject cleanly
    tampered_csv = tmp_path / "bundle-tampered"
    write_export_bundle(proj, tampered_csv)
    (tampered_csv / "report.csv").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ReportingError):
        verify_bundle(tampered_csv)

    extra_file = tmp_path / "bundle-extra"
    write_export_bundle(proj, extra_file)
    (extra_file / "notes.txt").write_text("extra\n", encoding="utf-8")
    with pytest.raises(ReportingError):
        verify_bundle(extra_file)

    missing_file = tmp_path / "bundle-missing"
    write_export_bundle(proj, missing_file)
    (missing_file / "report.md").unlink()
    with pytest.raises(ReportingError):
        verify_bundle(missing_file)

    symlink_bundle = tmp_path / "bundle-symlink-member"
    write_export_bundle(proj, symlink_bundle)
    (symlink_bundle / "report.md").unlink()
    os.symlink("/etc/hosts", symlink_bundle / "report.md")
    with pytest.raises(ReportingError):
        verify_bundle(symlink_bundle)

    symlink_root = tmp_path / "symlink-dir"
    os.symlink(dest, symlink_root)
    with pytest.raises(ReportingError):
        verify_bundle(symlink_root)

    # Bad traversal in manifest path rejects
    bad_manifest = tmp_path / "bundle-traversal"
    write_export_bundle(proj, bad_manifest)
    m_obj = verified.manifest_to_dict()
    as_object(as_array(m_obj["files"])[0])["path"] = "../report.csv"
    (bad_manifest / "manifest.json").write_text(canonical(m_obj) + "\n", encoding="utf-8")
    with pytest.raises(ReportingError):
        verify_bundle(bad_manifest)


def test_publication_no_replace_foreign_preservation_and_fault_boundaries(tmp_path: Path) -> None:
    proj = project_run(M1_PIN)

    # Existing directory, regular file, and symlink (including dangling) reject without overwrite
    existing_dir = tmp_path / "existing-dir"
    existing_dir.mkdir()
    foreign = existing_dir / "keep.txt"
    foreign.write_text("keep-me", encoding="utf-8")
    with pytest.raises(ReportingError):
        write_export_bundle(proj, existing_dir)
    assert foreign.read_text(encoding="utf-8") == "keep-me"

    dangling = tmp_path / "dangling-dest"
    os.symlink(tmp_path / "nonexistent-target", dangling)
    with pytest.raises(ReportingError):
        write_export_bundle(proj, dangling)
    assert os.path.islink(dangling)

    # Pre-reservation serialization fault leaves no dir created
    not_created = tmp_path / "never-created"

    def _fail_before(stage: str) -> None:
        if stage == "before-reservation":
            raise OSError("disk full before mkdir")

    with pytest.raises(ReportingError):
        _publish_bundle(proj, not_created, _fault_hook=_fail_before)
    assert not not_created.exists()

    # Pre-link KeyboardInterrupt raises & leaves incomplete bundle unverifiable
    pre_link = tmp_path / "pre-link-cancel"

    def _cancel_before_link(stage: str) -> None:
        if stage == "before-link":
            raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        _publish_bundle(proj, pre_link, _fault_hook=_cancel_before_link)
    assert not (pre_link / "manifest.json").exists()
    with pytest.raises(ReportingError):
        verify_bundle(pre_link)

    # Post-commit interruption after os.link committed manifest.json returns success
    post_link = tmp_path / "post-link-cancel"

    def _cancel_after_link(stage: str) -> None:
        if stage == "after-link":
            raise KeyboardInterrupt()

    committed = _publish_bundle(proj, post_link, _fault_hook=_cancel_after_link)
    assert committed == post_link
    assert verify_bundle(post_link).artifact_content_sha256 == proj.content_sha256
    assert not (post_link / ".manifest.json.tmp").exists()

    # Source bytes remain unchanged across both failures and successes
    assert hashlib.sha256(M1_PIN.read_bytes()).hexdigest() == (
        "1908b472b6e3b4af3806d8430fa83409f7ec67763c391f395e804666cafa2a9d"
    )

    # Hardlink alias inside verified bundle rejects cleanly
    hl_bundle = tmp_path / "bundle-hardlink"
    write_export_bundle(proj, hl_bundle)
    os.link(hl_bundle / "report.csv", tmp_path / "external-hardlink.csv")
    with pytest.raises(ReportingError, match="hardlink"):
        verify_bundle(hl_bundle)

    # Size mismatch & metadata mismatch against report.json reject cleanly
    size_bad = tmp_path / "bundle-size-bad"
    write_export_bundle(proj, size_bad)
    (size_bad / "report.csv").write_text(
        (size_bad / "report.csv").read_text(encoding="utf-8")[:-1] + "X", encoding="utf-8"
    )
    with pytest.raises(ReportingError):
        verify_bundle(size_bad)

    meta_bad = tmp_path / "bundle-meta-bad"
    write_export_bundle(proj, meta_bad)
    m_doc = verify_bundle(meta_bad).manifest_to_dict()
    m_doc["evidence_tier"] = "verified_join"
    (meta_bad / "manifest.json").write_text(canonical(m_doc) + "\n", encoding="utf-8")
    with pytest.raises(ReportingError, match="metadata"):
        verify_bundle(meta_bad)

    # ComparisonArtifact export + verification round-trip & fault boundaries on write stages
    from contextra.reporting import compare_runs

    cmp_art = compare_runs([proj, proj])
    cmp_bundle = tmp_path / "bundle-cmp"
    write_export_bundle(cmp_art, cmp_bundle)
    assert verify_bundle(cmp_bundle).artifact_schema == "contextra.comparison/1"

    for stage in ("csv-write", "before-manifest-tmp", "link-write"):
        bad_dest = tmp_path / f"fault-{stage}"

        def _fail_os(cur: str, *, _target: str = stage) -> None:
            if cur == _target:
                raise OSError("injected I/O fault")

        with pytest.raises(ReportingError):
            _publish_bundle(proj, bad_dest, _fault_hook=_fail_os)
        with pytest.raises(ReportingError):
            verify_bundle(bad_dest)

    with pytest.raises(ReportingError):
        write_export_bundle("invalid-art", tmp_path / "bad-art")  # type: ignore[arg-type]
    with pytest.raises(ReportingError):
        write_export_bundle(proj, "")
    with pytest.raises(ReportingError):
        write_export_bundle(proj, tmp_path / ("x" * 256))
