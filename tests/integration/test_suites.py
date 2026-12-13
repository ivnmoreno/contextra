"""Integration tests for offline smoke and core benchmark suites."""

from dataclasses import replace
from pathlib import Path

import pytest

from contextra import SuiteEntry, get_suite, list_suites, run_suite
from contextra.jsonio import ScenarioError, as_array, as_object, loads
from tests.helpers_reporting import block_network_sockets


def test_list_and_get_suites() -> None:
    suites = list_suites()
    assert [s.suite_id for s in suites] == [
        "smoke",
        "core",
        "cache",
        "multilingual",
        "code",
        "retrieval",
        "catalogue",
    ]
    assert get_suite("smoke").tier == "smoke"
    assert get_suite("core").tier == "core"
    for entry in get_suite("smoke").entries:
        assert entry.expected_observations() > 0
        assert "expected_observations" in entry.to_dict()
    with pytest.raises(ScenarioError, match="unknown suite"):
        get_suite("nonexistent-suite")
    with pytest.raises(ScenarioError, match="safe single path component"):
        SuiteEntry(
            entry_id="../escape",
            scenario_id="ref-001-small-monolingual",
            source_kind="builtin",
            source_spec="reference-v1",
            seed=None,
            split="evaluation",
            dimensions={},
            strategies=("full_context",),
            config_overrides={},
            notes="path traversal check",
        )


def test_suite_rejects_inconsistent_budget_before_creating_dir(tmp_path: Path) -> None:
    smoke = get_suite("smoke")
    bad_entry = replace(
        smoke.entries[0],
        config_overrides={
            "context_window_tokens": 1024,
            "full_context_max_tokens": 4096,
            "top_k": 3,
        },
    )
    custom = replace(smoke, entries=(bad_entry,))
    bad_out = tmp_path / "should_not_create"
    with pytest.raises(ScenarioError, match="invalid entry configuration"):
        run_suite(custom, bad_out)
    assert not bad_out.exists()


def test_smoke_suite_offline_execution_with_evaluation_v2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "smoke_run"
    repeat_dir = tmp_path / "smoke_repeat"
    with block_network_sockets(monkeypatch):
        res = run_suite("smoke", out_dir, evaluate=True)
        res_repeat = run_suite("smoke", repeat_dir, evaluate=True)
    assert res.schema == "contextra.suite-summary/1"
    assert res.suite_id == "smoke"
    assert res.summary_path.is_file()
    assert res.report_path.is_file()

    # Deterministic repeated execution reproduces exact identity fingerprints & observation counts
    for a, b in zip(res.entries, res_repeat.entries, strict=True):
        assert a.definition_fingerprint == b.definition_fingerprint
        assert a.instance_fingerprint == b.instance_fingerprint
        assert a.configured_observations == b.configured_observations
        assert a.completed_observations == b.completed_observations
        assert a.incompatible_observations == b.incompatible_observations

    payload = res.to_dict()
    assert as_object(loads(res.summary_path.read_text())) == payload
    entries = {as_object(e)["entry_id"]: as_object(e) for e in as_array(payload["entries"])}
    assert set(entries) == {
        "smoke-ref001-curated",
        "smoke-ref005-multi-doc",
        "smoke-ref011-abstention",
    }
    assert "strategies" in entries["smoke-ref005-multi-doc"]
    assert "resource_budget" in entries["smoke-ref005-multi-doc"]
    assert entries["smoke-ref001-curated"]["evaluation_status"] == "omitted_no_builtin_profile"
    assert entries["smoke-ref005-multi-doc"]["evaluation_status"] == "evaluated_v2"
    assert int(entries["smoke-ref005-multi-doc"]["sufficiency_measured_rows"]) > 0  # type: ignore[arg-type]

    eval_json = loads(
        (out_dir / str(entries["smoke-ref005-multi-doc"]["evaluation_path"])).read_text()
    )
    assert as_object(eval_json)["schema"] == "contextra.evaluation/2"

    # Reject existing destination
    with pytest.raises(ScenarioError, match="already exists"):
        run_suite("smoke", out_dir, evaluate=False)


def test_core_suite_offline_execution_verifies_overflow_and_all_generators(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "core_run"
    with block_network_sockets(monkeypatch):
        res = run_suite("core", out_dir, evaluate=True)
    assert len(res.entries) == 10
    by_id = {e.entry_id: e for e in res.entries}
    assert by_id["core-ref001-curated"].completed_observations > 0
    assert by_id["core-ref002-curated-semantic"].completed_observations > 0
    # Scaled needle workload overflows small Full Context budget without silent truncation
    overflow = by_id["core-ref008-needle-overflow"]
    assert overflow.incompatible_observations > 0
    assert overflow.completed_observations > 0
    # Generated entries produce validated evaluation/2 outputs
    for eid in (
        "core-ref001-generated",
        "core-ref002-generated",
        "core-ref003-exact-identifier",
        "core-ref005-multi-doc",
        "core-ref008-needle-in-budget",
        "core-ref009-distractor-heavy",
        "core-ref011-abstention",
    ):
        assert by_id[eid].evaluation_status == "evaluated_v2"
        eval_path = by_id[eid].evaluation_path
        assert eval_path is not None and eval_path.is_file()
