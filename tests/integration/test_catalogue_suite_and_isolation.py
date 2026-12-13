"""Integration tests for 120-slot catalogue matrix, isolation, and bounds (AC-016-06..12)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from contextra import (
    ExperimentConfig,
    get_suite,
    load_builtin_catalogue_profile,
    load_builtin_dataset,
    load_builtin_reference_profile,
    project_run,
    run_experiment,
    run_suite,
    verify_bundle,
    write_export_bundle,
)
from contextra.catalogue_workload import (
    CATALOGUE_SYSTEM_PROMPTS,
    CatalogueBoundTracker,
    CatalogueCeilingError,
)
from contextra.embeddings import (
    EmbeddingIdentity,
    EmbeddingRequest,
    EmbeddingResponse,
    OfflineEmbeddingProvider,
)
from contextra.jsonio import ScenarioError, as_array, as_object, loads
from contextra.providers import (
    GenerationRequest,
    GenerationResponse,
    OfflineProvider,
    ProviderIdentity,
)
from contextra.strategies import DenseRAG, FullContext, HybridRAG, LexicalRAG
from tests.helpers_reporting import block_network_sockets


def test_ac016_06_paired_120_slot_matrix_and_dual_budget_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    suite_dir_a = tmp_path / "cat_a"
    suite_dir_b = tmp_path / "cat_b"
    with block_network_sockets(monkeypatch):
        res_a = run_suite("catalogue", suite_dir_a, evaluate=True)
        res_b = run_suite("catalogue", suite_dir_b, evaluate=True)

    assert len(res_a.entries) == 4
    assert sum(e.configured_observations for e in res_a.entries) == 120
    assert sum(e.completed_observations for e in res_a.entries) == 112
    assert sum(e.incompatible_observations for e in res_a.entries) == 8
    assert sum(e.failed_observations for e in res_a.entries) == 0

    by_id = {e.entry_id: e for e in res_a.entries}
    assert by_id["ref010-temporal-8192"].configured_observations == 40
    assert by_id["ref010-temporal-8192"].completed_observations == 40
    assert by_id["ref012-long-table-8192"].configured_observations == 32
    assert by_id["ref012-long-table-8192"].completed_observations == 32
    assert by_id["ref012-long-table-2048"].configured_observations == 32
    assert by_id["ref012-long-table-2048"].completed_observations == 24
    assert by_id["ref012-long-table-2048"].incompatible_observations == 8
    assert by_id["ref006-two-hop-8192"].configured_observations == 16
    assert by_id["ref006-two-hop-8192"].completed_observations == 16

    # Hybrid routes: full_context at 8192, lexical_rag at 2048; zero gen dispatch on FC 2048
    r_8192 = as_object(loads(by_id["ref012-long-table-8192"].result_path.read_text()))
    r_2048 = as_object(loads(by_id["ref012-long-table-2048"].result_path.read_text()))
    obs_8192 = [as_object(o) for o in as_array(r_8192["observations"])]
    obs_2048 = [as_object(o) for o in as_array(r_2048["observations"])]
    assert all(
        as_object(o["routing"])["route"] == "full_context"
        for o in obs_8192
        if o["strategy_id"] == "hybrid"
    )
    assert all(
        as_object(o["routing"])["route"] == "lexical_rag"
        for o in obs_2048
        if o["strategy_id"] == "hybrid"
    )
    assert all(
        o["status"] == "incompatible" and o["request_attempted"] is False
        for o in obs_2048
        if o["strategy_id"] == "full_context"
    )
    # Prompt identical across 8192 and 2048 conditions
    assert (
        as_object(as_object(r_8192["experiment"])["effective_config"])["prompt"]
        == as_object(as_object(r_2048["experiment"])["effective_config"])["prompt"]
    )
    # Distinct question count = 22 across 3 datasets
    distinct_qs = {
        (spec.source_spec, q.id)
        for spec in get_suite("catalogue").entries
        for q in load_builtin_dataset(spec.source_spec).questions
    }
    assert len(distinct_qs) == 22

    # Determinism across repeated runs (catalogue-report content_sha256 identical)
    for ea, eb in zip(res_a.entries, res_b.entries, strict=True):
        assert ea.completed_observations == eb.completed_observations
        assert ea.incompatible_observations == eb.incompatible_observations
        rep_a = as_object(
            loads((suite_dir_a / ea.entry_id / "catalogue" / "catalogue-report.json").read_text())
        )
        rep_b = as_object(
            loads((suite_dir_b / eb.entry_id / "catalogue" / "catalogue-report.json").read_text())
        )
        assert rep_a["population"] == rep_b["population"]
        assert rep_a["rates"] == rep_b["rates"]
        sci_keys = (
            "question_alias",
            "question_match_digest",
            "category",
            "strategy_id",
            "effective_route",
            "answerable",
            "status",
            "catalogue_outcome",
            "format_state",
            "intermediate_match",
            "final_match",
            "legacy_outcome",
            "legacy_metrics",
        )
        rows_a = [{k: as_object(r)[k] for k in sci_keys} for r in as_array(rep_a["rows"])]
        rows_b = [{k: as_object(r)[k] for k in sci_keys} for r in as_array(rep_b["rows"])]
        assert rows_a == rows_b

    # Exact fit vs +1 token boundary on ref012 Full Context
    max_fc_tokens = max(
        int(str(as_object(o["budget_check"])["estimated_prompt_tokens"]))
        + int(str(as_object(o["budget_check"])["max_output_tokens"]))
        for o in obs_8192
        if o["strategy_id"] == "full_context"
    )
    exact_cfg = ExperimentConfig.from_dict(
        {
            "schema_version": 1,
            "dataset": {"builtin": "ref012-long-table-v1"},
            "strategies": {"enabled": ["full_context"]},
            "rag": {"top_k": 4},
            "generation": {"temperature": 0.0, "max_output_tokens": 256, "seed": 0},
            "budget": {"context_window_tokens": max_fc_tokens},
            "prompt": {"instructions": CATALOGUE_SYSTEM_PROMPTS["ref012-long-table-v1"]},
            "provider": {"kind": "offline"},
        }
    )
    over_cfg = ExperimentConfig.from_dict(
        {
            "schema_version": 1,
            "dataset": {"builtin": "ref012-long-table-v1"},
            "strategies": {"enabled": ["full_context"]},
            "rag": {"top_k": 4},
            "generation": {"temperature": 0.0, "max_output_tokens": 256, "seed": 0},
            "budget": {"context_window_tokens": max_fc_tokens - 1},
            "prompt": {"instructions": CATALOGUE_SYSTEM_PROMPTS["ref012-long-table-v1"]},
            "provider": {"kind": "offline"},
        }
    )
    exact_res = run_experiment(exact_cfg)
    over_res = run_experiment(over_cfg)
    assert all(
        as_object(o)["status"] == "completed" for o in as_array(exact_res.to_dict()["observations"])
    )
    assert any(
        as_object(o)["status"] == "incompatible"
        for o in as_array(over_res.to_dict()["observations"])
    )


def test_ac016_07_evaluator_isolation_across_all_four_arms(tmp_path: Path) -> None:
    ds_name = "ref006-two-hop-v1"
    ds = load_builtin_dataset(ds_name)
    rp = load_builtin_reference_profile(ds_name, dataset=ds)
    cp = load_builtin_catalogue_profile(ds_name, dataset=ds, reference_profile=rp)
    canaries = (
        "bridge=ASM-309; final=BAY-C12",
        "bridge=ASM-518; final=SEAL-KIT-94",
        cp.fingerprint,
        rp.fingerprint,
    )

    seen_embed_inputs: list[str] = []
    seen_gen_requests: list[GenerationRequest] = []

    class _ObsEmbed:
        def __init__(self, inner: OfflineEmbeddingProvider) -> None:
            self._inner = inner
            self.identity: EmbeddingIdentity = inner.identity

        def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
            seen_embed_inputs.extend(request.inputs)
            return self._inner.embed(request)

    class _ObsProvider:
        def __init__(self, inner: OfflineProvider) -> None:
            self._inner = inner
            self.identity: ProviderIdentity = inner.identity

        def generate(self, request: GenerationRequest) -> GenerationResponse:
            seen_gen_requests.append(request)
            return self._inner.generate(request)

    cfg = ExperimentConfig.from_dict(
        {
            "schema_version": 1,
            "dataset": {"builtin": ds_name},
            "strategies": {"enabled": ["full_context", "lexical_rag", "dense_rag", "hybrid"]},
            "rag": {"top_k": 4},
            "hybrid": {"full_context_max_tokens": 8192},
            "embedding": {
                "kind": "offline",
                "document_prefix": "",
                "query_prefix": "",
                "authorize_injected_provider": True,
            },
            "generation": {"temperature": 0.0, "max_output_tokens": 256, "seed": 0},
            "budget": {"context_window_tokens": 8192},
            "prompt": {"instructions": CATALOGUE_SYSTEM_PROMPTS[ds_name]},
            "provider": {"kind": "offline", "authorize_injected_provider": True},
        }
    )
    emb_prov = _ObsEmbed(OfflineEmbeddingProvider(cfg.embedding_identity))
    gen_prov = _ObsProvider(OfflineProvider(cfg.provider_identity))
    strats = (
        FullContext(),
        LexicalRAG(top_k=4),
        DenseRAG(emb_prov, top_k=4),
        HybridRAG(4, CATALOGUE_SYSTEM_PROMPTS[ds_name], 256, 8192, 8192),
    )
    res = run_experiment(
        cfg, dataset=ds, provider=gen_prov, strategies=strats, embedding_provider=emb_prov
    )
    assert len(seen_gen_requests) == 16
    assert len(seen_embed_inputs) > 0
    for text in seen_embed_inputs:
        for canary in canaries:
            assert canary not in text
    for req in seen_gen_requests:
        for canary in canaries:
            assert (
                canary not in req.system
                and canary not in req.user
                and canary not in req.question_text
            )
    assert res.run["status"] == "complete"


def test_ac016_11_12_cumulative_bounds_and_failure_preservation(tmp_path: Path) -> None:
    ds_name = "ref006-two-hop-v1"
    cfg = ExperimentConfig.from_dict(
        {
            "schema_version": 1,
            "dataset": {"builtin": ds_name},
            "strategies": {"enabled": ["full_context"]},
            "rag": {"top_k": 4},
            "generation": {"temperature": 0.0, "max_output_tokens": 256, "seed": 0},
            "budget": {"context_window_tokens": 8192},
            "prompt": {"instructions": CATALOGUE_SYSTEM_PROMPTS[ds_name]},
            "provider": {"kind": "offline"},
        }
    )
    # Allow only 1 generation call (~1.5 KiB) before tripping cumulative bound
    tracker = CatalogueBoundTracker(max_generation_bytes=2000)
    res = run_experiment(cfg, output_dir=tmp_path / "bound_run", _catalogue_tracker=tracker)
    obs = [as_object(o) for o in as_array(res.to_dict()["observations"])]
    assert obs[0]["status"] == "completed"
    assert obs[1]["status"] == "interrupted"
    assert obs[1]["request_attempted"] is False
    assert "catalogue ceiling exceeded" in str(obs[1].get("reason", ""))
    assert all(
        o["status"] == "interrupted"
        and not o["request_attempted"]
        and "catalogue ceiling exceeded" in str(o.get("reason", ""))
        for o in obs[2:]
    )

    # Simulated failure in offline provider retained cleanly
    fail_cfg = ExperimentConfig.from_dict(
        {
            "schema_version": 1,
            "dataset": {"builtin": ds_name},
            "strategies": {"enabled": ["full_context"]},
            "rag": {"top_k": 4},
            "generation": {"temperature": 0.0, "max_output_tokens": 256, "seed": 0},
            "budget": {"context_window_tokens": 8192},
            "prompt": {"instructions": CATALOGUE_SYSTEM_PROMPTS[ds_name]},
            "provider": {
                "kind": "offline",
                "offline": {
                    "simulate_failure": [
                        {"when_question_contains": "EQ-882", "category": "timeout"}
                    ]
                },
            },
        }
    )
    fail_res = run_experiment(fail_cfg)
    fail_obs = [as_object(o) for o in as_array(fail_res.to_dict()["observations"])]
    assert fail_obs[1]["status"] == "failed"
    assert fail_obs[1]["request_attempted"] is True

    # Reject non-offline suite entry before execution
    cat_suite = get_suite("catalogue")
    bad_suite = replace(
        cat_suite,
        entries=(replace(cat_suite.entries[0], source_spec="reference-v1"), *cat_suite.entries[1:]),
    )
    with pytest.raises(ScenarioError, match="catalogue"):
        run_suite(bad_suite, tmp_path / "should_not_exist", evaluate=False)
    assert not (tmp_path / "should_not_exist").exists()

    # Reject non-catalogue suite referencing a M13 built-in dataset before creating output_dir
    smuggled = replace(
        get_suite("smoke"),
        entries=(replace(cat_suite.entries[0]),),
    )
    with pytest.raises(ScenarioError, match="canonical four-entry 120-slot"):
        run_suite(smuggled, tmp_path / "smuggled_dir", evaluate=False)
    assert not (tmp_path / "smuggled_dir").exists()

    # Exact-fit vs bound-1 generation byte boundary on 1-slot vs multi-slot (IR-016-09)
    measure_tracker = CatalogueBoundTracker()
    run_experiment(
        ExperimentConfig.from_dict(
            {
                "schema_version": 1,
                "dataset": {"builtin": ds_name},
                "strategies": {"enabled": ["lexical_rag"]},
                "rag": {"top_k": 4},
                "generation": {"temperature": 0.0, "max_output_tokens": 256, "seed": 0},
                "budget": {"context_window_tokens": 8192},
                "prompt": {"instructions": CATALOGUE_SYSTEM_PROMPTS[ds_name]},
                "provider": {"kind": "offline"},
            }
        ),
        _catalogue_tracker=measure_tracker,
    )
    exact_fit = CatalogueBoundTracker(max_generation_bytes=measure_tracker.generation_bytes)
    ok_res = run_experiment(
        ExperimentConfig.from_dict(
            {
                "schema_version": 1,
                "dataset": {"builtin": ds_name},
                "strategies": {"enabled": ["lexical_rag"]},
                "rag": {"top_k": 4},
                "generation": {"temperature": 0.0, "max_output_tokens": 256, "seed": 0},
                "budget": {"context_window_tokens": 8192},
                "prompt": {"instructions": CATALOGUE_SYSTEM_PROMPTS[ds_name]},
                "provider": {"kind": "offline"},
            }
        ),
        _catalogue_tracker=exact_fit,
    )
    assert exact_fit.violation is None
    assert all(
        as_object(o)["status"] == "completed" for o in as_array(ok_res.to_dict()["observations"])
    )
    over_by_one = CatalogueBoundTracker(max_generation_bytes=measure_tracker.generation_bytes - 1)
    trip_res = run_experiment(
        ExperimentConfig.from_dict(
            {
                "schema_version": 1,
                "dataset": {"builtin": ds_name},
                "strategies": {"enabled": ["lexical_rag"]},
                "rag": {"top_k": 4},
                "generation": {"temperature": 0.0, "max_output_tokens": 256, "seed": 0},
                "budget": {"context_window_tokens": 8192},
                "prompt": {"instructions": CATALOGUE_SYSTEM_PROMPTS[ds_name]},
                "provider": {"kind": "offline"},
            }
        ),
        _catalogue_tracker=over_by_one,
    )
    assert over_by_one.violation is not None
    trip_obs = [as_object(o) for o in as_array(trip_res.to_dict()["observations"])]
    assert trip_obs[-1]["status"] == "interrupted"
    assert trip_obs[-1]["request_attempted"] is False

    # Cumulative suite ceiling termination across suite entries preserves prior entry results
    suite_tracker = CatalogueBoundTracker(max_generation_bytes=40_000)
    partial_suite_dir = tmp_path / "partial_suite"
    with pytest.raises(ScenarioError, match="approved ceiling exceeded"):
        run_suite("catalogue", partial_suite_dir, evaluate=True, _catalogue_tracker=suite_tracker)
    assert suite_tracker.violation is not None
    assert (partial_suite_dir / "suite_summary.json").is_file()
    summary_obj = as_object(loads((partial_suite_dir / "suite_summary.json").read_text()))
    entries_summary = [as_object(e) for e in as_array(summary_obj["entries"])]
    assert entries_summary[0]["execution_status"] in {"executed", "interrupted"}
    assert any(e["execution_status"] == "unstarted" for e in entries_summary[1:])

    # Sticky ceiling during strategy.prepare (corpus embedding) stops remaining strategies & slots
    prep_tracker = CatalogueBoundTracker(max_embedding_bytes=50)
    prep_cfg = ExperimentConfig.from_dict(
        {
            "schema_version": 1,
            "dataset": {"builtin": ds_name},
            "strategies": {"enabled": ["full_context", "dense_rag", "hybrid"]},
            "rag": {"top_k": 4},
            "hybrid": {"full_context_max_tokens": 8192},
            "embedding": {"kind": "offline", "document_prefix": "", "query_prefix": ""},
            "generation": {"temperature": 0.0, "max_output_tokens": 256, "seed": 0},
            "budget": {"context_window_tokens": 8192},
            "prompt": {"instructions": CATALOGUE_SYSTEM_PROMPTS[ds_name]},
            "provider": {"kind": "offline"},
        }
    )
    prep_res = run_experiment(
        prep_cfg, output_dir=tmp_path / "prep_bound", _catalogue_tracker=prep_tracker
    )
    assert prep_tracker.violation is not None
    assert prep_tracker.generation_bytes == 0
    assert not any(
        as_object(o)["request_attempted"] for o in as_array(prep_res.to_dict()["observations"])
    )
    with pytest.raises(CatalogueCeilingError, match="previously exceeded"):
        prep_tracker.check_and_add_generation(1)


def test_ac016_14_legacy_result3_eval_v2_and_portable_export_compatibility(tmp_path: Path) -> None:
    res_dir = tmp_path / "suite"
    res = run_suite("catalogue", res_dir, evaluate=True)
    entry = res.entries[0]
    ds = load_builtin_dataset("ref010-temporal-v1")
    rp = load_builtin_reference_profile("ref010-temporal-v1", dataset=ds)
    assert entry.evaluation_path is not None
    proj = project_run(
        entry.result_path,
        dataset=ds,
        evaluator="eval-v2",
        profile=rp,
        evaluation=entry.evaluation_path,
    )
    assert proj.to_dict()["evidence_tier"] == "verified_join"
    bundle_dir = tmp_path / "bundle"
    write_export_bundle(proj, bundle_dir)
    ver = verify_bundle(bundle_dir)
    assert ver.artifact_schema == "contextra.reporting_projection/1"


def test_ir016_09_output_byte_accounting_and_exact_bound_enforcement(tmp_path: Path) -> None:
    baseline_dir = tmp_path / "baseline"
    baseline_tracker = CatalogueBoundTracker()
    run_suite("catalogue", baseline_dir, evaluate=True, _catalogue_tracker=baseline_tracker)
    actual_bytes = sum(f.stat().st_size for f in baseline_dir.rglob("*") if f.is_file())
    assert baseline_tracker.output_bytes == actual_bytes
    assert baseline_tracker.violation is None

    # Generous headroom run matches exact byte count on disk
    exact_dir = tmp_path / "exact_bound"
    exact_tracker = CatalogueBoundTracker(max_output_bytes=actual_bytes + 8192)
    exact_res = run_suite("catalogue", exact_dir, evaluate=True, _catalogue_tracker=exact_tracker)
    assert exact_tracker.violation is None
    exact_disk = sum(f.stat().st_size for f in exact_dir.rglob("*") if f.is_file())
    assert exact_tracker.output_bytes == exact_disk
    assert exact_res.summary_path.is_file()

    # Exact-bound succeeds vs bound-plus-one rejects deterministically
    bound_ok = CatalogueBoundTracker(max_output_bytes=exact_disk)
    bound_ok.check_and_add_output(exact_disk)
    assert bound_ok.violation is None
    bound_plus_one = CatalogueBoundTracker(max_output_bytes=exact_disk)
    with pytest.raises(CatalogueCeilingError, match="reference output bytes"):
        bound_plus_one.check_and_add_output(exact_disk + 1)
    assert bound_plus_one.violation is not None

    # Tight suite ceiling blocks suite_summary/report publication and preserves entry outputs
    summary_short_dir = tmp_path / "summary_short"
    summary_short_limit = actual_bytes - 2000
    summary_short_tracker = CatalogueBoundTracker(max_output_bytes=summary_short_limit)
    with pytest.raises(ScenarioError, match="approved ceiling exceeded"):
        run_suite(
            "catalogue",
            summary_short_dir,
            evaluate=True,
            _catalogue_tracker=summary_short_tracker,
        )
    assert summary_short_tracker.violation is not None
    assert not (summary_short_dir / "suite_summary.json").exists()
    assert not (summary_short_dir / "suite_report.md").exists()
    disk_bytes = sum(f.stat().st_size for f in summary_short_dir.rglob("*") if f.is_file())
    assert disk_bytes <= summary_short_limit
    assert (
        summary_short_dir / "ref010-temporal-8192" / "catalogue" / "catalogue-report.json"
    ).is_file()
    with pytest.raises(CatalogueCeilingError, match="previously exceeded"):
        summary_short_tracker.check_and_add_output(1)

    # Tight mid-suite bound prevents over-budget companion/evaluation and stops remaining entries
    entry0_runs = sum(
        f.stat().st_size
        for f in (baseline_dir / "ref010-temporal-8192" / "runs").rglob("*")
        if f.is_file()
    )
    mid_dir = tmp_path / "mid_bound"
    mid_tracker = CatalogueBoundTracker(max_output_bytes=entry0_runs + 4096)
    with pytest.raises(ScenarioError, match="approved ceiling exceeded"):
        run_suite("catalogue", mid_dir, evaluate=True, _catalogue_tracker=mid_tracker)
    assert mid_tracker.violation is not None
    assert not (mid_dir / "ref010-temporal-8192" / "catalogue").exists()
    assert not (mid_dir / "ref010-temporal-8192" / "evaluation").exists()
    assert not (mid_dir / "ref012-long-table-8192").exists()
    assert not (mid_dir / "suite_summary.json").exists()

    # One-byte output ceiling permits zero published files (reserves result/report bytes upfront)
    one_byte_dir = tmp_path / "one_byte"
    one_byte_tracker = CatalogueBoundTracker(max_output_bytes=1)
    with pytest.raises(ScenarioError, match="approved ceiling exceeded"):
        run_suite("catalogue", one_byte_dir, evaluate=True, _catalogue_tracker=one_byte_tracker)
    assert one_byte_tracker.violation is not None
    assert one_byte_tracker.output_bytes == 0
    assert sum(f.stat().st_size for f in one_byte_dir.rglob("*") if f.is_file()) == 0
    with pytest.raises(CatalogueCeilingError, match="previously exceeded"):
        one_byte_tracker.check_and_add_output(1)

    # Bound allowing entry 0 preserves valid entry 0 artifacts & blocks entry 1 result publication
    entry0_total = sum(
        f.stat().st_size for f in (baseline_dir / "ref010-temporal-8192").rglob("*") if f.is_file()
    )
    entry1_dir = tmp_path / "entry1_blocked"
    entry1_tracker = CatalogueBoundTracker(max_output_bytes=entry0_total + 4096)
    with pytest.raises(ScenarioError, match="approved ceiling exceeded"):
        run_suite("catalogue", entry1_dir, evaluate=True, _catalogue_tracker=entry1_tracker)
    assert entry1_tracker.violation is not None
    assert (entry1_dir / "ref010-temporal-8192" / "catalogue" / "catalogue-report.json").is_file()
    assert not (entry1_dir / "ref012-long-table-8192" / "runs").exists()
    entry1_disk = sum(f.stat().st_size for f in entry1_dir.rglob("*") if f.is_file())
    assert entry1_tracker.output_bytes == entry1_disk <= entry0_total + 4096
