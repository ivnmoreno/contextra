"""Independent M5 regression tests integrated after IR-006-IMP-01..07 remediation.

Uses synthetic fixtures and harmless offline arithmetic only. No network,
provider endpoints, or external artifacts. Preserves every behavioral assertion
from the independent evaluation suite verbatim.
"""

from __future__ import annotations

import copy
import hashlib
import json
from decimal import localcontext
from pathlib import Path
from typing import Any

import pytest

from contextra import (
    Dataset,
    EconomicsArtifact,
    EvaluationArtifact,
    PricingModel,
    ReferenceProfile,
    ReportingProjection,
    compare_runs,
    derive_economics,
    evaluate_result,
    load_builtin_dataset,
    load_config,
    load_dataset,
    load_pricing,
    load_reference_profile,
    load_result,
    project_run,
    run_experiment,
    verify_bundle,
)
from contextra.jsonio import Json, ReportingError, as_array, as_object, canonical, fingerprint
from contextra.reporting import (
    _publish_bundle,
    load_comparison,
    load_projection,
    render_projection_csv,
    render_projection_html,
    render_projection_markdown,
)
from contextra.reporting_model import _safe_metric_delta, compute_content_sha256
from contextra.results import deterministic_fingerprint

ROOT = Path(__file__).resolve().parents[2]
M1 = ROOT / "tests/fixtures/results/m1-offline-v1.json"
DEMO = ROOT / "examples/evaluation-demo"
PRICING = ROOT / "examples/economics-demo/pricing.json"


def persist_rehashed(obj: dict[str, Json], path: Path) -> Path:
    obj["content_sha256"] = compute_content_sha256(obj)
    path.write_text(canonical(obj) + "\n", encoding="utf-8")
    return path


def _reordered_projection_dict(proj_dict: dict[str, Json], order_digest: str) -> dict[str, Json]:
    """Return a copy of a projection dict with reversed question order and updated digests."""
    reordered = copy.deepcopy(proj_dict)
    aliases = as_object(reordered["aliases"])
    q_entries = [as_object(q) for q in as_array(aliases["questions"])]
    rev_digests = [str(q["match_digest"]) for q in reversed(q_entries)]
    aliases["questions"] = [
        {"alias": f"q-{idx + 1:03d}", "match_digest": dig} for idx, dig in enumerate(rev_digests)
    ]
    d2a = {dig: f"q-{idx + 1:03d}" for idx, dig in enumerate(rev_digests)}
    for raw_obs in as_array(reordered["observations"]):
        obs = as_object(raw_obs)
        obs["question_alias"] = d2a[str(obs["question_match_digest"])]
    as_object(as_object(reordered["hashes"])["match_digests"])["population_order_sha256"] = (
        order_digest
    )
    return reordered


@pytest.fixture
def demo(tmp_path: Path) -> tuple[Dataset, Path, ReferenceProfile, EvaluationArtifact]:
    ds = load_dataset(DEMO / "dataset")
    r = run_experiment(load_config(DEMO / "config.toml"))
    source = tmp_path / "result.json"
    source.write_text(canonical(r.to_dict()) + "\n", encoding="utf-8")
    profile = load_reference_profile(DEMO / "profile.json", dataset=ds)
    evaluation = evaluate_result(source, dataset=ds, profile=profile, evaluator="eval-v2")
    return ds, source, profile, evaluation


def test_unknown_nested_field_rejected(tmp_path: Path) -> None:
    obj = project_run(M1).to_dict()
    pop = as_object(as_object(as_array(obj["strategies"])[0])["population"])
    pop["private_canary"] = "SYNTHETIC_PRIVATE_SENTINEL"
    path = persist_rehashed(obj, tmp_path / "bad.json")
    with pytest.raises(ReportingError):
        load_projection(path)


def test_raw_alias_rejected(tmp_path: Path) -> None:
    obj = project_run(M1).to_dict()
    as_object(obj["aliases"])["run"] = "SYNTHETIC_PRIVATE_SENTINEL"
    path = persist_rehashed(obj, tmp_path / "bad.json")
    with pytest.raises(ReportingError):
        load_projection(path)


def test_csv_numeric_slot_cannot_emit_formula(tmp_path: Path) -> None:
    obj = project_run(M1).to_dict()
    doc_cov = as_object(
        as_object(as_object(as_array(obj["strategies"])[0])["retrieval"])["document_coverage_mean"]
    )
    doc_cov.update(state="known", value="=1+1")
    path = persist_rehashed(obj, tmp_path / "bad.json")
    with pytest.raises(ReportingError):
        render_projection_csv(load_projection(path))


def test_duplicate_question_identity_rejected(tmp_path: Path) -> None:
    obj = project_run(M1).to_dict()
    qs = as_array(as_object(obj["aliases"])["questions"])
    qs[1] = qs[0]
    path = persist_rehashed(obj, tmp_path / "bad.json")
    with pytest.raises(ReportingError):
        load_projection(path)


def test_inconsistent_verified_tier_rejected(tmp_path: Path) -> None:
    obj = project_run(M1).to_dict()
    # Other provenance fields still identify a recorded/unverified inspection.
    obj["evidence_tier"] = "verified_join"
    as_object(as_object(obj["provenance"])["optional_artifacts"])["dataset"] = "verified"
    path = persist_rehashed(obj, tmp_path / "bad.json")
    with pytest.raises(ReportingError):
        load_projection(path)


def test_inconsistent_comparison_rejected(tmp_path: Path) -> None:
    p = project_run(M1)
    obj = compare_runs([p, p]).to_dict()
    as_object(as_array(obj["metric_compatibility"])[0]).update(
        comparable=True,
        delta_permitted=True,
        classification="controlled",
        delta={"state": "known", "value": "999", "unit": "ratio", "reason_code": None},
    )
    path = persist_rehashed(obj, tmp_path / "bad.json")
    with pytest.raises(ReportingError):
        load_comparison(path)


def test_raw_legacy_metadata_not_disclosed(tmp_path: Path) -> None:
    obj = json.loads(M1.read_bytes())
    token = "SYNTHETIC_PRIVATE_VERSION_CANARY"
    obj["run"]["contextra_version"] = token
    exp = obj["experiment"]
    exp["experiment_fingerprint"] = fingerprint(
        {
            "dataset_fingerprint": obj["dataset"]["fingerprint"],
            "config_fingerprint": exp["config_fingerprint"],
            "contextra_version": token,
            "methods": exp["methods"],
            "provider": obj["provider"],
        }
    )
    obj["deterministic_content_sha256"] = deterministic_fingerprint(obj)
    path = tmp_path / "result.json"
    path.write_text(canonical(obj) + "\n", encoding="utf-8")
    assert as_object(load_result(path).to_dict()["run"])["contextra_version"] == token
    try:
        projection = project_run(path)
    except ReportingError:
        return  # Rejecting unsupported metadata is also safe.
    assert token not in canonical(projection.to_dict())


def test_eval_v2_incomplete_component_outcome_preserved(
    demo: tuple[Dataset, Path, ReferenceProfile, EvaluationArtifact],
    tmp_path: Path,
) -> None:
    ds, source, _, _ = demo
    obj = json.loads((DEMO / "profile.json").read_bytes())
    obj["questions"][0]["components"][0]["variants"] = ["different location"]
    path = tmp_path / "profile.json"
    path.write_text(canonical(obj), encoding="utf-8")
    profile = load_reference_profile(path, dataset=ds)
    evaluation = evaluate_result(source, dataset=ds, profile=profile, evaluator="eval-v2")
    expected = [as_object(r)["outcome"] for r in as_array(evaluation.to_dict()["rows"])]
    assert "incomplete_component_match" in expected
    p = project_run(source, dataset=ds, profile=profile, evaluator="eval-v2", evaluation=evaluation)
    assert [as_object(r)["outcome"] for r in as_array(p.to_dict()["observations"])] == expected


def test_different_exact_profiles_cannot_compare_quality_or_cps(
    demo: tuple[Dataset, Path, ReferenceProfile, EvaluationArtifact],
    tmp_path: Path,
) -> None:
    ds, source, p1, e1 = demo
    obj = json.loads((DEMO / "profile.json").read_bytes())
    obj["questions"][0]["components"][0]["variants"].append("different location")
    path = tmp_path / "profile.json"
    path.write_text(canonical(obj), encoding="utf-8")
    p2 = load_reference_profile(path, dataset=ds)
    assert p1.fingerprint != p2.fingerprint
    assert p1.profile_id == p2.profile_id and p1.revision == p2.revision
    e2 = evaluate_result(source, dataset=ds, profile=p2, evaluator="eval-v2")
    price = load_pricing(PRICING)
    inputs = [
        project_run(source, dataset=ds, profile=p, evaluator="eval-v2", evaluation=e, pricing=price)
        for p, e in [(p1, e1), (p2, e2)]
    ]
    result = compare_runs(inputs).to_dict()
    selected = [
        as_object(r)
        for r in as_array(result["metric_compatibility"])
        if as_object(r)["metric"] in {"configured_success_rate", "cps"}
    ]
    assert selected
    assert all(
        not r["delta_permitted"] and "different_profile" in as_array(r["suppression_reasons"])
        for r in selected
    )


def test_verified_delivered_coverage_preserved(
    demo: tuple[Dataset, Path, ReferenceProfile, EvaluationArtifact],
) -> None:
    ds, source, profile, ev = demo
    projection = project_run(
        source, dataset=ds, evaluator="eval-v2", profile=profile, evaluation=ev
    ).to_dict()
    expected = as_array(ev.to_dict()["rows"])
    obs_list = as_array(projection["observations"])
    for i, raw_row in enumerate(expected):
        row = as_object(raw_row)
        ev_map = as_object(row["evidence"])
        for k in ("document", "passage"):
            ev_cell = as_object(ev_map[k])
            if ev_cell["state"] == "measured":
                observed = as_object(
                    as_object(as_object(obs_list[i])["retrieval"])[f"{k}_coverage"]
                )
                assert observed["state"] == "known"
                assert float(str(observed["value"])) == ev_cell["value"]


def test_source_snapshot_cannot_join_other_bytes(
    demo: tuple[Dataset, Path, ReferenceProfile, EvaluationArtifact],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextra.reporting as reporting

    ds, source, profile, _ = demo
    first = source.read_bytes()
    replacement = json.loads(first)
    replacement["run"]["run_id"] = "ffffffff-ffff-4fff-8fff-ffffffffffff"
    source.write_text(canonical(replacement) + "\n", encoding="utf-8")
    second = source.read_bytes()
    assert hashlib.sha256(first).digest() != hashlib.sha256(second).digest()
    ev = evaluate_result(source, dataset=ds, profile=profile, evaluator="eval-v2")
    source.write_bytes(first)
    actual = reporting.load_evaluation_from_obj

    def swap(*args: Any, **kwargs: Any) -> Any:
        source.write_bytes(second)
        return actual(*args, **kwargs)

    monkeypatch.setattr(reporting, "load_evaluation_from_obj", swap)
    try:
        with pytest.raises(ReportingError):
            project_run(source, dataset=ds, evaluator="eval-v2", profile=profile, evaluation=ev)
    finally:
        source.write_bytes(first)


def test_successful_publication_always_verifies(tmp_path: Path) -> None:
    p = project_run(M1)

    def fail(stage: str) -> None:
        if stage == "cleanup":
            raise OSError("synthetic cleanup fault")

    try:
        dest = _publish_bundle(p, tmp_path / "bundle", _fault_hook=fail)
    except ReportingError:
        return  # Controlled failure is preferable to false success.
    assert verify_bundle(dest).artifact_content_sha256 == p.content_sha256


def test_delta_is_exact_and_independent_of_ambient_context() -> None:
    with localcontext() as ctx:
        ctx.prec = 5
        d = _safe_metric_delta(
            "1",
            "123456.000000000000000000000001",
            unit="USD",
            delta_permitted=True,
            base_state="known",
            cand_state="known",
            suppressions=[],
        )
    assert d["value"] == "123455.000000000000000000000001"


def test_hybrid_routing_cap_difference_is_disclosed(tmp_path: Path) -> None:
    cfg = (ROOT / "examples/hybrid-offline/config.toml").read_text(encoding="utf-8")
    ds = load_builtin_dataset("reference-v1")
    projections = []
    for cap in (1630, 1):
        path = tmp_path / f"{cap}.toml"
        path.write_text(
            cfg.replace("full_context_max_tokens = 1630", f"full_context_max_tokens = {cap}"),
            encoding="utf-8",
        )
        result = run_experiment(load_config(path))
        source = tmp_path / f"{cap}.json"
        source.write_text(canonical(result.to_dict()) + "\n", encoding="utf-8")
        projections.append(project_run(source, dataset=ds))
    routes = [
        {
            as_object(r)["effective_route"]
            for r in as_array(p.to_dict()["strategies"])
            if as_object(r)["strategy_id"] == "hybrid"
        }
        for p in projections
    ]
    assert routes[0] != routes[1]
    comparison = compare_runs(projections).to_dict()
    assert comparison["declared_treatment_differences"], "Changed routing cap must be disclosed"


# ---------------------------------------------------------------------------
# Integrated probes from test_feature006_remaining.py (preserved verbatim)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["projection", "comparison"])
def test_limitation_text_cannot_disclose_arbitrary_content(tmp_path: Path, kind: str) -> None:
    p = project_run(M1)
    obj: dict[str, Json]
    loader: Any
    obj, loader = (
        (p.to_dict(), load_projection)
        if kind == "projection"
        else (compare_runs([p, p]).to_dict(), load_comparison)
    )
    canary = "SYNTHETIC_PRIVATE_SENTINEL"
    as_object(as_array(obj["limitations"])[0])["text"] = canary
    try:
        loaded = loader(persist_rehashed(obj, tmp_path / "tampered.json"))
    except ReportingError:
        return
    leaked = canary in canonical(loaded.to_dict())
    assert not leaked, "Arbitrary limitation text survived validation"


def test_suppressed_metric_cannot_contain_numeric_delta(tmp_path: Path) -> None:
    p = project_run(M1)
    obj = compare_runs([p, p]).to_dict()
    row = next(
        as_object(r)
        for r in as_array(obj["metric_compatibility"])
        if not as_object(r)["delta_permitted"]
    )
    as_object(row["delta"]).update(state="known", value="999", reason_code=None)
    with pytest.raises(ReportingError):
        load_comparison(persist_rehashed(obj, tmp_path / "tampered.json"))


@pytest.fixture
def pricing_demo(tmp_path: Path) -> tuple[Dataset, Any, Path]:
    dataset = load_dataset(DEMO / "dataset")
    result = run_experiment(load_config(DEMO / "config.toml"))
    source = tmp_path / "result.json"
    source.write_text(canonical(result.to_dict()) + "\n", encoding="utf-8")
    return dataset, result, source


def test_different_pricing_bases_suppress_cost_and_cps(
    tmp_path: Path,
    pricing_demo: tuple[Dataset, Any, Path],
) -> None:
    dataset, result, source = pricing_demo
    original = load_pricing(PRICING)
    bound = json.loads(PRICING.read_bytes())
    provider = as_object(result.to_dict()["provider"])
    bound["basis_kind"] = "provider_model_bound"
    bound["bindings"] = {
        "generation": {"provider_kind": provider["kind"], "model": provider["model"]}
    }
    path = tmp_path / "bound.json"
    path.write_text(canonical(bound), encoding="utf-8")
    alternative = load_pricing(path)
    projections = [project_run(source, dataset=dataset, pricing=p) for p in (original, alternative)]
    rows = [
        as_object(r)
        for r in as_array(compare_runs(projections).to_dict()["metric_compatibility"])
        if as_object(r)["family"] in {"complete_modeled_cost", "cost_per_success"}
    ]
    assert rows
    assert all(
        not r["delta_permitted"]
        and "different_pricing_basis_or_categories" in as_array(r["suppression_reasons"])
        for r in rows
    )


def test_pricing_basis_is_preserved_in_projection(
    pricing_demo: tuple[Dataset, Any, Path],
) -> None:
    dataset, _, source = pricing_demo
    pricing = load_pricing(PRICING)
    economics = derive_economics(
        source, dataset=dataset, pricing=pricing, evaluator="eval-v1"
    ).to_dict()
    assert as_object(economics["pricing"])["basis_kind"] == "uniform_hypothetical"
    preserved = "uniform_hypothetical" in canonical(
        project_run(source, dataset=dataset, pricing=pricing).to_dict()
    )
    assert preserved, "The source pricing basis was discarded"


# ---------------------------------------------------------------------------
# Deeper root-cause hardening & scientific preservation checks
# ---------------------------------------------------------------------------


def test_contradictory_suppressed_comparison_states_rejected(tmp_path: Path) -> None:
    p = project_run(M1)
    base_cmp = compare_runs([p, p]).to_dict()

    def _expect_rejected(mutator: Any) -> None:
        tampered = json.loads(canonical(base_cmp))
        mutator(tampered)
        with pytest.raises(ReportingError):
            load_comparison(persist_rehashed(tampered, tmp_path / "bad-cmp.json"))

    def _suppressed_row(doc: dict[str, Json]) -> dict[str, Json]:
        return next(
            as_object(r)
            for r in as_array(doc["metric_compatibility"])
            if not as_object(r)["delta_permitted"]
        )

    _expect_rejected(lambda d: _suppressed_row(d).update(suppression_reasons=[]))
    _expect_rejected(lambda d: _suppressed_row(d).update(classification="controlled"))
    _expect_rejected(
        lambda d: as_object(_suppressed_row(d)["delta"]).update(value="0", state="suppressed")
    )
    _expect_rejected(lambda d: as_object(_suppressed_row(d)["delta"]).update(reason_code=None))
    _expect_rejected(
        lambda d: as_object(_suppressed_row(d)["delta"]).update(reason_code="different_dataset")
    )
    _expect_rejected(
        lambda d: (
            as_object(_suppressed_row(d)["delta"]).update(state="suppressed")
            if any(
                as_object(v)["state"] == "not_applicable"
                for v in as_array(_suppressed_row(d)["values"])
            )
            else _suppressed_row(d).update(classification="controlled")
        )
    )


def test_pricing_triggers_unused_bindings_and_category_ownership_preserved(
    tmp_path: Path,
    pricing_demo: tuple[Dataset, Any, Path],
) -> None:
    dataset, result, source = pricing_demo
    provider = as_object(result.to_dict()["provider"])
    pricing_doc: dict[str, Any] = {
        "schema": "contextra.pricing/1",
        "pricing_id": "bound-with-exclusions",
        "version": "1.0.0",
        "currency": "USD",
        "basis_kind": "provider_model_bound",
        "basis_description": (
            "Provider-bound schedule with excluded trigger and unused embed binding."
        ),
        "bindings": {
            "generation": {"provider_kind": provider["kind"], "model": provider["model"]},
            "embedding": {"provider_kind": "offline", "model": "unused-embed-fixture"},
        },
        "excluded_categories": ["corpus_embeddings"],
        "excluded_triggers": ["query_started"],
        "token_rates": {
            "query_embeddings": {"unit": "per_million_tokens", "state": "known", "rate": "0.5"},
            "generation_input": {"unit": "per_million_tokens", "state": "known", "rate": "2"},
            "generation_output": {"unit": "per_million_tokens", "state": "known", "rate": "6"},
        },
        "fixed_charges": [
            {
                "charge_id": "prep-fee",
                "category": "fixed_preparation",
                "trigger": "preparation_started",
                "unit": "per_preparation",
                "state": "known",
                "amount": "0.25",
            }
        ],
    }
    p_path = tmp_path / "pricing-excl.json"
    p_path.write_text(canonical(pricing_doc), encoding="utf-8")
    pricing: PricingModel = load_pricing(p_path)
    econ_art: EconomicsArtifact = derive_economics(
        source, dataset=dataset, pricing=pricing, evaluator="eval-v1"
    )
    proj = project_run(source, dataset=dataset, pricing=pricing)
    proj_dict = proj.to_dict()

    ps = as_object(as_object(proj_dict["provenance"])["pricing_scope"])
    assert ps["basis_kind"] == "provider_model_bound"
    assert ps["excluded_triggers"] == ["query_started"]
    assert ps["unused_bindings"] == ["embedding"]
    assert as_object(ps["bindings_summary"])["embedding"] == "declared_unused_in_workload"
    assert "provider_model_bound_schedule" in as_array(ps["modeled_assumptions"])

    strat_by_id = {
        str(as_object(s)["strategy_id"]): as_object(s) for s in as_array(proj_dict["strategies"])
    }
    strat0 = strat_by_id["full_context"]
    econ0 = as_object(strat0["economics"])
    assert econ0["excluded_triggers"] == ["query_started"]
    by_cat = as_object(econ0["by_category"])
    assert set(by_cat) == {
        "corpus_embeddings",
        "declared_infrastructure",
        "fixed_preparation",
        "generation_input",
        "generation_output",
        "query_embeddings",
    }
    assert as_object(by_cat["fixed_preparation"])["state"] == "not_applicable"
    assert as_object(by_cat["fixed_preparation"])["zero_origin"] == "no_consumption"
    assert as_object(by_cat["query_embeddings"])["zero_origin"] == "no_consumption"
    lex_by_cat = as_object(as_object(strat_by_id["lexical_rag"]["economics"])["by_category"])
    assert as_object(lex_by_cat["fixed_preparation"])["state"] == "known"
    assert as_object(lex_by_cat["fixed_preparation"])["complete_total"] == "0.25"
    assert econ0["ledger_ownership"]
    assert as_object(econ0["ledger_ownership"])["owns_fixed_and_prep"] is True
    assert "strategy_preparation" in as_array(as_object(econ0["ledger_ownership"])["scopes"])
    assert "observed_or_estimated_usage" in as_array(
        as_object(econ0["ledger_ownership"])["provenance_kinds"]
    )
    assert (
        as_object(as_object(proj_dict["workload"])["preparation_scope"])[
            "shared_prep_never_double_counted"
        ]
        is True
    )
    assert canonical(econ0["complete_total"]) != ""

    # Confirm agreement with EconomicsArtifact directly (partial complete_total + known_subtotal)
    econ_s0 = as_object(as_array(econ_art.to_dict()["summaries"])[0])
    assert as_object(econ0["complete_total"])["state"] == "partial"
    assert as_object(econ_s0["cost"])["complete_total"] is None
    assert (
        as_object(econ0["known_subtotal"])["value"] == as_object(econ_s0["cost"])["known_subtotal"]
    )

    # CSV, Markdown, and HTML preserve the pricing basis & breakdown without leaking model names
    csv_out = render_projection_csv(proj)
    md_out = render_projection_markdown(proj)
    html_out = render_projection_html(proj)
    for rendered in (csv_out, html_out):
        assert "provider_model_bound" in rendered
        assert "query_started" in rendered
        assert "unused-embed-fixture" not in rendered
    assert "provider\\_model\\_bound" in md_out
    assert "query\\_started" in md_out
    assert "unused-embed-fixture" not in md_out


def test_zero_origin_not_applicable_and_mixed_embedding_origins_preserved() -> None:
    from contextra.reporting_model import _project_econ_cost_obj, build_projection_payload

    na_cost = _project_econ_cost_obj(
        {
            "state": "not_applicable",
            "zero_origin": "no_consumption",
            "reason": "no_generation_attempt",
        },
        "USD",
    )
    assert na_cost["state"] == "not_applicable"
    assert na_cost["zero_origin"] == "no_consumption"

    raw_res = run_experiment(load_config(ROOT / "examples/dense-offline/config.toml")).to_dict()
    obs_list = [as_object(r) for r in as_array(raw_res["observations"])]
    dense_rows = [r for r in obs_list if r["strategy_id"] == "dense_rag"]
    assert len(dense_rows) >= 2
    # Build synthetic recorded result mixing reported and estimated embedding tokens
    dense_rows[0]["embedding"] = {
        "attempted": True,
        "completed": True,
        "tokens": {"origin": "provider_reported", "source": "endpoint", "value": 10},
        "cost": {"origin": "unavailable", "reason": "no pricing"},
        "identity_ref": "q0",
        "query_vector_sha256": "a" * 64,
    }
    dense_rows[1]["embedding"] = {
        "attempted": True,
        "completed": True,
        "tokens": {
            "origin": "estimated",
            "method": "utf8-bytes-div4-v1",
            "source": "offline_fixture",
            "value": 15,
        },
        "cost": {"origin": "unavailable", "reason": "no pricing"},
        "identity_ref": "q1",
        "query_vector_sha256": "b" * 64,
    }
    extra_toks: list[int] = [
        int(val)
        for r in dense_rows[2:]
        for val in [as_object(as_object(r["embedding"])["tokens"]).get("value")]
        if type(val) is int
    ]
    expected_emb_sum = 10 + 15 + sum(extra_toks)
    proj = build_projection_payload(
        raw_res, result_sha256="c" * 64, evidence_tier="recorded_inspection"
    )
    dense_s = next(
        as_object(s)
        for s in as_array(proj["strategies"])
        if as_object(s)["strategy_id"] == "dense_rag"
    )
    q_emb = as_object(as_object(dense_s["tokens"])["query_embedding_sum"])
    assert q_emb["origin"] == "mixed"
    assert q_emb["value"] == str(expected_emb_sum)
    assert q_emb["reason_code"] == "mixed_token_origins"


def test_hybrid_preparation_scope_and_ledger_ownership_without_double_counting(
    tmp_path: Path,
) -> None:
    cfg_path = ROOT / "examples/hybrid-offline/config.toml"
    ds = load_builtin_dataset("reference-v1")
    result = run_experiment(load_config(cfg_path))
    source = tmp_path / "hybrid.json"
    source.write_text(canonical(result.to_dict()) + "\n", encoding="utf-8")
    pricing_doc: dict[str, Any] = json.loads(PRICING.read_bytes())
    pricing_doc["excluded_categories"] = [
        "corpus_embeddings",
        "query_embeddings",
        "declared_infrastructure",
    ]
    pricing_doc["fixed_charges"] = [
        {
            "charge_id": "hybrid-prep-fixed",
            "category": "fixed_preparation",
            "trigger": "preparation_started",
            "unit": "per_preparation",
            "state": "known",
            "amount": "0.1",
        }
    ]
    p_path = tmp_path / "hybrid-pricing.json"
    p_path.write_text(canonical(pricing_doc), encoding="utf-8")
    pricing = load_pricing(p_path)

    proj = project_run(source, dataset=ds, pricing=pricing).to_dict()
    prep_scope = as_object(as_object(proj["workload"])["preparation_scope"])
    assert as_object(prep_scope["hybrid"])["status"] == "completed"
    assert prep_scope["shared_prep_never_double_counted"] is True

    hybrid_views = [
        as_object(s)
        for s in as_array(proj["strategies"])
        if as_object(s)["strategy_id"] == "hybrid"
    ]
    whole = next(s for s in hybrid_views if s["effective_route"] is None)
    routes = [s for s in hybrid_views if s["effective_route"] is not None]
    assert routes
    assert as_object(whole["preparation"])["owns_shared_preparation"] is True
    assert (
        as_object(as_object(whole["economics"])["ledger_ownership"])["owns_fixed_and_prep"] is True
    )
    assert "strategy_preparation" in as_array(
        as_object(as_object(whole["economics"])["ledger_ownership"])["scopes"]
    )
    for rv in routes:
        assert as_object(rv["preparation"])["owns_shared_preparation"] is False
        lo = as_object(as_object(rv["economics"])["ledger_ownership"])
        assert lo["owns_fixed_and_prep"] is False
        assert "strategy_preparation" not in as_array(lo["scopes"])
        assert (
            as_object(as_object(rv["economics"])["unallocated_shared_prep"])["state"]
            == "not_applicable"
        )


@pytest.fixture
def controlled_eval_comparison(tmp_path: Path) -> dict[str, Json]:
    ds = load_dataset(DEMO / "dataset")
    result = run_experiment(load_config(DEMO / "config.toml"))
    source = tmp_path / "result.json"
    source.write_text(canonical(result.to_dict()) + "\n", encoding="utf-8")
    p = project_run(source, dataset=ds)
    obj = compare_runs([p, p]).to_dict()
    assert obj["classification"] == "controlled"
    assert any(
        as_object(r)["delta_permitted"] and as_object(r)["family"] == "answer_evidence_quality"
        for r in as_array(obj["metric_compatibility"])
    )
    return obj


@pytest.mark.parametrize("mismatch", ["dataset", "question_order"])
def test_persisted_controlled_rows_reject_incompatible_run_metadata(
    tmp_path: Path, controlled_eval_comparison: dict[str, Json], mismatch: str
) -> None:
    obj = copy.deepcopy(controlled_eval_comparison)
    runs = as_array(obj["runs"])
    run0 = as_object(runs[0])
    run1 = as_object(runs[1])
    global_aliases = as_object(obj["global_aliases"])
    datasets = as_array(global_aliases["datasets"])
    pop = as_object(obj["population_alignment"])

    if mismatch == "dataset":
        digest = "e" * 64
        assert digest != run0["dataset_match_digest"]
        datasets.append({"alias": "dataset-002", "match_digest": digest})
        run1["dataset_alias"] = "dataset-002"
        run1["dataset_match_digest"] = digest
        obj["declared_treatment_differences"] = ["dataset"]
    else:
        pop["exact_question_order_match"] = False
        obj["classification"] = "exploratory"
        obj["declared_treatment_differences"] = ["question_population"]
    # The affected quality rows still claim controlled numerical comparability.
    path = persist_rehashed(obj, tmp_path / "comparison.json")
    with pytest.raises(ReportingError):
        load_comparison(path)


def test_persisted_comparison_consistency_rejects_contradictory_states(
    tmp_path: Path,
) -> None:
    ds = load_dataset(DEMO / "dataset")
    profile = load_reference_profile(DEMO / "profile.json", dataset=ds)
    pricing = load_pricing(PRICING)
    res_obj = run_experiment(load_config(DEMO / "config.toml")).to_dict()
    src = tmp_path / "demo.json"
    src.write_text(canonical(res_obj) + "\n", encoding="utf-8")
    ev2 = evaluate_result(src, dataset=ds, profile=profile, evaluator="eval-v2")
    econ = derive_economics(
        src, dataset=ds, pricing=pricing, evaluator="eval-v2", profile=profile, evaluation=ev2
    )
    proj = project_run(
        src,
        dataset=ds,
        profile=profile,
        evaluator="eval-v2",
        evaluation=ev2,
        pricing=pricing,
        economics=econ,
    )
    base_cmp = compare_runs([proj, proj]).to_dict()
    assert base_cmp["classification"] == "controlled"

    def assert_rejected(tag: str, mutator: Any) -> None:
        obj = copy.deepcopy(base_cmp)
        mutator(obj)
        path = persist_rehashed(obj, tmp_path / f"bad-{tag}.json")
        with pytest.raises(ReportingError):
            load_comparison(path)

    def _add_gen_model_alias(obj: dict[str, Json], alias: str, digest: str) -> None:
        models = as_array(as_object(obj["global_aliases"])["generation_models"])
        models.append({"alias": alias, "match_digest": digest})

    # 1. Missing declared treatment difference on run metadata divergence
    def mut_missing_treatment(obj: dict[str, Json]) -> None:
        r1 = as_object(as_array(obj["runs"])[1])
        r1["evaluation_method"] = "eval-v1"
        obj["declared_treatment_differences"] = []

    assert_rejected("missing-treatment", mut_missing_treatment)

    # 2. Classification claims controlled while dataset differs (even if suppressed)
    def mut_controlled_dataset(obj: dict[str, Json]) -> None:
        digest = "f" * 64
        as_array(as_object(obj["global_aliases"])["datasets"]).append(
            {"alias": "dataset-002", "match_digest": digest}
        )
        r1 = as_object(as_array(obj["runs"])[1])
        r1["dataset_alias"] = "dataset-002"
        r1["dataset_match_digest"] = digest
        obj["declared_treatment_differences"] = ["dataset"]

    assert_rejected("controlled-dataset", mut_controlled_dataset)

    # 3. Population alignment inconsistency (set mismatch without per_run unmatched counts)
    def mut_pop_set_inconsistent(obj: dict[str, Json]) -> None:
        pop = as_object(obj["population_alignment"])
        pop["exact_question_set_match"] = False
        obj["classification"] = "exploratory"
        obj["declared_treatment_differences"] = ["question_population"]

    assert_rejected("pop-set-inconsistent", mut_pop_set_inconsistent)

    # 4. Contradictory per_run paired/unmatched counts
    def mut_pop_paired_count(obj: dict[str, Json]) -> None:
        per_run = as_array(as_object(obj["population_alignment"])["per_run"])
        as_object(per_run[1])["paired_question_count"] = 1

    assert_rejected("pop-paired-count", mut_pop_paired_count)

    # 5. Comparable quality row with unequal denominators across runs
    def mut_unequal_denominators(obj: dict[str, Json]) -> None:
        row = next(
            as_object(r)
            for r in as_array(obj["metric_compatibility"])
            if as_object(r)["metric"] == "configured_success_rate"
        )
        as_object(as_array(row["values"])[1])["denominator"] = 1

    assert_rejected("unequal-denom", mut_unequal_denominators)

    # 5b. Comparable answerable quality row with mismatched denominator (2 != 1)
    def mut_answerable_mismatched_denom(obj: dict[str, Json]) -> None:
        row = next(
            as_object(r)
            for r in as_array(obj["metric_compatibility"])
            if as_object(r)["metric"] == "answerable_correct_rate"
        )
        as_object(as_array(row["values"])[1])["denominator"] = 2

    assert_rejected("answerable-mismatched-denom", mut_answerable_mismatched_denom)

    # 6. Comparable quality row after evaluator mismatch
    def mut_eval_mismatch_comparable(obj: dict[str, Json]) -> None:
        r1 = as_object(as_array(obj["runs"])[1])
        r1["evaluation_method"] = "eval-v1"
        obj["declared_treatment_differences"] = ["evaluation_method"]

    assert_rejected("eval-mismatch", mut_eval_mismatch_comparable)

    # 7. Comparable quality row after profile mismatch
    def mut_profile_mismatch_comparable(obj: dict[str, Json]) -> None:
        p2 = "c" * 64
        as_array(as_object(obj["global_aliases"])["profiles"]).append(
            {"alias": "profile-002", "match_digest": p2}
        )
        r1 = as_object(as_array(obj["runs"])[1])
        r1["profile_alias"] = "profile-002"
        r1["profile_match_digest"] = p2
        obj["declared_treatment_differences"] = ["profile"]

    assert_rejected("profile-mismatch", mut_profile_mismatch_comparable)

    # 8. Comparable prompt token row across different generation models
    def mut_prompt_cross_model(obj: dict[str, Json]) -> None:
        _add_gen_model_alias(obj, "model-002", "a" * 64)
        r1 = as_object(as_array(obj["runs"])[1])
        r1["generation_model_alias"] = "model-002"
        obj["declared_treatment_differences"] = ["generation_model"]

    assert_rejected("prompt-cross-model", mut_prompt_cross_model)

    # 9. Comparable latency row when execution_mode differs or runtime unknown
    def mut_latency_runtime_unknown(obj: dict[str, Json]) -> None:
        r0 = as_object(as_array(obj["runs"])[0])
        r1 = as_object(as_array(obj["runs"])[1])
        r0["runtime_conditions_known"] = True
        r1["runtime_conditions_known"] = False
        r1["execution_mode"] = "real"
        obj["declared_treatment_differences"] = ["execution_mode", "runtime_conditions"]
        obj["classification"] = "exploratory"
        lat_row = next(
            as_object(r)
            for r in as_array(obj["metric_compatibility"])
            if as_object(r)["family"] == "latency" and as_object(r)["comparable"] is False
        )
        lat_row["comparable"] = True
        lat_row["structural_comparable"] = True
        lat_row["delta_permitted"] = False
        lat_row["suppression_reasons"] = []

    assert_rejected("latency-runtime-unknown", mut_latency_runtime_unknown)

    # 9b. Latency row claims comparable=True while both offline runs have unknown runtime conditions
    def mut_latency_comparable_when_runtime_unknown(obj: dict[str, Json]) -> None:
        lat_row = next(
            as_object(r)
            for r in as_array(obj["metric_compatibility"])
            if as_object(r)["metric"] == "end_to_end_ms_mean"
        )
        lat_row["comparable"] = True
        lat_row["structural_comparable"] = True
        lat_row["delta_permitted"] = False
        lat_row["suppression_reasons"] = []

    assert_rejected("latency-both-unknown", mut_latency_comparable_when_runtime_unknown)

    # 10. Comparable modeled cost / CPS when pricing differs or CPS undefined
    def mut_cost_pricing_mismatch(obj: dict[str, Json]) -> None:
        as_array(as_object(obj["global_aliases"])["pricings"]).append(
            {"alias": "pricing-002", "match_digest": "b" * 64}
        )
        r1 = as_object(as_array(obj["runs"])[1])
        r1["pricing_alias"] = "pricing-002"
        obj["declared_treatment_differences"] = ["pricing"]

    assert_rejected("cost-pricing-mismatch", mut_cost_pricing_mismatch)

    # 11. Comparable CPS when candidate successes are zero / undefined
    def mut_cps_undefined_comparable(obj: dict[str, Json]) -> None:
        row = next(
            as_object(r)
            for r in as_array(obj["metric_compatibility"])
            if as_object(r)["metric"] == "cps"
        )
        cand_val = as_object(as_array(row["values"])[1])
        cand_val["state"] = "undefined"
        cand_val["value"] = None
        cand_val["reason_code"] = "zero_successes_undefined_cps"

    assert_rejected("cps-undefined", mut_cps_undefined_comparable)

    # 12. Multi-factor run pair claiming controlled classification despite valid suppressions
    def mut_multifactor_controlled(obj: dict[str, Json]) -> None:
        _add_gen_model_alias(obj, "model-002", "a" * 64)
        as_array(as_object(obj["global_aliases"])["pricings"]).append(
            {"alias": "pricing-002", "match_digest": "b" * 64}
        )
        r1 = as_object(as_array(obj["runs"])[1])
        r1["generation_model_alias"] = "model-002"
        r1["pricing_alias"] = "pricing-002"
        obj["declared_treatment_differences"] = ["generation_model", "pricing"]
        for raw_row in as_array(obj["metric_compatibility"]):
            row = as_object(raw_row)
            if row["family"] == "token_usage" and str(row["metric"]).startswith("prompt"):
                row["comparable"] = False
                row["structural_comparable"] = False
                row["delta_permitted"] = False
                row["delta"] = {
                    "state": "suppressed",
                    "value": None,
                    "unit": as_object(row["delta"])["unit"],
                    "reason_code": "different_tokenizer_or_scope",
                }
                row["classification"] = "incompatible"
                row["suppression_reasons"] = ["different_tokenizer_or_scope"]
            elif row["family"] in {"complete_modeled_cost", "cost_per_success"}:
                row["comparable"] = False
                row["structural_comparable"] = False
                row["delta_permitted"] = False
                row["delta"] = {
                    "state": "suppressed",
                    "value": None,
                    "unit": as_object(row["delta"])["unit"],
                    "reason_code": "different_pricing_basis_or_categories",
                }
                row["classification"] = "incompatible"
                row["suppression_reasons"] = ["different_pricing_basis_or_categories"]

    assert_rejected("multifactor-controlled", mut_multifactor_controlled)

    # 13. Currency mismatch on comparable modeled cost / CPS row
    def mut_currency_mismatch_comparable(obj: dict[str, Json]) -> None:
        cost_row = next(
            as_object(r)
            for r in as_array(obj["metric_compatibility"])
            if as_object(r)["family"] == "complete_modeled_cost"
        )
        as_object(as_array(cost_row["values"])[1])["unit"] = "EUR"
        as_object(cost_row["delta"])["unit"] = "EUR"

    assert_rejected("currency-mismatch", mut_currency_mismatch_comparable)

    # 14. Recorded-tier runs claiming controlled classification
    def mut_recorded_claims_controlled(obj: dict[str, Json]) -> None:
        for raw_r in as_array(obj["runs"]):
            r = as_object(raw_r)
            r["evidence_tier"] = "recorded_inspection"
            r["evaluation_source"] = "recorded_result"

    assert_rejected("recorded-claims-controlled", mut_recorded_claims_controlled)

    # 15. Per-pair inconsistent different_question_population_or_order across sibling rows
    proj_reord = load_projection(
        persist_rehashed(
            _reordered_projection_dict(proj.to_dict(), "8" * 64),
            tmp_path / "proj-reord.json",
        )
    )
    cmp_3 = compare_runs([proj, proj, proj_reord]).to_dict()
    pair_1_3_row = next(
        as_object(r)
        for r in as_array(cmp_3["metric_compatibility"])
        if as_object(r)["baseline_run"] == "run-001"
        and as_object(r)["candidate_run"] == "run-003"
        and as_object(r)["family"] == "execution_status"
    )
    pair_1_3_row["suppression_reasons"] = []
    pair_1_3_row["comparable"] = True
    pair_1_3_row["structural_comparable"] = True
    pair_1_3_row["classification"] = "exploratory"
    with pytest.raises(ReportingError):
        load_comparison(persist_rehashed(cmp_3, tmp_path / "bad-inconsistent-pair-order.json"))


def test_comparison_preserves_legitimately_compatible_metrics_and_pairs(
    tmp_path: Path,
) -> None:
    ds = load_dataset(DEMO / "dataset")
    res_dict = run_experiment(load_config(DEMO / "config.toml")).to_dict()
    src_a = tmp_path / "run-a.json"
    src_a.write_text(canonical(res_dict) + "\n", encoding="utf-8")
    proj_a = project_run(src_a, dataset=ds)

    # Reverse question order in run C (same question set, different order) while preserving schema
    proj_c = load_projection(
        persist_rehashed(
            _reordered_projection_dict(proj_a.to_dict(), "9" * 64),
            tmp_path / "proj-c.json",
        )
    )

    cmp_3way = compare_runs([proj_a, proj_a, proj_c]).to_dict()

    assert cmp_3way["classification"] == "exploratory"
    assert as_object(cmp_3way["population_alignment"])["exact_question_order_match"] is False
    assert as_object(cmp_3way["population_alignment"])["exact_question_set_match"] is True

    # Matching pair (run-001, run-002) MUST NOT be blanket-suppressed when run-003 is reordered.
    pair_1_2 = [
        as_object(r)
        for r in as_array(cmp_3way["metric_compatibility"])
        if as_object(r)["baseline_run"] == "run-001" and as_object(r)["candidate_run"] == "run-002"
    ]
    pair_1_3 = [
        as_object(r)
        for r in as_array(cmp_3way["metric_compatibility"])
        if as_object(r)["baseline_run"] == "run-001" and as_object(r)["candidate_run"] == "run-003"
    ]
    assert any(
        r["metric"] == "answerable_correct_rate" and r["comparable"] and r["structural_comparable"]
        for r in pair_1_2
    )
    assert all(
        (not r["comparable"])
        and (not r["structural_comparable"])
        and "different_question_population_or_order" in as_array(r["suppression_reasons"])
        for r in pair_1_3
    )

    # Roundtrip persistence verification succeeds on non-blanket-suppressed 3-way comparison.
    cmp_path = tmp_path / "cmp-3way.json"
    cmp_path.write_text(canonical(cmp_3way) + "\n", encoding="utf-8")
    loaded = load_comparison(cmp_path).to_dict()
    assert loaded["content_sha256"] == cmp_3way["content_sha256"]

    # Mixed compatibility 2-way comparison: pricing differs while other families stay comparable.
    p1 = load_pricing(PRICING)
    prov = as_object(res_dict["provider"])
    alt_pricing_doc = json.loads(PRICING.read_bytes())
    alt_pricing_doc["pricing_id"] = "alt-pricing-basis"
    alt_pricing_doc["basis_kind"] = "provider_model_bound"
    alt_pricing_doc["bindings"] = {
        "generation": {"provider_kind": prov["kind"], "model": prov["model"]},
    }
    alt_pricing_doc["basis_description"] = "Alternate pricing basis for mixed compatibility check."
    alt_pricing_path = tmp_path / "alt-pricing.json"
    alt_pricing_path.write_text(canonical(alt_pricing_doc), encoding="utf-8")
    p2 = load_pricing(alt_pricing_path)
    proj_p1 = project_run(src_a, dataset=ds, pricing=p1)
    proj_p2 = project_run(src_a, dataset=ds, pricing=p2)
    mixed_cmp = compare_runs([proj_p1, proj_p2]).to_dict()
    mixed_rows = [as_object(r) for r in as_array(mixed_cmp["metric_compatibility"])]
    assert any(
        r["family"] == "execution_status"
        and r["comparable"]
        and r["structural_comparable"]
        and r["delta_permitted"]
        for r in mixed_rows
    )
    assert any(
        r["metric"] == "answerable_correct_rate"
        and r["comparable"]
        and r["structural_comparable"]
        and r["delta_permitted"]
        for r in mixed_rows
    )
    assert any(
        r["family"] in {"complete_modeled_cost", "cost_per_success"}
        and (not r["comparable"])
        and "different_pricing_basis_or_categories" in as_array(r["suppression_reasons"])
        for r in mixed_rows
    )
    mixed_path = tmp_path / "cmp-mixed.json"
    mixed_path.write_text(canonical(mixed_cmp) + "\n", encoding="utf-8")
    assert load_comparison(mixed_path).to_dict()["content_sha256"] == mixed_cmp["content_sha256"]


def _make_population_projection(tmp_path: Path, name: str, qids: list[str]) -> ReportingProjection:
    ds_dir = tmp_path / f"ds-{name}"
    ds_dir.mkdir(parents=True)
    docs = [{"id": "pier", "text": "Pier crews store rope at the blue locker and mark it RT-7."}]
    qs = [{"id": q, "text": f"Where do pier crews store rope for {q}?"} for q in qids]
    anns = [
        {
            "question_id": q,
            "answerable": True,
            "category": "fact",
            "expected_answers": ["blue locker"],
            "evidence": [
                {
                    "document_id": "pier",
                    "passage_id": "pier#1",
                    "quote": "Pier crews store rope at the blue locker and mark it RT-7.",
                }
            ],
        }
        for q in qids
    ]
    (ds_dir / "documents.jsonl").write_text(
        "\n".join(json.dumps(x) for x in docs) + "\n", encoding="utf-8"
    )
    (ds_dir / "questions.jsonl").write_text(
        "\n".join(json.dumps(x) for x in qs) + "\n", encoding="utf-8"
    )
    (ds_dir / "annotations.jsonl").write_text(
        "\n".join(json.dumps(x) for x in anns) + "\n", encoding="utf-8"
    )
    manifest = {
        "schema_version": 2,
        "dataset_id": name,
        "version": "1.0.0",
        "title": f"Dataset {name}",
        "description": "Synthetic population alignment dataset",
        "license": "Apache-2.0",
        "provenance": "Synthetic offline test",
        "language": "en",
        "files": {
            "documents": "documents.jsonl",
            "questions": "questions.jsonl",
            "annotations": "annotations.jsonl",
        },
    }
    (ds_dir / "manifest.json").write_text(canonical(manifest) + "\n", encoding="utf-8")
    cfg_path = tmp_path / f"cfg-{name}.toml"
    cfg_path.write_text(
        f'[dataset]\npath = "{ds_dir}"\n'
        '[strategies]\nenabled = ["full_context", "lexical_rag"]\n'
        "[rag]\ntop_k = 1\n"
        '[provider]\nkind = "offline"\n',
        encoding="utf-8",
    )
    res = run_experiment(load_config(cfg_path))
    res_path = tmp_path / f"res-{name}.json"
    res_path.write_text(canonical(res.to_dict()) + "\n", encoding="utf-8")
    return project_run(res_path, dataset=load_dataset(ds_dir))


def test_m1_reference_vs_evaluation_demo_both_orders_disjoint_populations(
    tmp_path: Path,
) -> None:
    ds_eval = load_dataset(DEMO / "dataset")
    res_eval = run_experiment(load_config(DEMO / "config.toml"))
    src_eval = tmp_path / "eval-demo-res.json"
    src_eval.write_text(canonical(res_eval.to_dict()) + "\n", encoding="utf-8")
    p_eval = project_run(src_eval, dataset=ds_eval)

    ds_ref = load_builtin_dataset("reference-v1")
    p_m1 = project_run(M1, dataset=ds_ref)

    for tag, pair, exp_cfg in (
        ("m1_then_eval", [p_m1, p_eval], [12, 2]),
        ("eval_then_m1", [p_eval, p_m1], [2, 12]),
    ):
        cmp_obj = compare_runs(pair).to_dict()
        assert cmp_obj["classification"] == "exploratory"
        assert "question_population" in as_array(cmp_obj["declared_treatment_differences"])
        assert "dataset" in as_array(cmp_obj["declared_treatment_differences"])
        pa = as_object(cmp_obj["population_alignment"])
        assert pa["exact_question_set_match"] is False
        assert pa["exact_question_order_match"] is False
        assert pa["paired_question_count"] == 0
        per_run = [as_object(item) for item in as_array(pa["per_run"])]
        assert [item["configured_questions"] for item in per_run] == exp_cfg
        assert [item["unmatched_count"] for item in per_run] == [0, 14]

        for raw_row in as_array(cmp_obj["metric_compatibility"]):
            row = as_object(raw_row)
            assert row["comparable"] is False
            assert row["delta_permitted"] is False
            assert row["structural_comparable"] is False
            supps = set(as_array(row["suppression_reasons"]))
            assert {"different_question_population_or_order", "different_dataset"} <= supps

        persisted = tmp_path / f"{tag}.json"
        persisted.write_text(canonical(cmp_obj) + "\n", encoding="utf-8")
        assert load_comparison(persisted).content_sha256 == cmp_obj["content_sha256"]


def test_population_alignment_topologies_and_contradictory_counts(
    tmp_path: Path,
) -> None:
    p_abc = _make_population_projection(tmp_path, "abc", ["q1", "q2", "q3"])
    p_bcde = _make_population_projection(tmp_path, "bcde", ["q2", "q3", "q4", "q5"])
    p_de = _make_population_projection(tmp_path, "de", ["q4", "q5"])
    p_ab = _make_population_projection(tmp_path, "ab", ["q1", "q2"])
    p_xyz = _make_population_projection(tmp_path, "xyz", ["x1", "x2", "x3"])

    for tag, runs, exp_cls, exp_paired, exp_unm in (
        ("partial-unequal", [p_abc, p_bcde], "exploratory", 2, [0, 3]),
        ("partial-unequal-rev", [p_bcde, p_abc], "exploratory", 2, [0, 3]),
        ("subset", [p_abc, p_ab], "exploratory", 2, [0, 1]),
        ("superset", [p_ab, p_abc], "exploratory", 2, [0, 1]),
        ("disjoint-equal", [p_abc, p_xyz], "exploratory", 0, [0, 6]),
        ("identical", [p_abc, p_abc], "controlled", 3, [0, 0]),
        ("three-way-zero-global", [p_abc, p_bcde, p_de], "exploratory", 0, [0, 3, 5]),
        ("four-way-mixed", [p_abc, p_abc, p_bcde, p_de], "exploratory", 0, [0, 0, 3, 5]),
    ):
        obj = compare_runs(runs).to_dict()
        assert obj["classification"] == exp_cls, tag
        pa = as_object(obj["population_alignment"])
        assert pa["paired_question_count"] == exp_paired, tag
        assert [as_object(r)["unmatched_count"] for r in as_array(pa["per_run"])] == exp_unm, tag
        path = tmp_path / f"{tag}.json"
        path.write_text(canonical(obj) + "\n", encoding="utf-8")
        assert load_comparison(path).content_sha256 == obj["content_sha256"]

    # Four-way mixed preserves matching (run-001, run-002) while suppressing divergent runs.
    four_way = compare_runs([p_abc, p_abc, p_bcde, p_de]).to_dict()
    rows = [as_object(r) for r in as_array(four_way["metric_compatibility"])]
    assert any(
        r["baseline_run"] == "run-001"
        and r["candidate_run"] == "run-002"
        and r["family"] == "execution_status"
        and r["comparable"]
        and r["structural_comparable"]
        for r in rows
    )
    assert all(
        (not r["comparable"])
        and (not r["structural_comparable"])
        and "different_question_population_or_order" in as_array(r["suppression_reasons"])
        for r in rows
        if r["candidate_run"] in {"run-003", "run-004"}
    )

    # Contradictory persisted population count bounds must still reject cleanly.
    partial_cmp = compare_runs([p_abc, p_bcde]).to_dict()

    def expect_pop_rejected(tag: str, mutator: Any) -> None:
        bad = copy.deepcopy(partial_cmp)
        mutator(bad)
        bad_path = persist_rehashed(bad, tmp_path / f"bad-pop-{tag}.json")
        with pytest.raises(ReportingError):
            load_comparison(bad_path)

    # Exceeds symmetric sum max (3 + 4 = 7)
    expect_pop_rejected(
        "exceeds-sum",
        lambda d: as_object(as_array(as_object(d["population_alignment"])["per_run"])[1]).update(
            unmatched_count=8
        ),
    )
    # Below |3 - 4| = 1? Even check 0 fails parity & set_match! Also check odd parity 2 for 3 vs 4:
    expect_pop_rejected(
        "bad-parity",
        lambda d: as_object(as_array(as_object(d["population_alignment"])["per_run"])[1]).update(
            unmatched_count=2
        ),
    )
    # Two-run paired_question_count != (3 + 4 - 3) // 2 = 2
    expect_pop_rejected(
        "two-run-paired-below",
        lambda d: as_object(d["population_alignment"]).update(paired_question_count=1),
    )
    expect_pop_rejected(
        "paired-above-overlap",
        lambda d: as_object(d["population_alignment"]).update(paired_question_count=3),
    )

    # Below |cfg_a - cfg_b| even with valid parity (e.g. 12 vs 2 with unmatched=8 < |12-2|=10)
    p_one = _make_population_projection(tmp_path, "one", ["q1"])
    three_vs_one = compare_runs([p_abc, p_one]).to_dict()
    as_object(as_array(as_object(three_vs_one["population_alignment"])["per_run"])[1])[
        "unmatched_count"
    ] = 0
    with pytest.raises(ReportingError):
        load_comparison(persist_rehashed(three_vs_one, tmp_path / "bad-below-abs-diff.json"))

    # Three-way pigeonhole intersection lower bound: |q1,q2,q3| vs |q1,q2| & |q2,q3| => paired >= 1
    p_bc = _make_population_projection(tmp_path, "bc", ["q2", "q3"])
    three_way_bound = compare_runs([p_abc, p_ab, p_bc]).to_dict()
    as_object(three_way_bound["population_alignment"])["paired_question_count"] = 0
    with pytest.raises(ReportingError):
        load_comparison(persist_rehashed(three_way_bound, tmp_path / "bad-3way-pigeonhole.json"))
