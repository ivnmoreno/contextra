"""Unit and independent-oracle tests for M13 REF-006/010/012 workloads (AC-016-02..05, 08..10)."""

from __future__ import annotations

import copy
import hashlib
import random
from dataclasses import replace
from importlib.resources import files

import pytest

from contextra.catalogue_workload import (
    CATALOGUE_DATASETS,
    CATALOGUE_SNAPSHOT_CUTOFF,
    MAX_CATALOGUE_AGGREGATE_SOURCE_BYTES,
    REF006_SCENARIO,
    REF010_SCENARIO,
    REF010_SYSTEM_PROMPT,
    REF012_SCENARIO,
    CatalogueBoundTracker,
    CatalogueCeilingError,
    check_aggregate_catalogue_source_bytes,
    check_ref012_dual_budgets,
    compute_exact_success_cost,
    compute_population_summary,
    evaluate_catalogue_answer,
    parse_temporal_question_params,
    parse_two_hop_response,
    resolve_temporal_query,
    validate_bounded_id,
    validate_catalogue_dataset_bounds,
    validate_iso_date,
    validate_lf_utf8_text,
    validate_table_layout,
    validate_temporal_layout,
    validate_two_hop_routes,
)
from contextra.dataset import (
    Dataset,
    DatasetManifest,
    Document,
    ExecutionQuestion,
    QuestionAnnotation,
    load_builtin_dataset,
)
from contextra.jsonio import Json, ScenarioError, as_array, as_object, canonical, loads
from contextra.reference_profile import (
    EvidenceAtom,
    EvidenceGroup,
    SufficientRoute,
    load_builtin_reference_profile,
)
from contextra.scenarios import (
    check_dataset_suitability,
    get_scenario,
    list_scenarios,
)


def _load_layout(name: str) -> dict[str, Json]:
    raw = files("contextra").joinpath("data", name, "layout.json").read_text(encoding="utf-8")
    return as_object(loads(raw))


def test_ac016_02_catalogue_revisions_and_suitability_rejections() -> None:
    all_scenarios = {s.scenario_id: s for s in list_scenarios()}
    # Preserve REF-001..015 without inventing synthetic REF-016+ IDs
    assert len(all_scenarios) == 15
    for sid in (REF006_SCENARIO, REF010_SCENARIO, REF012_SCENARIO):
        scn = get_scenario(sid)
        assert scn.version == "0.2.0"
        assert scn.support_status == "partial"
        assert scn.applicability["cag"] == "unsupported"
    assert "D04" in " ".join(get_scenario(REF010_SCENARIO).limitations)
    assert "native PDF" in " ".join(get_scenario(REF012_SCENARIO).limitations)
    assert "iterative retrieval" in " ".join(get_scenario(REF006_SCENARIO).limitations)

    ds10 = load_builtin_dataset("ref010-temporal-v1")
    ds12 = load_builtin_dataset("ref012-long-table-v1")
    ds06 = load_builtin_dataset("ref006-two-hop-v1")
    ref_v1 = load_builtin_dataset("reference-v1")

    check_dataset_suitability(get_scenario(REF010_SCENARIO), ds10)
    check_dataset_suitability(get_scenario(REF012_SCENARIO), ds12)
    check_dataset_suitability(get_scenario(REF006_SCENARIO), ds06)

    # Misrepresented / incompatible fixtures rejected cleanly
    with pytest.raises(ScenarioError, match="suitability"):
        check_dataset_suitability(get_scenario(REF010_SCENARIO), ds12)
    with pytest.raises(ScenarioError, match="suitability"):
        check_dataset_suitability(get_scenario(REF012_SCENARIO), ds10)
    with pytest.raises(ScenarioError, match="suitability"):
        check_dataset_suitability(get_scenario(REF006_SCENARIO), ds10)
    with pytest.raises(ScenarioError, match="suitability"):
        check_dataset_suitability(get_scenario(REF010_SCENARIO), ref_v1)


def _rec_text(
    rid: str, key: str, rev: str, pub: str, frm: str, auth: str, sup: str, claim: str
) -> str:
    return (
        f"[POLICY RECORD {rid}] record_key={key} revision={rev} published_on={pub} "
        f"valid_from={frm} valid_until=open authority={auth} supersedes={sup}. "
        f"Test requirement for {key} is {claim}."
    )


def test_ac016_03_temporal_oracle_order_invariance_and_rejections() -> None:
    ds10 = load_builtin_dataset("ref010-temporal-v1")
    layout = _load_layout("ref010-temporal-v1")
    cutoff, auth_order, records = validate_temporal_layout(layout, ds10)
    assert cutoff == CATALOGUE_SNAPSHOT_CUTOFF

    expected_t = {
        "T01": (True, "365 days"),
        "T02": (True, "90 days"),
        "T03": (True, "180 days"),
        "T04": (True, "180 days"),
        "T05": (True, "AES-256-GCM"),
        "T06": (True, "4 hours"),
        "T07": (True, "CONFLICT"),
        "T08": (False, None),
        "T09": (False, None),
        "T10": (False, None),
    }

    # Reordered input records must yield identical deterministic truth for T01..T10
    shuffled = list(records)
    random.Random(42).shuffle(shuffled)
    for q in ds10.questions:
        rk, vat, cut, mode, rev = parse_temporal_question_params(q.text)
        res_orig = resolve_temporal_query(
            records,
            auth_order,
            record_key=rk,
            valid_at=vat,
            cutoff=cut,
            mode=mode,
            explicit_revision=rev,
        )
        res_shuf = resolve_temporal_query(
            shuffled,
            auth_order,
            record_key=rk,
            valid_at=vat,
            cutoff=cut,
            mode=mode,
            explicit_revision=rev,
        )
        assert res_orig.answerable == res_shuf.answerable
        assert res_orig.answer == res_shuf.answer
        exp_ans, exp_val = expected_t[q.id]
        assert res_orig.answerable is exp_ans
        assert res_orig.answer == exp_val

    # Unknown authority cannot silently win; yields unanswerable if it alters outcome
    rec_u = replace(records[2], authority="alien_authority")
    res_unk = resolve_temporal_query(
        [*records[:2], rec_u],
        auth_order,
        record_key="audit.retention_days",
        valid_at="2026-01-15",
        cutoff=CATALOGUE_SNAPSHOT_CUTOFF,
    )
    assert not res_unk.answerable
    assert res_unk.reason == "unknown_authority"

    # Focused control: equal top-authority records with identical claim are valid & answerable
    eq_claim = replace(records[7], claim_value="us-east-4")
    res_eq = resolve_temporal_query(
        [eq_claim, records[8]],
        auth_order,
        record_key="dr.failover_region",
        valid_at="2026-01-15",
        cutoff=CATALOGUE_SNAPSHOT_CUTOFF,
    )
    assert res_eq.answerable is True
    assert res_eq.answer == "us-east-4"

    # Malformed temporal graph rejections
    def _mutate_rec(idx: int, **updates: str | None) -> dict[str, Json]:
        bad = as_object(copy.deepcopy(layout))
        recs = as_array(bad["records"])
        as_object(recs[idx]).update(updates)
        return bad

    with pytest.raises(ValueError, match="(valid calendar date|day is out of range)"):
        validate_temporal_layout(_mutate_rec(0, valid_from="2025-02-30"), ds10)
    with pytest.raises(ValueError, match="reversed"):
        validate_temporal_layout(
            _mutate_rec(0, valid_from="2025-08-01", valid_until="2025-07-01"), ds10
        )
    with pytest.raises(ValueError, match="duplicate temporal record_id"):
        validate_temporal_layout(_mutate_rec(1, record_id="rec-a1"), ds10)
    with pytest.raises(ValueError, match="cannot supersede itself"):
        validate_temporal_layout(_mutate_rec(0, supersedes="rec-a1"), ds10)

    def _make_sup_ds_layout(
        *, target_id: str, sup_id: str, target_key: str, target_auth: str, sup_auth: str
    ) -> tuple[Dataset, dict[str, object]]:
        t1 = _rec_text(
            target_id, target_key, "rev-1", "2025-01-01", "2025-01-01", target_auth, "none", "1"
        )
        t2 = _rec_text(sup_id, "k.1", "rev-2", "2025-02-01", "2025-02-01", sup_auth, target_id, "2")
        ds = Dataset(
            DatasetManifest(
                canonical(
                    {
                        "schema_version": 2,
                        "dataset_id": "sup-ds",
                        "version": "1.0.0",
                        "title": "sup",
                        "description": "sup",
                        "license": "Apache-2.0",
                        "provenance": "test",
                        "language": "en",
                        "files": {
                            "documents": "documents.jsonl",
                            "questions": "questions.jsonl",
                            "annotations": "annotations.jsonl",
                        },
                    }
                )
            ),
            (Document("d1", t1), Document("d2", t2)),
            (ExecutionQuestion("q1", "Q?"),),
            (QuestionAnnotation("q1", False, (), (), category="test"),),
        )
        lay: dict[str, object] = {
            "schema": "contextra.catalogue-layout/1",
            "workload_kind": "temporal_policy_v1",
            "snapshot_cutoff": "2026-01-31",
            "authority_order": ["field_memo", "corporate_policy"],
            "records": [
                {
                    "record_id": target_id,
                    "document_id": "d1",
                    "record_key": target_key,
                    "revision": "rev-1",
                    "published_on": "2025-01-01",
                    "valid_from": "2025-01-01",
                    "valid_until": None,
                    "authority": target_auth,
                    "supersedes": None,
                    "claim_value": "1",
                    "claim_unit": "",
                    "char_start": 0,
                    "char_end": len(t1),
                    "sha256": hashlib.sha256(t1.encode("utf-8")).hexdigest(),
                },
                {
                    "record_id": sup_id,
                    "document_id": "d2",
                    "record_key": "k.1",
                    "revision": "rev-2",
                    "published_on": "2025-02-01",
                    "valid_from": "2025-02-01",
                    "valid_until": None,
                    "authority": sup_auth,
                    "supersedes": target_id,
                    "claim_value": "2",
                    "claim_unit": "",
                    "char_start": 0,
                    "char_end": len(t2),
                    "sha256": hashlib.sha256(t2.encode("utf-8")).hexdigest(),
                },
            ],
        }
        return ds, lay

    with pytest.raises(ValueError, match="declared supersedes"):
        validate_temporal_layout(_mutate_rec(0, supersedes="rec-missing"), ds10)
    ds_xk, lay_xk = _make_sup_ds_layout(
        target_id="r-other",
        sup_id="r-2",
        target_key="k.other",
        target_auth="corporate_policy",
        sup_auth="corporate_policy",
    )
    with pytest.raises(ValueError, match="different record_key"):
        validate_temporal_layout(lay_xk, ds_xk)  # type: ignore[arg-type]
    ds_xa, lay_xa = _make_sup_ds_layout(
        target_id="r-other",
        sup_id="r-2",
        target_key="k.1",
        target_auth="field_memo",
        sup_auth="corporate_policy",
    )
    with pytest.raises(ValueError, match="same authority"):
        validate_temporal_layout(lay_xa, ds_xa)  # type: ignore[arg-type]

    # Cycle detection (rec-a1 -> rec-a2 -> rec-a1) when source text includes supersedes
    doc_cyc_text = (
        _rec_text(
            "rec-c1", "k.1", "rev-1", "2025-02-01", "2025-02-01", "corporate_policy", "rec-c2", "1"
        )
        + "\n\n"
        + _rec_text(
            "rec-c2", "k.1", "rev-2", "2025-02-01", "2025-02-01", "corporate_policy", "rec-c1", "2"
        )
    )
    p1 = doc_cyc_text.index("\n\n")
    s1, s2 = doc_cyc_text[:p1], doc_cyc_text[p1 + 2 :]
    cyc_ds = Dataset(
        DatasetManifest(
            canonical(
                {
                    "schema_version": 2,
                    "dataset_id": "cyc-ds",
                    "version": "1.0.0",
                    "title": "cyc",
                    "description": "cyc",
                    "license": "Apache-2.0",
                    "provenance": "test",
                    "language": "en",
                    "files": {
                        "documents": "documents.jsonl",
                        "questions": "questions.jsonl",
                        "annotations": "annotations.jsonl",
                    },
                }
            )
        ),
        (Document("d1", doc_cyc_text),),
        (ExecutionQuestion("q1", "Q?"),),
        (QuestionAnnotation("q1", False, (), (), category="test"),),
    )
    cyc_layout = {
        "schema": "contextra.catalogue-layout/1",
        "workload_kind": "temporal_policy_v1",
        "snapshot_cutoff": "2026-01-31",
        "authority_order": ["corporate_policy"],
        "records": [
            {
                "record_id": "rec-c1",
                "document_id": "d1",
                "record_key": "k.1",
                "revision": "rev-1",
                "published_on": "2025-02-01",
                "valid_from": "2025-02-01",
                "valid_until": None,
                "authority": "corporate_policy",
                "supersedes": "rec-c2",
                "claim_value": "1",
                "claim_unit": "",
                "char_start": 0,
                "char_end": p1,
                "sha256": hashlib.sha256(s1.encode("utf-8")).hexdigest(),
            },
            {
                "record_id": "rec-c2",
                "document_id": "d1",
                "record_key": "k.1",
                "revision": "rev-2",
                "published_on": "2025-02-01",
                "valid_from": "2025-02-01",
                "valid_until": None,
                "authority": "corporate_policy",
                "supersedes": "rec-c1",
                "claim_value": "2",
                "claim_unit": "",
                "char_start": p1 + 2,
                "char_end": len(doc_cyc_text),
                "sha256": hashlib.sha256(s2.encode("utf-8")).hexdigest(),
            },
        ],
    }
    with pytest.raises(ValueError, match="cycle"):
        validate_temporal_layout(cyc_layout, cyc_ds)  # type: ignore[arg-type]


def test_ac016_04_table_layout_spans_and_negative_controls() -> None:
    ds12 = load_builtin_dataset("ref012-long-table-v1")
    layout = _load_layout("ref012-long-table-v1")
    cells = validate_table_layout(layout, ds12, require_long_doc_band=True)
    assert len(cells) == 8 * 5 + 2 * 3 + 2 * 3
    # Typed missing cell is explicit UNSPECIFIED, never "0"
    missing_cell = cells[("doc_manual_01", "sec-valves", "tbl-valves", "row-v105", "backup_rating")]
    assert missing_cell["missing"] is True
    assert missing_cell["value"] == "UNSPECIFIED"

    # Dual-budget verification for all 8 questions
    max_fc, max_rag = check_ref012_dual_budgets(ds12)
    assert 2048 < max_fc <= 8192
    assert max_rag <= 2048

    # Ragged row rejected
    bad_ragged = copy.deepcopy(layout)
    first_row = as_object(as_array(as_object(as_array(bad_ragged["tables"])[0])["rows"])[0])
    as_array(first_row["cells"]).pop()
    with pytest.raises(ValueError, match="ragged"):
        validate_table_layout(bad_ragged, ds12)

    # Duplicate cell identity rejected
    bad_dup = copy.deepcopy(layout)
    dup_row = as_object(as_array(as_object(as_array(bad_dup["tables"])[0])["rows"])[0])
    first_row_cells = as_array(dup_row["cells"])
    first_row_cells[1] = copy.deepcopy(first_row_cells[0])
    with pytest.raises(ValueError, match="(duplicate cell|unit|order|contradicts|exact source)"):
        validate_table_layout(bad_dup, ds12)

    # False span / changed raw bytes rejected
    bad_span = copy.deepcopy(layout)
    as_object(as_array(bad_span["sections"])[0])["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="sha256 mismatch"):
        validate_table_layout(bad_span, ds12)

    # Missing cell represented as "0" rejected
    bad_zero = copy.deepcopy(layout)
    zero_row = as_object(as_array(as_object(as_array(bad_zero["tables"])[0])["rows"])[4])
    v105_cells = as_array(zero_row["cells"])
    as_object(v105_cells[4])["value"] = "0"
    with pytest.raises(ValueError, match="must not be represented as '0'"):
        validate_table_layout(bad_zero, ds12)


def test_ac016_05_two_hop_necessity_and_ablation() -> None:
    ds06 = load_builtin_dataset("ref006-two-hop-v1")
    rp06 = load_builtin_reference_profile("ref006-two-hop-v1", dataset=ds06)
    anns = {a.question_id: a for a in ds06.annotations}
    for rq in rp06.questions:
        ans = anns[rq.question_id].answerable
        min_docs = validate_two_hop_routes(rq.sufficient_routes, answerable=ans)
        if ans:
            assert min_docs == 2
        else:
            assert rq.sufficient_routes is None

    # Shortcut route using a single document must fail necessity check
    shortcut_route = (
        SufficientRoute(
            "r01",
            (
                EvidenceGroup("g01", (EvidenceAtom("a01", "doc_eq_catalog", 0, 10),)),
                EvidenceGroup("g02", (EvidenceAtom("a01", "doc_eq_catalog", 10, 20),)),
            ),
        ),
    )
    with pytest.raises(ValueError, match="single-document shortcut"):
        validate_two_hop_routes(shortcut_route, answerable=True)


def test_ac016_08_exact_scoring_oracles() -> None:
    alts = ("5 kPa",)
    # Outer ASCII whitespace trimmed; non-ASCII whitespace NOT trimmed
    assert (
        evaluate_catalogue_answer(
            "completed",
            "  \t5 kPa\n",
            answerable=True,
            answer_format="scalar_or_statement_v1",
            alternatives=alts,
        ).outcome
        == "exact_match"
    )
    assert (
        evaluate_catalogue_answer(
            "completed",
            "\u00a05 kPa",
            answerable=True,
            answer_format="scalar_or_statement_v1",
            alternatives=alts,
        ).outcome
        == "exact_mismatch"
    )
    # Case, sign, punctuation, unit, extra/stale claims, substring traps
    for bad in (
        "5 kpa",
        "+5 kPa",
        "5 kPa.",
        "5000 Pa",
        "5 kPa (previously 3 kPa)",
        "INSUFFICIENT_INFORMATION extra",
        "",
    ):
        res = evaluate_catalogue_answer(
            "completed",
            bad,
            answerable=True,
            answer_format="scalar_or_statement_v1",
            alternatives=alts,
        )
        assert res.outcome == "exact_mismatch", bad

    # Sentinel predicate vs non-abstention vs failure/incompatible
    assert (
        evaluate_catalogue_answer(
            "completed",
            "INSUFFICIENT_INFORMATION",
            answerable=False,
            answer_format="scalar_or_statement_v1",
            alternatives=(),
        ).outcome
        == "justified_abstention"
    )
    assert (
        evaluate_catalogue_answer(
            "completed",
            " insufficient_information ",
            answerable=True,
            answer_format="scalar_or_statement_v1",
            alternatives=alts,
        ).outcome
        == "unjustified_abstention"
    )
    assert (
        evaluate_catalogue_answer(
            "completed",
            "INSUFFICIENT_INFORMATION (see doc)",
            answerable=False,
            answer_format="scalar_or_statement_v1",
            alternatives=(),
        ).outcome
        == "non_abstention_on_unanswerable"
    )
    assert (
        evaluate_catalogue_answer(
            "failed",
            None,
            answerable=False,
            answer_format="scalar_or_statement_v1",
            alternatives=(),
        ).outcome
        == "not_evaluated"
    )

    # Two-hop fixed form and intermediate/final diagnostics
    two_alts = ("bridge=ASM-309; final=BAY-C12",)
    s_ok = evaluate_catalogue_answer(
        "completed",
        "bridge=ASM-309; final=BAY-C12",
        answerable=True,
        answer_format="two_hop_bridge_final_v1",
        alternatives=two_alts,
    )
    assert (
        s_ok.outcome == "exact_match"
        and s_ok.intermediate_match is True
        and s_ok.final_match is True
    )
    s_partial = evaluate_catalogue_answer(
        "completed",
        "bridge=ASM-309; final=BAY-A01",
        answerable=True,
        answer_format="two_hop_bridge_final_v1",
        alternatives=two_alts,
    )
    assert (
        s_partial.outcome == "exact_mismatch"
        and s_partial.intermediate_match is True
        and s_partial.final_match is False
    )
    s_malformed = evaluate_catalogue_answer(
        "completed",
        "ASM-309 leads to BAY-C12",
        answerable=True,
        answer_format="two_hop_bridge_final_v1",
        alternatives=two_alts,
    )
    assert (
        s_malformed.outcome == "exact_mismatch"
        and s_malformed.format_state == "invalid_format"
        and s_malformed.intermediate_match is None
        and s_malformed.final_match is None
    )


def test_ac016_10_toy_8_slot_numerical_oracle() -> None:
    def _row(status: str, attempted: bool, answerable: bool, outcome: str) -> dict[str, object]:
        return {
            "status": status,
            "request_attempted": attempted,
            "answerable": answerable,
            "catalogue_outcome": outcome,
            "legacy_metrics": {
                "sufficiency": (
                    {"state": "measured", "sufficient": True, "best_route_group_coverage": 1.0}
                    if answerable and attempted and status in {"completed", "failed"}
                    else {
                        "state": "not_applicable",
                        "reason": "unanswerable" if not answerable else "not_attempted",
                    }
                )
            },
        }

    # Exact AC-016-10 8-slot toy oracle:
    # 5 answerable: 3 completed (exact, mismatch, sentinel), 1 failed attempted, 1 incompatible
    # 3 unanswerable: 2 completed (sentinel, non-abstention), 1 skipped
    toy = [
        _row("completed", True, True, "exact_match"),
        _row("completed", True, True, "exact_mismatch"),
        _row("completed", True, True, "unjustified_abstention"),
        _row("failed", True, True, "not_evaluated"),
        _row("incompatible", False, True, "not_evaluated"),
        _row("completed", True, False, "justified_abstention"),
        _row("completed", True, False, "non_abstention_on_unanswerable"),
        _row("skipped", False, False, "not_evaluated"),
    ]
    summary = compute_population_summary(toy)  # type: ignore[arg-type]
    c = as_object(summary["counts"])
    r = as_object(summary["rates"])
    assert (c["S"], c["A"], c["C"], c["SA"], c["SU"], c["CA"], c["CU"]) == (8, 6, 5, 5, 3, 3, 2)
    assert as_object(r["end_to_end_exact_success_scheduled"])["value"] == pytest.approx(2 / 8)
    assert as_object(r["completed_quality"])["value"] == pytest.approx(2 / 5)
    assert as_object(r["answerable_exact_rate"])["value"] == pytest.approx(1 / 3)
    assert as_object(r["unnecessary_abstention_rate"])["value"] == pytest.approx(1 / 3)
    assert as_object(r["justified_abstention_rate"])["value"] == pytest.approx(1 / 2)
    assert as_object(r["unsupported_non_abstention_rate"])["value"] == pytest.approx(1 / 2)
    assert as_object(r["scheduled_answerable_exact_rate"])["value"] == pytest.approx(1 / 5)
    assert as_object(r["scheduled_justified_abstention_rate"])["value"] == pytest.approx(1 / 3)

    # Exact-success cost oracle
    c_ok = compute_exact_success_cost([(3.0, "USD"), (4.0, "USD"), (5.0, "USD")], exact_successes=2)
    assert c_ok["state"] == "measured" and c_ok["cost_per_exact_success"] == pytest.approx(6.0)
    c_zero = compute_exact_success_cost([(3.0, "USD")], exact_successes=0)
    assert c_zero["state"] == "unavailable" and c_zero["reason"] == "zero_exact_successes"
    c_miss = compute_exact_success_cost([(3.0, "USD"), (None, "USD")], exact_successes=2)
    assert c_miss["state"] == "unavailable" and c_miss["reason"] == "incomplete_or_missing_cost"

    # Decimal accumulation preserves accounting precision without float drift
    c_dec = compute_exact_success_cost([("0.1", "USD"), ("0.2", "USD")], exact_successes=3)
    assert c_dec["total_cost_decimal"] == "0.3"
    assert c_dec["cost_per_exact_success_decimal"] == "0.1"
    assert c_dec["cost_per_exact_success"] == pytest.approx(0.1)

    # Sticky bound trackers + exact vs bound+1 across all 5 runtime/source counters
    gen_tracker = CatalogueBoundTracker(max_generation_bytes=10)
    gen_tracker.check_and_add_generation(10)
    with pytest.raises(CatalogueCeilingError, match="cumulative generation text"):
        gen_tracker.check_and_add_generation(1)
    # Sticky termination blocks zero-byte follow-ups on any counter
    with pytest.raises(CatalogueCeilingError, match="previously exceeded"):
        gen_tracker.check_and_add_embedding(0)
    with pytest.raises(CatalogueCeilingError, match="previously exceeded"):
        gen_tracker.check_and_add_response(0)

    emb_tracker = CatalogueBoundTracker(max_embedding_bytes=10)
    emb_tracker.check_and_add_embedding(10)
    with pytest.raises(CatalogueCeilingError, match="cumulative embedding input"):
        emb_tracker.check_and_add_embedding(1)

    resp_tracker = CatalogueBoundTracker(max_response_bytes=10)
    resp_tracker.check_and_add_response(10)
    with pytest.raises(CatalogueCeilingError, match="cumulative response bytes"):
        resp_tracker.check_and_add_response(1)

    adm_tracker = CatalogueBoundTracker(max_admitted_result_bytes=10)
    adm_tracker.check_and_add_admitted_result(10)
    with pytest.raises(CatalogueCeilingError, match="cumulative admitted result bytes"):
        adm_tracker.check_and_add_admitted_result(1)

    out_tracker = CatalogueBoundTracker(max_output_bytes=10)
    out_tracker.check_and_add_output(10)
    with pytest.raises(CatalogueCeilingError, match="cumulative reference output bytes"):
        out_tracker.check_and_add_output(1)

    check_aggregate_catalogue_source_bytes(MAX_CATALOGUE_AGGREGATE_SOURCE_BYTES)
    with pytest.raises(ValueError, match="catalogue source bytes"):
        check_aggregate_catalogue_source_bytes(MAX_CATALOGUE_AGGREGATE_SOURCE_BYTES + 1)

    # IR-016-08: General temporal policy visible in REF010_SYSTEM_PROMPT without gold leakage
    for token in (
        "field_memo",
        "division_notice",
        "corporate_policy",
        "regulatory_directive",
        "cutoff",
        "supersedes",
        "conflict",
    ):
        assert token in REF010_SYSTEM_PROMPT
    assert "365 days" not in REF010_SYSTEM_PROMPT
    assert "AES-256-GCM" not in REF010_SYSTEM_PROMPT

    with pytest.raises(ValueError):
        validate_iso_date("not-a-date", "d")
    with pytest.raises(ValueError):
        validate_iso_date("2025-02-29", "d")
    with pytest.raises(ValueError):
        validate_bounded_id(123, "id")
    with pytest.raises(ValueError):
        validate_bounded_id("bad id", "id")
    with pytest.raises(ValueError):
        validate_lf_utf8_text(123, "t", max_bytes=10)
    with pytest.raises(ValueError):
        validate_lf_utf8_text("   ", "t", max_bytes=10)
    with pytest.raises(ValueError):
        validate_lf_utf8_text("a\rb", "t", max_bytes=10)
    with pytest.raises(ValueError):
        validate_lf_utf8_text("01234567890", "t", max_bytes=10)

    assert parse_two_hop_response("bridge=A ; final=B") is None
    assert parse_two_hop_response("bridge=A; final=B") == ("A", "B")
    assert parse_two_hop_response("bridge=; final=B") is None
    with pytest.raises(ValueError):
        evaluate_catalogue_answer(
            "completed",
            None,
            answerable=True,
            answer_format="scalar_or_statement_v1",
            alternatives=("x",),
        )
    with pytest.raises(ValueError):
        evaluate_catalogue_answer(
            "completed", "x", answerable=True, answer_format="bad_fmt", alternatives=("x",)
        )

    assert len(CATALOGUE_DATASETS) == 3
    for name in CATALOGUE_DATASETS:
        validate_catalogue_dataset_bounds(load_builtin_dataset(name))

    ds10 = load_builtin_dataset("ref010-temporal-v1")
    _, auth10, recs10 = validate_temporal_layout(_load_layout("ref010-temporal-v1"), ds10)
    with pytest.raises(ValueError):
        resolve_temporal_query(
            recs10,
            auth10,
            record_key="audit.retention_days",
            valid_at="2026-01-15",
            cutoff=CATALOGUE_SNAPSHOT_CUTOFF,
            mode="explicit_revision",
        )
    r_none = resolve_temporal_query(
        recs10,
        auth10,
        record_key="audit.retention_days",
        valid_at="2026-01-15",
        cutoff=CATALOGUE_SNAPSHOT_CUTOFF,
        mode="explicit_revision",
        explicit_revision="rev-missing",
    )
    assert r_none.reason == "revision_not_eligible"
    r_noc = resolve_temporal_query(
        recs10,
        auth10,
        record_key="audit.retention_days",
        valid_at="2026-01-15",
        cutoff=CATALOGUE_SNAPSHOT_CUTOFF,
        mode="conflict_diagnosis",
    )
    assert r_noc.reason == "no_conflict"
