"""Foundation unit tests for Feature 006 reporting bounds, aliasing, reasons and measures."""

from __future__ import annotations

import json

import pytest

from contextra.jsonio import (
    MAX_BUNDLE_FILES,
    MAX_CELL_TEXT_CHARS,
    MAX_COMPARE_RUNS,
    MAX_CSV_BYTES,
    MAX_HTML_BYTES,
    MAX_MANIFEST_BYTES,
    MAX_MARKDOWN_BYTES,
    MAX_PATH_COMPONENT_CHARS,
    MAX_POPULATION_QUESTIONS,
    MAX_PROJECTION_JSON_BYTES,
    MAX_REPORTING_ARTIFACT_BYTES,
    MAX_REPORTING_DEPTH,
    MAX_REPORTING_ROWS,
    MAX_REPORTING_SOURCE_BYTES,
    ContextraError,
    ReportingError,
    as_object,
)
from contextra.reporting_model import (
    AliasRegistry,
    ReportingLimits,
    format_exact_decimal,
    loads_bounded_reporting_json,
    normalize_reason_token,
    normalize_strategy_difference,
)


def test_reporting_error_hierarchy_and_limits_constants() -> None:
    assert issubclass(ReportingError, ContextraError)
    assert issubclass(ReportingError, ValueError)
    assert MAX_REPORTING_SOURCE_BYTES == 536_870_912
    assert MAX_REPORTING_ARTIFACT_BYTES == 805_306_368
    assert MAX_PROJECTION_JSON_BYTES == 67_108_864
    assert MAX_CSV_BYTES == 33_554_432
    assert MAX_MARKDOWN_BYTES == 16_777_216
    assert MAX_HTML_BYTES == 33_554_432
    assert MAX_MANIFEST_BYTES == 1_048_576
    assert MAX_REPORTING_DEPTH == 24
    assert MAX_COMPARE_RUNS == 16
    assert MAX_POPULATION_QUESTIONS == 100_000
    assert MAX_REPORTING_ROWS == 500_000
    assert MAX_BUNDLE_FILES == 5
    assert MAX_CELL_TEXT_CHARS == 4_096
    assert MAX_PATH_COMPONENT_CHARS == 255
    defaults = ReportingLimits()
    assert defaults.max_compare_runs == MAX_COMPARE_RUNS


def test_bounded_reporting_json_rejects_malformed_utf8_dup_nonfinite_and_depth() -> None:
    limits = ReportingLimits(max_artifact_bytes=128, max_depth=4)
    # Valid exact depth 4
    valid_raw = json.dumps({"a": {"b": {"c": {"d": 1}}}}).encode("utf-8")
    parsed = loads_bounded_reporting_json(valid_raw, stage="projection", limits=limits)
    assert as_object(as_object(as_object(parsed["a"])["b"])["c"])["d"] == 1

    # Depth 5 exceeds max_depth=4
    too_deep = json.dumps({"a": {"b": {"c": {"d": {"e": 1}}}}}).encode("utf-8")
    with pytest.raises(ReportingError, match="depth"):
        loads_bounded_reporting_json(too_deep, stage="projection", limits=limits)

    # Exact byte limit vs limit + 1 (including multibyte UTF-8)
    at_limit = ('{"t":"' + "€" * 39 + '"}').encode("utf-8")
    assert len(at_limit) < 128
    exact_128 = ('{"t":"' + "€" * 39 + "a" * (128 - len(at_limit)) + '"}').encode("utf-8")
    assert len(exact_128) == 128
    loads_bounded_reporting_json(exact_128, stage="projection", limits=limits)
    with pytest.raises(ReportingError, match="byte limit"):
        loads_bounded_reporting_json(exact_128 + b" ", stage="projection", limits=limits)

    # Bad UTF-8, duplicate key, nonfinite constant
    with pytest.raises(ReportingError):
        loads_bounded_reporting_json(b"\xff\xfe", stage="projection", limits=limits)
    with pytest.raises(ReportingError):
        loads_bounded_reporting_json(b'{"a":1,"a":2}', stage="projection", limits=limits)
    with pytest.raises(ReportingError):
        loads_bounded_reporting_json(b'{"a":NaN}', stage="projection", limits=limits)
    with pytest.raises(ReportingError):
        loads_bounded_reporting_json(b'{"a":"\\ud800"}', stage="projection", limits=limits)


def test_safe_aliasing_match_digests_and_reason_normalization() -> None:
    reg = AliasRegistry()
    assert reg.alias_question("raw-q-secret-1") == ("q-001", reg.question_digest("raw-q-secret-1"))
    assert reg.alias_question("raw-q-secret-2")[0] == "q-002"
    # Repeated call preserves same alias
    assert reg.alias_question("raw-q-secret-1")[0] == "q-001"
    assert reg.alias_model("gpt-secret-canary") == "model-001"
    assert reg.alias_dataset("canary-dataset-id") == "dataset-001"
    # Known system reasons normalize cleanly; unknown strings redact completely without leaking text
    assert normalize_reason_token("no pricing") == "no_pricing"
    assert normalize_reason_token("within_full_context_cap") == "within_full_context_cap"
    redacted = normalize_reason_token("Bearer sk-SECRET-9999 failed at https://evil.internal")
    assert redacted == "recorded_reason_redacted"
    assert "SECRET" not in redacted
    assert "https" not in redacted

    diff_ok = normalize_strategy_difference(
        "delivered context: all documents versus top-k qualifying passages"
    )
    assert diff_ok == "delivered context: all documents versus top-k qualifying passages"
    diff_redacted = normalize_strategy_difference("CANARY_DIFF_LEAK")
    assert diff_redacted == "recorded_strategy_difference_redacted"
    assert "CANARY" not in diff_redacted


def test_exact_decimal_formatting_preserves_zero_negatives_and_precision() -> None:
    assert format_exact_decimal(0) == "0"
    assert format_exact_decimal("-0.0000") == "0"
    assert format_exact_decimal("0.6421000") == "0.6421"
    assert format_exact_decimal("-0.00013400") == "-0.000134"
    assert format_exact_decimal("1.000") == "1"


def test_projection_builder_and_validator_on_m1_recorded_and_wire_fixtures() -> None:
    from pathlib import Path

    from contextra.jsonio import as_array
    from contextra.reporting_model import (
        build_projection_payload,
        validate_comparison_payload,
        validate_projection_payload,
    )

    wire = Path(__file__).parents[1] / "fixtures/reporting/wire-example-projection.json"
    wire_obj = loads_bounded_reporting_json(wire.read_bytes(), stage="projection")
    assert validate_projection_payload(wire_obj)["schema"] == "contextra.reporting_projection/1"

    wire_cmp_p = Path(__file__).parents[1] / "fixtures/reporting/wire-example-comparison.json"
    wire_cmp_obj = loads_bounded_reporting_json(wire_cmp_p.read_bytes(), stage="comparison")
    assert validate_comparison_payload(wire_cmp_obj)["schema"] == "contextra.comparison/1"

    m1_path = Path(__file__).parents[1] / "fixtures/results/m1-offline-v1.json"
    m1_raw = m1_path.read_bytes()
    m1_data = loads_bounded_reporting_json(m1_raw, stage="source")
    proj = build_projection_payload(
        m1_data,
        result_sha256="a" * 64,
        evidence_tier="recorded_inspection",
    )
    validate_projection_payload(proj)
    assert proj["evidence_tier"] == "recorded_inspection"
    strategies = {
        str(as_object(s)["strategy_id"]): as_object(s) for s in as_array(proj["strategies"])
    }
    # Full context retrieval rank must stay structurally not_applicable
    fc_ret = as_object(strategies["full_context"]["retrieval"])
    assert fc_ret["ranking_state"] == "not_applicable"
    assert fc_ret["reason_code"] == "full_context_not_applicable"
    # Cost without economics join must stay unavailable, never zero
    fc_econ = as_object(strategies["full_context"]["economics"])
    assert as_object(fc_econ["complete_total"])["state"] == "unavailable"


def test_comparison_compatibility_matrix_covers_all_7_families_and_suppressions() -> None:
    import copy
    from pathlib import Path

    from contextra.jsonio import Json, as_array
    from contextra.reporting_model import (
        build_comparison_payload,
        compute_content_sha256,
        domain_digest,
        validate_comparison_payload,
    )

    wire = Path(__file__).parents[1] / "fixtures/reporting/wire-example-projection.json"
    base_proj = loads_bounded_reporting_json(wire.read_bytes(), stage="projection")

    # 1. Self-comparison: controlled, zero deltas on eligible metrics, runtime/rank stay suppressed
    self_cmp = build_comparison_payload([base_proj, copy.deepcopy(base_proj)])
    validate_comparison_payload(self_cmp)
    assert self_cmp["classification"] == "controlled"
    assert self_cmp["statistical_inference_supported"] is False
    by_metric = {
        (as_object(row)["family"], as_object(row)["metric"]): as_object(row)
        for row in as_array(self_cmp["metric_compatibility"])
    }
    assert by_metric[("cost_per_success", "cps")]["delta_permitted"] is True
    assert as_object(by_metric[("cost_per_success", "cps")]["delta"])["value"] == "0"
    lat_row = by_metric[("latency", "end_to_end_ms_mean")]
    assert "unknown_runtime_conditions" in as_array(lat_row["suppression_reasons"])

    # 2. Recorded-only pair -> recorded_identity, deltas suppressed with recorded_identity_only
    def _to_recorded(proj: dict[str, Json]) -> dict[str, Json]:
        rec = copy.deepcopy(proj)
        rec["evidence_tier"] = "recorded_inspection"
        prov = as_object(rec["provenance"])
        prov["dataset_kind"] = "unverified_recorded"
        prov["evaluation_method"] = "eval-v1"
        prov["evaluation_source"] = "recorded_eval_v1"
        prov["pricing_scope"] = None
        prov_opt = as_object(prov["optional_artifacts"])
        prov_opt["dataset"] = "absent_unverified"
        for k in ("evaluation", "economics", "profile", "pricing"):
            prov_opt[k] = "absent"
        aliases = as_object(rec["aliases"])
        aliases["pricing"] = None
        aliases["profile"] = None
        hashes = as_object(rec["hashes"])
        src_b = as_object(hashes["source_bytes"])
        for k in ("evaluation_sha256", "economics_sha256", "profile_sha256", "pricing_sha256"):
            src_b[k] = None
        bind_d = as_object(hashes["binding_digests"])
        for k in (
            "economics_content_sha256",
            "evaluation_content_sha256",
            "pricing_fingerprint",
            "profile_fingerprint",
        ):
            bind_d[k] = None
        match_d = as_object(hashes["match_digests"])
        match_d["pricing_identity_sha256"] = None
        match_d["profile_identity_sha256"] = None
        as_array(rec["limitations"]).append(
            {
                "code": "recorded_tier_unverified_external_source",
                "text": (
                    "Recorded inspection reports saved run metadata only; original corpus, "
                    "annotations, and ground truth were not re-verified."
                ),
            }
        )
        rec["content_sha256"] = compute_content_sha256(rec)
        return rec

    rec_a = _to_recorded(base_proj)
    rec_b = _to_recorded(base_proj)
    rec_cmp = build_comparison_payload([rec_a, rec_b])
    assert rec_cmp["classification"] == "recorded_identity"
    rec_by = {
        (as_object(row)["family"], as_object(row)["metric"]): as_object(row)
        for row in as_array(rec_cmp["metric_compatibility"])
    }
    qual_rec = rec_by[("answer_evidence_quality", "configured_success_rate")]
    assert qual_rec["delta_permitted"] is False
    assert "recorded_identity_only" in as_array(qual_rec["suppression_reasons"])

    # 3. Mixed isolated incompatibility: currency + evaluator + zero successes -> suppressed
    cand = copy.deepcopy(base_proj)
    cand_prov = as_object(cand["provenance"])
    cand_prov["evaluation_method"] = "eval-v1"
    cand_prov["evaluation_source"] = "recomputed_eval_v1"
    as_object(cand_prov["optional_artifacts"])["evaluation"] = "absent"
    as_object(cand_prov["pricing_scope"])["currency"] = "EUR"
    cand_hashes = as_object(cand["hashes"])
    as_object(cand_hashes["source_bytes"])["evaluation_sha256"] = None
    as_object(cand_hashes["binding_digests"])["evaluation_content_sha256"] = None
    cand_md = as_object(cand_hashes["match_digests"])
    cand_md["evaluator_identity_sha256"] = domain_digest("evaluator", "eval-v1")
    cand_md["pricing_identity_sha256"] = domain_digest("pricing", "eur")
    cand_strat = as_object(as_array(cand["strategies"])[0])
    cand_econ = as_object(cand_strat["economics"])
    cand_econ["currency"] = "EUR"
    as_object(cand_econ["complete_total"])["unit"] = "EUR"
    cand_econ["cps"] = {
        "denominator_successes": 0,
        "origin": "modeled_economics_v1",
        "reason_code": "zero_successes",
        "state": "undefined",
        "unit": "EUR_per_success",
        "value": None,
    }
    cand["content_sha256"] = compute_content_sha256(cand)
    mixed_cmp = build_comparison_payload([base_proj, cand])
    mixed_by = {
        (as_object(row)["family"], as_object(row)["metric"]): as_object(row)
        for row in as_array(mixed_cmp["metric_compatibility"])
    }
    assert mixed_cmp["classification"] == "exploratory"
    assert mixed_by[("execution_status", "completion_rate")]["delta_permitted"] is True
    qual_mixed = mixed_by[("answer_evidence_quality", "configured_success_rate")]
    assert qual_mixed["delta_permitted"] is False
    assert "different_evaluator" in as_array(qual_mixed["suppression_reasons"])
    cost_mixed = mixed_by[("complete_modeled_cost", "complete_total")]
    assert "different_currency" in as_array(cost_mixed["suppression_reasons"])
    cps_mixed = mixed_by[("cost_per_success", "cps")]
    assert "different_evaluator" in as_array(cps_mixed["suppression_reasons"])
    assert "zero_successes_undefined_cps" in as_array(cps_mixed["suppression_reasons"])


def test_comparison_exhausts_all_remaining_compatibility_and_suppression_reasons() -> None:
    import copy
    from pathlib import Path

    from contextra.jsonio import Json, as_array, as_number
    from contextra.reporting_model import (
        build_comparison_payload,
        compute_content_sha256,
        domain_digest,
        validate_comparison_payload,
    )

    wire = Path(__file__).parents[1] / "fixtures/reporting/wire-example-projection.json"
    base = loads_bounded_reporting_json(wire.read_bytes(), stage="projection")
    observed_reasons: set[str] = set()

    def _collect_reasons(
        cand_mutator: object, *, pairs: list[tuple[str, str]] | None = None
    ) -> None:
        cand = loads_bounded_reporting_json(json.dumps(base).encode("utf-8"), stage="projection")
        cand_mutator(cand)  # type: ignore[operator]
        cand["content_sha256"] = compute_content_sha256(cand)
        cmp_doc = build_comparison_payload([base, cand], strategy_pairs=pairs)
        validate_comparison_payload(cmp_doc)
        for row in as_array(cmp_doc["metric_compatibility"]):
            for reason in as_array(as_object(row)["suppression_reasons"]):
                observed_reasons.add(str(reason))

    def _mutate_diff_model_provider_prompt_budget_retrieval_exec_ds(
        c: dict[str, Json],
    ) -> None:
        prov = as_object(c["provenance"])
        prov["execution_mode"] = "live_endpoint"
        prov["evaluation_method"] = "eval-v1"
        prov["evaluation_source"] = "recomputed_eval_v1"
        prov["embedding_kind"] = "offline"
        opt_art = as_object(prov["optional_artifacts"])
        opt_art["evaluation"] = "absent"
        opt_art["profile"] = "absent"
        ps = as_object(prov["pricing_scope"])
        ps["currency"] = "EUR"
        ps["excluded_categories"] = ["generation_output"]
        al = as_object(c["aliases"])
        al["embedding_model"] = "embed-model-001"
        al["profile"] = None
        hashes = as_object(c["hashes"])
        src_b = as_object(hashes["source_bytes"])
        src_b["evaluation_sha256"] = None
        src_b["profile_sha256"] = None
        bind_d = as_object(hashes["binding_digests"])
        bind_d["evaluation_content_sha256"] = None
        bind_d["profile_fingerprint"] = None
        md = as_object(hashes["match_digests"])
        md["dataset_identity_sha256"] = domain_digest("ds", "other")
        md["population_order_sha256"] = domain_digest("ord", "other-order")
        md["provider_model_sha256"] = domain_digest("pm", "other-pm")
        md["evaluator_identity_sha256"] = domain_digest("ev", "eval-v1")
        md["profile_identity_sha256"] = None
        md["pricing_identity_sha256"] = domain_digest("pr", "other-pr")
        md["runtime_config_sha256"] = domain_digest("rt", "other-rt")
        md["embedding_model_sha256"] = domain_digest("emb", "other-emb")
        st0 = as_object(as_array(as_object(c)["strategies"])[0])
        comp = as_object(st0["population"])
        comp["completed"] = 1
        comp["successful"] = 0
        comp["answerable_completed"] = 1
        comp["failed"] = int(as_number(as_object(c["workload"])["configured_question_count"])) - 1
        as_object(st0["quality"])["outcome_counts"] = {"incorrect": 1, "not_evaluated": 1}
        st0_tok = as_object(st0["tokens"])
        as_object(st0_tok["prompt_provider_reported_sum"])["state"] = "known"
        as_object(st0_tok["prompt_provider_reported_sum"])["value"] = "100"
        as_object(st0_tok["prompt_estimated_sum"])["state"] = "known"
        as_object(st0_tok["prompt_estimated_sum"])["value"] = "120"
        st0_econ = as_object(st0["economics"])
        st0_econ["currency"] = "EUR"
        as_object(st0_econ["complete_total"])["unit"] = "EUR"
        as_object(st0_econ["complete_total"])["state"] = "partial"
        as_object(st0_econ["complete_total"])["value"] = None
        as_object(st0_econ["complete_total"])["reason_code"] = "missing_token_quantity"
        as_object(st0_econ["known_subtotal"])["unit"] = "EUR"
        as_object(st0_econ["known_subtotal"])["state"] = "known"
        as_object(st0_econ["known_subtotal"])["value"] = "0.6421"
        as_object(st0_econ["known_subtotal"])["reason_code"] = None
        as_object(st0_econ["cps"])["unit"] = "EUR_per_success"
        as_object(st0_econ["cps"])["state"] = "undefined"
        as_object(st0_econ["cps"])["value"] = None
        as_object(st0_econ["cps"])["denominator_successes"] = 0
        as_object(st0_econ["cps"])["reason_code"] = "zero_successes"

    _collect_reasons(_mutate_diff_model_provider_prompt_budget_retrieval_exec_ds)

    def _mutate_order_and_zero_denom(c: dict[str, Json]) -> None:
        md = as_object(as_object(c["hashes"])["match_digests"])
        md["population_order_sha256"] = domain_digest("ord", "reordered")
        q_list = list(as_array(as_object(c["aliases"])["questions"]))
        q_digests = [as_object(q)["match_digest"] for q in q_list]
        q_digests.reverse()
        as_object(c["aliases"])["questions"] = [
            {"alias": f"q-{idx + 1:03d}", "match_digest": dig} for idx, dig in enumerate(q_digests)
        ]
        as_object(as_array(c["observations"])[0])["question_match_digest"] = q_digests[0]
        st0 = as_object(as_array(as_object(c)["strategies"])[0])
        as_object(as_object(st0["quality"])["answerable_correct_rate"])["denominator"] = 99
        as_object(as_object(st0["quality"])["strict_component_match_rate"])["state"] = (
            "not_applicable"
        )
        as_object(as_object(st0["quality"])["strict_component_match_rate"])["value"] = None
        as_object(as_object(st0["retrieval"])["document_coverage_mean"])["reason_code"] = (
            "absent_gold_evidence"
        )
        as_object(as_object(st0["retrieval"])["document_coverage_mean"])["state"] = "unavailable"
        as_object(as_object(st0["retrieval"])["document_coverage_mean"])["value"] = None

    _collect_reasons(_mutate_order_and_zero_denom)

    # Recorded-only adds recorded_identity_only; mixed adds different_evidence_tier
    rec_a = loads_bounded_reporting_json(json.dumps(base).encode("utf-8"), stage="projection")
    rec_b = loads_bounded_reporting_json(json.dumps(base).encode("utf-8"), stage="projection")
    for r in (rec_a, rec_b):
        r["evidence_tier"] = "recorded_inspection"
        prov_r = as_object(r["provenance"])
        prov_r["dataset_kind"] = "unverified_recorded"
        prov_r["evaluation_method"] = "eval-v1"
        prov_r["evaluation_source"] = "recorded_eval_v1"
        prov_r["pricing_scope"] = None
        opt_a = as_object(prov_r["optional_artifacts"])
        opt_a["dataset"] = "absent_unverified"
        for k in ("economics", "evaluation", "pricing", "profile"):
            opt_a[k] = "absent"
        al_r = as_object(r["aliases"])
        al_r["pricing"] = None
        al_r["profile"] = None
        hashes_r = as_object(r["hashes"])
        src_b = as_object(hashes_r["source_bytes"])
        for k in (
            "evaluation_sha256",
            "economics_sha256",
            "profile_sha256",
            "pricing_sha256",
        ):
            src_b[k] = None
        bind_r = as_object(hashes_r["binding_digests"])
        for k in (
            "economics_content_sha256",
            "evaluation_content_sha256",
            "pricing_fingerprint",
            "profile_fingerprint",
        ):
            bind_r[k] = None
        md_r = as_object(hashes_r["match_digests"])
        md_r["pricing_identity_sha256"] = None
        md_r["profile_identity_sha256"] = None
        as_array(r["limitations"]).append(
            {
                "code": "recorded_tier_unverified_external_source",
                "text": (
                    "Recorded inspection reports saved run metadata only; original corpus, "
                    "annotations, and ground truth were not re-verified."
                ),
            }
        )
        r["content_sha256"] = compute_content_sha256(r)
    with pytest.raises(ReportingError, match="must not be empty"):
        build_comparison_payload([rec_a, rec_b], strategy_pairs=[])
    with pytest.raises(ReportingError, match="not present"):
        build_comparison_payload([rec_a, rec_b], strategy_pairs=[("full_context", "lexical_rag")])
    for pair_inputs in ([rec_a, rec_b], [base, rec_b]):
        cmp_tier = build_comparison_payload(
            pair_inputs, strategy_pairs=[("full_context", "full_context")]
        )
        for row in as_array(cmp_tier["metric_compatibility"]):
            for reason in as_array(as_object(row)["suppression_reasons"]):
                observed_reasons.add(str(reason))

    self_doc = build_comparison_payload([base, copy.deepcopy(base)])
    for row in as_array(self_doc["metric_compatibility"]):
        for reason in as_array(as_object(row)["suppression_reasons"]):
            observed_reasons.add(str(reason))

    expected_emitted = {
        "recorded_identity_only",
        "different_evidence_tier",
        "different_dataset",
        "different_question_population_or_order",
        "different_evaluator",
        "different_profile",
        "different_execution_mode",
        "unavailable_or_not_applicable_metric",
        "not_applicable_strategy_rank",
        "absent_gold_evidence",
        "different_tokenizer_or_scope",
        "different_token_origin",
        "unknown_runtime_conditions",
        "different_currency",
        "different_pricing_basis_or_categories",
        "incomplete_cost",
        "zero_successes_undefined_cps",
        "multi_factor_exploratory",
    }
    assert expected_emitted <= observed_reasons, (
        f"Uncovered suppression reasons: {sorted(expected_emitted - observed_reasons)}"
    )

    # Known M4 exact decimal totals/CPS & Hybrid shared preparation values preserve cleanly
    for exact_num in ("0.6421", "0.7742", "0.3871", "2.1", "0.5", "1.2", "0.4"):
        assert format_exact_decimal(exact_num) == exact_num


def test_limits_and_manifest_bounds_reject_limit_plus_one() -> None:
    from pathlib import Path

    from contextra.jsonio import as_array, as_number
    from contextra.reporting_model import (
        build_comparison_payload,
        build_manifest_payload,
        validate_manifest_payload,
    )

    wire = Path(__file__).parents[1] / "fixtures/reporting/wire-example-projection.json"
    proj = loads_bounded_reporting_json(wire.read_bytes(), stage="projection")

    # max_compare_runs: exactly 2 passes, 3 fails when limit=2
    lim_runs = ReportingLimits(max_compare_runs=2)
    build_comparison_payload([proj, proj], limits=lim_runs)
    with pytest.raises(ReportingError, match="MAX_COMPARE_RUNS"):
        build_comparison_payload([proj, proj, proj], limits=lim_runs)

    # max_population_questions boundary on limit vs limit + 1
    q_count = int(as_number(as_object(proj["workload"])["configured_question_count"]))
    with pytest.raises(ReportingError, match="exceed"):
        build_comparison_payload(
            [proj, proj], limits=ReportingLimits(max_population_questions=q_count - 1)
        )

    # Manifest traversal and exact byte budget checks
    members = {
        "report.csv": b"a,b\n",
        "report.html": b"<!doctype html><html></html>\n",
        "report.json": b"{}\n",
        "report.md": b"# M\n",
    }
    man = build_manifest_payload(
        "contextra.reporting_projection/1",
        "a" * 64,
        "recorded_inspection",
        members,
    )
    assert len(as_array(validate_manifest_payload(man)["files"])) == 4
    as_object(as_array(man["files"])[0])["path"] = "sub/report.csv"
    with pytest.raises(ReportingError):
        validate_manifest_payload(man)


def test_strict_recursive_validators_and_coverage_eligibility_edge_cases() -> None:
    import copy
    import decimal
    from pathlib import Path

    from contextra.jsonio import Json, as_array
    from contextra.reporting_model import (
        build_comparison_payload,
        compute_content_sha256,
        domain_digest,
        normalize_category_token,
        normalize_currency_token,
        normalize_version_token,
        validate_comparison_payload,
        validate_projection_payload,
    )

    assert normalize_version_token("0.1.0") == "0.1.0"
    assert normalize_version_token("0.1.0-secret.meta") == "version_redacted"
    assert normalize_version_token(123) == "version_redacted"
    assert normalize_currency_token(None) is None
    assert normalize_currency_token("usd-leak") == "UNK"
    assert normalize_category_token("secret_cat") == "redacted_category"

    wire_p = Path(__file__).parents[1] / "fixtures/reporting/wire-example-projection.json"
    base = loads_bounded_reporting_json(wire_p.read_bytes(), stage="projection")

    def _expect_bad_proj(mutator: object) -> None:
        bad = copy.deepcopy(base)
        mutator(bad)  # type: ignore[operator]
        bad["content_sha256"] = compute_content_sha256(bad)
        with pytest.raises(ReportingError):
            validate_projection_payload(bad)

    _expect_bad_proj(lambda d: as_object(d["provenance"]).update(contextra_version_token="bad-ver"))
    _expect_bad_proj(
        lambda d: as_object(d["provenance"]).update(dataset_kind="unverified_recorded")
    )
    _expect_bad_proj(
        lambda d: as_object(as_object(d["provenance"])["pricing_scope"]).update(extra=1)
    )
    _expect_bad_proj(lambda d: as_object(as_array(d["observations"])[0]).update(extra=1))
    _expect_bad_proj(
        lambda d: as_object(
            as_object(as_object(as_array(d["observations"])[0])["tokens"])["prompt"]
        ).update(method="raw-method")
    )
    _expect_bad_proj(
        lambda d: as_array(d["observations"]).append(copy.deepcopy(as_array(d["observations"])[0]))
    )
    _expect_bad_proj(
        lambda d: as_object(as_array(d["strategies"])[0]).update(
            quality={
                **as_object(as_object(as_array(d["strategies"])[0])["quality"]),
                "outcome_counts": {"strict_component_match": 99},
            }
        )
    )
    _expect_bad_proj(
        lambda d: as_object(as_array(d["limitations"])[0]).update(code="unapproved_code")
    )
    _expect_bad_proj(
        lambda d: as_object(d["workload"]).update(strategy_differences=["raw unapproved note"])
    )

    wire_c = Path(__file__).parents[1] / "fixtures/reporting/wire-example-comparison.json"
    base_c = loads_bounded_reporting_json(wire_c.read_bytes(), stage="comparison")
    validate_comparison_payload(base_c)

    def _expect_bad_cmp(mutator: object) -> None:
        bad = copy.deepcopy(base_c)
        mutator(bad)  # type: ignore[operator]
        bad["content_sha256"] = compute_content_sha256(bad)
        with pytest.raises(ReportingError):
            validate_comparison_payload(bad)

    _expect_bad_cmp(lambda d: as_object(d["global_aliases"]).update(extra=[]))
    _expect_bad_cmp(lambda d: d.update(declared_treatment_differences=["unknown_axis"]))
    _expect_bad_cmp(lambda d: as_object(as_array(d["runs"])[0]).update(dataset_alias="dataset-999"))
    _expect_bad_cmp(
        lambda d: as_object(as_array(d["metric_compatibility"])[0]).update(metric="bad_metric")
    )
    _expect_bad_cmp(
        lambda d: as_object(as_array(d["metric_compatibility"])[0]).update(
            suppression_reasons=["different_dataset", "different_dataset"]
        )
    )
    _expect_bad_cmp(lambda d: as_object(d["population_alignment"]).update(extra=True))
    _expect_bad_cmp(
        lambda d: as_object(as_array(d["runs"])[0]).update(evaluation_source="recorded_eval_v1")
    )

    # Full Context vs Lexical RAG measured eval-v2 coverage is comparable while ranking stays NA
    fc = copy.deepcopy(base)
    rag = copy.deepcopy(base)
    fc_ret = as_object(as_object(as_array(fc["strategies"])[0])["retrieval"])
    as_object(fc_ret["document_coverage_mean"]).update(
        denominator=2, origin="measured", reason_code=None, state="known", value="1"
    )
    as_object(fc_ret["passage_coverage_mean"]).update(
        denominator=2, origin="measured", reason_code=None, state="known", value="0.5"
    )
    fc["content_sha256"] = compute_content_sha256(fc)

    as_object(rag["workload"])["configured_strategies"] = ["lexical_rag"]
    rag_s = as_object(as_array(rag["strategies"])[0])
    rag_s["strategy_id"] = "lexical_rag"
    as_object(as_array(rag["observations"])[0])["strategy_id"] = "lexical_rag"
    rag_ret = as_object(rag_s["retrieval"])
    as_object(rag_ret["document_coverage_mean"]).update(
        denominator=2, origin="measured", reason_code=None, state="known", value="0.75"
    )
    as_object(rag_ret["passage_coverage_mean"]).update(
        denominator=2, origin="measured", reason_code=None, state="known", value="0.25"
    )
    rag["content_sha256"] = compute_content_sha256(rag)

    with decimal.localcontext() as ctx:
        ctx.prec = 2
        fc_cmp = build_comparison_payload(
            [fc, rag], strategy_pairs=[("full_context", "lexical_rag")]
        )
    validate_comparison_payload(fc_cmp)
    rows_by_m: dict[tuple[str, str], dict[str, Json]] = {
        (str(as_object(r)["family"]), str(as_object(r)["metric"])): as_object(r)
        for r in as_array(fc_cmp["metric_compatibility"])
    }
    doc_row = rows_by_m[("retrieval_coverage_rank", "document_coverage_mean")]
    assert doc_row["comparable"] is True
    assert as_object(doc_row["delta"])["value"] == "-0.25"
    assert rows_by_m[("retrieval_coverage_rank", "mrr")]["comparable"] is False
    assert "not_applicable_strategy_rank" in as_array(
        rows_by_m[("retrieval_coverage_rank", "mrr")]["suppression_reasons"]
    )
    assert domain_digest("check", "x") != ""
