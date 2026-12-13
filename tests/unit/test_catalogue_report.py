"""Contract, security, tampering, and publication tests for catalogue companions (AC-016-11..13)."""

from __future__ import annotations

import copy
import json
import os
from collections.abc import Callable
from pathlib import Path

import pytest

from contextra import (
    CatalogueProfile,
    CatalogueReport,
    ExperimentConfig,
    derive_catalogue_report,
    derive_code_report,
    derive_economics,
    derive_language_report,
    evaluate_result,
    load_builtin_catalogue_profile,
    load_builtin_code_profile,
    load_builtin_dataset,
    load_builtin_reference_profile,
    load_catalogue_profile,
    load_catalogue_report,
    load_pricing,
    render_catalogue_report_markdown,
    run_experiment,
    verify_catalogue_report,
    write_catalogue_report,
    write_code_report,
    write_language_report,
)
from contextra.catalogue_workload import (
    CATALOGUE_SYSTEM_PROMPTS,
    MAX_CATALOGUE_PROFILE_BYTES,
)
from contextra.jsonio import (
    EvaluationError,
    Json,
    ReportingError,
    as_array,
    as_object,
    canonical,
    fingerprint,
)
from contextra.language_report import _publish_companion
from contextra.reporting import _write_new


def _run_one(tmp_path: Path, builtin_name: str) -> Path:
    cfg = ExperimentConfig.from_dict(
        {
            "schema_version": 1,
            "dataset": {"builtin": builtin_name},
            "strategies": {"enabled": ["full_context", "lexical_rag", "dense_rag", "hybrid"]},
            "rag": {"top_k": 4},
            "hybrid": {"full_context_max_tokens": 8192},
            "embedding": {"kind": "offline", "document_prefix": "", "query_prefix": ""},
            "generation": {"temperature": 0.0, "max_output_tokens": 256, "seed": 0},
            "budget": {"context_window_tokens": 8192},
            "prompt": {"instructions": CATALOGUE_SYSTEM_PROMPTS[builtin_name]},
            "provider": {"kind": "offline"},
        }
    )
    res = run_experiment(cfg, output_dir=tmp_path / "runs")
    return tmp_path / "runs" / str(res.run["run_id"]) / "result.json"


def test_companion_derive_inspect_verify_tamper_and_rehash(tmp_path: Path) -> None:
    ds_name = "ref012-long-table-v1"
    res_path = _run_one(tmp_path, ds_name)
    ds = load_builtin_dataset(ds_name)
    rp = load_builtin_reference_profile(ds_name, dataset=ds)
    cp = load_builtin_catalogue_profile(ds_name, dataset=ds, reference_profile=rp)

    report = derive_catalogue_report(
        res_path, dataset=ds, reference_profile=rp, catalogue_profile=cp
    )
    assert report.verification_tier == "verified_original_source_join"
    data = report.to_dict()
    assert data["schema"] == "contextra.catalogue-report/1"
    assert as_object(data["exact_success_cost"])["state"] == "unavailable"

    out_dir = tmp_path / "pub"
    written = write_catalogue_report(report, out_dir)
    assert written.name == "catalogue-report.json"
    assert (out_dir / "catalogue-report.md").is_file()

    # Standalone inspection cannot verify source provenance or republish directly
    inspected = load_catalogue_report(written)
    assert inspected.verification_tier == "schema_digest_only"
    with pytest.raises(ReportingError, match="original artifact path or source-verified"):
        verify_catalogue_report(
            inspected, res_path, dataset=ds, reference_profile=rp, catalogue_profile=cp
        )
    with pytest.raises(ReportingError, match="cannot publish standalone"):
        write_catalogue_report(inspected, tmp_path / "pub2")

    # Source-bound verification passes on clean copy
    verified = verify_catalogue_report(
        written, res_path, dataset=ds, reference_profile=rp, catalogue_profile=cp
    )
    assert verified.verification_tier == "verified_original_source_join"

    # Tampering & coherently rehashed contradiction rejected
    tampered = report.to_dict()
    as_object(tampered["population"])["S"] = 999
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(canonical(tampered), encoding="utf-8")
    with pytest.raises(ReportingError, match="content hash mismatch"):
        verify_catalogue_report(
            tampered_path, res_path, dataset=ds, reference_profile=rp, catalogue_profile=cp
        )

    rehashed = copy.deepcopy(tampered)
    rehashed["content_sha256"] = fingerprint(
        {k: v for k, v in rehashed.items() if k != "content_sha256"}
    )
    rehashed_path = tmp_path / "rehashed.json"
    rehashed_path.write_text(canonical(rehashed), encoding="utf-8")
    with pytest.raises(ReportingError, match="catalogue report schema"):
        verify_catalogue_report(
            rehashed_path, res_path, dataset=ds, reference_profile=rp, catalogue_profile=cp
        )

    # Schema-valid but coherently rehashed contradiction against original sources rejected
    contradictory = report.to_dict()
    as_object(contradictory["scope"])["context_window_tokens"] = 4096
    contradictory["content_sha256"] = fingerprint(
        {k: v for k, v in contradictory.items() if k != "content_sha256"}
    )
    contradictory_path = tmp_path / "contradictory.json"
    contradictory_path.write_text(canonical(contradictory), encoding="utf-8")
    with pytest.raises(ReportingError, match="contradicts verified original sources"):
        verify_catalogue_report(
            contradictory_path, res_path, dataset=ds, reference_profile=rp, catalogue_profile=cp
        )

    # Wrong profile/dataset binding rejected
    other_ds = load_builtin_dataset("ref006-two-hop-v1")
    other_rp = load_builtin_reference_profile("ref006-two-hop-v1", dataset=other_ds)
    other_cp = load_builtin_catalogue_profile(
        "ref006-two-hop-v1", dataset=other_ds, reference_profile=other_rp
    )
    with pytest.raises(ReportingError):
        derive_catalogue_report(
            res_path, dataset=other_ds, reference_profile=other_rp, catalogue_profile=other_cp
        )


def test_pricing_scoped_exact_success_cost_and_markdown_escaping(tmp_path: Path) -> None:
    ds_name = "ref010-temporal-v1"
    res_path = _run_one(tmp_path, ds_name)
    ds = load_builtin_dataset(ds_name)
    rp = load_builtin_reference_profile(ds_name, dataset=ds)
    cp = load_builtin_catalogue_profile(ds_name, dataset=ds, reference_profile=rp)
    pricing_path = tmp_path / "pricing.json"
    pricing_path.write_text(
        json.dumps(
            {
                "schema": "contextra.pricing/1",
                "pricing_id": "test-usd",
                "version": "1.0.0",
                "currency": "USD",
                "basis_kind": "uniform_hypothetical",
                "basis_description": "Illustrative test rates in USD; not provider billing.",
                "excluded_categories": [
                    "declared_infrastructure",
                    "fixed_preparation",
                ],
                "excluded_triggers": [],
                "token_rates": {
                    "generation_input": {
                        "unit": "per_million_tokens",
                        "state": "known",
                        "rate": "2",
                    },
                    "generation_output": {
                        "unit": "per_million_tokens",
                        "state": "known",
                        "rate": "6",
                    },
                    "corpus_embeddings": {
                        "unit": "per_million_tokens",
                        "state": "known",
                        "rate": "0.5",
                    },
                    "query_embeddings": {
                        "unit": "per_million_tokens",
                        "state": "known",
                        "rate": "0.5",
                    },
                },
                "fixed_charges": [],
            }
        ),
        encoding="utf-8",
    )
    pricing = load_pricing(pricing_path)
    report = derive_catalogue_report(
        res_path, dataset=ds, reference_profile=rp, catalogue_profile=cp, pricing=pricing
    )
    data = report.to_dict()
    assert "legacy_eval_v2_economics" in data
    assert as_object(data["exact_success_cost"])["currency"] == "USD"
    # Standalone schema round-trip on priced companion (IR-016-04 + IR-016-05)
    priced_written = write_catalogue_report(report, tmp_path / "priced_pub")
    priced_loaded = load_catalogue_report(priced_written)
    assert priced_loaded.verification_tier == "schema_digest_only"
    priced_verified = verify_catalogue_report(
        priced_written,
        res_path,
        dataset=ds,
        reference_profile=rp,
        catalogue_profile=cp,
        pricing=pricing,
    )
    assert priced_verified.verification_tier == "verified_original_source_join"
    # Verify exact scope distinction: strategy includes preparation, route/category exclude it
    assert (
        as_object(as_object(as_array(data["strategy_summaries"])[0])["exact_success_cost"])["scope"]
        == "preparation_and_attempted_inference"
    )
    assert (
        as_object(as_object(as_array(data["category_summaries"])[0])["exact_success_cost"])["scope"]
        == "observation_only_excludes_shared_preparation"
    )
    # Foreign economics rejected even when pricing is supplied for recomputation (IR-016-04)
    other_res = _run_one(tmp_path / "other", "ref006-two-hop-v1")
    other_ds = load_builtin_dataset("ref006-two-hop-v1")
    other_rp = load_builtin_reference_profile("ref006-two-hop-v1", dataset=other_ds)
    other_eval = evaluate_result(other_res, dataset=other_ds, profile=other_rp, evaluator="eval-v2")
    foreign_econ = derive_economics(
        other_res,
        dataset=other_ds,
        pricing=pricing,
        evaluator="eval-v2",
        profile=other_rp,
        evaluation=other_eval,
    )
    with pytest.raises(ReportingError):
        derive_catalogue_report(
            res_path,
            dataset=ds,
            reference_profile=rp,
            catalogue_profile=cp,
            pricing=pricing,
            economics=foreign_econ,
        )

    partial_pricing_path = tmp_path / "pricing_partial.json"
    partial_pricing_path.write_text(
        json.dumps(
            {
                "schema": "contextra.pricing/1",
                "pricing_id": "test-usd-partial",
                "version": "1.0.0",
                "currency": "USD",
                "basis_kind": "uniform_hypothetical",
                "basis_description": "Marks embedding rates unknown for incomplete cost check.",
                "excluded_categories": [
                    "declared_infrastructure",
                    "fixed_preparation",
                ],
                "excluded_triggers": [],
                "token_rates": {
                    "generation_input": {
                        "unit": "per_million_tokens",
                        "state": "known",
                        "rate": "2",
                    },
                    "generation_output": {
                        "unit": "per_million_tokens",
                        "state": "known",
                        "rate": "6",
                    },
                    "corpus_embeddings": {
                        "unit": "per_million_tokens",
                        "state": "unavailable",
                        "reason": "unpriced_in_test",
                    },
                    "query_embeddings": {
                        "unit": "per_million_tokens",
                        "state": "unavailable",
                        "reason": "unpriced_in_test",
                    },
                },
                "fixed_charges": [],
            }
        ),
        encoding="utf-8",
    )
    partial_report = derive_catalogue_report(
        res_path,
        dataset=ds,
        reference_profile=rp,
        catalogue_profile=cp,
        pricing=load_pricing(partial_pricing_path),
    )
    partial_data = partial_report.to_dict()
    assert as_object(partial_data["exact_success_cost"])["state"] == "unavailable"

    # Markdown escaping neutralizes pipe/HTML injection
    malicious = report.to_dict()
    as_object(malicious["scope"])["builtin_dataset"] = "<script>alert(1)</script>|col"
    md = render_catalogue_report_markdown(malicious)
    assert "<script>" not in md
    assert "&lt;script&gt;alert(1)&lt;/script&gt;\\|col" in md


def test_admission_hazards_symlinks_json_bounds_and_publication_safety(tmp_path: Path) -> None:
    ds_name = "ref006-two-hop-v1"
    ds = load_builtin_dataset(ds_name)
    rp = load_builtin_reference_profile(ds_name, dataset=ds)
    cp = load_builtin_catalogue_profile(ds_name, dataset=ds, reference_profile=rp)
    res_path = _run_one(tmp_path, ds_name)
    report = derive_catalogue_report(
        res_path, dataset=ds, reference_profile=rp, catalogue_profile=cp
    )

    # Duplicate key, NaN, bool-as-int, oversize rejected at profile admission
    dup_path = tmp_path / "dup.json"
    dup_path.write_text('{"schema":"contextra.catalogue-profile/1","schema":"x"}', encoding="utf-8")
    with pytest.raises(EvaluationError):
        load_catalogue_profile(dup_path, dataset=ds, reference_profile=rp)

    nan_path = tmp_path / "nan.json"
    bad_cp = cp.to_dict()
    bad_cp["revision"] = True
    nan_path.write_text(json.dumps(bad_cp), encoding="utf-8")
    with pytest.raises(EvaluationError):
        load_catalogue_profile(nan_path, dataset=ds, reference_profile=rp)

    oversize = tmp_path / "big.json"
    oversize.write_bytes(b" " * (MAX_CATALOGUE_PROFILE_BYTES + 1))
    with pytest.raises(EvaluationError):
        load_catalogue_profile(oversize, dataset=ds, reference_profile=rp)

    # Symlink & FIFO rejection on report read
    real_rep = write_catalogue_report(report, tmp_path / "rep_ok")
    sym_rep = tmp_path / "sym.json"
    sym_rep.symlink_to(real_rep)
    with pytest.raises(ReportingError):
        load_catalogue_report(sym_rep)

    fifo_path = tmp_path / "pipe.json"
    os.mkfifo(fifo_path)
    with pytest.raises(ReportingError):
        load_catalogue_report(fifo_path)

    # Exclusive publication refuses existing foreign directory and preserves its inode
    foreign = tmp_path / "existing_foreign"
    foreign.mkdir()
    sentinel = foreign / "catalogue-report.json"
    sentinel.write_text("foreign", encoding="utf-8")
    orig_inode = sentinel.stat().st_ino
    with pytest.raises(ReportingError, match="cannot reserve"):
        write_catalogue_report(report, foreign)
    assert sentinel.stat().st_ino == orig_inode
    assert sentinel.read_text(encoding="utf-8") == "foreign"


def test_catalogue_profile_validation_rejections_and_constructors(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        CatalogueProfile()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        CatalogueReport()

    ds06 = load_builtin_dataset("ref006-two-hop-v1")
    rp06 = load_builtin_reference_profile("ref006-two-hop-v1", dataset=ds06)
    cp06 = load_builtin_catalogue_profile("ref006-two-hop-v1", dataset=ds06, reference_profile=rp06)
    base = cp06.to_dict()

    def _expect_bad(mutator: dict[str, Json]) -> None:
        bad_path = tmp_path / "bad_cp.json"
        bad_path.write_text(json.dumps(mutator), encoding="utf-8")
        with pytest.raises(EvaluationError):
            load_catalogue_profile(bad_path, dataset=ds06, reference_profile=rp06)

    for key, val in (
        ("schema", "wrong"),
        ("revision", 0),
        ("scenario_id", "REF-999"),
        ("method", "wrong"),
        ("layout_sha256", "a" * 64),
    ):
        d = copy.deepcopy(base)
        d[key] = val
        _expect_bad(d)

    d_ds = copy.deepcopy(base)
    as_object(d_ds["dataset"])["dataset_id"] = "other"
    _expect_bad(d_ds)

    d_ref = copy.deepcopy(base)
    as_object(d_ref["reference_profile"])["revision"] = 999
    _expect_bad(d_ref)

    d_prov1 = copy.deepcopy(base)
    as_object(d_prov1["provenance"])["review_status"] = "bogus"
    _expect_bad(d_prov1)

    d_prov2 = copy.deepcopy(base)
    as_object(d_prov2["provenance"])["review_status"] = "independently_reviewed"
    _expect_bad(d_prov2)

    d_prov3 = copy.deepcopy(base)
    as_object(d_prov3["provenance"])["reviewed_by"] = "someone"
    _expect_bad(d_prov3)

    d_q_cnt = copy.deepcopy(base)
    d_q_cnt["questions"] = []
    _expect_bad(d_q_cnt)

    ds10 = load_builtin_dataset("ref010-temporal-v1")
    rp10 = load_builtin_reference_profile("ref010-temporal-v1", dataset=ds10)
    cp10 = load_builtin_catalogue_profile(
        "ref010-temporal-v1", dataset=ds10, reference_profile=rp10
    )
    bad10 = cp10.to_dict()
    bad10["layout_sha256"] = "0" * 64
    p10 = tmp_path / "bad10.json"
    p10.write_text(canonical(bad10), encoding="utf-8")
    with pytest.raises(EvaluationError):
        load_catalogue_profile(p10, dataset=ds10, reference_profile=rp10)


def test_ir016_05_06_schema_and_historical_companion_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds_name = "ref006-two-hop-v1"
    res_path = _run_one(tmp_path, ds_name)
    ds = load_builtin_dataset(ds_name)
    rp = load_builtin_reference_profile(ds_name, dataset=ds)
    cp = load_builtin_catalogue_profile(ds_name, dataset=ds, reference_profile=rp)
    report = derive_catalogue_report(
        res_path, dataset=ds, reference_profile=rp, catalogue_profile=cp
    )

    # IR-016-05: contradictory population / status / hybrid distribution rejected on standalone load
    bad_pop = report.to_dict()
    as_object(bad_pop["population"])["S"] = 1
    bad_pop["content_sha256"] = fingerprint(
        {k: v for k, v in bad_pop.items() if k != "content_sha256"}
    )
    p_pop = tmp_path / "bad_pop.json"
    p_pop.write_text(canonical(bad_pop), encoding="utf-8")
    with pytest.raises(ReportingError, match="catalogue report schema"):
        load_catalogue_report(p_pop)

    # Incompatible row claiming request_attempted=True or non-hybrid row claiming route rejected
    bad_row = report.to_dict()
    as_object(as_array(bad_row["rows"])[0])["effective_route"] = "full_context"
    bad_row["content_sha256"] = fingerprint(
        {k: v for k, v in bad_row.items() if k != "content_sha256"}
    )
    p_row = tmp_path / "bad_row.json"
    p_row.write_text(canonical(bad_row), encoding="utf-8")
    with pytest.raises(ReportingError, match="catalogue report schema"):
        load_catalogue_report(p_row)

    # IR-016-06 regression: historical write_language_report & write_code_report share safe helper
    lang_ds = load_builtin_dataset("ref004-mul-en-en-v1")
    lang_rp = load_builtin_reference_profile("ref004-mul-en-en-v1", dataset=lang_ds)
    lang_cfg = ExperimentConfig.from_dict(
        {
            "schema_version": 1,
            "dataset": {"builtin": "ref004-mul-en-en-v1"},
            "strategies": {"enabled": ["full_context", "lexical_rag"]},
            "rag": {"top_k": 3},
            "generation": {"temperature": 0.0, "max_output_tokens": 128, "seed": 0},
            "budget": {"context_window_tokens": 8192},
            "prompt": {"instructions": CATALOGUE_SYSTEM_PROMPTS["ref010-temporal-v1"]},
            "provider": {"kind": "offline"},
        }
    )
    lang_res_obj = run_experiment(lang_cfg, output_dir=tmp_path / "lang_run")
    lang_res = tmp_path / "lang_run" / str(lang_res_obj.run["run_id"]) / "result.json"
    lang_rep = derive_language_report(lang_res, dataset=lang_ds, profile=lang_rp)

    code_ds = load_builtin_dataset("ref007-python-r1-v1")
    code_rp = load_builtin_reference_profile("ref007-python-r1-v1", dataset=code_ds)
    code_cp = load_builtin_code_profile(
        "ref007-python-r1-v1", dataset=code_ds, reference_profile=code_rp
    )
    code_cfg = ExperimentConfig.from_dict(
        {
            "schema_version": 1,
            "dataset": {"builtin": "ref007-python-r1-v1"},
            "strategies": {"enabled": ["full_context", "lexical_rag"]},
            "rag": {"top_k": 3},
            "generation": {"temperature": 0.0, "max_output_tokens": 128, "seed": 0},
            "budget": {"context_window_tokens": 8192},
            "prompt": {"instructions": CATALOGUE_SYSTEM_PROMPTS["ref012-long-table-v1"]},
            "provider": {"kind": "offline"},
        }
    )
    code_res_obj = run_experiment(code_cfg, output_dir=tmp_path / "code_run")
    code_res = tmp_path / "code_run" / str(code_res_obj.run["run_id"]) / "result.json"
    code_rep = derive_code_report(
        code_res, dataset=code_ds, reference_profile=code_rp, code_profile=code_cp
    )

    real_unlink = os.unlink

    def _fail_tmp_unlink(path: str | bytes, *args: object, **kwargs: object) -> None:
        if path in {".language-report.tmp", ".code-report.tmp"}:
            raise OSError("post-link unlink fault")
        real_unlink(path, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "unlink", _fail_tmp_unlink)
    with pytest.raises(ReportingError, match="committed"):
        write_language_report(lang_rep, tmp_path / "lang_pub")
    assert (tmp_path / "lang_pub" / "language_report.json").is_file()
    with pytest.raises(ReportingError, match="committed"):
        write_code_report(code_rep, tmp_path / "code_pub")
    assert (tmp_path / "code_pub" / "code-report.json").is_file()
    monkeypatch.undo()

    # Non-faulted writes succeed normally
    assert write_language_report(lang_rep, tmp_path / "lang_clean").is_file()
    assert write_code_report(code_rep, tmp_path / "code_clean").is_file()


def test_ir016_05_summary_completeness_uniqueness_and_consistency(tmp_path: Path) -> None:
    ds_name = "ref006-two-hop-v1"
    res_path = _run_one(tmp_path, ds_name)
    ds = load_builtin_dataset(ds_name)
    rp = load_builtin_reference_profile(ds_name, dataset=ds)
    cp = load_builtin_catalogue_profile(ds_name, dataset=ds, reference_profile=rp)
    base = derive_catalogue_report(
        res_path, dataset=ds, reference_profile=rp, catalogue_profile=cp
    ).to_dict()

    def _expect_rejected(name: str, mutator: Callable[[dict[str, Json]], object]) -> None:
        cloned = copy.deepcopy(base)
        mutator(cloned)
        cloned["content_sha256"] = fingerprint(
            {k: v for k, v in cloned.items() if k != "content_sha256"}
        )
        out = tmp_path / f"{name}.json"
        out.write_text(canonical(cloned), encoding="utf-8")
        with pytest.raises(ReportingError, match="catalogue report schema"):
            load_catalogue_report(out)

    # Omitted and duplicated strategy summaries
    _expect_rejected("omit_strat", lambda d: as_array(d["strategy_summaries"]).pop())
    _expect_rejected(
        "dup_strat",
        lambda d: as_array(d["strategy_summaries"]).append(
            copy.deepcopy(as_array(d["strategy_summaries"])[0])
        ),
    )
    _expect_rejected(
        "strat_with_route",
        lambda d: as_object(as_array(d["strategy_summaries"])[0]).__setitem__(
            "effective_route", "full_context"
        ),
    )

    # Omitted and duplicated hybrid route summaries
    _expect_rejected("omit_route", lambda d: as_array(d["hybrid_route_summaries"]).clear())
    _expect_rejected(
        "dup_route",
        lambda d: as_array(d["hybrid_route_summaries"]).append(
            copy.deepcopy(as_array(d["hybrid_route_summaries"])[0])
        ),
    )

    # Omitted and duplicated category summaries
    _expect_rejected("omit_cat", lambda d: as_array(d["category_summaries"]).pop())
    _expect_rejected(
        "dup_cat",
        lambda d: as_array(d["category_summaries"]).append(
            copy.deepcopy(as_array(d["category_summaries"])[0])
        ),
    )

    # Contradictory evidence_sufficiency or exact_successes in summary and top level
    def _corrupt_summary_sufficiency(d: dict[str, Json]) -> None:
        item = as_object(as_array(d["strategy_summaries"])[0])
        suf = as_object(item["evidence_sufficiency"])
        suf["measured"] = 0
        suf["unavailable"] = as_object(item["population"])["S"]

    def _corrupt_summary_exact_cost(d: dict[str, Json]) -> None:
        item = as_object(as_array(d["strategy_summaries"])[0])
        as_object(item["exact_success_cost"])["exact_successes"] = 999

    def _corrupt_top_exact_cost(d: dict[str, Json]) -> None:
        as_object(d["exact_success_cost"])["exact_successes"] = 999

    _expect_rejected("bad_summary_suf", _corrupt_summary_sufficiency)
    _expect_rejected("bad_summary_cost", _corrupt_summary_exact_cost)
    _expect_rejected("bad_top_cost", _corrupt_top_exact_cost)


def test_ir016_06_companion_fd_ownership_preserves_foreign_replacements(
    tmp_path: Path,
) -> None:
    ds_name = "ref006-two-hop-v1"
    res_path = _run_one(tmp_path, ds_name)
    ds = load_builtin_dataset(ds_name)
    rp = load_builtin_reference_profile(ds_name, dataset=ds)
    cp = load_builtin_catalogue_profile(ds_name, dataset=ds, reference_profile=rp)
    payload = derive_catalogue_report(
        res_path, dataset=ds, reference_profile=rp, catalogue_profile=cp
    ).to_dict()
    markdown = render_catalogue_report_markdown(payload)

    # Foreign replacement of markdown before staging temp write fails must never be unlinked
    out_md_swap = tmp_path / "swap_md"

    def _swap_md_then_fail(fd: int, name: str, data: bytes) -> tuple[int, int] | None:
        if name.endswith(".md"):
            ident = _write_new(fd, name, data, return_identity=True)
            assert ident is not None
            foreign = _write_new(fd, "foreign.md", b"foreign-md\n", return_identity=True)
            assert foreign is not None
            os.replace("foreign.md", name, src_dir_fd=fd, dst_dir_fd=fd)
            return ident
        raise OSError("staging write fault")

    with pytest.raises(ReportingError, match="failed to publish companion"):
        _publish_companion(
            payload,
            markdown,
            out_md_swap,
            "catalogue-report",
            stage="catalogue report",
            temp_name=".catalogue-report.tmp",
            write_fn=_swap_md_then_fail,
        )
    assert (out_md_swap / "catalogue-report.md").read_bytes() == b"foreign-md\n"

    # Foreign replacement of staging temp before promotion must refuse promotion & preserve foreign
    out_tmp_swap = tmp_path / "swap_tmp"

    def _swap_tmp_before_link(fd: int, name: str, data: bytes) -> tuple[int, int] | None:
        ident = _write_new(fd, name, data, return_identity=True)
        assert ident is not None
        if name.startswith("."):
            _write_new(fd, "foreign.tmp", b"foreign-temp\n")
            os.replace("foreign.tmp", name, src_dir_fd=fd, dst_dir_fd=fd)
        return ident

    with pytest.raises(ReportingError, match="failed to publish companion"):
        _publish_companion(
            payload,
            markdown,
            out_tmp_swap,
            "catalogue-report",
            stage="catalogue report",
            temp_name=".catalogue-report.tmp",
            write_fn=_swap_tmp_before_link,
        )
    assert not (out_tmp_swap / "catalogue-report.json").exists()
    assert not (out_tmp_swap / "catalogue-report.md").exists()
    assert (out_tmp_swap / ".catalogue-report.tmp").read_bytes() == b"foreign-temp\n"
