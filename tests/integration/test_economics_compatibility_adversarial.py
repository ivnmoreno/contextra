import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from contextra import (
    evaluate_result,
    load_builtin_dataset,
    load_config,
    load_dataset,
    load_result,
    render_report,
    run_experiment,
)
from contextra.accounting import cost, estimate
from contextra.dataset import Dataset
from contextra.economics import derive_economics
from contextra.embeddings import (
    EmbeddingError,
    EmbeddingRequest,
    EmbeddingResponse,
    OfflineEmbeddingProvider,
    ResolvedIdentity,
)
from contextra.jsonio import (
    EconomicsError,
    Json,
    as_array,
    as_object,
    canonical,
    fingerprint,
    loads,
)
from contextra.pricing import PricingModel, load_pricing
from contextra.providers import (
    GenerationRequest,
    GenerationResponse,
    OfflineProvider,
    ProviderError,
    Usage,
)
from contextra.reference_profile import load_reference_profile
from contextra.results import aggregate, aggregate_v2, aggregate_v3, deterministic_fingerprint
from contextra.strategies import DenseRAG, FullContext, HybridRAG, LexicalRAG
from tests import helpers as test_helpers
from tests.helpers import RecordingEmbedding, RecordingProvider, dense_config, hybrid_config
from tests.helpers_economics import INDEPENDENT_EV_VECTORS

ROOT = Path(__file__).parents[2]
DEMO = ROOT / "examples/evaluation-demo"
FIXTURES = ROOT / "tests/fixtures/results"
M1_RESULT = FIXTURES / "m1-offline-v1.json"
M1_REPORT = FIXTURES / "m1-offline-v1-report.md"
M2_RESULT = FIXTURES / "m2-offline-v2.json"
M2_REPORT = FIXTURES / "m2-offline-v2-report.md"


def _make_pricing(
    tmp_path: Path,
    name: str,
    *,
    excluded_cats: list[str] | None = None,
    excluded_trigs: list[str] | None = None,
    rates: dict[str, str] | None = None,
    charges: list[dict[str, Any]] | None = None,
) -> PricingModel:
    tok = {
        k: {"unit": "per_million_tokens", "state": "known", "rate": v}
        for k, v in (rates or {}).items()
    }
    p = tmp_path / name
    p.write_text(
        json.dumps(
            {
                "schema": "contextra.pricing/1",
                "pricing_id": name,
                "version": "1",
                "currency": "USD",
                "basis_kind": "uniform_hypothetical",
                "basis_description": "Compatibility & adversarial test pricing.",
                "excluded_categories": excluded_cats or [],
                "excluded_triggers": excluded_trigs or [],
                "token_rates": tok,
                "fixed_charges": charges or [],
            }
        ),
        encoding="utf-8",
    )
    return load_pricing(p)


def _pad_doc_tokens(quote: str, target_tokens: int) -> str:
    # "search_document: " is 17 bytes; estimate = (len + 3) // 4
    total_bytes = target_tokens * 4
    pad = total_bytes - 17 - len(quote.encode("utf-8")) - 1
    assert pad >= 0
    return f"{quote} {'a' * pad}"


def _pad_query_tokens(prefix: str, target_tokens: int) -> str:
    # "search_query: " is 14 bytes
    total_bytes = target_tokens * 4
    pad = total_bytes - 14 - len(prefix.encode("utf-8"))
    assert pad >= 0
    return f"{prefix}{'b' * pad}"


def _custom_v2_dataset(
    tmp_path: Path, name: str, docs: list[str], questions: list[str], quote: str
) -> Dataset:
    ds_dir = tmp_path / name
    ds_dir.mkdir(exist_ok=True)
    (ds_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "dataset_id": f"ds-{name}",
                "version": "1.0.0",
                "title": f"Test {name}",
                "description": "Synthetic lifecycle test dataset.",
                "license": "Apache-2.0",
                "provenance": "unit-test",
                "language": "en",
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
        "\n".join(canonical({"id": f"doc{i}", "text": t}) for i, t in enumerate(docs, 1)) + "\n",
        encoding="utf-8",
    )
    (ds_dir / "questions.jsonl").write_text(
        "\n".join(canonical({"id": f"q{i:02d}", "text": q}) for i, q in enumerate(questions, 1))
        + "\n",
        encoding="utf-8",
    )
    anns = []
    for i in range(1, len(questions) + 1):
        anns.append(
            canonical(
                {
                    "question_id": f"q{i:02d}",
                    "answerable": True,
                    "category": "single_hop",
                    "expected_answers": [quote],
                    "evidence": [{"document_id": "doc1", "passage_id": "doc1#1", "quote": quote}],
                }
            )
        )
    (ds_dir / "annotations.jsonl").write_text("\n".join(anns) + "\n", encoding="utf-8")
    return load_dataset(ds_dir)


def test_historical_m1_m2_and_external_directory_compatibility(tmp_path: Path) -> None:
    # Pinned M1 result/1 admitted cleanly under eval-v1 & eval-v2
    builtin_ref = load_builtin_dataset("reference-v1")
    m1_profile = load_reference_profile(DEMO / "reference-v1-profile.json", dataset=builtin_ref)
    demo_pricing = load_pricing(ROOT / "examples/economics-demo/pricing.json")
    assert render_report(load_result(M1_RESULT)) == M1_REPORT.read_text()

    m1_v1 = derive_economics(
        M1_RESULT, dataset=builtin_ref, pricing=demo_pricing, evaluator="eval-v1"
    )
    m1_v2 = derive_economics(
        M1_RESULT,
        dataset=builtin_ref,
        pricing=demo_pricing,
        evaluator="eval-v2",
        profile=m1_profile,
        evaluation=evaluate_result(
            M1_RESULT, dataset=builtin_ref, profile=m1_profile, evaluator="eval-v2"
        ),
    )
    d_m1 = m1_v1.to_dict()
    assert len(as_array(d_m1["rows"])) == 24
    assert m1_v2.to_dict()["ledger"] == d_m1["ledger"]
    ledger_v1 = [as_object(e) for e in as_array(d_m1["ledger"])]
    fc_prep = next(
        e
        for e in ledger_v1
        if e["strategy_id"] == "full_context" and e["category"] == "fixed_preparation"
    )
    lex_prep = next(
        e
        for e in ledger_v1
        if e["strategy_id"] == "lexical_rag" and e["category"] == "fixed_preparation"
    )
    assert fc_prep["event_state"] == "false"
    assert lex_prep["event_state"] == "true"

    # Pinned M2 result/2: legacy read/report intact; economics rejected due to missing dataset
    assert render_report(load_result(M2_RESULT)) == M2_REPORT.read_text()
    for name in ("reference-v1", "semantic-v1"):
        with pytest.raises(EconomicsError, match="^source: invalid or inconsistent result$"):
            derive_economics(
                M2_RESULT,
                dataset=load_builtin_dataset(name),
                pricing=demo_pricing,
                evaluator="eval-v1",
            )

    # Positive matched external_directory result/2 (examples/evaluation-demo/dataset)
    ext_ds = load_dataset(DEMO / "dataset")
    ext_res = tmp_path / "ext_res.json"
    ext_res.write_text(
        canonical(run_experiment(load_config(DEMO / "config.toml")).to_dict()), encoding="utf-8"
    )
    ext_art = derive_economics(ext_res, dataset=ext_ds, pricing=demo_pricing, evaluator="eval-v1")
    assert as_object(ext_art.to_dict()["dataset"])["dataset_id"] == "evaluation-demo"


def test_real_runner_interruption_probes_pr005_01_and_02(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = load_builtin_dataset("reference-v1")
    p_dense = _make_pricing(
        tmp_path,
        "dense_p.json",
        rates={
            "corpus_embeddings": "0.10",
            "query_embeddings": "0.10",
            "generation_input": "2",
            "generation_output": "6",
        },
        charges=[
            {
                "charge_id": "prep",
                "category": "fixed_preparation",
                "trigger": "preparation_started",
                "unit": "per_preparation",
                "state": "known",
                "amount": "0.50",
            }
        ],
    )

    # Probe A: Dense.prepare clock interrupt -> status=="skipped", preparation_started=="unknown"
    cfg_a = dense_config({"strategies": {"enabled": ["dense_rag"]}})
    emb_prov = OfflineEmbeddingProvider(cfg_a.embedding_identity)

    # Trigger KeyboardInterrupt on DenseRAG's internal self.clock at prepare segmentation start
    call_n = 0

    def dense_clock() -> int:
        nonlocal call_n
        call_n += 1
        if call_n == 1:
            return 10
        raise KeyboardInterrupt

    res_a = run_experiment(
        cfg_a,
        strategies=[DenseRAG(emb_prov, clock=dense_clock)],
    )
    a_dict = res_a.to_dict()
    assert as_object(a_dict["embedding_preparation"])["status"] == "skipped"
    src_a = tmp_path / "probe_a.json"
    src_a.write_text(canonical(a_dict), encoding="utf-8")
    art_a = derive_economics(src_a, dataset=ds, pricing=p_dense, evaluator="eval-v1")
    prep_entry = next(
        as_object(e)
        for e in as_array(art_a.to_dict()["ledger"])
        if as_object(e)["category"] == "fixed_preparation"
    )
    corp_entry = next(
        as_object(e)
        for e in as_array(art_a.to_dict()["ledger"])
        if as_object(e)["category"] == "corpus_embeddings"
    )
    assert prep_entry["event_state"] == "unknown"
    assert prep_entry["state"] == "unavailable"
    assert corp_entry["quantity_state"] == "not_applicable"
    assert corp_entry["state"] == "not_applicable"

    # Probe B (EV-013): ["hybrid", "dense_rag", "full_context"], interrupt Hybrid.prepare
    # => Dense preparation_started=="false", Full Context stays "false" despite unavailable timing
    cfg_b = hybrid_config(
        {
            "strategies": {"enabled": ["hybrid", "dense_rag", "full_context"]},
            "embedding": {"kind": "offline", "authorize_injected_provider": True, "batch_size": 2},
        }
    )

    def _interrupt_prepare(self: Any, corpus: Any) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(HybridRAG, "prepare", _interrupt_prepare)
        res_b = run_experiment(cfg_b)
    src_b = tmp_path / "probe_b.json"
    src_b.write_text(canonical(res_b.to_dict()), encoding="utf-8")
    p_no_wrk = _make_pricing(
        tmp_path,
        "ev013.json",
        excluded_cats=[],
        excluded_trigs=["configured_strategy_workload"],
        rates={
            "corpus_embeddings": "0.10",
            "query_embeddings": "0.10",
            "generation_input": "2",
            "generation_output": "6",
        },
        charges=[
            {
                "charge_id": "prep",
                "category": "fixed_preparation",
                "trigger": "preparation_started",
                "unit": "per_preparation",
                "state": "known",
                "amount": "0.50",
            }
        ],
    )
    art_b = derive_economics(src_b, dataset=ds, pricing=p_no_wrk, evaluator="eval-v1")
    sums_b = {
        as_object(s)["strategy_id"]: as_object(s)
        for s in as_array(art_b.to_dict()["summaries"])
        if as_object(s)["effective_route"] is None
    }
    assert as_object(sums_b["dense_rag"]["cost"])["state"] == "not_applicable"
    assert as_object(sums_b["dense_rag"]["cost"])["complete_total"] == "0"
    assert as_object(sums_b["dense_rag"]["cost"])["zero_origin"] == "no_consumption"
    assert as_object(sums_b["full_context"]["cost"])["state"] == "not_applicable"

    # Probe C (EV-012): Dense prepares ("0.51"), Hybrid interrupts -> Dense setup 0.51, 0 queries
    quote_12 = "The blue locker is RT-7."
    ds12 = _custom_v2_dataset(
        tmp_path,
        "ev12",
        [_pad_doc_tokens(quote_12, 100_000)],
        [_pad_query_tokens("Locker? ", 1_000)],
        quote_12,
    )
    cfg_c = dense_config(
        {
            "dataset": {"path": str(tmp_path / "ev12")},
            "strategies": {"enabled": ["dense_rag", "hybrid"]},
            "embedding": {
                "kind": "offline",
                "authorize_injected_provider": True,
                "batch_size": 2,
                "max_input_bytes": 1_048_576,
            },
            "budget": {"context_window_tokens": 200_000},
            "generation": {"max_output_tokens": 10_000},
            "hybrid": {"full_context_max_tokens": 150_000},
        }
    )
    with monkeypatch.context() as m:
        m.setattr(HybridRAG, "prepare", _interrupt_prepare)
        res_c = run_experiment(cfg_c)
    src_c = tmp_path / "ev12.json"
    src_c.write_text(canonical(res_c.to_dict()), encoding="utf-8")
    art_c = derive_economics(src_c, dataset=ds12, pricing=p_no_wrk, evaluator="eval-v1")
    dense_sum_c = next(
        as_object(s)
        for s in as_array(art_c.to_dict()["summaries"])
        if as_object(s)["strategy_id"] == "dense_rag"
    )
    assert as_object(dense_sum_c["cost"])["complete_total"] == "0.51"
    assert as_object(dense_sum_c["cps"])["state"] == "undefined"

    # Probe D (PR-005-01): result/2 render_user interrupt retains estimated not_submitted prompt
    def interrupt_render(context: str, question: str) -> str:
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr("contextra.runner.render_user", interrupt_render)
        res_d = run_experiment(load_config(DEMO / "config.toml"))
    row_d0 = as_object(as_array(res_d.to_dict()["observations"])[0])
    assert "compatible" not in as_object(row_d0["budget_check"])
    assert as_object(as_object(row_d0["tokens"])["prompt"])["scope"] == "not_submitted"
    src_d = tmp_path / "render_int.json"
    src_d.write_text(canonical(res_d.to_dict()), encoding="utf-8")
    art_d = derive_economics(
        src_d,
        dataset=load_dataset(DEMO / "dataset"),
        pricing=load_pricing(ROOT / "examples/economics-demo/pricing.json"),
        evaluator="eval-v1",
    )
    # Must admit cleanly with zero generation charges!
    assert all(
        as_object(as_object(s)["cost"])["complete_total"] == "0"
        for s in as_array(art_d.to_dict()["summaries"])
    )


def test_persisted_ev010_ev014_ev021_to_ev026_ev029_ev030(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    quote = "The blue locker is RT-7."
    ds_100k = _custom_v2_dataset(
        tmp_path,
        "ev10_24",
        [_pad_doc_tokens(quote, 100_000)],
        [_pad_query_tokens("Locker? ", 1_000)],
        quote,
    )
    p_std = _make_pricing(
        tmp_path,
        "std.json",
        excluded_trigs=["query_started", "configured_strategy_workload"],
        rates={
            "corpus_embeddings": "0.10",
            "query_embeddings": "0.10",
            "generation_input": "2",
            "generation_output": "6",
        },
        charges=[
            {
                "charge_id": "prep",
                "category": "fixed_preparation",
                "trigger": "preparation_started",
                "unit": "per_preparation",
                "state": "known",
                "amount": "0.50",
            },
            {
                "charge_id": "gen_infra",
                "category": "declared_infrastructure",
                "trigger": "generation_attempted",
                "unit": "per_generation_attempt",
                "state": "known",
                "amount": "0.10",
            },
        ],
    )

    # EV-010: incompatible Dense row -> unsent estimate uncharged, 0.5101 total
    cfg_10 = dense_config(
        {
            "dataset": {"path": str(tmp_path / "ev10_24")},
            "strategies": {"enabled": ["dense_rag"]},
            "embedding": {
                "kind": "offline",
                "authorize_injected_provider": True,
                "batch_size": 2,
                "max_input_bytes": 1_048_576,
            },
            "budget": {"context_window_tokens": 10},
            "generation": {"max_output_tokens": 5},
        }
    )
    res_10 = run_experiment(cfg_10)
    src_10 = tmp_path / "ev10.json"
    src_10.write_text(canonical(res_10.to_dict()), encoding="utf-8")
    art_10 = derive_economics(src_10, dataset=ds_100k, pricing=p_std, evaluator="eval-v1")
    s10 = as_object(as_array(art_10.to_dict()["summaries"])[0])
    assert as_object(s10["cost"])["complete_total"] == "0.5101"

    # EV-014 & EV-024: 2 paragraphs (20k tokens each); batch_size=1, batch 1 reports 20k tokens,
    # batch 2 fails with EmbeddingError("timeout", attempted=True) -> partial corpus 0.502 total
    ds_batch = _custom_v2_dataset(
        tmp_path,
        "ev14_24",
        [_pad_doc_tokens(quote, 20_000) + "\n\n" + _pad_doc_tokens("Second.", 20_000)],
        [_pad_query_tokens("Locker? ", 1_000)],
        quote,
    )
    cfg_24 = dense_config(
        {
            "dataset": {"path": str(tmp_path / "ev14_24")},
            "strategies": {"enabled": ["dense_rag"]},
            "embedding": {
                "kind": "ollama",
                "authorize_injected_provider": True,
                "batch_size": 1,
                "max_input_bytes": 1_048_576,
                "ollama": {
                    "model": "nomic-embed-text",
                    "base_url": "https://127.0.0.1:11434",
                    "authorize_external_requests": True,
                },
            },
            "budget": {"context_window_tokens": 200_000},
            "generation": {"max_output_tokens": 10_000},
        }
    )
    b_call = 0

    def fail_second_batch(req: EmbeddingRequest) -> EmbeddingResponse:
        nonlocal b_call
        b_call += 1
        if b_call == 2:
            raise EmbeddingError("timeout", attempted=True)
        return EmbeddingResponse(
            vectors=((1.0, 0.0, 0.0, 0.0),),
            resolved_identity=ResolvedIdentity(model="nomic-embed-text", digest="sha256:abc"),
            tokens=20_000,
        )

    res_24 = run_experiment(
        cfg_24, embedding_provider=RecordingEmbedding(cfg_24, fail_second_batch)
    )
    src_24 = tmp_path / "ev24.json"
    src_24.write_text(canonical(res_24.to_dict()), encoding="utf-8")
    art_24_mixed = derive_economics(src_24, dataset=ds_batch, pricing=p_std, evaluator="eval-v1")
    corp24_mixed = next(
        as_object(e)
        for e in as_array(art_24_mixed.to_dict()["ledger"])
        if as_object(e)["category"] == "corpus_embeddings"
    )
    assert corp24_mixed["quantity_origin"] == "mixed"
    assert corp24_mixed["quantity_by_origin"] == {
        "estimated": 20_000,
        "provider_reported": 20_000,
    }
    assert corp24_mixed["execution_source"] == "endpoint"
    assert corp24_mixed["amount"] == "0.004"

    # Also test EV-014 & EV-024 partial corpus tokens on a valid rehashed result/2 snapshot
    part_dict = as_object(loads(src_24.read_text(encoding="utf-8")))
    emb_prep_p = as_object(part_dict["embedding_preparation"])
    emb_prep_p["tokens"] = {
        "by_origin": {"provider_reported": 20_000},
        "completeness": "partial",
        "origin": "provider_reported",
        "source": "endpoint",
        "unavailable_components": 1,
        "unit": "tokens",
        "value": 20_000,
    }
    part_dict["aggregates"] = aggregate_v2(
        [as_object(r) for r in as_array(part_dict["observations"])],
        [as_object(e) for e in as_array(part_dict["evaluation"])],
        emb_prep_p,
        None,
        False,
    )
    part_dict["deterministic_content_sha256"] = deterministic_fingerprint(part_dict)
    src_24_part = tmp_path / "ev24_part.json"
    src_24_part.write_text(canonical(part_dict), encoding="utf-8")
    art_24 = derive_economics(src_24_part, dataset=ds_batch, pricing=p_std, evaluator="eval-v1")
    c24 = as_object(as_object(as_array(art_24.to_dict()["summaries"])[0])["cost"])
    assert c24["state"] == "partial"
    assert c24["known_subtotal"] == "0.502"
    assert c24["complete_total"] is None
    corp24 = next(
        as_object(e)
        for e in as_array(art_24.to_dict()["ledger"])
        if as_object(e)["category"] == "corpus_embeddings"
    )
    assert corp24["state"] == "partial"
    assert corp24["known_amount"] == "0.002"
    assert corp24["unavailable_components"] == 1
    assert corp24["quantity_by_origin"] == {"provider_reported": 20_000}

    # EV-021, EV-022, EV-023: persisted result/3 Hybrid runs
    # q1..6 fit full_context cap (route="full_context"), q7..11 exceed cap (lexical_rag)
    short_q = "Locker?"
    long_q = "Locker? " + ("detail " * 80)
    ds_hyb = _custom_v2_dataset(
        tmp_path,
        "hyb11",
        ["The blue locker is RT-7."],
        [short_q] * 6 + [long_q] * 5,
        "The blue locker is RT-7.",
    )
    cfg_h = hybrid_config(
        {
            "dataset": {"path": str(tmp_path / "hyb11")},
            "strategies": {"enabled": ["hybrid"]},
            "budget": {"context_window_tokens": 2048},
            "hybrid": {"full_context_max_tokens": 120},
            "generation": {"max_output_tokens": 30},
        }
    )

    def hyb_gen(req: GenerationRequest) -> GenerationResponse:
        # Full route -> 79_000 in + 2_000 out = 0.17 (+ 0.03 qstart = 0.20)
        # Lexical route -> 29_000 in + 2_000 out = 0.07 (+ 0.03 qstart = 0.10)
        in_tok = 79_000 if len(req.question_text) < 50 else 29_000
        return GenerationResponse(text="The blue locker is RT-7.", usage=Usage(in_tok, 2_000))

    real_decide = HybridRAG.decide
    decide_count = 0

    def _interrupt_11_decide(self: Any, question: Any) -> Any:
        nonlocal decide_count
        decide_count += 1
        if decide_count == 11:
            raise KeyboardInterrupt
        return real_decide(self, question)

    p_hyb = _make_pricing(
        tmp_path,
        "hyb_p.json",
        excluded_cats=["corpus_embeddings", "query_embeddings"],
        excluded_trigs=["generation_attempted", "configured_strategy_workload"],
        rates={"generation_input": "2", "generation_output": "6"},
        charges=[
            {
                "charge_id": "prep",
                "category": "fixed_preparation",
                "trigger": "preparation_started",
                "unit": "per_preparation",
                "state": "known",
                "amount": "0.50",
            },
            {
                "charge_id": "qs",
                "category": "declared_infrastructure",
                "trigger": "query_started",
                "unit": "per_query_start",
                "state": "known",
                "amount": "0.03",
            },
        ],
    )
    with monkeypatch.context() as m:
        m.setattr(HybridRAG, "decide", _interrupt_11_decide)
        res_23 = run_experiment(cfg_h, provider=RecordingProvider(cfg_h, hyb_gen))
    src_23 = tmp_path / "ev23.json"
    src_23.write_text(canonical(res_23.to_dict()), encoding="utf-8")
    art_23 = derive_economics(src_23, dataset=ds_hyb, pricing=p_hyb, evaluator="eval-v1")
    sums23 = as_array(art_23.to_dict()["summaries"])
    whole23 = as_object(sums23[0])
    assert as_object(whole23["cost"])["complete_total"] == "2.13"
    rec23 = as_object(whole23["hybrid_reconciliation"])
    assert as_object(rec23["unallocated_strategy"])["complete_total"] == "0.5"
    assert as_object(as_object(rec23["reached_routes"])["full_context"])["complete_total"] == "1.2"
    assert as_object(as_object(rec23["reached_routes"])["lexical_rag"])["complete_total"] == "0.4"
    assert as_object(rec23["unreached_observations"])["complete_total"] == "0.03"

    # EV-022: 6 Full-only questions (no lexical reached -> lexical omitted; 1.7)
    ds_hyb6 = _custom_v2_dataset(
        tmp_path, "hyb6", ["The blue locker is RT-7."], [short_q] * 6, quote
    )
    cfg_h6 = hybrid_config(
        {
            "dataset": {"path": str(tmp_path / "hyb6")},
            "strategies": {"enabled": ["hybrid"]},
            "budget": {"context_window_tokens": 2048},
            "hybrid": {"full_context_max_tokens": 120},
            "generation": {"max_output_tokens": 30},
        }
    )
    src_22 = tmp_path / "ev22.json"
    src_22.write_text(
        canonical(run_experiment(cfg_h6, provider=RecordingProvider(cfg_h6, hyb_gen)).to_dict()),
        encoding="utf-8",
    )
    art_22 = derive_economics(src_22, dataset=ds_hyb6, pricing=p_hyb, evaluator="eval-v1")
    sums22 = [as_object(s) for s in as_array(art_22.to_dict()["summaries"])]
    assert as_object(sums22[0]["cost"])["complete_total"] == "1.7"
    assert [s["effective_route"] for s in sums22] == [None, "full_context"]

    # EV-026, EV-029, EV-030 on valid persisted skipped / interrupted workload
    ds_idle = _custom_v2_dataset(tmp_path, "idle", ["The blue locker is RT-7."], ["Locker?"], quote)
    cfg_idle = test_helpers.config(
        {"dataset": {"path": str(tmp_path / "idle")}, "strategies": {"enabled": ["lexical_rag"]}}
    )
    src_idle = tmp_path / "idle.json"
    with monkeypatch.context() as m:
        m.setattr(
            LexicalRAG, "prepare", lambda self, corpus: (_ for _ in ()).throw(KeyboardInterrupt())
        )
        # Lexical interrupted during prepare -> rows interrupted without execution evidence
        src_idle.write_text(canonical(run_experiment(cfg_idle).to_dict()), encoding="utf-8")
    p_all_excl = _make_pricing(
        tmp_path,
        "all_excl.json",
        excluded_cats=[
            "corpus_embeddings",
            "fixed_preparation",
            "query_embeddings",
            "generation_input",
            "generation_output",
            "declared_infrastructure",
        ],
    )
    art_26_unmod = derive_economics(
        src_idle, dataset=ds_idle, pricing=p_all_excl, evaluator="eval-v1"
    )
    assert (
        as_object(as_object(as_array(art_26_unmod.to_dict()["summaries"])[0])["cost"])["state"]
        == "unmodeled"
    )

    # Nonempty scope + all not_applicable via EV-013 checked above; now EV-029 & EV-030:
    p_29 = _make_pricing(
        tmp_path,
        "ev29.json",
        excluded_cats=[
            "corpus_embeddings",
            "fixed_preparation",
            "query_embeddings",
            "generation_input",
            "generation_output",
        ],
        excluded_trigs=["query_started", "generation_attempted"],
        charges=[
            {
                "charge_id": "w",
                "category": "declared_infrastructure",
                "trigger": "configured_strategy_workload",
                "unit": "per_configured_strategy",
                "state": "known",
                "amount": "0.30",
            }
        ],
    )
    art_29 = derive_economics(src_idle, dataset=ds_idle, pricing=p_29, evaluator="eval-v1")
    s29 = as_object(as_array(art_29.to_dict()["summaries"])[0])
    assert as_object(s29["cost"])["complete_total"] == "0.3"
    assert as_object(s29["cps"])["state"] == "undefined"

    # EV-030: ambiguous interrupted lexical prep with 0.00 fixed_preparation -> unavailable
    p_30 = _make_pricing(
        tmp_path,
        "ev30.json",
        excluded_cats=[
            "corpus_embeddings",
            "query_embeddings",
            "generation_input",
            "generation_output",
            "declared_infrastructure",
        ],
        charges=[
            {
                "charge_id": "p",
                "category": "fixed_preparation",
                "trigger": "preparation_started",
                "unit": "per_preparation",
                "state": "known",
                "amount": "0.00",
            }
        ],
    )
    art_30 = derive_economics(src_idle, dataset=ds_idle, pricing=p_30, evaluator="eval-v1")
    assert (
        as_object(as_object(as_array(art_30.to_dict()["summaries"])[0])["cost"])["state"]
        == "unavailable"
    )


def test_adversarial_provider_config_and_usage_rejections(tmp_path: Path) -> None:
    # AN-005-03 / PR-005-01: mutate effective_config.provider and saved provider consistently
    dataset = load_dataset(DEMO / "dataset")
    pricing = load_pricing(ROOT / "examples/economics-demo/pricing.json")
    base_data = run_experiment(load_config(DEMO / "config.toml")).to_dict()

    def _write_rehashed(
        name: str,
        mutator: Callable[[dict[str, Json]], None],
        *,
        recompute_aggregates: bool = False,
    ) -> Path:
        d = as_object(loads(canonical(base_data)))
        mutator(d)
        if recompute_aggregates:
            d["aggregates"] = aggregate_v2(
                [as_object(r) for r in as_array(d["observations"])],
                [as_object(e) for e in as_array(d["evaluation"])],
                as_object(d["embedding_preparation"]),
                None,
                as_object(d["embedding"]).get("fixture") is True,
            )
        # Recompute experiment_fingerprint & deterministic_content_sha256 faithfully
        exp = as_object(d["experiment"])
        cfg = as_object(exp["effective_config"])
        exp["config_fingerprint"] = fingerprint(cfg)
        id_payload: dict[str, Json] = {
            "dataset_fingerprint": as_object(d["dataset"])["fingerprint"],
            "config_fingerprint": exp["config_fingerprint"],
            "contextra_version": as_object(d["run"])["contextra_version"],
            "methods": as_object(exp["methods"]),
            "provider": d["provider"],
        }
        exp["experiment_fingerprint"] = fingerprint(id_payload)
        d["deterministic_content_sha256"] = deterministic_fingerprint(d)
        p = tmp_path / f"{name}.json"
        p.write_text(canonical(d), encoding="utf-8")
        return p

    # 1. Unsupported kind
    def mut_kind(d: dict[str, Json]) -> None:
        prov_cfg = as_object(as_object(as_object(d["experiment"])["effective_config"])["provider"])
        prov_cfg["kind"] = "bogus"
        as_object(d["provider"])["kind"] = "bogus"

    with pytest.raises(EconomicsError):
        derive_economics(
            _write_rehashed("bad_kind", mut_kind),
            dataset=dataset,
            pricing=pricing,
            evaluator="eval-v1",
        )

    # 2. Extra settings key in effective_config.provider
    def mut_extra(d: dict[str, Json]) -> None:
        prov_cfg = as_object(as_object(as_object(d["experiment"])["effective_config"])["provider"])
        as_object(prov_cfg["offline"])["extra_flag"] = True
        as_object(as_object(d["provider"])["settings"])["extra_flag"] = True

    with pytest.raises(EconomicsError):
        derive_economics(
            _write_rehashed("extra_key", mut_extra),
            dataset=dataset,
            pricing=pricing,
            evaluator="eval-v1",
        )

    # 3. Inactive openai_compatible block supplied with kind=="offline"
    def mut_inactive(d: dict[str, Json]) -> None:
        prov_cfg = as_object(as_object(as_object(d["experiment"])["effective_config"])["provider"])
        prov_cfg["openai_compatible"] = {"base_url": "https://api.example.invalid", "model": "m"}

    with pytest.raises(EconomicsError):
        derive_economics(
            _write_rehashed("inactive_blk", mut_inactive),
            dataset=dataset,
            pricing=pricing,
            evaluator="eval-v1",
        )

    # 4. Inconsistent provider.label / simulated provenance
    def mut_label(d: dict[str, Json]) -> None:
        as_object(d["provider"])["label"] = "real_endpoint"

    with pytest.raises(EconomicsError):
        derive_economics(
            _write_rehashed("bad_label", mut_label),
            dataset=dataset,
            pricing=pricing,
            evaluator="eval-v1",
        )

    # 4b. Malformed openai_compatible provider settings (bad URL, timeout<=0, bool coercion)
    def _set_openai(d: dict[str, Json], settings: dict[str, Json]) -> None:
        prov_cfg = as_object(as_object(as_object(d["experiment"])["effective_config"])["provider"])
        prov_cfg.pop("offline", None)
        prov_cfg["kind"] = "openai_compatible"
        prov_cfg["openai_compatible"] = settings
        d["provider"] = {
            "kind": "openai_compatible",
            "name": "openai_compatible",
            "model": settings.get("model", "m"),
            "label": "real_endpoint",
            "settings": settings,
        }

    bad_oai_cases: tuple[tuple[str, dict[str, Json]], ...] = (
        (
            "bad_oai_url",
            {
                "base_url": "http://169.254.169.254/v1",
                "model": "gpt-4o-mini",
                "timeout_seconds": 30.0,
                "max_response_bytes": 1048576,
                "api_key_env": None,
                "authorize_external_requests": True,
                "authorize_loopback_http": False,
            },
        ),
        (
            "bad_oai_timeout",
            {
                "base_url": "https://api.example.invalid/v1",
                "model": "gpt-4o-mini",
                "timeout_seconds": 0,
                "max_response_bytes": 1048576,
                "api_key_env": None,
                "authorize_external_requests": True,
                "authorize_loopback_http": False,
            },
        ),
        (
            "bad_oai_bool",
            {
                "base_url": "https://api.example.invalid/v1",
                "model": "gpt-4o-mini",
                "timeout_seconds": 30.0,
                "max_response_bytes": 1048576,
                "api_key_env": None,
                "authorize_external_requests": "true",
                "authorize_loopback_http": False,
            },
        ),
    )
    for bad_name, bad_settings in bad_oai_cases:

        def _apply_oai(d: dict[str, Json], settings: dict[str, Json] = bad_settings) -> None:
            _set_openai(d, settings)

        with pytest.raises(EconomicsError):
            derive_economics(
                _write_rehashed(bad_name, _apply_oai),
                dataset=dataset,
                pricing=pricing,
                evaluator="eval-v1",
            )

    # 5. Tampered v2 finalized budget prompt mismatch (rehashed!)
    def mut_budget(d: dict[str, Json]) -> None:
        row0 = as_object(as_array(d["observations"])[0])
        bc = as_object(row0["budget_check"])
        bc["estimated_prompt_tokens"] = 99999

    with pytest.raises(EconomicsError):
        derive_economics(
            _write_rehashed("bad_budget", mut_budget),
            dataset=dataset,
            pricing=pricing,
            evaluator="eval-v1",
        )

    # 6. EV-016 token >= 10^18 rejected without clipping/fallback
    def mut_huge_tok(d: dict[str, Json]) -> None:
        row0 = as_object(as_array(d["observations"])[0])
        tok = as_object(as_object(row0["tokens"])["prompt"])
        tok["value"] = 10**18

    with pytest.raises(EconomicsError):
        derive_economics(
            _write_rehashed("huge_tok", mut_huge_tok),
            dataset=dataset,
            pricing=pricing,
            evaluator="eval-v1",
        )

    # 7. Contradictory incompatible claiming request_attempted=True (rehashed!)
    def mut_incompat_attempt(d: dict[str, Json]) -> None:
        row0 = as_object(as_array(d["observations"])[0])
        row0["status"] = "incompatible"
        row0["reason"] = "exceeded budget"
        row0["request_attempted"] = True
        ev0 = as_object(as_array(d["evaluation"])[0])
        ev0["outcome"] = "not_evaluated"
        ev0["reason"] = "exceeded budget"
        ev0.pop("abstained", None)
        ev0.pop("answer_score", None)

    with pytest.raises(EconomicsError):
        derive_economics(
            _write_rehashed("bad_incompat", mut_incompat_attempt, recompute_aggregates=True),
            dataset=dataset,
            pricing=pricing,
            evaluator="eval-v1",
        )

    # 8. Wrong usage origin / source / extra keys on generation token record
    def mut_tok_source(d: dict[str, Json]) -> None:
        row0 = as_object(as_array(d["observations"])[0])
        as_object(as_object(row0["tokens"])["prompt"])["source"] = "endpoint"

    with pytest.raises(EconomicsError):
        derive_economics(
            _write_rehashed("bad_tok_src", mut_tok_source),
            dataset=dataset,
            pricing=pricing,
            evaluator="eval-v1",
        )

    # 9. Positive control: result/2 with optional legacy tokenizer omitted in embedding identity
    dense_ds = load_builtin_dataset("reference-v1")
    dense_res = run_experiment(dense_config()).to_dict()
    del as_object(dense_res["embedding"])["tokenizer"]
    exp_d = as_object(dense_res["experiment"])
    exp_d["experiment_fingerprint"] = fingerprint(
        {
            "dataset_fingerprint": as_object(dense_res["dataset"])["fingerprint"],
            "config_fingerprint": exp_d["config_fingerprint"],
            "contextra_version": as_object(dense_res["run"])["contextra_version"],
            "methods": exp_d["methods"],
            "provider": dense_res["provider"],
            "embedding": dense_res["embedding"],
        }
    )
    dense_res["deterministic_content_sha256"] = deterministic_fingerprint(dense_res)
    no_tok_path = tmp_path / "no_tok_v2.json"
    no_tok_path.write_text(canonical(dense_res), encoding="utf-8")
    art_no_tok = derive_economics(
        no_tok_path, dataset=dense_ds, pricing=pricing, evaluator="eval-v1"
    )
    assert as_object(art_no_tok.to_dict()["execution_provenance"])["embedding"] is not None


def test_ir005_01_v3_question_major_interrupt_ordering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = load_builtin_dataset("reference-v1")
    p_v3 = _make_pricing(
        tmp_path,
        "v3_qm.json",
        excluded_cats=["corpus_embeddings", "query_embeddings"],
        excluded_trigs=["configured_strategy_workload"],
        rates={"generation_input": "2", "generation_output": "6"},
        charges=[
            {
                "charge_id": "prep",
                "category": "fixed_preparation",
                "trigger": "preparation_started",
                "unit": "per_preparation",
                "state": "known",
                "amount": "0.50",
            },
            {
                "charge_id": "qs",
                "category": "declared_infrastructure",
                "trigger": "query_started",
                "unit": "per_query_start",
                "state": "known",
                "amount": "0.03",
            },
            {
                "charge_id": "ga",
                "category": "declared_infrastructure",
                "trigger": "generation_attempted",
                "unit": "per_generation_attempt",
                "state": "known",
                "amount": "0.10",
            },
        ],
    )

    # Positive 1: full_context + hybrid, interrupt on 3rd generation call (q-002/full_context)
    cfg_fh = hybrid_config({"strategies": {"enabled": ["full_context", "hybrid"]}})
    calls = 0

    def stop_on_3(req: GenerationRequest) -> GenerationResponse:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise KeyboardInterrupt
        return OfflineProvider(cfg_fh.provider_identity).generate(req)

    res_fh = run_experiment(cfg_fh, provider=RecordingProvider(cfg_fh, stop_on_3))
    src_fh = tmp_path / "v3_fh_stop3.json"
    src_fh.write_text(canonical(res_fh.to_dict()), encoding="utf-8")
    load_result(src_fh)

    art_fh = derive_economics(src_fh, dataset=ds, pricing=p_v3, evaluator="eval-v1")
    d_fh = art_fh.to_dict()
    rows_fh = [as_object(r) for r in as_array(d_fh["rows"])]
    # Output rows remain canonical question-major
    assert [(r["question_id"], r["strategy_id"]) for r in rows_fh[:6]] == [
        ("q-001", "full_context"),
        ("q-001", "hybrid"),
        ("q-002", "full_context"),
        ("q-002", "hybrid"),
        ("q-003", "full_context"),
        ("q-003", "hybrid"),
    ]
    assert [r["status"] for r in rows_fh[:6]] == [
        "completed",
        "completed",
        "interrupted",
        "interrupted",
        "interrupted",
        "interrupted",
    ]
    ledger_fh = [as_object(e) for e in as_array(d_fh["ledger"])]
    by_obs = {
        (e["question_id"], e["strategy_id"], e["component_id"]): e
        for e in ledger_fh
        if e["question_id"] is not None
    }
    # q-001 both completed => query_started + generation_attempted charged
    for sid in ("full_context", "hybrid"):
        assert by_obs[("q-001", sid, "query_started")]["state"] == "known"
        assert by_obs[("q-001", sid, "generation_attempted")]["state"] == "known"
    # q-002/full_context interrupted during 3rd generation call =>
    # query_started + generation_attempted charged, completion missing => unavailable
    assert by_obs[("q-002", "full_context", "query_started")]["event_state"] == "true"
    assert by_obs[("q-002", "full_context", "query_started")]["amount"] == "0.03"
    assert by_obs[("q-002", "full_context", "generation_attempted")]["event_state"] == "true"
    assert by_obs[("q-002", "full_context", "generation_attempted")]["amount"] == "0.1"
    assert by_obs[("q-002", "full_context", "generation_output")]["state"] == "unavailable"
    # q-002/hybrid and all later rows unreached => zero charges (not_applicable)
    assert by_obs[("q-002", "hybrid", "query_started")]["event_state"] == "false"
    assert by_obs[("q-002", "hybrid", "query_started")]["state"] == "not_applicable"
    assert by_obs[("q-002", "hybrid", "generation_attempted")]["state"] == "not_applicable"
    for q_idx in range(3, 13):
        qid = f"q-{q_idx:03d}"
        for sid in ("full_context", "hybrid"):
            assert by_obs[(qid, sid, "query_started")]["event_state"] == "false"
            assert by_obs[(qid, sid, "query_started")]["state"] == "not_applicable"
            assert by_obs[(qid, sid, "generation_attempted")]["state"] == "not_applicable"

    # Positive 2: hybrid + full_context, interrupt on 3rd generation call (q-002/hybrid)
    cfg_hf = hybrid_config({"strategies": {"enabled": ["hybrid", "full_context"]}})
    calls_hf = 0

    def stop_hf_3(req: GenerationRequest) -> GenerationResponse:
        nonlocal calls_hf
        calls_hf += 1
        if calls_hf == 3:
            raise KeyboardInterrupt
        return OfflineProvider(cfg_hf.provider_identity).generate(req)

    res_hf = run_experiment(cfg_hf, provider=RecordingProvider(cfg_hf, stop_hf_3))
    src_hf = tmp_path / "v3_hf_stop3.json"
    src_hf.write_text(canonical(res_hf.to_dict()), encoding="utf-8")
    art_hf = derive_economics(src_hf, dataset=ds, pricing=p_v3, evaluator="eval-v1")
    by_obs_hf = {
        (e["question_id"], e["strategy_id"], e["component_id"]): e
        for e in map(as_object, as_array(art_hf.to_dict()["ledger"]))
        if e["question_id"] is not None
    }
    assert by_obs_hf[("q-002", "hybrid", "query_started")]["event_state"] == "true"
    assert by_obs_hf[("q-002", "hybrid", "generation_attempted")]["event_state"] == "true"
    assert by_obs_hf[("q-002", "full_context", "query_started")]["event_state"] == "false"
    assert by_obs_hf[("q-003", "hybrid", "query_started")]["event_state"] == "false"

    # Positive 3: first interrupt at q-002/full_context BEFORE context build ->
    # q-002/full_context unknown, q-002/hybrid and q-003+ false
    orig_fc_build = FullContext.build_context
    fc_calls = 0

    def stop_build_3(self: FullContext, question: Any) -> Any:
        nonlocal fc_calls
        fc_calls += 1
        if fc_calls == 3:
            raise KeyboardInterrupt
        return orig_fc_build(self, question)

    with monkeypatch.context() as m:
        m.setattr(FullContext, "build_context", stop_build_3)
        res_b3 = run_experiment(cfg_fh)
    src_b3 = tmp_path / "v3_b3.json"
    src_b3.write_text(canonical(res_b3.to_dict()), encoding="utf-8")
    art_b3 = derive_economics(src_b3, dataset=ds, pricing=p_v3, evaluator="eval-v1")
    by_obs_b3 = {
        (e["question_id"], e["strategy_id"], e["component_id"]): e
        for e in map(as_object, as_array(art_b3.to_dict()["ledger"]))
        if e["question_id"] is not None
    }
    assert by_obs_b3[("q-002", "full_context", "query_started")]["event_state"] == "unknown"
    assert by_obs_b3[("q-002", "hybrid", "query_started")]["event_state"] == "false"
    assert by_obs_b3[("q-003", "full_context", "query_started")]["event_state"] == "false"

    # Positive 4: result/2 runs real runner question-major and NEVER infers post-stop "false"
    # from interrupt position (unstarted interrupted rows remain "unknown" unlike result/3).
    cfg_v2_df = dense_config({"strategies": {"enabled": ["dense_rag", "full_context"]}})
    df_calls = 0

    def stop_df_4(req: GenerationRequest) -> GenerationResponse:
        nonlocal df_calls
        df_calls += 1
        # Call 1: q-001/dr, Call 2: q-001/fc, Call 3: q-002/dr, Call 4: q-002/fc interrupts
        if df_calls == 4:
            raise KeyboardInterrupt
        return OfflineProvider(cfg_v2_df.provider_identity).generate(req)

    res_v2_df = run_experiment(cfg_v2_df, provider=RecordingProvider(cfg_v2_df, stop_df_4))
    src_v2_df = tmp_path / "v2_df_stop4.json"
    src_v2_df.write_text(canonical(res_v2_df.to_dict()), encoding="utf-8")
    load_result(src_v2_df)
    art_v2_df = derive_economics(src_v2_df, dataset=ds, pricing=p_v3, evaluator="eval-v1")
    by_obs_v2 = {
        (e["question_id"], e["strategy_id"], e["component_id"]): e
        for e in map(as_object, as_array(art_v2_df.to_dict()["ledger"]))
        if e["question_id"] is not None
    }
    assert by_obs_v2[("q-002", "dense_rag", "query_started")]["event_state"] == "true"
    assert by_obs_v2[("q-002", "full_context", "query_started")]["event_state"] == "true"
    assert by_obs_v2[("q-003", "dense_rag", "query_started")]["event_state"] == "unknown"
    assert by_obs_v2[("q-003", "full_context", "query_started")]["event_state"] == "unknown"

    # Negative: rehashed impossible v3 ordering (strategy-major observations) & post-stop work
    bad_v3_order = as_object(loads(src_fh.read_text(encoding="utf-8")))
    obs_list = [as_object(r) for r in as_array(bad_v3_order["observations"])]
    eval_list = [as_object(e) for e in as_array(bad_v3_order["evaluation"])]
    s_idx = {"full_context": 0, "hybrid": 1}
    obs_list.sort(key=lambda r: (s_idx[str(r["strategy_id"])], str(r["question_id"])))
    eval_list.sort(key=lambda r: (s_idx[str(r["strategy_id"])], str(r["question_id"])))
    bad_v3_order["observations"] = list[Json](obs_list)
    bad_v3_order["evaluation"] = list[Json](eval_list)
    bad_v3_order["deterministic_content_sha256"] = deterministic_fingerprint(bad_v3_order)
    bad_v3_order_p = tmp_path / "bad_v3_order.json"
    bad_v3_order_p.write_text(canonical(bad_v3_order), encoding="utf-8")
    with pytest.raises(EconomicsError):
        derive_economics(bad_v3_order_p, dataset=ds, pricing=p_v3, evaluator="eval-v1")

    # Negative: rehashed v3 post-interrupt row claiming request_attempted=True (contradicts v3 stop)
    bad_v3_post = as_object(loads(src_fh.read_text(encoding="utf-8")))
    q3_fc = as_object(as_array(bad_v3_post["observations"])[4])
    assert q3_fc["question_id"] == "q-003"
    q3_fc["request_attempted"] = True
    q3_fc["budget_check"] = dict(
        as_object(as_object(as_array(bad_v3_post["observations"])[0])["budget_check"])
    )
    q3_fc["timings"] = {
        "end_to_end_ms": {"origin": "measured", "value": 1.0},
        "retrieval_ms": {"origin": "not_applicable", "reason": "Full Context"},
        "generation_ms": {"origin": "unavailable", "reason": "interrupted"},
    }
    q3_fc["tokens"] = {
        "context": {"origin": "unavailable", "reason": "context not built"},
        "prompt": {
            "value": 100,
            "origin": "estimated",
            "scope": "attempted_request",
            "method": "utf8-bytes-div4-v1",
        },
        "completion": {"origin": "unavailable", "reason": "no usage"},
    }
    q3_fc["cost"] = cost(as_object(q3_fc["tokens"]), None, True, True)
    bad_v3_post["aggregates"] = aggregate_v3(
        [as_object(r) for r in as_array(bad_v3_post["observations"])],
        [as_object(e) for e in as_array(bad_v3_post["evaluation"])],
        as_object(bad_v3_post["embedding_preparation"]),
        None,
        False,
    )
    bad_v3_post["deterministic_content_sha256"] = deterministic_fingerprint(bad_v3_post)
    bad_v3_post_p = tmp_path / "bad_v3_post.json"
    bad_v3_post_p.write_text(canonical(bad_v3_post), encoding="utf-8")
    with pytest.raises(EconomicsError):
        derive_economics(bad_v3_post_p, dataset=ds, pricing=p_v3, evaluator="eval-v1")


def test_ir005_04_strict_resource_admission_and_provenance(tmp_path: Path) -> None:
    ref_ds = load_builtin_dataset("reference-v1")
    demo_ds = load_dataset(DEMO / "dataset")
    pricing = load_pricing(ROOT / "examples/economics-demo/pricing.json")

    def _write_m1_rehashed(name: str, mutator: Callable[[dict[str, Json]], None]) -> Path:
        d = as_object(loads(M1_RESULT.read_text(encoding="utf-8")))
        mutator(d)
        row0 = as_object(as_array(d["observations"])[0])
        exp_cfg = as_object(as_object(d["experiment"])["effective_config"])
        prices_raw = exp_cfg.get("pricing")
        row0["cost"] = cost(
            as_object(row0["tokens"]),
            as_object(prices_raw) if prices_raw is not None else None,
            row0["request_attempted"] is True,
            True,
        )
        d["aggregates"] = aggregate(
            [as_object(r) for r in as_array(d["observations"])],
            [as_object(e) for e in as_array(d["evaluation"])],
        )
        d["deterministic_content_sha256"] = deterministic_fingerprint(d)
        p = tmp_path / f"{name}.json"
        p.write_text(canonical(d), encoding="utf-8")
        return p

    # Probe A (rehashed M1 contradictory estimated completion 9999 vs answer estimator 9):
    # legacy load_result accepts, economics rejects!
    def mut_probe_a(d: dict[str, Json]) -> None:
        row0 = as_object(as_array(d["observations"])[0])
        assert estimate(str(row0["answer"])) == 9
        as_object(row0["tokens"])["completion"] = {
            "value": 9999,
            "scope": "attempted_request",
            "origin": "estimated",
            "method": "utf8-bytes-div4-v1",
        }

    probe_a = _write_m1_rehashed("probe_a_completion", mut_probe_a)
    load_result(probe_a)
    with pytest.raises(EconomicsError):
        derive_economics(probe_a, dataset=ref_ds, pricing=pricing, evaluator="eval-v1")

    # Probe B (rehashed M1 context 10**18 out of bounds):
    # legacy load_result accepts, economics rejects!
    def mut_probe_b(d: dict[str, Json]) -> None:
        row0 = as_object(as_array(d["observations"])[0])
        as_object(as_object(row0["tokens"])["context"])["value"] = 10**18

    probe_b = _write_m1_rehashed("probe_b_context", mut_probe_b)
    load_result(probe_b)
    with pytest.raises(EconomicsError):
        derive_economics(probe_b, dataset=ref_ds, pricing=pricing, evaluator="eval-v1")

    # Additional M1 rehashed contradictions (legacy accepts, economics rejects)
    def _reject_m1(name: str, mutator: Callable[[dict[str, Json]], None]) -> None:
        p = _write_m1_rehashed(name, mutator)
        load_result(p)
        with pytest.raises(EconomicsError):
            derive_economics(p, dataset=ref_ds, pricing=pricing, evaluator="eval-v1")

    # Wrong estimated context vs verified reconstructed framing
    def _set_tok(d: dict[str, Json], slot: str, payload: dict[str, Json], idx: int = 0) -> None:
        toks = as_object(as_object(as_array(d["observations"])[idx])["tokens"])
        toks[slot] = payload

    _reject_m1(
        "m1_bad_ctx_est",
        lambda d: as_object(
            as_object(as_object(as_array(d["observations"])[0])["tokens"])["context"]
        ).__setitem__("value", 12345),
    )
    _reject_m1(
        "m1_ctx_extra_key",
        lambda d: as_object(
            as_object(as_object(as_array(d["observations"])[0])["tokens"])["context"]
        ).__setitem__("extra", "bad"),
    )
    _reject_m1(
        "m1_ctx_provider",
        lambda d: _set_tok(
            d,
            "context",
            {
                "value": 1319,
                "origin": "provider_reported",
                "scope": "context_size",
                "source": "offline_fixture",
            },
        ),
    )
    _reject_m1(
        "m1_ctx_missing",
        lambda d: _set_tok(d, "context", {"origin": "unavailable", "reason": "dropped"}),
    )
    _reject_m1(
        "m1_prompt_est_mismatch",
        lambda d: _set_tok(
            d,
            "prompt",
            {
                "value": 777,
                "origin": "estimated",
                "scope": "attempted_request",
                "method": "utf8-bytes-div4-v1",
            },
        ),
    )
    _reject_m1(
        "m1_prompt_missing",
        lambda d: _set_tok(d, "prompt", {"origin": "unavailable", "reason": "omitted"}),
    )
    _reject_m1(
        "m1_comp_extra_key",
        lambda d: as_object(
            as_object(as_object(as_array(d["observations"])[0])["tokens"])["completion"]
        ).__setitem__("note", "bad"),
    )
    _reject_m1(
        "m1_comp_missing_with_answer",
        lambda d: _set_tok(d, "completion", {"origin": "unavailable", "reason": "none"}),
    )
    _reject_m1(
        "m1_prep_extra_key",
        lambda d: as_object(d["strategy_preparation_ms"]).__setitem__(
            "extra_strategy", {"origin": "measured", "value": 1.0}
        ),
    )
    _reject_m1(
        "m1_prep_neg",
        lambda d: as_object(as_object(d["strategy_preparation_ms"])["lexical_rag"]).__setitem__(
            "value", -0.5
        ),
    )
    _reject_m1(
        "m1_prep_bad_missing",
        lambda d: as_object(d["strategy_preparation_ms"]).__setitem__(
            "lexical_rag", {"origin": "unavailable", "reason": ""}
        ),
    )

    # Positive provider-reported quantity NOT compared to estimator
    def mut_pos_prov(d: dict[str, Json]) -> None:
        _set_tok(
            d,
            "completion",
            {
                "value": 4242,
                "origin": "provider_reported",
                "scope": "attempted_request",
                "source": "offline_fixture",
            },
        )

    pos_prov = _write_m1_rehashed("m1_pos_provider_reported", mut_pos_prov)
    art_pos_prov = derive_economics(pos_prov, dataset=ref_ds, pricing=pricing, evaluator="eval-v1")
    comp_entry = next(
        as_object(e)
        for e in as_array(art_pos_prov.to_dict()["ledger"])
        if as_object(e)["question_id"] == "q-001"
        and as_object(e)["strategy_id"] == "full_context"
        and as_object(e)["category"] == "generation_output"
    )
    assert comp_entry["quantity"] == 4242
    assert comp_entry["quantity_origin"] == "provider_reported"

    # Rehashed v2 failures & embedding bounds (10**18 in aggregate and by_origin, skipped ctx)
    base_dense = run_experiment(dense_config()).to_dict()

    def _write_v2_rehashed(
        base: dict[str, Json],
        name: str,
        mutator: Callable[[dict[str, Json]], None],
        *,
        recompute_agg: bool = True,
    ) -> Path:
        d = as_object(loads(canonical(base)))
        mutator(d)
        exp = as_object(d["experiment"])
        cfg = as_object(exp["effective_config"])
        exp["config_fingerprint"] = fingerprint(cfg)
        id_payload: dict[str, Json] = {
            "dataset_fingerprint": as_object(d["dataset"])["fingerprint"],
            "config_fingerprint": exp["config_fingerprint"],
            "contextra_version": as_object(d["run"])["contextra_version"],
            "methods": as_object(exp["methods"]),
            "provider": d["provider"],
        }
        if "embedding" in d and as_object(d["embedding"]).get("kind") is not None:
            id_payload["embedding"] = d["embedding"]
        exp["experiment_fingerprint"] = fingerprint(id_payload)
        if recompute_agg:
            raw_ep = cfg.get("embedding_pricing")
            d["aggregates"] = aggregate_v2(
                [as_object(r) for r in as_array(d["observations"])],
                [as_object(e) for e in as_array(d["evaluation"])],
                as_object(d["embedding_preparation"]),
                as_object(raw_ep) if raw_ep is not None else None,
                as_object(d["embedding"]).get("fixture") is True,
            )
        d["deterministic_content_sha256"] = deterministic_fingerprint(d)
        p = tmp_path / f"{name}.json"
        p.write_text(canonical(d), encoding="utf-8")
        return p

    # Corpus embedding tokens 10**18 rejected by economics even when legacy load_result accepts
    def mut_corp_1e18(d: dict[str, Json]) -> None:
        tok = as_object(as_object(d["embedding_preparation"])["tokens"])
        tok["value"] = 10**18
        as_object(tok["by_origin"])["estimated"] = 10**18

    corp_1e18 = _write_v2_rehashed(base_dense, "corp_1e18", mut_corp_1e18)
    load_result(corp_1e18)
    with pytest.raises(EconomicsError):
        derive_economics(corp_1e18, dataset=ref_ds, pricing=pricing, evaluator="eval-v1")

    # Query embedding tokens 10**18 rejected by economics even when legacy load_result accepts
    def mut_qemb_1e18(d: dict[str, Json]) -> None:
        dense_row = next(
            r
            for r in map(as_object, as_array(d["observations"]))
            if r["strategy_id"] == "dense_rag"
        )
        tok = as_object(as_object(dense_row["embedding"])["tokens"])
        tok["value"] = 10**18
        as_object(tok["by_origin"])["estimated"] = 10**18

    qemb_1e18 = _write_v2_rehashed(base_dense, "qemb_1e18", mut_qemb_1e18)
    load_result(qemb_1e18)
    with pytest.raises(EconomicsError):
        derive_economics(qemb_1e18, dataset=ref_ds, pricing=pricing, evaluator="eval-v1")

    # Provider.model > 4096 chars rejected
    def mut_long_model(d: dict[str, Json]) -> None:
        prov_cfg = as_object(as_object(as_object(d["experiment"])["effective_config"])["provider"])
        prov_cfg.pop("offline", None)
        prov_cfg["kind"] = "openai_compatible"
        long_m = "m" * 4097
        settings: dict[str, Json] = {
            "base_url": "https://api.example.invalid/v1",
            "model": long_m,
            "api_key_env": None,
            "timeout_seconds": 30.0,
            "authorize_external_requests": True,
            "authorize_loopback_http": False,
        }
        prov_cfg["openai_compatible"] = settings
        d["provider"] = {
            "kind": "openai_compatible",
            "name": "openai_compatible",
            "model": long_m,
            "label": "real_endpoint",
            "settings": settings,
        }
        for row in map(as_object, as_array(d["observations"])):
            toks = as_object(row["tokens"])
            for k in ("prompt", "completion"):
                rec = as_object(toks[k])
                if rec.get("origin") == "provider_reported":
                    rec["source"] = "endpoint"
            raw_p = as_object(as_object(d["experiment"])["effective_config"]).get("pricing")
            row["cost"] = cost(
                toks,
                as_object(raw_p) if raw_p is not None else None,
                row["request_attempted"] is True,
                False,
            )

    long_model_p = _write_v2_rehashed(
        run_experiment(load_config(DEMO / "config.toml")).to_dict(), "long_model", mut_long_model
    )
    with pytest.raises(EconomicsError):
        derive_economics(long_model_p, dataset=demo_ds, pricing=pricing, evaluator="eval-v1")

    # v3 strict rule: context tokens 10**18 rejected even when legacy accepts
    v3_base = run_experiment(hybrid_config({"strategies": {"enabled": ["hybrid"]}})).to_dict()
    v3_ctx_big = as_object(loads(canonical(v3_base)))
    v3_r0 = as_object(as_array(v3_ctx_big["observations"])[0])
    as_object(as_object(v3_r0["tokens"])["context"])["value"] = 10**18
    v3_r0["cost"] = cost(as_object(v3_r0["tokens"]), None, True, True)
    v3_ctx_big["aggregates"] = aggregate_v3(
        [as_object(r) for r in as_array(v3_ctx_big["observations"])],
        [as_object(e) for e in as_array(v3_ctx_big["evaluation"])],
        as_object(v3_ctx_big["embedding_preparation"]),
        None,
        False,
    )
    v3_ctx_big["deterministic_content_sha256"] = deterministic_fingerprint(v3_ctx_big)
    v3_ctx_p = tmp_path / "v3_ctx_big.json"
    v3_ctx_p.write_text(canonical(v3_ctx_big), encoding="utf-8")
    load_result(v3_ctx_p)
    with pytest.raises(EconomicsError):
        derive_economics(v3_ctx_p, dataset=ref_ds, pricing=pricing, evaluator="eval-v1")

    # Numeric context on skipped row rejected
    def stop_auth_fail(req: GenerationRequest) -> GenerationResponse:
        raise ProviderError("authentication")

    cfg_skip = test_helpers.config({"strategies": {"enabled": ["full_context"]}})
    skip_base = run_experiment(
        cfg_skip, provider=RecordingProvider(cfg_skip, stop_auth_fail)
    ).to_dict()
    skip_bad = _write_v2_rehashed(
        skip_base,
        "skip_with_ctx",
        lambda d: _set_tok(
            d,
            "context",
            {
                "value": 10,
                "origin": "estimated",
                "scope": "context_size",
                "method": "utf8-bytes-div4-v1",
            },
            idx=1,
        ),
    )
    with pytest.raises(EconomicsError):
        derive_economics(skip_bad, dataset=ref_ds, pricing=pricing, evaluator="eval-v1")


def test_ir005_05_persisted_preparation_and_query_truth_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = load_builtin_dataset("reference-v1")
    p_prep = _make_pricing(
        tmp_path,
        "prep_regress.json",
        excluded_cats=[
            "corpus_embeddings",
            "query_embeddings",
            "generation_input",
            "generation_output",
            "declared_infrastructure",
        ],
        charges=[
            {
                "charge_id": "prep",
                "category": "fixed_preparation",
                "trigger": "preparation_started",
                "unit": "per_preparation",
                "state": "known",
                "amount": "0.50",
            }
        ],
    )

    # 1. Probe 2: result/2 Full Context + Lexical, interrupt on first generation call ->
    # Global query-loop entry proves Lexical preparation ran -> charges 0.50 once!
    cfg_fl = test_helpers.config({"strategies": {"enabled": ["full_context", "lexical_rag"]}})
    res_fl = run_experiment(
        cfg_fl,
        provider=RecordingProvider(cfg_fl, lambda req: (_ for _ in ()).throw(KeyboardInterrupt())),
    )
    src_fl = tmp_path / "fl_stop1.json"
    src_fl.write_text(canonical(res_fl.to_dict()), encoding="utf-8")
    art_fl = derive_economics(src_fl, dataset=ds, pricing=p_prep, evaluator="eval-v1")
    preps_fl = {
        e["strategy_id"]: e
        for e in map(as_object, as_array(art_fl.to_dict()["ledger"]))
        if e["category"] == "fixed_preparation"
    }
    assert preps_fl["full_context"]["event_state"] == "false"
    assert preps_fl["full_context"]["state"] == "not_applicable"
    assert preps_fl["lexical_rag"]["event_state"] == "true"
    assert preps_fl["lexical_rag"]["state"] == "known"
    assert preps_fl["lexical_rag"]["amount"] == "0.5"

    # 2. Ambiguous ["lexical_rag", "dense_rag"]: LexicalRAG.prepare interrupts ->
    # dense_rag skipped; timing/skipped position do not resolve Lexical vs Dense -> BOTH unknown!
    cfg_ld = dense_config({"strategies": {"enabled": ["lexical_rag", "dense_rag"]}})
    with monkeypatch.context() as m:
        m.setattr(LexicalRAG, "prepare", lambda self, c: (_ for _ in ()).throw(KeyboardInterrupt()))
        res_ld_lex = run_experiment(cfg_ld)
    src_ld_lex = tmp_path / "ld_lex_stop.json"
    src_ld_lex.write_text(canonical(res_ld_lex.to_dict()), encoding="utf-8")
    art_ld_lex = derive_economics(src_ld_lex, dataset=ds, pricing=p_prep, evaluator="eval-v1")
    preps_ld_lex = {
        e["strategy_id"]: e
        for e in map(as_object, as_array(art_ld_lex.to_dict()["ledger"]))
        if e["category"] == "fixed_preparation"
    }
    assert preps_ld_lex["lexical_rag"]["event_state"] == "unknown"
    assert preps_ld_lex["dense_rag"]["event_state"] == "unknown"

    # 3. Ambiguous ["lexical_rag", "dense_rag"]: DenseRAG.prepare clock skip before seg ->
    # dense status == skipped, dense timing == measured; timing MUST NOT prove Lexical entered!
    emb_prov = OfflineEmbeddingProvider(cfg_ld.embedding_identity)
    dc_calls = 0

    def dense_clock_skip() -> int:
        nonlocal dc_calls
        dc_calls += 1
        if dc_calls == 1:
            return 10
        raise KeyboardInterrupt

    res_ld_dskip = run_experiment(
        cfg_ld,
        strategies=[LexicalRAG(3), DenseRAG(emb_prov, clock=dense_clock_skip)],
    )
    src_ld_dskip = tmp_path / "ld_dense_skip.json"
    src_ld_dskip.write_text(canonical(res_ld_dskip.to_dict()), encoding="utf-8")
    art_ld_dskip = derive_economics(src_ld_dskip, dataset=ds, pricing=p_prep, evaluator="eval-v1")
    preps_ld_dskip = {
        e["strategy_id"]: e
        for e in map(as_object, as_array(art_ld_dskip.to_dict()["ledger"]))
        if e["category"] == "fixed_preparation"
    }
    assert preps_ld_dskip["lexical_rag"]["event_state"] == "unknown"
    assert preps_ld_dskip["dense_rag"]["event_state"] == "unknown"

    # 4. Dense interrupted AFTER segmentation, no attempt -> unknown prep, not_applicable corpus
    cfg_fd = dense_config({"strategies": {"enabled": ["full_context", "dense_rag"]}})
    emb_fd = OfflineEmbeddingProvider(cfg_fd.embedding_identity)
    fd_calls = 0

    def dense_clock_after_seg() -> int:
        nonlocal fd_calls
        fd_calls += 1
        # call 1: seg start; call 2: seg end; call 3: corpus_embedding start -> KI
        if fd_calls <= 2:
            return fd_calls * 10
        raise KeyboardInterrupt

    res_fd_int = run_experiment(
        cfg_fd,
        strategies=[FullContext(), DenseRAG(emb_fd, clock=dense_clock_after_seg)],
    )
    assert as_object(res_fd_int.to_dict()["embedding_preparation"])["status"] == "interrupted"
    assert as_object(res_fd_int.to_dict()["embedding_preparation"])["attempted"] is False
    src_fd_int = tmp_path / "fd_dense_int.json"
    src_fd_int.write_text(canonical(res_fd_int.to_dict()), encoding="utf-8")
    art_fd_int = derive_economics(src_fd_int, dataset=ds, pricing=p_prep, evaluator="eval-v1")
    ledger_fd_int = [as_object(e) for e in as_array(art_fd_int.to_dict()["ledger"])]
    d_prep = next(
        e
        for e in ledger_fd_int
        if e["strategy_id"] == "dense_rag" and e["category"] == "fixed_preparation"
    )
    d_corp = next(
        e
        for e in ledger_fd_int
        if e["strategy_id"] == "dense_rag" and e["category"] == "corpus_embeddings"
    )
    assert d_prep["event_state"] == "unknown"
    assert d_prep["state"] == "unavailable"
    assert d_corp["event_state"] == "false"
    assert d_corp["quantity_state"] == "not_applicable"
    assert d_corp["state"] == "unmodeled"
    p_corp = _make_pricing(
        tmp_path,
        "prep_with_corp.json",
        excluded_cats=["query_embeddings", "declared_infrastructure"],
        rates={"corpus_embeddings": "1", "generation_input": "2", "generation_output": "6"},
        charges=[
            {
                "charge_id": "prep",
                "category": "fixed_preparation",
                "trigger": "preparation_started",
                "unit": "per_preparation",
                "state": "known",
                "amount": "0.50",
            }
        ],
    )
    art_fd_corp = derive_economics(src_fd_int, dataset=ds, pricing=p_corp, evaluator="eval-v1")
    d_corp2 = next(
        as_object(e)
        for e in as_array(art_fd_corp.to_dict()["ledger"])
        if as_object(e)["strategy_id"] == "dense_rag"
        and as_object(e)["category"] == "corpus_embeddings"
    )
    assert d_corp2["event_state"] == "false"
    assert d_corp2["quantity_state"] == "not_applicable"
    assert d_corp2["state"] == "not_applicable"

    # 5. ["full_context", "lexical_rag"] interrupted in LexicalRAG.prepare ->
    # query_started MUST be unknown (not false from timing)
    p_qs = _make_pricing(
        tmp_path,
        "qs_regress.json",
        excluded_cats=[
            "corpus_embeddings",
            "fixed_preparation",
            "query_embeddings",
            "generation_input",
            "generation_output",
        ],
        excluded_trigs=["generation_attempted", "configured_strategy_workload"],
        charges=[
            {
                "charge_id": "qs",
                "category": "declared_infrastructure",
                "trigger": "query_started",
                "unit": "per_query_start",
                "state": "known",
                "amount": "0.10",
            }
        ],
    )
    with monkeypatch.context() as m:
        m.setattr(LexicalRAG, "prepare", lambda self, c: (_ for _ in ()).throw(KeyboardInterrupt()))
        res_fl_prep = run_experiment(cfg_fl)
    src_fl_prep = tmp_path / "fl_prep_stop.json"
    src_fl_prep.write_text(canonical(res_fl_prep.to_dict()), encoding="utf-8")
    art_fl_prep = derive_economics(src_fl_prep, dataset=ds, pricing=p_qs, evaluator="eval-v1")
    qs_fl_prep = [
        e["event_state"]
        for e in map(as_object, as_array(art_fl_prep.to_dict()["ledger"]))
        if e["trigger"] == "query_started"
    ]
    assert set(qs_fl_prep) == {"unknown"}

    # 6. Contradiction #3: dense status == "skipped" with segmentation_ms measured -> reject
    bad_seg = as_object(loads(src_ld_dskip.read_text(encoding="utf-8")))
    as_object(bad_seg["embedding_preparation_timings"])["segmentation_ms"] = {
        "origin": "measured",
        "value": 1.23,
    }
    bad_seg["deterministic_content_sha256"] = deterministic_fingerprint(bad_seg)
    bad_seg_p = tmp_path / "bad_dense_skip_seg.json"
    bad_seg_p.write_text(canonical(bad_seg), encoding="utf-8")
    with pytest.raises(EconomicsError):
        derive_economics(bad_seg_p, dataset=ds, pricing=p_prep, evaluator="eval-v1")

    # 7. Contradiction #6: hybrid routing.state == "not_reached" with end_to_end_ms measured
    cfg_h_pre = hybrid_config({"strategies": {"enabled": ["hybrid"]}})
    h_clk = 0

    def pre_routing_clock() -> int:
        nonlocal h_clk
        h_clk += 1
        # Prep calls: 1, 2; obs start: 3; routing_start: 4 -> KeyboardInterrupt
        if h_clk == 4:
            raise KeyboardInterrupt
        return h_clk * 10

    res_h_pre = run_experiment(cfg_h_pre, clock=pre_routing_clock)
    h_r0 = as_object(as_array(res_h_pre.to_dict()["observations"])[0])
    assert as_object(h_r0["routing"])["state"] == "not_reached"
    assert "value" in as_object(as_object(h_r0["timings"])["end_to_end_ms"])
    src_h_pre = tmp_path / "h_pre_routing.json"
    src_h_pre.write_text(canonical(res_h_pre.to_dict()), encoding="utf-8")
    art_h_pre = derive_economics(src_h_pre, dataset=ds, pricing=p_qs, evaluator="eval-v1")
    h_qs0 = next(
        e
        for e in map(as_object, as_array(art_h_pre.to_dict()["ledger"]))
        if e["question_id"] == "q-001" and e["trigger"] == "query_started"
    )
    assert h_qs0["event_state"] == "false"
    assert h_qs0["state"] == "not_applicable"


def test_ir005_04a_malformed_timings_rejected_as_economics_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from contextra.cli import main

    ds = load_builtin_dataset("reference-v1")
    pricing = load_pricing(ROOT / "examples/economics-demo/pricing.json")

    # 1. Exact IR-005-04a probe: fatal ProviderError("authentication") on result/2 ->
    # extra="malformed" on skipped row remains readable by legacy load_result, but
    # derive_economics and CLI reject with controlled EconomicsError / exit 2 & zero outputs.
    cfg = test_helpers.config()
    call_count = 0

    def fail_first_auth(req: GenerationRequest) -> GenerationResponse:
        nonlocal call_count
        call_count += 1
        raise ProviderError("authentication", diagnostic="secret-auth-detail")

    res_auth = run_experiment(cfg, provider=RecordingProvider(cfg, fail_first_auth))
    good_raw = res_auth.to_dict()
    assert any(as_object(r)["status"] == "skipped" for r in as_array(good_raw["observations"]))
    src_good = tmp_path / "auth_good.json"
    src_good.write_text(canonical(good_raw), encoding="utf-8")
    assert derive_economics(src_good, dataset=ds, pricing=pricing, evaluator="eval-v1")

    bad_extra = as_object(loads(src_good.read_text(encoding="utf-8")))
    skipped_row = next(
        as_object(r)
        for r in as_array(bad_extra["observations"])
        if as_object(r)["status"] == "skipped"
    )
    as_object(skipped_row["timings"])["extra"] = "malformed"
    bad_extra["deterministic_content_sha256"] = deterministic_fingerprint(bad_extra)
    src_bad_extra = tmp_path / "auth_bad_extra_timings.json"
    src_bad_extra.write_text(canonical(bad_extra), encoding="utf-8")
    assert load_result(src_bad_extra) is not None
    with pytest.raises(EconomicsError, match="^source: invalid observation timings$"):
        derive_economics(src_bad_extra, dataset=ds, pricing=pricing, evaluator="eval-v1")

    capsys.readouterr()
    cli_out = tmp_path / "cli_bad_timings_out"
    assert (
        main(
            [
                "economics",
                str(src_bad_extra),
                "--pricing",
                str(ROOT / "examples/economics-demo/pricing.json"),
                "--builtin",
                "reference-v1",
                "--evaluator",
                "eval-v1",
                "--output-dir",
                str(cli_out),
            ]
        )
        == 2
    )
    assert "source: invalid observation timings" in capsys.readouterr().err
    assert not cli_out.exists()

    # 2. Dict-shaped unexpected key (e.g., query_embedding_ms on full_context or extra={...})
    # still passes legacy load_result on result/1 & result/2, but economics rejects cleanly.
    bad_m1 = as_object(loads(M1_RESULT.read_text(encoding="utf-8")))
    m1_row0 = as_object(as_array(bad_m1["observations"])[0])
    assert m1_row0["strategy_id"] == "full_context"
    as_object(m1_row0["timings"])["query_embedding_ms"] = {
        "origin": "unavailable",
        "reason": "injected",
    }
    bad_m1["deterministic_content_sha256"] = deterministic_fingerprint(bad_m1)
    src_bad_m1 = tmp_path / "m1_extra_key.json"
    src_bad_m1.write_text(canonical(bad_m1), encoding="utf-8")
    assert load_result(src_bad_m1) is not None
    with pytest.raises(EconomicsError, match="^source: invalid observation timings$"):
        derive_economics(src_bad_m1, dataset=ds, pricing=pricing, evaluator="eval-v1")

    # 3. Genuine Dense result/2: valid passes (including query_embedding_ms & similarity_search_ms),
    # extra timing key passes load_result yet rejects cleanly in derive_economics.
    dense_cfg = test_helpers.dense_config()
    src_dense_ok = tmp_path / "dense_ok.json"
    src_dense_ok.write_text(
        canonical(run_experiment(dense_cfg, provider=RecordingProvider(dense_cfg)).to_dict()),
        encoding="utf-8",
    )
    assert derive_economics(src_dense_ok, dataset=ds, pricing=pricing, evaluator="eval-v1")
    bad_dense = as_object(loads(src_dense_ok.read_text(encoding="utf-8")))
    dense_row = next(
        as_object(r)
        for r in as_array(bad_dense["observations"])
        if as_object(r)["strategy_id"] == "dense_rag"
    )
    as_object(dense_row["timings"])["extra"] = {"origin": "unavailable", "reason": "noise"}
    bad_dense["deterministic_content_sha256"] = deterministic_fingerprint(bad_dense)
    src_bad_dense = tmp_path / "dense_extra_key.json"
    src_bad_dense.write_text(canonical(bad_dense), encoding="utf-8")
    assert load_result(src_bad_dense) is not None
    with pytest.raises(EconomicsError, match="^source: invalid observation timings$"):
        derive_economics(src_bad_dense, dataset=ds, pricing=pricing, evaluator="eval-v1")

    # 4. Result/3 Hybrid extra key rejected while valid result/1, result/2 (Dense), result/3 pass
    hyb_cfg = hybrid_config()
    src_hyb = tmp_path / "hyb_valid.json"
    src_hyb.write_text(
        canonical(run_experiment(hyb_cfg, provider=RecordingProvider(hyb_cfg)).to_dict()),
        encoding="utf-8",
    )
    assert derive_economics(src_hyb, dataset=ds, pricing=pricing, evaluator="eval-v1")
    bad_hyb = as_object(loads(src_hyb.read_text(encoding="utf-8")))
    as_object(as_object(as_array(bad_hyb["observations"])[0])["timings"])["extra"] = {
        "origin": "unavailable",
        "reason": "injected",
    }
    bad_hyb["deterministic_content_sha256"] = deterministic_fingerprint(bad_hyb)
    src_bad_hyb = tmp_path / "hyb_extra_key.json"
    src_bad_hyb.write_text(canonical(bad_hyb), encoding="utf-8")
    with pytest.raises(EconomicsError, match="^source: invalid observation timings$"):
        derive_economics(src_bad_hyb, dataset=ds, pricing=pricing, evaluator="eval-v1")

    # 5. Malformed timing values on known keys reject cleanly with EconomicsError; valid M1 passes
    assert derive_economics(M1_RESULT, dataset=ds, pricing=pricing, evaluator="eval-v1")
    bad_entries: list[Json] = [
        "bad-entry",
        {"origin": "measured", "value": -1},
        {"origin": "weird", "reason": "x"},
        {"origin": "unavailable", "reason": ""},
    ]
    for idx, bad_entry in enumerate(bad_entries):
        bad_val = as_object(loads(src_good.read_text(encoding="utf-8")))
        bad_row = next(
            as_object(r)
            for r in as_array(bad_val["observations"])
            if as_object(r)["status"] == "skipped"
        )
        as_object(bad_row["timings"])["end_to_end_ms"] = bad_entry
        bad_val["deterministic_content_sha256"] = deterministic_fingerprint(bad_val)
        p_val = tmp_path / f"bad_timing_entry_{idx}.json"
        p_val.write_text(canonical(bad_val), encoding="utf-8")
        with pytest.raises(EconomicsError):
            derive_economics(p_val, dataset=ds, pricing=pricing, evaluator="eval-v1")


def test_ir005_08b_persisted_ev014_ev021_ev028_independent_probes(tmp_path: Path) -> None:
    quote = "The blue locker is RT-7."

    # 1. Exact persisted EV-014: 20k-token batch 1 completed; batch 2 fails with attempted=False ->
    # complete_total == "0.502" and all query rows have query_started == "false".
    ds14 = _custom_v2_dataset(
        tmp_path,
        "ir005_08b_ev14",
        [_pad_doc_tokens(quote, 20_000) + "\n\n" + _pad_doc_tokens("Second.", 20_000)],
        [_pad_query_tokens("Locker? ", 1_000)],
        quote,
    )
    cfg14 = dense_config(
        {
            "dataset": {"path": str(tmp_path / "ir005_08b_ev14")},
            "strategies": {"enabled": ["dense_rag"]},
            "embedding": {
                "kind": "ollama",
                "authorize_injected_provider": True,
                "batch_size": 1,
                "max_input_bytes": 1_048_576,
                "ollama": {
                    "model": "nomic-embed-text",
                    "base_url": "https://127.0.0.1:11434",
                    "authorize_external_requests": True,
                },
            },
            "budget": {"context_window_tokens": 200_000},
            "generation": {"max_output_tokens": 10_000},
        }
    )
    calls14 = 0

    def embed14(req: EmbeddingRequest) -> EmbeddingResponse:
        nonlocal calls14
        calls14 += 1
        if calls14 == 2:
            raise EmbeddingError("timeout", attempted=False)
        return EmbeddingResponse(
            vectors=((1.0, 0.0, 0.0, 0.0),),
            resolved_identity=ResolvedIdentity(model="nomic-embed-text", digest="sha256:abc"),
            tokens=20_000,
        )

    src14 = tmp_path / "ev14_complete.json"
    res14 = run_experiment(cfg14, embedding_provider=RecordingEmbedding(cfg14, embed14)).to_dict()
    assert as_object(res14["embedding_preparation"])["status"] == "failed"
    src14.write_text(canonical(res14), encoding="utf-8")
    p14 = _make_pricing(
        tmp_path,
        "p14_exact.json",
        excluded_trigs=["query_started", "configured_strategy_workload"],
        rates={
            "corpus_embeddings": "0.10",
            "query_embeddings": "0.10",
            "generation_input": "2",
            "generation_output": "6",
        },
        charges=[
            {
                "charge_id": "prep",
                "category": "fixed_preparation",
                "trigger": "preparation_started",
                "unit": "per_preparation",
                "state": "known",
                "amount": "0.50",
            },
            {
                "charge_id": "infra",
                "category": "declared_infrastructure",
                "trigger": "generation_attempted",
                "unit": "per_generation_attempt",
                "state": "known",
                "amount": "0.10",
            },
        ],
    )
    d14 = derive_economics(src14, dataset=ds14, pricing=p14, evaluator="eval-v1").to_dict()
    s14 = as_object(as_array(d14["summaries"])[0])
    assert (
        as_object(s14["cost"])["complete_total"]
        == INDEPENDENT_EV_VECTORS["EV-014"].complete_total
        == "0.502"
    )
    assert as_object(s14["cps"])["state"] == "undefined"
    assert [
        as_object(e)["event_state"]
        for e in as_array(d14["ledger"])
        if as_object(e)["trigger"] == "query_started"
    ] == ["false"]

    # 2. Exact persisted EV-021: 10 completed Hybrid queries (6 Full + 4 Lexical, no interrupt) ->
    # whole "2.1", full_context "1.2" (no CPS), lexical_rag "0.4" (no CPS), unallocated "0.5".
    short_q = "Locker?"
    long_q = "Locker? " + ("detail " * 80)
    ds21 = _custom_v2_dataset(
        tmp_path,
        "ir005_08b_ev21",
        [quote],
        [short_q] * 6 + [long_q] * 4,
        quote,
    )
    cfg21 = hybrid_config(
        {
            "dataset": {"path": str(tmp_path / "ir005_08b_ev21")},
            "strategies": {"enabled": ["hybrid"]},
            "budget": {"context_window_tokens": 2048},
            "hybrid": {"full_context_max_tokens": 120},
            "generation": {"max_output_tokens": 30},
        }
    )

    def gen21(req: GenerationRequest) -> GenerationResponse:
        in_tok = 79_000 if len(req.question_text) < 50 else 29_000
        return GenerationResponse(text=quote, usage=Usage(in_tok, 2_000))

    src21 = tmp_path / "ev21_exact.json"
    src21.write_text(
        canonical(run_experiment(cfg21, provider=RecordingProvider(cfg21, gen21)).to_dict()),
        encoding="utf-8",
    )
    p21 = _make_pricing(
        tmp_path,
        "p21_exact.json",
        excluded_cats=["corpus_embeddings", "query_embeddings"],
        excluded_trigs=["generation_attempted", "configured_strategy_workload"],
        rates={"generation_input": "2", "generation_output": "6"},
        charges=[
            {
                "charge_id": "prep",
                "category": "fixed_preparation",
                "trigger": "preparation_started",
                "unit": "per_preparation",
                "state": "known",
                "amount": "0.50",
            },
            {
                "charge_id": "qs",
                "category": "declared_infrastructure",
                "trigger": "query_started",
                "unit": "per_query_start",
                "state": "known",
                "amount": "0.03",
            },
        ],
    )
    d21 = derive_economics(src21, dataset=ds21, pricing=p21, evaluator="eval-v1").to_dict()
    sums21 = [as_object(s) for s in as_array(d21["summaries"])]
    assert [
        (
            s["effective_route"],
            (as_object(s["cost"]) if "cost" in s else as_object(s["variable_cost"]))[
                "complete_total"
            ],
            "cps" in s,
        )
        for s in sums21
    ] == [
        (None, INDEPENDENT_EV_VECTORS["EV-021"].complete_total, True),
        ("full_context", "1.2", False),
        ("lexical_rag", "0.4", False),
    ]
    rec21 = as_object(sums21[0]["hybrid_reconciliation"])
    assert as_object(rec21["unallocated_strategy"])["complete_total"] == "0.5"
    assert as_object(as_object(rec21["reached_routes"])["full_context"])["complete_total"] == "1.2"
    assert as_object(as_object(rec21["reached_routes"])["lexical_rag"])["complete_total"] == "0.4"
    assert as_object(rec21["unreached_observations"])["state"] == "unavailable"
    assert as_object(rec21["unreached_observations"])["reason"] == "empty_ledger"
    assert as_object(rec21["unreached_observations"])["complete_total"] is None
    assert as_object(sums21[0]["cps"])["value"] == "0.21"

    # 3. Exact persisted EV-028: saved source cost "0.02", 10,000 input tokens repriced at "3"/M ->
    # modeled total "0.03" (not "0.05"), original bytes unchanged, non-additive provenance retained.
    ds28 = _custom_v2_dataset(tmp_path, "ir005_08b_ev28", [quote], ["Locker?"], quote)
    cfg28 = test_helpers.config(
        {
            "dataset": {"path": str(tmp_path / "ir005_08b_ev28")},
            "strategies": {"enabled": ["full_context"]},
            "pricing": {
                "pricing_id": "old",
                "currency": "USD",
                "input_per_million_tokens": 2,
                "output_per_million_tokens": 0,
            },
        }
    )
    res28 = run_experiment(
        cfg28,
        provider=RecordingProvider(cfg28, lambda req: GenerationResponse(quote, Usage(10_000, 1))),
    ).to_dict()
    assert (
        as_object(as_object(as_object(as_array(res28["observations"])[0])["cost"])["total"])[
            "value"
        ]
        == 0.02
    )
    src28 = tmp_path / "ev28_exact.json"
    src28.write_text(canonical(res28), encoding="utf-8")
    before_sha28 = hashlib.sha256(src28.read_bytes()).hexdigest()
    p28 = _make_pricing(
        tmp_path,
        "p28_exact.json",
        excluded_cats=[
            "corpus_embeddings",
            "query_embeddings",
            "fixed_preparation",
            "generation_output",
            "declared_infrastructure",
        ],
        rates={"generation_input": "3"},
    )
    d28 = derive_economics(src28, dataset=ds28, pricing=p28, evaluator="eval-v1").to_dict()
    assert hashlib.sha256(src28.read_bytes()).hexdigest() == before_sha28
    c28 = as_object(as_object(as_array(d28["summaries"])[0])["cost"])
    assert c28["complete_total"] == INDEPENDENT_EV_VECTORS["EV-028"].complete_total == "0.03"
    assert c28["complete_total"] != "0.05"
    assert as_object(as_object(d28["execution_provenance"])["original_pricing_provenance"]) == {
        "any_saved_cost_present": True,
        "embedding_pricing_id": None,
        "generation_pricing_id": "old",
    }

    # 4. Persisted EV-025 true branch (incompatible result/2 row with query_started "0.10" ->
    # "0.1" total, zero generation charges; complements persisted unknown & false checks).
    cfg25 = test_helpers.config(
        {
            "dataset": {"path": str(tmp_path / "ir005_08b_ev28")},
            "strategies": {"enabled": ["full_context"]},
            "budget": {"context_window_tokens": 5},
            "generation": {"max_output_tokens": 2},
        }
    )
    src25 = tmp_path / "ev25_incompat.json"
    src25.write_text(canonical(run_experiment(cfg25).to_dict()), encoding="utf-8")
    p25 = _make_pricing(
        tmp_path,
        "p25_qs.json",
        excluded_cats=[
            "corpus_embeddings",
            "fixed_preparation",
            "query_embeddings",
            "generation_input",
            "generation_output",
        ],
        excluded_trigs=["generation_attempted", "configured_strategy_workload"],
        charges=[
            {
                "charge_id": "qs",
                "category": "declared_infrastructure",
                "trigger": "query_started",
                "unit": "per_query_start",
                "state": "known",
                "amount": "0.10",
            }
        ],
    )
    d25 = derive_economics(src25, dataset=ds28, pricing=p25, evaluator="eval-v1").to_dict()
    assert as_object(as_object(as_array(d25["summaries"])[0])["cost"])["complete_total"] == "0.1"
