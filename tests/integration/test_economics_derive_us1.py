import hashlib
import json
import socket
from pathlib import Path

import pytest

from contextra import load_dataset, run_experiment
from contextra.dataset import Dataset
from contextra.economics import (
    EconomicsArtifact,
    _validate_economics_artifact_shape,
    derive_economics,
)
from contextra.jsonio import as_array, as_object, canonical, loads
from contextra.pricing import PricingModel, load_pricing
from contextra.providers import GenerationRequest, GenerationResponse, ProviderError, Usage
from tests.helpers import RecordingProvider, dense_config
from tests.helpers_economics import INDEPENDENT_EV_VECTORS


def _make_dense_pricing(
    tmp_path: Path,
    name: str,
    *,
    factor: int = 1,
    omit_output_rate: bool = False,
    excluded_categories: list[str] | None = None,
    zero_all: bool = False,
) -> PricingModel:
    excluded = set(excluded_categories or [])
    rates = {
        "corpus_embeddings": "0" if zero_all else ("0.20" if factor == 2 else "0.10"),
        "query_embeddings": "0" if zero_all else ("0.20" if factor == 2 else "0.10"),
        "generation_input": "0" if zero_all else str(2 * factor),
        "generation_output": "0" if zero_all else str(6 * factor),
    }
    token_rates = {
        k: {"unit": "per_million_tokens", "state": "known", "rate": v}
        for k, v in rates.items()
        if k not in excluded and not (omit_output_rate and k == "generation_output")
    }
    charges = []
    if "fixed_preparation" not in excluded:
        charges.append(
            {
                "charge_id": "prep",
                "category": "fixed_preparation",
                "trigger": "preparation_started",
                "unit": "per_preparation",
                "state": "known",
                "amount": "0" if zero_all else ("1.00" if factor == 2 else "0.50"),
            }
        )
    if "declared_infrastructure" not in excluded:
        charges.append(
            {
                "charge_id": "gen_infra",
                "category": "declared_infrastructure",
                "trigger": "generation_attempted",
                "unit": "per_generation_attempt",
                "state": "known",
                "amount": "0" if zero_all else ("0.20" if factor == 2 else "0.10"),
            }
        )
    path = tmp_path / name
    path.write_text(
        json.dumps(
            {
                "schema": "contextra.pricing/1",
                "pricing_id": f"dense-{name}",
                "version": "1",
                "currency": "USD",
                "basis_kind": "uniform_hypothetical",
                "basis_description": "US1 integrated derivation fixture.",
                "excluded_categories": sorted(excluded),
                "excluded_triggers": (
                    []
                    if "declared_infrastructure" in excluded
                    else ["query_started", "configured_strategy_workload"]
                ),
                "token_rates": token_rates,
                "fixed_charges": charges,
            }
        ),
        encoding="utf-8",
    )
    return load_pricing(path)


def _sized_dense_run(
    tmp_path: Path,
    *,
    num_questions: int = 1,
    fail_indices: set[int] | None = None,
    missing_completion_indices: set[int] | None = None,
    wrong_answer_indices: set[int] | None = None,
    output_tokens: int = 2_000,
    input_tokens: int = 10_000,
) -> tuple[Path, Dataset]:
    """Build a valid schema-2 Dense run where offline estimator produces 100k corpus + 1k query."""
    ds_dir = tmp_path / f"ds_{num_questions}"
    ds_dir.mkdir(parents=True, exist_ok=True)
    # "search_document: " (17B) + doc paragraph = 400_000B => 100_000 tokens
    quote = "The blue locker in hallway RT-7 is unlocked."
    pad_len = 400_000 - 17 - len(quote) - 1
    doc_text = f"{quote} {'a' * pad_len}"
    assert (len(("search_document: " + doc_text).encode("utf-8")) + 3) // 4 == 100_000
    # "search_query: " (14B) + q_text = 4_000B => 1_000 tokens per query
    q_prefix = "Which locker is unlocked? "
    q_text = q_prefix + ("b" * (4_000 - 14 - len(q_prefix)))
    assert (len(("search_query: " + q_text).encode("utf-8")) + 3) // 4 == 1_000

    (ds_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "dataset_id": f"econ-us1-{num_questions}",
                "version": "1.0.0",
                "title": "Economics US1 test dataset",
                "description": "Synthetic deterministic fixture.",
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
        canonical({"id": "doc1", "text": doc_text}) + "\n", encoding="utf-8"
    )
    qs = [canonical({"id": f"q{i:02d}", "text": q_text}) for i in range(1, num_questions + 1)]
    anns = [
        canonical(
            {
                "question_id": f"q{i:02d}",
                "answerable": True,
                "category": "single_hop",
                "expected_answers": [quote],
                "evidence": [{"document_id": "doc1", "passage_id": "doc1#1", "quote": quote}],
            }
        )
        for i in range(1, num_questions + 1)
    ]
    (ds_dir / "questions.jsonl").write_text("\n".join(qs) + "\n", encoding="utf-8")
    (ds_dir / "annotations.jsonl").write_text("\n".join(anns) + "\n", encoding="utf-8")
    dataset = load_dataset(ds_dir)

    cfg = dense_config(
        {
            "dataset": {"path": str(ds_dir)},
            "strategies": {"enabled": ["dense_rag"]},
            "embedding": {
                "kind": "offline",
                "authorize_injected_provider": True,
                "batch_size": 2,
                "max_input_bytes": 1_048_576,
            },
            "budget": {"context_window_tokens": 200_000},
            "generation": {"max_output_tokens": 10_000},
        }
    )

    q_counter = 0

    def gen_behavior(req: GenerationRequest) -> GenerationResponse:
        nonlocal q_counter
        q_counter += 1
        idx = q_counter
        if missing_completion_indices and idx in missing_completion_indices:
            raise ProviderError(
                "rate_limit",
                usage=Usage(input_tokens=input_tokens, output_tokens=None),
            )
        if fail_indices and idx in fail_indices:
            raise ProviderError(
                "rate_limit",
                usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
            )
        text = "wrong answer" if (wrong_answer_indices and idx in wrong_answer_indices) else quote
        return GenerationResponse(
            text=text, usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens)
        )

    result = run_experiment(cfg, provider=RecordingProvider(cfg, gen_behavior))
    src = tmp_path / f"res_{num_questions}_{len(fail_indices or set())}.json"
    src.write_text(canonical(result.to_dict()), encoding="utf-8")
    return src, dataset


def test_persisted_us1_vectors_and_exact_wire_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src1, ds1 = _sized_dense_run(tmp_path / "ev1", num_questions=1)
    pricing = _make_dense_pricing(tmp_path, "base.json")
    before_sha = hashlib.sha256(src1.read_bytes()).hexdigest()

    with monkeypatch.context() as m:
        m.setattr(
            socket, "socket", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no network"))
        )
        m.setattr(
            "contextra.runner.resolve_provider",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("no provider")),
        )
        m.setattr(
            "contextra.runner.resolve_embedding",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("no embedder")),
        )
        art1 = derive_economics(src1, dataset=ds1, pricing=pricing, evaluator="eval-v1")
    assert hashlib.sha256(src1.read_bytes()).hexdigest() == before_sha
    with pytest.raises(TypeError):
        EconomicsArtifact()
    d1 = art1.to_dict()
    detached = art1.to_dict()
    as_array(detached["ledger"]).clear()
    assert len(as_array(art1.to_dict()["ledger"])) == 8

    assert d1.keys() == {
        "schema",
        "methods",
        "source",
        "dataset",
        "execution_provenance",
        "pricing",
        "evaluation_binding",
        "ledger",
        "rows",
        "summaries",
        "limitations",
        "content_sha256",
    }
    assert d1["schema"] == "contextra.economics/1"
    methods = as_object(d1["methods"])
    assert methods["economics_method"] == "workload-economics-v1"
    assert methods["evaluation_source"] == "recomputed_original_eval_v1"
    s1 = as_object(as_array(d1["summaries"])[0])
    assert (
        as_object(s1["cost"])["complete_total"]
        == INDEPENDENT_EV_VECTORS["EV-001"].complete_total
        == "0.6421"
    )
    assert as_object(s1["cps"])["value"] == INDEPENDENT_EV_VECTORS["EV-001"].cps_value == "0.6421"

    # EV-002, EV-003, EV-017
    src2_fail, ds2 = _sized_dense_run(tmp_path / "ev2", num_questions=2, fail_indices={2})
    s2f = as_object(
        as_array(
            derive_economics(
                src2_fail, dataset=ds2, pricing=pricing, evaluator="eval-v1"
            ).to_dict()["summaries"]
        )[0]
    )
    assert as_object(s2f["cost"])["complete_total"] == "0.7742"
    assert as_object(s2f["cps"])["value"] == "0.7742"

    src2_ok, ds2_ok = _sized_dense_run(tmp_path / "ev3", num_questions=2)
    s2ok = as_object(
        as_array(
            derive_economics(
                src2_ok, dataset=ds2_ok, pricing=pricing, evaluator="eval-v1"
            ).to_dict()["summaries"]
        )[0]
    )
    assert as_object(s2ok["cost"])["complete_total"] == "0.7742"
    assert as_object(s2ok["cost"])["complete_total"] != "1.2842"
    assert as_object(s2ok["cps"])["value"] == "0.3871"

    # EV-004 (2 completed wrong answers -> 0 successes)
    src_zero_succ, ds_zero_succ = _sized_dense_run(
        tmp_path / "ev4", num_questions=2, wrong_answer_indices={1, 2}
    )
    s_ev4 = as_object(
        as_array(
            derive_economics(
                src_zero_succ, dataset=ds_zero_succ, pricing=pricing, evaluator="eval-v1"
            ).to_dict()["summaries"]
        )[0]
    )
    assert as_object(s_ev4["cost"])["complete_total"] == "0.7742"
    assert as_object(s_ev4["cps"])["state"] == "undefined"
    assert as_object(s_ev4["cps"])["denominator_successes"] == 0

    # EV-019 repricing x 2 -> 1.5484
    p2 = _make_dense_pricing(tmp_path, "double.json", factor=2)
    art_ev19 = derive_economics(src2_ok, dataset=ds2_ok, pricing=p2, evaluator="eval-v1")
    assert (
        as_object(as_object(as_array(art_ev19.to_dict()["summaries"])[0])["cost"])["complete_total"]
        == "1.5484"
    )

    # EV-005 & EV-006
    art_ev5 = derive_economics(
        src1,
        dataset=ds1,
        pricing=_make_dense_pricing(tmp_path, "no_out.json", omit_output_rate=True),
        evaluator="eval-v1",
    )
    c5 = as_object(as_object(as_array(art_ev5.to_dict()["summaries"])[0])["cost"])
    assert c5["known_subtotal"] == "0.6301"
    assert c5["complete_total"] is None

    # EV-006: 2 queries, 1 completed + 1 attempted failure missing completion tokens
    src_ev6, ds_ev6 = _sized_dense_run(
        tmp_path / "ev6", num_questions=2, missing_completion_indices={2}
    )
    art_ev6 = derive_economics(src_ev6, dataset=ds_ev6, pricing=pricing, evaluator="eval-v1")
    c6 = as_object(as_object(as_array(art_ev6.to_dict()["summaries"])[0])["cost"])
    assert c6["known_subtotal"] == INDEPENDENT_EV_VECTORS["EV-006"].known_subtotal == "0.7622"
    assert c6["complete_total"] is None

    # EV-011 & EV-020 & EV-031
    src_ev11, ds_ev11 = _sized_dense_run(tmp_path / "ev11", num_questions=1, fail_indices={1})
    s11 = as_object(
        as_array(
            derive_economics(
                src_ev11, dataset=ds_ev11, pricing=pricing, evaluator="eval-v1"
            ).to_dict()["summaries"]
        )[0]
    )
    assert as_object(s11["cost"])["complete_total"] == "0.6421"
    assert as_object(s11["cps"])["state"] == "undefined"

    art20 = derive_economics(
        src1,
        dataset=ds1,
        pricing=_make_dense_pricing(tmp_path, "zero.json", zero_all=True),
        evaluator="eval-v1",
    )
    d20 = art20.to_dict()
    s20 = as_object(as_array(d20["summaries"])[0])
    assert as_object(s20["cost"])["complete_total"] == "0"
    assert as_object(s20["cps"])["value"] == "0"
    # EV-008: explicit "0" rate with known quantity -> entry state == "known", amount == "0"
    q1_in_zero = next(
        as_object(e)
        for e in as_array(d20["ledger"])
        if as_object(e)["question_id"] == ds1.questions[0].id
        and as_object(e)["category"] == "generation_input"
    )
    assert q1_in_zero["state"] == "known"
    assert q1_in_zero["amount"] == "0"

    # EV-007: all applicable rates & charges omitted -> unavailable known_subtotal & complete_total
    p_ev7 = tmp_path / "ev7_omitted.json"
    p_ev7.write_text(
        json.dumps(
            {
                "schema": "contextra.pricing/1",
                "pricing_id": "ev7-omitted",
                "version": "1",
                "currency": "USD",
                "basis_kind": "uniform_hypothetical",
                "basis_description": "EV-007 omitted rates and charges.",
                "excluded_categories": [],
                "excluded_triggers": ["query_started", "configured_strategy_workload"],
                "token_rates": {},
                "fixed_charges": [],
            }
        ),
        encoding="utf-8",
    )
    c7 = as_object(
        as_object(
            as_array(
                derive_economics(
                    src1, dataset=ds1, pricing=load_pricing(p_ev7), evaluator="eval-v1"
                ).to_dict()["summaries"]
            )[0]
        )["cost"]
    )
    assert c7["state"] == "unavailable"
    assert c7["known_subtotal"] is None
    assert c7["complete_total"] is None
    assert as_array(c7["missing_reasons"])

    # EV-009: explicit "0" rate with missing quantity -> entry unavailable & complete_total None
    art9 = derive_economics(
        src_ev6,
        dataset=ds_ev6,
        pricing=_make_dense_pricing(tmp_path, "zero_ev9.json", zero_all=True),
        evaluator="eval-v1",
    )
    d9 = art9.to_dict()
    q2_out_ev9 = next(
        as_object(e)
        for e in as_array(d9["ledger"])
        if as_object(e)["question_id"] == ds_ev6.questions[1].id
        and as_object(e)["category"] == "generation_output"
    )
    assert q2_out_ev9["state"] == "unavailable"
    assert q2_out_ev9["reason"] == "missing_quantity"
    assert as_object(as_object(as_array(d9["summaries"])[0])["cost"])["complete_total"] is None

    # EV-031 single tiny token at 0.000000000000000001/M
    tiny_p = tmp_path / "tiny.json"
    tiny_p.write_text(
        json.dumps(
            {
                "schema": "contextra.pricing/1",
                "pricing_id": "ev31",
                "version": "1",
                "currency": "USD",
                "basis_kind": "uniform_hypothetical",
                "basis_description": "EV-031 tiny rate.",
                "excluded_categories": [
                    "corpus_embeddings",
                    "fixed_preparation",
                    "query_embeddings",
                    "generation_output",
                    "declared_infrastructure",
                ],
                "excluded_triggers": [],
                "token_rates": {
                    "generation_input": {
                        "unit": "per_million_tokens",
                        "state": "known",
                        "rate": "0.000000000000000001",
                    }
                },
                "fixed_charges": [],
            }
        ),
        encoding="utf-8",
    )
    src31, ds31 = _sized_dense_run(tmp_path / "ev31", num_questions=1, input_tokens=1)
    art31 = derive_economics(src31, dataset=ds31, pricing=load_pricing(tiny_p), evaluator="eval-v1")
    s31 = as_object(as_array(art31.to_dict()["summaries"])[0])
    assert as_object(s31["cost"])["complete_total"] == "0.000000000000000000000001"


def test_ir005_03_exact_wire_contract_methods_dataset_provenance_and_fixture(
    tmp_path: Path,
) -> None:
    root = Path(__file__).parents[2]
    pub_wire = as_object(
        loads((root / "tests/fixtures/economics/wire-example-economics.json").read_text())
    )

    src1, ds1 = _sized_dense_run(tmp_path / "cwire", num_questions=1)
    pricing = _make_dense_pricing(tmp_path, "cwire_p.json")
    art = derive_economics(src1, dataset=ds1, pricing=pricing, evaluator="eval-v1").to_dict()

    expected_top = {
        "schema",
        "methods",
        "source",
        "dataset",
        "execution_provenance",
        "pricing",
        "evaluation_binding",
        "ledger",
        "rows",
        "summaries",
        "limitations",
        "content_sha256",
    }
    for payload in (art, pub_wire):
        assert payload.keys() == expected_top
        assert as_object(payload["methods"]) == {
            "economics_method": "workload-economics-v1",
            "arithmetic": "exact-scaled-decimal-1e-24-cps-34-half-even",
            "ledger_model": "six-category-nonoverlapping-v1",
            "completeness": "conservative-applicability-v1",
            "evaluator": "eval-v1",
            "normalization": "norm-v1",
            "abstention": "sentinel-exact-v1",
            "evaluation_source": "recomputed_original_eval_v1",
        }
        assert set(as_object(payload["dataset"]).keys()) == {"dataset_id", "version", "fingerprint"}
        assert set(as_object(payload["execution_provenance"]).keys()) == {
            "provider",
            "embedding",
            "original_pricing_provenance",
        }

    _validate_economics_artifact_shape(pub_wire, max_entries=1_000_000)
    assert as_object(pub_wire["dataset"])["dataset_id"] == "illustrative-only"
    assert as_object(pub_wire["pricing"])["pricing_id"] == "wire-example"
    assert len(as_array(pub_wire["ledger"])) == 8
    assert len(as_array(pub_wire["rows"])) == 1
    assert len(as_array(pub_wire["summaries"])) == 1
