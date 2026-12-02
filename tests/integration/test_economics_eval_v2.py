import decimal
import json
from fractions import Fraction
from pathlib import Path

from contextra import evaluate_result, load_dataset, run_experiment
from contextra.dataset import Dataset
from contextra.economics import derive_economics
from contextra.jsonio import as_array, as_object, canonical
from contextra.pricing import PricingModel, load_pricing
from contextra.providers import GenerationRequest, GenerationResponse, ProviderError, Usage
from contextra.reference_profile import ReferenceProfile, load_reference_profile
from tests.helpers import RecordingProvider, dense_config
from tests.helpers_economics import INDEPENDENT_EV_VECTORS, oracle_cps_half_even_34


def _make_dense_pricing(
    tmp_path: Path,
    name: str,
    *,
    factor: int = 1,
    omit_output: bool = False,
    fixed_only: str | None = None,
) -> PricingModel:
    if fixed_only is not None:
        tok: dict[str, object] = {}
        excluded = [
            "corpus_embeddings",
            "query_embeddings",
            "generation_input",
            "generation_output",
            "declared_infrastructure",
        ]
        charges = [
            {
                "charge_id": "prep",
                "category": "fixed_preparation",
                "trigger": "preparation_started",
                "unit": "per_preparation",
                "state": "known",
                "amount": fixed_only,
            }
        ]
    else:
        excluded = []
        tok = {
            "corpus_embeddings": {
                "unit": "per_million_tokens",
                "state": "known",
                "rate": "0.20" if factor == 2 else "0.10",
            },
            "query_embeddings": {
                "unit": "per_million_tokens",
                "state": "known",
                "rate": "0.20" if factor == 2 else "0.10",
            },
            "generation_input": {
                "unit": "per_million_tokens",
                "state": "known",
                "rate": str(2 * factor),
            },
        }
        if not omit_output:
            tok["generation_output"] = {
                "unit": "per_million_tokens",
                "state": "known",
                "rate": str(6 * factor),
            }
        charges = [
            {
                "charge_id": "prep",
                "category": "fixed_preparation",
                "trigger": "preparation_started",
                "unit": "per_preparation",
                "state": "known",
                "amount": "1.00" if factor == 2 else "0.50",
            },
            {
                "charge_id": "gen_infra",
                "category": "declared_infrastructure",
                "trigger": "generation_attempted",
                "unit": "per_generation_attempt",
                "state": "known",
                "amount": "0.20" if factor == 2 else "0.10",
            },
        ]
    p = tmp_path / name
    p.write_text(
        json.dumps(
            {
                "schema": "contextra.pricing/1",
                "pricing_id": name,
                "version": "1",
                "currency": "USD",
                "basis_kind": "uniform_hypothetical",
                "basis_description": "EV2 persisted integration pricing.",
                "excluded_categories": excluded,
                "excluded_triggers": (
                    []
                    if "declared_infrastructure" in excluded
                    else ["query_started", "configured_strategy_workload"]
                ),
                "token_rates": tok,
                "fixed_charges": charges,
            }
        ),
        encoding="utf-8",
    )
    return load_pricing(p)


def _ev018_dense_fixture(tmp_path: Path) -> tuple[Path, Dataset, ReferenceProfile]:
    ds_dir = tmp_path / "ds_ev18"
    ds_dir.mkdir()
    quote = "The blue locker in hallway RT-7 is unlocked."
    # 400_000 bytes total paragraph with prefix => 100_000 corpus tokens
    doc_text = f"{quote} {'a' * (400_000 - 17 - len(quote) - 1)}"
    q1_prefix = "Where is the unlocked locker? "
    q1_text = q1_prefix + ("b" * (4_000 - 14 - len(q1_prefix)))
    q2_prefix = "What is the emergency override code? "
    q2_text = q2_prefix + ("c" * (4_000 - 14 - len(q2_prefix)))
    (ds_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "dataset_id": "ev018-dense",
                "version": "1.0.0",
                "title": "EV-018 Dense Fixture",
                "description": (
                    "Two completed responses differing cleanly between eval-v1 and eval-v2."
                ),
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
    (ds_dir / "questions.jsonl").write_text(
        canonical({"id": "q01", "text": q1_text})
        + "\n"
        + canonical({"id": "q02", "text": q2_text})
        + "\n",
        encoding="utf-8",
    )
    (ds_dir / "annotations.jsonl").write_text(
        "\n".join(
            [
                canonical(
                    {
                        "question_id": "q01",
                        "answerable": True,
                        "category": "multi_component",
                        "expected_answers": ["blue locker in hallway RT-7"],
                        "evidence": [
                            {"document_id": "doc1", "passage_id": "doc1#1", "quote": quote}
                        ],
                    }
                ),
                canonical(
                    {
                        "question_id": "q02",
                        "answerable": False,
                        "category": "unanswerable",
                        "expected_answers": [],
                        "evidence": [],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    dataset = load_dataset(ds_dir)
    prof_path = tmp_path / "prof_ev18.json"
    prof_path.write_text(
        json.dumps(
            {
                "schema": "contextra.reference-profile/1",
                "profile_id": "ev018-prof",
                "revision": 1,
                "dataset": {
                    "dataset_id": "ev018-dense",
                    "version": "1.0.0",
                    "fingerprint": dataset.fingerprint,
                },
                "provenance": {"author": "Test", "basis": "Component split match test."},
                "questions": [
                    {
                        "question_id": "q01",
                        "components": [
                            {
                                "component_id": "locker",
                                "variants": ["blue locker"],
                                "gold_refs": [1],
                            },
                            {"component_id": "hallway", "variants": ["RT-7"], "gold_refs": [1]},
                        ],
                    },
                    {"question_id": "q02", "components": []},
                ],
            }
        ),
        encoding="utf-8",
    )
    profile = load_reference_profile(prof_path, dataset=dataset)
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

    def gen_behavior(req: GenerationRequest) -> GenerationResponse:
        if req.question_text.startswith("Where is the unlocked locker?"):
            text = "Check the blue locker located near RT-7."
        else:
            text = "INSUFFICIENT_INFORMATION"
        return GenerationResponse(text=text, usage=Usage(input_tokens=10_000, output_tokens=2_000))

    result = run_experiment(cfg, provider=RecordingProvider(cfg, gen_behavior))
    src = tmp_path / "ev18-source.json"
    src.write_text(canonical(result.to_dict()), encoding="utf-8")
    return src, dataset, profile


def test_persisted_ev018_and_ev019_evaluator_and_pricing_independence(tmp_path: Path) -> None:
    src, dataset, profile = _ev018_dense_fixture(tmp_path)
    p1 = _make_dense_pricing(tmp_path, "p1.json")
    p2 = _make_dense_pricing(tmp_path, "p2.json", factor=2)
    eval_art = evaluate_result(src, dataset=dataset, profile=profile, evaluator="eval-v2")

    art_v1 = derive_economics(src, dataset=dataset, pricing=p1, evaluator="eval-v1")
    art_v2 = derive_economics(
        src, dataset=dataset, pricing=p1, evaluator="eval-v2", profile=profile, evaluation=eval_art
    )
    d1, d2 = art_v1.to_dict(), art_v2.to_dict()

    assert d1["ledger"] == d2["ledger"]
    assert d1["pricing"] == d2["pricing"]
    assert d1["execution_provenance"] == d2["execution_provenance"]
    assert [as_object(r)["cost"] for r in as_array(d1["rows"])] == [
        as_object(r)["cost"] for r in as_array(d2["rows"])
    ]
    s1 = as_object(as_array(d1["summaries"])[0])
    s2 = as_object(as_array(d2["summaries"])[0])
    assert s1["cost"] == s2["cost"]
    assert as_object(s1["cost"])["complete_total"] == "0.7742"
    assert as_object(s1["cps"])["value"] == "0.7742"
    assert as_object(s2["cps"])["value"] == "0.3871"
    assert d1["content_sha256"] != d2["content_sha256"]

    # EV-019 repricing x 2
    art_v2_double = derive_economics(
        src, dataset=dataset, pricing=p2, evaluator="eval-v2", profile=profile, evaluation=eval_art
    )
    d2d = art_v2_double.to_dict()
    assert d2d["evaluation_binding"] == d2["evaluation_binding"]
    s2d = as_object(as_array(d2d["summaries"])[0])
    assert s2d["population"] == s2["population"]
    assert as_object(s2d["cost"])["complete_total"] == "1.5484"
    assert as_object(s2d["cps"])["value"] == "0.7742"
    res_keys = (
        "event_state",
        "quantity_state",
        "quantity",
        "quantity_origin",
        "quantity_by_origin",
        "unavailable_components",
        "execution_source",
    )
    for ea, eb in zip(as_array(d2["ledger"]), as_array(d2d["ledger"]), strict=True):
        oa, ob = as_object(ea), as_object(eb)
        assert {k: oa[k] for k in res_keys} == {k: ob[k] for k in res_keys}

    # M-11 hostile ambient Decimal context invariance
    with decimal.localcontext() as ctx:
        ctx.prec = 2
        ctx.rounding = decimal.ROUND_DOWN
        ctx.traps[decimal.Inexact] = True
        ctx.traps[decimal.Rounded] = True
        hostile = derive_economics(
            src,
            dataset=dataset,
            pricing=p1,
            evaluator="eval-v2",
            profile=profile,
            evaluation=eval_art,
        )
    assert canonical(hostile.to_dict()) == canonical(d2)
    assert hostile.to_dict()["content_sha256"] == d2["content_sha256"]


def test_persisted_ev027_and_ev032_under_eval_v2(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds3"
    ds_dir.mkdir()
    (ds_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "dataset_id": "ev032-three",
                "version": "1.0.0",
                "title": "Three questions",
                "description": "3-success CPS dataset.",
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
        canonical({"id": "d1", "text": "The blue locker is RT-7."}) + "\n", encoding="utf-8"
    )
    (ds_dir / "questions.jsonl").write_text(
        "\n".join(canonical({"id": f"q{i}", "text": "Which locker?"}) for i in (1, 2, 3)) + "\n",
        encoding="utf-8",
    )
    (ds_dir / "annotations.jsonl").write_text(
        "\n".join(
            canonical(
                {
                    "question_id": f"q{i}",
                    "answerable": True,
                    "category": "single_hop",
                    "expected_answers": ["The blue locker is RT-7."],
                    "evidence": [
                        {
                            "document_id": "d1",
                            "passage_id": "d1#1",
                            "quote": "The blue locker is RT-7.",
                        }
                    ],
                }
            )
            for i in (1, 2, 3)
        )
        + "\n",
        encoding="utf-8",
    )
    dataset = load_dataset(ds_dir)
    prof_path = tmp_path / "prof3.json"
    prof_path.write_text(
        json.dumps(
            {
                "schema": "contextra.reference-profile/1",
                "profile_id": "prof3",
                "revision": 1,
                "dataset": {
                    "dataset_id": "ev032-three",
                    "version": "1.0.0",
                    "fingerprint": dataset.fingerprint,
                },
                "provenance": {"author": "Test", "basis": "EV-032 3-success fixture."},
                "questions": [
                    {
                        "question_id": f"q{i}",
                        "components": [
                            {
                                "component_id": "locker",
                                "variants": ["blue locker"],
                                "gold_refs": [1],
                            }
                        ],
                    }
                    for i in (1, 2, 3)
                ],
            }
        ),
        encoding="utf-8",
    )
    profile = load_reference_profile(prof_path, dataset=dataset)
    cfg = dense_config(
        {
            "dataset": {"path": str(ds_dir)},
            "strategies": {"enabled": ["dense_rag"]},
            "embedding": {"kind": "offline", "authorize_injected_provider": True, "batch_size": 2},
        }
    )

    def ok_gen(req: GenerationRequest) -> GenerationResponse:
        return GenerationResponse(
            text="blue locker", usage=Usage(input_tokens=100, output_tokens=20)
        )

    def fail_gen(req: GenerationRequest) -> GenerationResponse:
        raise ProviderError("rate_limit", usage=Usage(input_tokens=100, output_tokens=20))

    src3 = tmp_path / "src3.json"
    src3.write_text(
        canonical(run_experiment(cfg, provider=RecordingProvider(cfg, ok_gen)).to_dict()),
        encoding="utf-8",
    )
    eval3 = evaluate_result(src3, dataset=dataset, profile=profile, evaluator="eval-v2")

    p_1usd = _make_dense_pricing(tmp_path, "one.json", fixed_only="1")
    p_2usd = _make_dense_pricing(tmp_path, "two.json", fixed_only="2")
    art_1_3 = derive_economics(
        src3,
        dataset=dataset,
        pricing=p_1usd,
        evaluator="eval-v2",
        profile=profile,
        evaluation=eval3,
    )
    art_2_3 = derive_economics(
        src3,
        dataset=dataset,
        pricing=p_2usd,
        evaluator="eval-v2",
        profile=profile,
        evaluation=eval3,
    )
    assert (
        as_object(as_object(as_array(art_1_3.to_dict()["summaries"])[0])["cps"])["value"]
        == oracle_cps_half_even_34(Fraction(1, 3), 1)
        == "0.3333333333333333333333333333333333"
    )
    assert (
        as_object(as_object(as_array(art_2_3.to_dict()["summaries"])[0])["cps"])["value"]
        == INDEPENDENT_EV_VECTORS["EV-032"].cps_value
        == "0.6666666666666666666666666666666667"
    )

    # EV-027 incomplete expenditure + zero successes (eval-v2)
    src0 = tmp_path / "src0.json"
    src0.write_text(
        canonical(run_experiment(cfg, provider=RecordingProvider(cfg, fail_gen)).to_dict()),
        encoding="utf-8",
    )
    eval0 = evaluate_result(src0, dataset=dataset, profile=profile, evaluator="eval-v2")
    p_partial = _make_dense_pricing(tmp_path, "partial.json", omit_output=True)
    art_27 = derive_economics(
        src0,
        dataset=dataset,
        pricing=p_partial,
        evaluator="eval-v2",
        profile=profile,
        evaluation=eval0,
    )
    cps27 = as_object(as_object(as_array(art_27.to_dict()["summaries"])[0])["cps"])
    assert cps27["state"] == "unavailable"
    assert cps27["reason"] == "incomplete_workload_cost"
    assert cps27["denominator_successes"] == 0
    assert cps27["zero_successes"] is True
    assert len(as_array(cps27["missing_reasons"])) > 0
