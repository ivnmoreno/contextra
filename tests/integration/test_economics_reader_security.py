import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest

from contextra.config import load_config
from contextra.dataset import load_builtin_dataset, load_dataset
from contextra.economics import (
    EconomicsArtifact,
    _load_economics_with_limits,
    _validate_economics_artifact_shape,
    derive_economics,
    load_economics,
    write_economics,
)
from contextra.jsonio import (
    MAX_JSON_DEPTH,
    MAX_LEDGER_ENTRIES,
    EconomicsError,
    Json,
    as_array,
    as_object,
    canonical,
    fingerprint,
    loads,
)
from contextra.pricing import PricingModel, load_pricing
from contextra.reference_profile import load_reference_profile
from contextra.replay import evaluate_result
from contextra.report import render_economics_report
from contextra.runner import run_experiment

ROOT = Path(__file__).parents[2]
DEMO = ROOT / "examples/evaluation-demo"
PRICING_DEMO = ROOT / "examples/economics-demo/pricing.json"
WIRE_FIXTURE = ROOT / "tests/fixtures/economics/wire-example-economics.json"


def _rehash(payload: dict[str, Json]) -> dict[str, Json]:
    out = dict(payload)
    out.pop("content_sha256", None)
    out["content_sha256"] = fingerprint(out)
    return out


def test_wire_example_fixture_grammar_and_unbound_source_rejection(tmp_path: Path) -> None:
    text = WIRE_FIXTURE.read_text(encoding="utf-8")
    raw = as_object(loads(text))
    assert raw["schema"] == "contextra.economics/1"
    expected_hash = raw["content_sha256"]
    unsigned = {k: v for k, v in raw.items() if k != "content_sha256"}
    assert fingerprint(unsigned) == expected_hash
    assert len(as_array(raw["limitations"])) == 8
    assert as_object(raw["methods"])["economics_method"] == "workload-economics-v1"
    assert as_object(raw["dataset"]) == {
        "dataset_id": "illustrative-only",
        "version": "1",
        "fingerprint": "2" * 64,
    }
    assert as_object(raw["source"])["run_id"] == "00000000-0000-4000-8000-000000000001"
    assert as_object(raw["pricing"])["pricing_id"] == "wire-example"
    assert len(as_array(raw["ledger"])) == 8
    assert len(as_array(raw["rows"])) == 1
    assert len(as_array(raw["summaries"])) == 1
    assert "/home/" not in text
    assert "agent-notes" not in text
    assert "evaluation-demo" not in text
    _validate_economics_artifact_shape(raw, max_entries=1_000_000)

    # Unbound source (different run_id/sha/dataset/pricing) must reject cleanly
    ds = load_dataset(DEMO / "dataset")
    pricing = load_pricing(PRICING_DEMO)
    unbound_src = tmp_path / "unbound_source.json"
    unbound_src.write_text(
        canonical(run_experiment(load_config(DEMO / "config.toml")).to_dict()), encoding="utf-8"
    )
    with pytest.raises(EconomicsError):
        load_economics(
            WIRE_FIXTURE, source=unbound_src, dataset=ds, pricing=pricing, evaluator="eval-v1"
        )


def test_round_trip_relocation_whitespace_binding_and_object_guards(tmp_path: Path) -> None:
    ds = load_dataset(DEMO / "dataset")
    prof = load_reference_profile(DEMO / "profile.json", dataset=ds)
    pricing = load_pricing(PRICING_DEMO)
    src_a = tmp_path / "dir_a" / "source.json"
    src_b = tmp_path / "dir_b" / "relocated.json"
    src_a.parent.mkdir()
    src_b.parent.mkdir()
    res_bytes = (
        canonical(run_experiment(load_config(DEMO / "config.toml")).to_dict()) + "\n"
    ).encode("utf-8")
    src_a.write_bytes(res_bytes)
    src_b.write_bytes(res_bytes)

    eval_art = evaluate_result(src_a, dataset=ds, profile=prof, evaluator="eval-v2")
    art_a = derive_economics(
        src_a, dataset=ds, pricing=pricing, evaluator="eval-v2", profile=prof, evaluation=eval_art
    )
    art_b = derive_economics(
        src_b, dataset=ds, pricing=pricing, evaluator="eval-v2", profile=prof, evaluation=eval_art
    )
    assert art_a.to_dict() == art_b.to_dict()

    out_path = write_economics(art_a, tmp_path / "pub")
    loaded = load_economics(
        out_path,
        source=src_a,
        dataset=ds,
        pricing=pricing,
        evaluator="eval-v2",
        profile=prof,
        evaluation=eval_art,
    )
    assert loaded.to_dict() == art_a.to_dict()

    # A-02: whitespace-reserialized source fails byte binding; fresh derivation succeeds
    ws_src = tmp_path / "ws_source.json"
    ws_src.write_text(json.dumps(loads(res_bytes.decode("utf-8")), indent=2), encoding="utf-8")
    with pytest.raises(EconomicsError):
        load_economics(
            out_path,
            source=ws_src,
            dataset=ds,
            pricing=pricing,
            evaluator="eval-v2",
            profile=prof,
            evaluation=eval_art,
        )
    eval_ws = evaluate_result(ws_src, dataset=ds, profile=prof, evaluator="eval-v2")
    art_ws = derive_economics(
        ws_src, dataset=ds, pricing=pricing, evaluator="eval-v2", profile=prof, evaluation=eval_ws
    )
    assert (
        as_object(art_ws.to_dict()["source"])["sha256"]
        != as_object(art_a.to_dict()["source"])["sha256"]
    )

    # A-09: direct constructor TypeError & uninitialized object / raw dict rejection
    with pytest.raises(TypeError):
        EconomicsArtifact()
    with pytest.raises(TypeError):
        PricingModel()
    uninit = object.__new__(EconomicsArtifact)
    for bad in (uninit, art_a.to_dict(), {"schema": "contextra.economics/1"}):
        with pytest.raises(EconomicsError):
            write_economics(cast(EconomicsArtifact, bad), tmp_path / "bad_out")
        with pytest.raises(EconomicsError):
            render_economics_report(cast(EconomicsArtifact, bad))


def _del_qty_state(d: dict[str, Json]) -> None:
    del as_object(as_array(d["ledger"])[3])["quantity_state"]


def _add_recursive_subtotal(d: dict[str, Json]) -> None:
    by_cat = as_object(as_object(as_object(as_array(d["summaries"])[0])["cost"])["by_category"])
    as_object(by_cat["generation_input"])["by_category"] = {}


def _pop_ledger_entry(d: dict[str, Json]) -> None:
    as_array(d["ledger"]).pop()


def _swap_rows(d: dict[str, Json]) -> None:
    rows = as_array(d["rows"])
    rows[0], rows[1] = rows[1], rows[0]


def test_tampered_rehashed_artifact_and_bounds_rejections_a08(tmp_path: Path) -> None:
    ds = load_builtin_dataset("reference-v1")
    prof = load_reference_profile(DEMO / "reference-v1-profile.json", dataset=ds)
    pricing = load_pricing(PRICING_DEMO)
    src = ROOT / "tests/fixtures/results/m1-offline-v1.json"
    eval_art = evaluate_result(src, dataset=ds, profile=prof, evaluator="eval-v2")
    art = derive_economics(
        src, dataset=ds, pricing=pricing, evaluator="eval-v2", profile=prof, evaluation=eval_art
    )
    base = art.to_dict()

    mutations: list[tuple[str, Callable[[dict[str, Json]], None]]] = [
        ("row_amount", lambda d: as_object(as_array(d["ledger"])[3]).__setitem__("amount", "9.99")),
        ("row_status", lambda d: as_object(as_array(d["rows"])[0]).__setitem__("status", "failed")),
        (
            "row_outcome",
            lambda d: as_object(as_array(d["rows"])[0]).__setitem__(
                "outcome", "no_component_match"
            ),
        ),
        (
            "row_success",
            lambda d: as_object(as_array(d["rows"])[0]).__setitem__("successful", False),
        ),
        (
            "subtotal_total",
            lambda d: as_object(as_object(as_array(d["summaries"])[0])["cost"]).__setitem__(
                "complete_total", "999"
            ),
        ),
        ("missing_qty_state", _del_qty_state),
        (
            "fixed_qty_zero",
            lambda d: as_object(as_array(d["ledger"])[1]).__setitem__("quantity", 0),
        ),
        ("recursive_subtotal", _add_recursive_subtotal),
        ("bool_for_str", lambda d: as_object(as_array(d["ledger"])[0]).__setitem__("state", True)),
        (
            "exec_source_est",
            lambda d: as_object(as_array(d["ledger"])[3]).__setitem__(
                "execution_source", "estimated"
            ),
        ),
        (
            "null_profile_v2",
            lambda d: as_object(d["evaluation_binding"]).__setitem__("profile", None),
        ),
        (
            "bad_method",
            lambda d: as_object(d["methods"]).__setitem__(
                "economics_method", "workload-economics-v2"
            ),
        ),
        (
            "cps_value",
            lambda d: as_object(as_object(as_array(d["summaries"])[0])["cps"]).__setitem__(
                "value", "0"
            ),
        ),
        (
            "completeness_state",
            lambda d: as_object(as_object(as_array(d["summaries"])[0])["cost"]).__setitem__(
                "state", "partial"
            ),
        ),
        (
            "provenance_tamper",
            lambda d: as_object(as_object(d["execution_provenance"])["provider"]).__setitem__(
                "model", "other"
            ),
        ),
        ("pop_ledger", _pop_ledger_entry),
        ("swap_rows", _swap_rows),
        ("schema_v2", lambda d: d.__setitem__("schema", "contextra.economics/2")),
    ]
    for name, fn in mutations:
        mutated = as_object(loads(canonical(base)))
        fn(mutated)
        p = tmp_path / f"tamper_{name}.json"
        p.write_text(canonical(_rehash(mutated)), encoding="utf-8")
        with pytest.raises(EconomicsError, match="^economics:"):
            load_economics(
                p,
                source=src,
                dataset=ds,
                pricing=pricing,
                evaluator="eval-v2",
                profile=prof,
                evaluation=eval_art,
            )

    # Bad hash mismatch without rehash
    bad_hash = as_object(loads(canonical(base)))
    bad_hash["content_sha256"] = "0" * 64
    p_hash = tmp_path / "bad_hash.json"
    p_hash.write_text(canonical(bad_hash), encoding="utf-8")
    with pytest.raises(EconomicsError):
        load_economics(
            p_hash,
            source=src,
            dataset=ds,
            pricing=pricing,
            evaluator="eval-v2",
            profile=prof,
            evaluation=eval_art,
        )

    # Route CPS injection on Hybrid
    from tests.helpers import RecordingProvider, hybrid_config

    hyb_cfg = hybrid_config()
    hyb_src = tmp_path / "hyb_src.json"
    hyb_src.write_text(
        canonical(run_experiment(hyb_cfg, provider=RecordingProvider(hyb_cfg)).to_dict()),
        encoding="utf-8",
    )
    hyb_art = derive_economics(hyb_src, dataset=ds, pricing=pricing, evaluator="eval-v1")
    hyb_bad = hyb_art.to_dict()
    route_sum = next(
        as_object(s)
        for s in as_array(hyb_bad["summaries"])
        if as_object(s)["effective_route"] is not None
    )
    route_sum["cps"] = as_object(as_array(hyb_bad["summaries"])[0])["cps"]
    p_hyb_bad = tmp_path / "hyb_route_cps.json"
    p_hyb_bad.write_text(canonical(_rehash(hyb_bad)), encoding="utf-8")
    with pytest.raises(EconomicsError):
        load_economics(p_hyb_bad, source=hyb_src, dataset=ds, pricing=pricing, evaluator="eval-v1")

    # Depth > MAX_JSON_DEPTH and exact / one-over LF byte limit (multibyte/escaped)
    deep: Any = "leaf"
    for _ in range(MAX_JSON_DEPTH + 2):
        deep = [deep]
    p_deep = tmp_path / "deep.json"
    p_deep.write_text(
        json.dumps({"schema": "contextra.economics/1", "nested": deep}), encoding="utf-8"
    )
    with pytest.raises(EconomicsError):
        load_economics(
            p_deep,
            source=src,
            dataset=ds,
            pricing=pricing,
            evaluator="eval-v2",
            profile=prof,
            evaluation=eval_art,
        )

    p_uni = tmp_path / "pricing_uni.json"
    raw_p = json.loads(PRICING_DEMO.read_text(encoding="utf-8"))
    raw_p["pricing_id"] = 'id-\u00e9-"quoted"'
    p_uni.write_text(json.dumps(raw_p, ensure_ascii=False), encoding="utf-8")
    uni_pricing = load_pricing(p_uni)
    uni_art = derive_economics(
        src, dataset=ds, pricing=uni_pricing, evaluator="eval-v2", profile=prof, evaluation=eval_art
    )
    pub_uni = write_economics(uni_art, tmp_path / "pub_uni")
    exact_len = len(pub_uni.read_bytes())
    loaded_exact = _load_economics_with_limits(
        pub_uni,
        source=src,
        dataset=ds,
        pricing=uni_pricing,
        evaluator="eval-v2",
        profile=prof,
        evaluation=eval_art,
        max_economics_bytes=exact_len,
    )
    assert loaded_exact.to_dict() == uni_art.to_dict()
    with pytest.raises(EconomicsError, match="^economics: input exceeds byte limit$"):
        _load_economics_with_limits(
            pub_uni,
            source=src,
            dataset=ds,
            pricing=uni_pricing,
            evaluator="eval-v2",
            profile=prof,
            evaluation=eval_art,
            max_economics_bytes=exact_len - 1,
        )


def test_zero_corpus_answer_gold_or_credential_leaks_i06_i07(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    canary_doc = "CANARY_SECRET_DOC_TOKEN_987654"
    canary_ans = "CANARY_GOLD_ANSWER_54321"
    canary_var = "CANARY_PROFILE_VARIANT_XYZ"
    canary_cred = "sk-CANARY-CREDENTIAL-DO-NOT-LEAK"
    monkeypatch.setenv("CONTEXTRA_TEST_SECRET_KEY", canary_cred)

    ds_dir = tmp_path / "secret_ds"
    ds_dir.mkdir()
    (ds_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "dataset_id": "privacy-check",
                "version": "1.0.0",
                "title": "Privacy Canary",
                "description": "Private canary test.",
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
        canonical({"id": "doc1", "text": f"{canary_doc} {canary_ans}."}) + "\n", encoding="utf-8"
    )
    (ds_dir / "questions.jsonl").write_text(
        canonical({"id": "q1", "text": "CANARY_QUESTION_SECRET_WHAT?"}) + "\n", encoding="utf-8"
    )
    (ds_dir / "annotations.jsonl").write_text(
        canonical(
            {
                "question_id": "q1",
                "answerable": True,
                "category": "single_hop",
                "expected_answers": [canary_ans],
                "evidence": [{"document_id": "doc1", "passage_id": "doc1#1", "quote": canary_ans}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ds = load_dataset(ds_dir)
    prof_path = tmp_path / "prof.json"
    prof_path.write_text(
        json.dumps(
            {
                "schema": "contextra.reference-profile/1",
                "profile_id": "priv-prof",
                "revision": 1,
                "dataset": {
                    "dataset_id": "privacy-check",
                    "version": "1.0.0",
                    "fingerprint": ds.fingerprint,
                },
                "provenance": {"author": "Test", "basis": "Canary"},
                "questions": [
                    {
                        "question_id": "q1",
                        "components": [
                            {"component_id": "c1", "variants": [canary_var], "gold_refs": [1]}
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    prof = load_reference_profile(prof_path, dataset=ds)
    cfg_dir = tmp_path / "cfg_run"
    from tests.helpers import config as helper_config

    cfg = helper_config(
        {"dataset": {"path": str(ds_dir)}, "output": {"retain_delivered_context": True}}
    )
    run_experiment(cfg, output_dir=cfg_dir)
    src = next(cfg_dir.glob("*/result.json"))
    eval_art = evaluate_result(src, dataset=ds, profile=prof, evaluator="eval-v2")
    pricing = load_pricing(PRICING_DEMO)
    art = derive_economics(
        src, dataset=ds, pricing=pricing, evaluator="eval-v2", profile=prof, evaluation=eval_art
    )
    json_text = (write_economics(art, tmp_path / "out").parent / "economics.json").read_text(
        encoding="utf-8"
    )
    md_text = render_economics_report(art)

    for forbidden in (
        canary_doc,
        canary_ans,
        canary_var,
        canary_cred,
        "CANARY_QUESTION_SECRET_WHAT",
        str(tmp_path),
        "CONTEXTRA_TEST_SECRET_KEY",
    ):
        assert forbidden not in json_text
        assert forbidden not in md_text


def test_ir005_03_strict_wire_shape_validation_rejects_rehashed_sections(tmp_path: Path) -> None:
    ds = load_builtin_dataset("reference-v1")
    prof = load_reference_profile(DEMO / "reference-v1-profile.json", dataset=ds)
    pricing = load_pricing(PRICING_DEMO)
    src = ROOT / "tests/fixtures/results/m1-offline-v1.json"
    eval_art = evaluate_result(src, dataset=ds, profile=prof, evaluator="eval-v2")
    base = derive_economics(
        src, dataset=ds, pricing=pricing, evaluator="eval-v2", profile=prof, evaluation=eval_art
    ).to_dict()

    def _mutate_first_ledger(d: dict[str, Json], key: str, value: Json) -> None:
        as_object(as_array(d["ledger"])[0])[key] = value

    def _drop_method(d: dict[str, Json], key: str) -> None:
        as_object(d["methods"]).pop(key, None)

    mutations: list[tuple[str, Callable[[dict[str, Json]], None]]] = [
        (
            "methods_extra_pricing_schema",
            lambda d: as_object(d["methods"]).__setitem__("pricing_schema", "contextra.pricing/1"),
        ),
        (
            "methods_bad_arithmetic",
            lambda d: as_object(d["methods"]).__setitem__("arithmetic", "float64"),
        ),
        (
            "methods_missing_norm",
            lambda d: _drop_method(d, "normalization"),
        ),
        (
            "methods_eval_source_mismatch",
            lambda d: as_object(d["methods"]).__setitem__(
                "evaluation_source", "recomputed_original_eval_v1"
            ),
        ),
        (
            "dataset_extra_question_count",
            lambda d: as_object(d["dataset"]).__setitem__("question_count", 12),
        ),
        (
            "dataset_bad_fingerprint",
            lambda d: as_object(d["dataset"]).__setitem__("fingerprint", "not-hex"),
        ),
        (
            "prov_extra_gen_source",
            lambda d: as_object(d["execution_provenance"]).__setitem__(
                "generation_execution_source", "offline_fixture"
            ),
        ),
        (
            "prov_simulated_int",
            lambda d: as_object(as_object(d["execution_provenance"])["provider"]).__setitem__(
                "simulated", 1
            ),
        ),
        (
            "orig_pricing_bool_str",
            lambda d: as_object(
                as_object(d["execution_provenance"])["original_pricing_provenance"]
            ).__setitem__("any_saved_cost_present", "false"),
        ),
        (
            "eval_bind_bad_rev_bool",
            lambda d: as_object(as_object(d["evaluation_binding"])["profile"]).__setitem__(
                "revision", True
            ),
        ),
        ("pricing_extra_key", lambda d: as_object(d["pricing"]).__setitem__("extra", "x")),
        ("pricing_bad_fp", lambda d: as_object(d["pricing"]).__setitem__("fingerprint", "xyz")),
        ("ledger_bad_scope", lambda d: _mutate_first_ledger(d, "scope", "global")),
        ("ledger_bad_category", lambda d: _mutate_first_ledger(d, "category", "other")),
        ("ledger_bad_prov_kind", lambda d: _mutate_first_ledger(d, "provenance_kind", "synthetic")),
        (
            "ledger_noncanonical_amount",
            lambda d: as_object(as_array(d["ledger"])[3]).__setitem__("amount", "1.0"),
        ),
        (
            "ledger_bool_unavail",
            lambda d: as_object(as_array(d["ledger"])[3]).__setitem__(
                "unavailable_components", True
            ),
        ),
        ("ledger_extra_key", lambda d: _mutate_first_ledger(d, "extra", 1)),
        ("row_extra_key", lambda d: as_object(as_array(d["rows"])[0]).__setitem__("extra", 1)),
        (
            "row_bad_status",
            lambda d: as_object(as_array(d["rows"])[0]).__setitem__("status", "unknown"),
        ),
        (
            "subtotal_noncanonical",
            lambda d: as_object(
                as_object(as_object(as_object(as_array(d["summaries"])[0])["cost"])["by_category"])[
                    "generation_input"
                ]
            ).__setitem__("complete_total", "0.10"),
        ),
        (
            "cps_bool_denom",
            lambda d: as_object(as_object(as_array(d["summaries"])[0])["cps"]).__setitem__(
                "denominator_successes", True
            ),
        ),
        (
            "cps_noncanonical",
            lambda d: as_object(as_object(as_array(d["summaries"])[0])["cps"]).__setitem__(
                "value", "0.10"
            ),
        ),
        (
            "summary_extra_key",
            lambda d: as_object(as_array(d["summaries"])[0]).__setitem__("extra", 1),
        ),
        (
            "pop_bool_count",
            lambda d: as_object(as_object(as_array(d["summaries"])[0])["population"]).__setitem__(
                "completed", True
            ),
        ),
    ]

    for name, fn in mutations:
        mutated = _rehash(as_object(loads(canonical(base))))
        fn(mutated)
        rehashed = _rehash(mutated)
        with pytest.raises(EconomicsError, match="^economics:"):
            _validate_economics_artifact_shape(rehashed, max_entries=MAX_LEDGER_ENTRIES)
        p = tmp_path / f"shape_{name}.json"
        p.write_text(canonical(rehashed), encoding="utf-8")
        with pytest.raises(EconomicsError, match="^economics:"):
            load_economics(
                p,
                source=src,
                dataset=ds,
                pricing=pricing,
                evaluator="eval-v2",
                profile=prof,
                evaluation=eval_art,
            )
