"""Integration tests for reference-profile/2 and evaluation/2 sufficiency."""

import json
from pathlib import Path

from contextra import (
    ExperimentConfig,
    evaluate_result,
    load_dataset,
    load_evaluation,
    run_experiment,
    write_evaluation,
)
from contextra.dataset import Evidence, QuestionAnnotation
from contextra.economics import derive_economics
from contextra.expanded_metrics import sufficiency_measure, summarize_sufficiency
from contextra.jsonio import as_array, as_object
from contextra.passages import segment
from contextra.pricing import PricingModel, load_pricing
from contextra.providers import GenerationRequest, GenerationResponse, Usage
from contextra.reference_profile import (
    PROFILE_SCHEMA_V2,
    DatasetIdentity,
    EvidenceAtom,
    EvidenceGroup,
    SufficientRoute,
    load_reference_profile,
)
from contextra.replay_source import ReplayObservation, SavedRanking
from contextra.report import render_evaluation_report
from contextra.reporting import project_run, render_projection_markdown
from contextra.strategies import Segment
from tests.helpers import RecordingProvider


def _make_pricing(tmp_path: Path) -> PricingModel:
    p = tmp_path / "pricing.json"
    p.write_text(
        json.dumps(
            {
                "schema": "contextra.pricing/1",
                "pricing_id": "unit-suf-pricing",
                "version": "1",
                "currency": "USD",
                "basis_kind": "uniform_hypothetical",
                "basis_description": "Integration sufficiency pricing check.",
                "excluded_categories": [
                    "fixed_preparation",
                    "corpus_embeddings",
                    "query_embeddings",
                    "declared_infrastructure",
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
                },
                "fixed_charges": [],
            }
        )
    )
    return load_pricing(p)


def _write_multi_route_dataset(root: Path) -> Path:
    ds_dir = root / "multi_route_ds"
    ds_dir.mkdir(parents=True, exist_ok=True)
    docs = [
        {
            "id": "d1",
            "text": "North relay code is Amber-14.\n\nUnrelated filler paragraph.",
        },
        {
            "id": "d2",
            "text": "South gate key is Cedar-9.\n\nBackup depot is West Vault.",
        },
        {
            "id": "d3",
            "text": "Master ledger confirms North relay Amber-14 pairs with South gate Cedar-9.",
        },
        {
            "id": "d4",
            "text": "Dock manifest lists Blue Crate arrival at pier 4.",
        },
    ]
    questions = [
        {"id": "q1", "text": "Which relay code and gate key pair together?"},
        {"id": "q2", "text": "Where did the Blue Crate arrive?"},
        {"id": "q3", "text": "What is the undisclosed vault PIN?"},
    ]
    annotations = [
        {
            "question_id": "q1",
            "answerable": True,
            "expected_answers": ["Amber-14 and Cedar-9"],
            "evidence": [
                {
                    "document_id": "d1",
                    "quote": "North relay code is Amber-14.",
                    "passage_id": "d1#1",
                },
                {
                    "document_id": "d2",
                    "quote": "South gate key is Cedar-9.",
                    "passage_id": "d2#1",
                },
            ],
            "category": "multi_doc",
        },
        {
            "question_id": "q2",
            "answerable": True,
            "expected_answers": ["pier 4"],
            "evidence": [
                {
                    "document_id": "d4",
                    "quote": "Dock manifest lists Blue Crate arrival at pier 4.",
                    "passage_id": "d4#1",
                }
            ],
            "category": "single_fact",
        },
        {
            "question_id": "q3",
            "answerable": False,
            "expected_answers": [],
            "evidence": [],
            "category": "unanswerable",
        },
    ]
    (ds_dir / "documents.jsonl").write_text("\n".join(json.dumps(x) for x in docs) + "\n")
    (ds_dir / "questions.jsonl").write_text("\n".join(json.dumps(x) for x in questions) + "\n")
    (ds_dir / "annotations.jsonl").write_text("\n".join(json.dumps(x) for x in annotations) + "\n")
    (ds_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "dataset_id": "multi-route-eval-v2",
                "version": "1.0.0",
                "title": "Multi-route sufficiency integration dataset",
                "description": "Tests OR routes, AND groups, omitted annotations, unanswerable.",
                "license": "Apache-2.0",
                "provenance": "Integration test fixture.",
                "language": "en",
                "files": {
                    "documents": "documents.jsonl",
                    "questions": "questions.jsonl",
                    "annotations": "annotations.jsonl",
                },
            }
        )
    )
    return ds_dir


def test_hand_derived_dnf_sufficiency_and_summary_joint_metrics() -> None:
    ann_ans = QuestionAnnotation(
        "q1", True, ("Amber-14 Cedar-9",), (Evidence("d1", "North relay", "d1#1"),), "multi"
    )
    ann_unans = QuestionAnnotation("q3", False, (), (), "unanswerable")
    routes = (
        SufficientRoute(
            "route_split",
            (
                EvidenceGroup(
                    "g_relay",
                    (
                        EvidenceAtom("a1", "d1", 0, 29, "d1#1", None),
                        EvidenceAtom("a1_alt", "d2", 29, 55, "d2#2", None),
                    ),
                ),
                EvidenceGroup(
                    "g_gate",
                    (EvidenceAtom("a2", "d2", 0, 27, "d2#1", None),),
                ),
            ),
        ),
        SufficientRoute(
            "route_ledger",
            (EvidenceGroup("g_all", (EvidenceAtom("a3", "d3", 0, 40, "d3#1", None),)),),
        ),
    )

    def mk_obs(
        q_id: str,
        status: str,
        req_attempted: bool,
        segs: tuple[Segment, ...] | None,
        ann: QuestionAnnotation,
    ) -> ReplayObservation:
        return ReplayObservation(
            (q_id, "lexical_rag"),
            status,
            req_attempted,
            "Amber-14 Cedar-9" if ann.answerable else "INSUFFICIENT_INFORMATION",
            ann,
            None,
            "correct",
            SavedRanking(3, ()),
            "",
            segs,
        )

    # 1. Partial delivery of route_split (1 of 2 groups satisfied; route_ledger has 0/1)
    partial = sufficiency_measure(
        mk_obs("q1", "completed", True, (Segment("d1", 0, 29, "0" * 64),), ann_ans),
        routes,
    )
    assert partial["state"] == "measured"
    assert partial["sufficient"] is False
    assert partial["best_route_id"] == "route_split"
    assert partial["best_route_group_coverage"] == 0.5
    assert partial["satisfied_group_count"] == 1
    assert partial["required_group_count"] == 2

    # 2. Split contiguous segments across d2[0:15) + d2[15:27) plus d1[0:29) complete route_split
    split_complete = sufficiency_measure(
        mk_obs(
            "q1",
            "completed",
            True,
            (
                Segment("d1", 0, 29, "0" * 64),
                Segment("d2", 0, 15, "0" * 64),
                Segment("d2", 15, 27, "0" * 64),
            ),
            ann_ans,
        ),
        routes,
    )
    assert split_complete["sufficient"] is True
    assert split_complete["best_route_id"] == "route_split"
    assert split_complete["best_route_group_coverage"] == 1.0

    # 3. Alternative route_ledger satisfied alone
    alt = sufficiency_measure(
        mk_obs("q1", "completed", True, (Segment("d3", 0, 40, "0" * 64),), ann_ans),
        routes,
    )
    assert alt["sufficient"] is True
    assert alt["best_route_id"] == "route_ledger"

    # 4. Non-measured states: omitted routes, unanswerable, incompatible, interrupted, missing segs
    assert sufficiency_measure(
        mk_obs("q2", "completed", True, (Segment("d4", 0, 10, "0" * 64),), ann_ans), None
    ) == {"state": "unavailable", "reason": "no_sufficiency_annotation"}
    assert sufficiency_measure(mk_obs("q3", "completed", True, None, ann_unans), routes) == {
        "state": "not_applicable",
        "reason": "unanswerable",
    }
    assert sufficiency_measure(mk_obs("q1", "incompatible", False, None, ann_ans), routes) == {
        "state": "not_applicable",
        "reason": "incompatible",
    }
    assert sufficiency_measure(mk_obs("q1", "interrupted", False, None, ann_ans), routes) == {
        "state": "not_evaluated",
        "reason": "status_interrupted",
    }
    assert sufficiency_measure(mk_obs("q1", "completed", True, None, ann_ans), routes) == {
        "state": "unavailable",
        "reason": "missing_segments",
    }

    # 5. Summary aggregation: 4 joint counts + exclusions + conditional rates
    rows: list[dict[str, object]] = [
        {
            "status": "completed",
            "outcome": "strict_component_match",
            "sufficiency": split_complete,
        },
        {
            "status": "completed",
            "outcome": "strict_component_match",
            "sufficiency": partial,
        },
        {
            "status": "completed",
            "outcome": "no_component_match",
            "sufficiency": alt,
        },
        {
            "status": "completed",
            "outcome": "unjustified_abstention",
            "sufficiency": partial,
        },
        {
            "status": "completed",
            "outcome": "justified_abstention",
            "sufficiency": {"state": "not_applicable", "reason": "unanswerable"},
        },
    ]
    summary = summarize_sufficiency(rows)  # type: ignore[arg-type]
    rate = as_object(summary["sufficiency_rate"])
    cov = as_object(summary["best_route_group_coverage_mean"])
    joint = as_object(summary["joint_outcomes"])
    assert rate["state"] == "measured"
    assert rate["denominator"] == 4
    assert rate["population"] == 5
    assert rate["value"] == 0.5  # 2 sufficient out of 4 measured
    assert cov["value"] == (1.0 + 0.5 + 1.0 + 0.5) / 4
    assert joint["counts"] == {
        "correct_sufficient": 1,
        "correct_insufficient": 1,
        "incorrect_sufficient": 1,
        "incorrect_insufficient": 1,
    }
    cond_s = as_object(joint["correctness_given_sufficient"])
    cond_i = as_object(joint["correctness_given_insufficient"])
    assert cond_s["value"] == 0.5 and cond_s["denominator"] == 2
    assert cond_i["value"] == 0.5 and cond_i["denominator"] == 2

    # 6. Zero sufficient and zero insufficient edge cases + empty/failed observations
    zero_suf_rows: list[dict[str, object]] = [
        {"status": "completed", "outcome": "strict_component_match", "sufficiency": partial}
    ]
    zero_summary = summarize_sufficiency(zero_suf_rows)  # type: ignore[arg-type]
    zero_cond = as_object(as_object(zero_summary["joint_outcomes"])["correctness_given_sufficient"])
    assert zero_cond["state"] == "unavailable"
    assert zero_cond["reason"] == "zero_sufficient_observations"
    assert zero_cond["denominator"] == 0

    zero_insuf_rows: list[dict[str, object]] = [
        {"status": "completed", "outcome": "strict_component_match", "sufficiency": split_complete}
    ]
    zero_i_sum = summarize_sufficiency(zero_insuf_rows)  # type: ignore[arg-type]
    zero_i_cond = as_object(
        as_object(zero_i_sum["joint_outcomes"])["correctness_given_insufficient"]
    )
    assert zero_i_cond["state"] == "unavailable"
    assert zero_i_cond["reason"] == "zero_insufficient_observations"
    assert zero_i_cond["denominator"] == 0

    # Empty delivered segments () with attempted request -> measured 0.0 coverage / sufficient=False
    empty_deliv = sufficiency_measure(mk_obs("q1", "completed", True, (), ann_ans), routes)
    assert empty_deliv["state"] == "measured"
    assert empty_deliv["sufficient"] is False
    assert empty_deliv["best_route_group_coverage"] == 0.0

    # Failed attempted request with segments still measures delivered sufficiency row
    # (while excluding from completed joint outcome counts)
    failed_seg = sufficiency_measure(
        mk_obs("q1", "failed", True, (Segment("d3", 0, 40, "0" * 64),), ann_ans), routes
    )
    assert failed_seg["state"] == "measured"
    assert failed_seg["sufficient"] is True


def test_end_to_end_v2_evaluation_economics_and_reporting(tmp_path: Path) -> None:
    ds_dir = _write_multi_route_dataset(tmp_path)
    dataset = load_dataset(ds_dir)
    passages = {p.passage_id: p for p in segment(dataset.corpus)}
    p_d1 = passages["d1#1"]
    p_d2 = passages["d2#1"]
    p_d3 = passages["d3#1"]

    profile_doc = {
        "schema": PROFILE_SCHEMA_V2,
        "profile_id": "multi-route-profile-v2",
        "revision": 1,
        "dataset": DatasetIdentity.from_dataset(dataset).to_dict(),
        "provenance": {"author": "Contextra contributors", "basis": "integration verification"},
        "questions": [
            {
                "question_id": "q1",
                "components": [
                    {"component_id": "relay", "variants": ["Amber-14"], "gold_refs": [1]},
                    {"component_id": "gate", "variants": ["Cedar-9"], "gold_refs": [2]},
                ],
                "sufficient_routes": [
                    {
                        "route_id": "split_route",
                        "groups": [
                            {
                                "group_id": "relay_group",
                                "atoms": [
                                    {
                                        "atom_id": "a_d1",
                                        "document_id": "d1",
                                        "char_start": p_d1.char_start,
                                        "char_end": p_d1.char_end,
                                        "passage_id": p_d1.passage_id,
                                        "quote": p_d1.text,
                                    }
                                ],
                            },
                            {
                                "group_id": "gate_group",
                                "atoms": [
                                    {
                                        "atom_id": "a_d2",
                                        "document_id": "d2",
                                        "char_start": p_d2.char_start,
                                        "char_end": p_d2.char_end,
                                        "passage_id": p_d2.passage_id,
                                        "quote": p_d2.text,
                                    }
                                ],
                            },
                        ],
                    },
                    {
                        "route_id": "master_route",
                        "groups": [
                            {
                                "group_id": "master_group",
                                "atoms": [
                                    {
                                        "atom_id": "a_d3",
                                        "document_id": "d3",
                                        "char_start": p_d3.char_start,
                                        "char_end": p_d3.char_end,
                                        "passage_id": p_d3.passage_id,
                                        "quote": p_d3.text,
                                    }
                                ],
                            }
                        ],
                    },
                ],
            },
            {
                "question_id": "q2",
                "components": [{"component_id": "pier", "variants": ["pier 4"], "gold_refs": [1]}],
            },
            {"question_id": "q3", "components": []},
        ],
    }
    prof_path = tmp_path / "profile_v2.json"
    prof_path.write_text(json.dumps(profile_doc))
    profile = load_reference_profile(prof_path, dataset=dataset)

    cfg = ExperimentConfig.from_dict(
        {
            "dataset": {"path": str(ds_dir)},
            "strategies": {"enabled": ["full_context", "lexical_rag"]},
            "rag": {"top_k": 1},
            "provider": {"authorize_injected_provider": True},
        }
    )

    def _respond(req: GenerationRequest) -> GenerationResponse:
        if "Amber-14" in req.user and "Cedar-9" in req.user:
            txt = "Amber-14 and Cedar-9."
        elif "Amber-14" in req.user:
            txt = "Amber-14 only."
        elif "pier 4" in req.user:
            txt = "It arrived at pier 4."
        else:
            txt = "INSUFFICIENT_INFORMATION"
        return GenerationResponse(txt, Usage(20, 6))

    runs_dir = tmp_path / "runs"
    run_experiment(cfg, provider=RecordingProvider(cfg, behavior=_respond), output_dir=runs_dir)
    result_path = next(runs_dir.glob("*/result.json"))

    artifact = evaluate_result(result_path, dataset=dataset, profile=profile, evaluator="eval-v2")
    payload = artifact.to_dict()
    assert payload["schema"] == "contextra.evaluation/2"
    assert as_object(payload["methods"])["sufficiency"] == "delivered-span-sufficiency-v1"
    assert "sufficiency_is_annotated_evidence_not_causality" in as_array(payload["limitations"])

    eval_dir = tmp_path / "eval_out"
    eval_path = write_evaluation(artifact, eval_dir)
    reloaded = load_evaluation(
        eval_path, source=result_path, dataset=dataset, profile=profile, evaluator="eval-v2"
    )
    assert reloaded == artifact

    md = render_evaluation_report(artifact)
    assert "evidence sufficiency rate:" in md
    assert "best-route group coverage:" in md
    assert "correctness | sufficient:" in md
    assert "correctness | insufficient:" in md

    # Economics and Reporting accept evaluation/2 without regression
    pricing = _make_pricing(tmp_path)
    econ = derive_economics(
        result_path,
        dataset=dataset,
        pricing=pricing,
        evaluator="eval-v2",
        profile=profile,
        evaluation=artifact,
    )
    assert econ.to_dict()["schema"] == "contextra.economics/1"
    proj = project_run(
        result_path,
        dataset=dataset,
        evaluator="eval-v2",
        profile=profile,
        evaluation=artifact,
        pricing=None,
    )
    proj_md = render_projection_markdown(proj)
    assert proj.to_dict()["evidence_tier"] == "verified_join"
    assert "## Provenance and Evidence Tier" in proj_md
