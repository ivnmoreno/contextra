"""Integration tests for REF-007 code workloads, suite `code`, metrics and leakage barriers."""

from __future__ import annotations

import ast
import builtins
import hashlib
import importlib
import json
import os
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from contextra import (
    CODE_SYSTEM_PROMPT,
    EvaluationError,
    ExperimentConfig,
    ReportingError,
    ScenarioError,
    derive_code_report,
    evaluate_result,
    get_scenario,
    get_suite,
    instantiate_scenario,
    load_builtin_code_profile,
    load_builtin_dataset,
    load_builtin_reference_profile,
    load_code_profile,
    load_dataset,
    load_reference_profile,
    project_run,
    run_experiment,
    run_suite,
    verify_code_report,
    write_code_report,
    write_export_bundle,
)
from contextra.code_workload import (
    CODE_CATEGORIES,
    CODE_DATASETS,
    REF007_SCENARIO,
    compute_snapshot_sha256,
    min_distinct_route_documents,
)
from contextra.jsonio import Json, as_array, as_number, as_object, as_string, loads
from contextra.providers import GenerationRequest, GenerationResponse, ProviderError
from contextra.reference_profile import DatasetIdentity
from contextra.suites import SuiteRunResult
from tests.helpers import RecordingProvider, rows
from tests.helpers_reporting import block_network_sockets


def _read_json(path: Path) -> dict[str, Json]:
    return as_object(loads(path.read_text(encoding="utf-8")))


@contextmanager
def _forbid_code_execution(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Fail immediately if benchmark source text or answers hit exec/eval/compile-run/subprocess."""
    real_import = importlib.import_module
    real_exec = builtins.exec
    real_eval = builtins.eval
    real_sub = subprocess.run

    def _bad_exec(*args: object, **kwargs: object) -> object:
        raise AssertionError("forbidden exec during REF-007 load/run/evaluation")

    def _bad_eval(*args: object, **kwargs: object) -> object:
        raise AssertionError("forbidden eval during REF-007 load/run/evaluation")

    def _bad_import(name: str, package: str | None = None) -> object:
        if "harbor" in name or "orchard" in name:
            raise AssertionError(f"forbidden import of fixture module {name!r}")
        return real_import(name, package)

    def _bad_sub(*args: Any, **kwargs: Any) -> Any:
        # Allow stdlib platform.uname() probe while blocking code/shell subprocesses.
        if args and args[0] == ["uname", "-p"]:
            return real_sub(*args, **kwargs)
        raise AssertionError(f"forbidden subprocess invocation: {args!r}")

    monkeypatch.setattr(builtins, "exec", _bad_exec)
    monkeypatch.setattr(builtins, "eval", _bad_eval)
    monkeypatch.setattr(importlib, "import_module", _bad_import)
    monkeypatch.setattr(subprocess, "run", _bad_sub)
    try:
        yield
    finally:
        monkeypatch.setattr(builtins, "exec", real_exec)
        monkeypatch.setattr(builtins, "eval", real_eval)
        monkeypatch.setattr(importlib, "import_module", real_import)
        monkeypatch.setattr(subprocess, "run", real_sub)


def test_packaged_ref007_snapshots_parity_ast_and_cross_file_necessity() -> None:
    r1 = load_builtin_dataset("ref007-python-r1-v1")
    r2 = load_builtin_dataset("ref007-python-r2-v1")
    ts = load_builtin_dataset("ref007-typescript-r1-v1")

    assert 8 <= len(r1.corpus) <= 12
    assert 8 <= len(r2.corpus) <= 12
    assert 12 <= len(ts.corpus) <= 18
    assert [d.id for d in r1.corpus] == [d.id for d in r2.corpus]
    assert [(q.id, q.text) for q in r1.questions] == [(q.id, q.text) for q in r2.questions]

    cp_r1 = load_builtin_code_profile("ref007-python-r1-v1")
    cp_r2 = load_builtin_code_profile("ref007-python-r2-v1")
    cp_ts = load_builtin_code_profile("ref007-typescript-r1-v1")

    for name, ds, cp in (
        ("ref007-python-r1-v1", r1, cp_r1),
        ("ref007-python-r2-v1", r2, cp_r2),
        ("ref007-typescript-r1-v1", ts, cp_ts),
    ):
        assert len(ds.questions) == 16
        assert cp.review_status == "provisional"
        rp = load_builtin_reference_profile(name, dataset=ds)
        ann_by_q = {a.question_id: a for a in ds.annotations}
        rp_by_q = {q.question_id: q for q in rp.questions}
        for cat in CODE_CATEGORIES:
            cat_qs = [a for a in ds.annotations if a.category == cat]
            assert len(cat_qs) == 4
            assert sum(a.answerable for a in cat_qs) == 3
            assert sum(not a.answerable for a in cat_qs) == 1

        max_cross = max(
            min_distinct_route_documents(
                rp_by_q[q.id].sufficient_routes, answerable=ann_by_q[q.id].answerable
            )
            or 0
            for q in ds.questions
            if ann_by_q[q.id].category == "cross_file_reasoning"
        )
        assert max_cross >= 3
        # Confirm at least one multi-paragraph reference atom omitting passage_id exists
        assert any(
            atom.passage_id is None
            for qr in rp.questions
            for route in (qr.sufficient_routes or ())
            for grp in route.groups
            for atom in grp.atoms
        )

    changed = [
        (q1.question_id, q1.category)
        for q1, q2 in zip(cp_r1.questions, cp_r2.questions, strict=True)
        if q1.alternatives != q2.alternatives
    ]
    assert len(changed) == 4
    assert {cat for _, cat in changed} == set(CODE_CATEGORIES)

    # Independent static Python AST verification (parsing bounded source text only)
    for ds, cp in ((r1, cp_r1), (r2, cp_r2)):
        trees = {
            doc.id: ast.parse(doc.text)
            for doc in ds.corpus
            if doc.metadata.get("programming_language") == "python"
        }
        aliases_defs = {
            node.targets[0].id: ast.literal_eval(node.value)
            for node in trees["src/harbor/aliases.py"].body
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
        }
        metrics_defs = {
            node.targets[0].id: ast.literal_eval(node.value)
            for node in trees["src/harbor/metrics.py"].body
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
        }
        q_map = {q.question_id: q for q in cp.questions}
        assert q_map["q01"].alternatives[0]["value"] == aliases_defs["BERTH_TIER"]
        assert q_map["q02"].alternatives[0]["value"] == str(metrics_defs["STALE_HEARTBEAT_SECONDS"])
        scheduler_defs = {
            node.targets[0].id: ast.literal_eval(node.value)
            for node in trees["src/harbor/scheduler.py"].body
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
        }
        assert q_map["q06"].alternatives[0]["path"] == "src/harbor/scheduler.py"
        assert q_map["q06"].alternatives[0]["symbol"] == "MAX_DISPATCH_RETRIES"
        assert q_map["q06"].alternatives[0]["max_retries"] == str(
            scheduler_defs["MAX_DISPATCH_RETRIES"]
        )


def test_ref007_scenario_instantiation_and_custom_rejection(tmp_path: Path) -> None:
    scn = get_scenario(REF007_SCENARIO)
    assert scn.support_status == "supported"
    assert scn.primary_family == "C"
    assert scn.catalog_entries[0].support_status == "supported"

    r1 = load_builtin_dataset("ref007-python-r1-v1")
    inst = instantiate_scenario(REF007_SCENARIO, r1)
    assert inst.dimensions == {
        "snapshot": "ref007-python-r1-v1",
        "repository_id": "harbor-routing",
        "revision": "r1",
        "programming_language": "python",
        "size_band": "tiny",
        "dependency_depth_class": "three_files_plus",
    }
    with pytest.raises(ScenarioError, match="contradict"):
        instantiate_scenario(REF007_SCENARIO, r1, dimensions={"revision": "r2"})

    # Mutated/custom dataset rejected for scenario execution
    tampered = replace(
        r1,
        questions=(replace(r1.questions[0], text="Changed text?"), *r1.questions[1:]),
    )
    with pytest.raises(ScenarioError, match="curated code snapshot"):
        instantiate_scenario(REF007_SCENARIO, tampered)


def test_code_suite_offline_execution_and_determinism(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    suite_def = get_suite("code")
    assert suite_def.version == "1.0.0"
    assert [e.entry_id for e in suite_def.entries] == list(CODE_DATASETS)
    assert sum(e.expected_observations() for e in suite_def.entries) == 192

    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    with block_network_sockets(monkeypatch), _forbid_code_execution(monkeypatch):
        res1: SuiteRunResult = run_suite("code", out1, evaluate=True)
        res2: SuiteRunResult = run_suite("code", out2, evaluate=True)

    assert len(res1.entries) == 3
    assert sum(e.configured_observations for e in res1.entries) == 192
    assert sum(e.completed_observations for e in res1.entries) == 192
    assert not (out1 / "language").exists()
    assert not (out1 / "code").exists()

    summary1 = _read_json(res1.summary_path)
    summary2 = _read_json(res2.summary_path)
    assert summary1["entry_count"] == summary2["entry_count"] == 3
    for e1, e2 in zip(
        map(as_object, as_array(summary1["entries"])),
        map(as_object, as_array(summary2["entries"])),
        strict=True,
    ):
        assert e1["entry_id"] == e2["entry_id"]
        assert e1["definition_fingerprint"] == e2["definition_fingerprint"]
        assert e1["instance_fingerprint"] == e2["instance_fingerprint"]

    for entry, entry2 in zip(res1.entries, res2.entries, strict=True):
        entry_dir = out1 / entry.entry_id
        assert entry.evaluation_status == "evaluated_v2"
        assert not (entry_dir / "language").exists()
        assert (entry_dir / "evaluation" / "evaluation.json").is_file()
        assert (entry_dir / "evaluation" / "evaluation.md").is_file()
        rep_path = entry_dir / "code" / "code-report.json"
        md_path = entry_dir / "code" / "code-report.md"
        assert rep_path.is_file() and md_path.is_file()

        rep = _read_json(rep_path)
        rep2 = _read_json(out2 / entry2.entry_id / "code" / "code-report.json")
        b1 = as_object(rep["bindings"])
        b2 = as_object(rep2["bindings"])
        assert b1["deterministic_content_sha256"] == b2["deterministic_content_sha256"]
        assert b1["snapshot_sha256"] == b2["snapshot_sha256"]
        assert rep["population"] == rep2["population"]
        for field in ("strategy_summaries", "hybrid_route_summaries", "category_summaries"):
            s_list1 = [as_object(item) for item in as_array(rep[field])]
            s_list2 = [as_object(item) for item in as_array(rep2[field])]
            assert len(s_list1) == len(s_list2)
            for s1, s2 in zip(s_list1, s_list2, strict=True):
                for key in (
                    "strategy_id",
                    "effective_route",
                    "category",
                    "population",
                    "rates",
                    "joint_exact_sufficiency",
                    "legacy_eval_v2",
                ):
                    assert s1[key] == s2[key]
        assert rep["schema"] == "contextra.code-report/1"
        pop = as_object(rep["population"])
        assert pop["scheduled"] == 64
        assert pop["answerable"] == 48
        assert pop["unanswerable"] == 16
        assert as_object(rep["scope"])["prompt_alignment"] == "canonical"

        # Primary full_context fits cleanly inside 8192 window without truncation
        raw_res = _read_json(entry.result_path)
        fc_rows = [
            as_object(o)
            for o in as_array(raw_res["observations"])
            if as_object(o)["strategy_id"] == "full_context"
        ]
        assert len(fc_rows) == 16
        ds_entry = load_builtin_dataset(entry.entry_id)
        for fc in fc_rows:
            assert fc["status"] == "completed"
            deliv = as_object(fc["delivered_context"])
            segs = [as_object(s) for s in as_array(deliv["segments"])]
            assert [s["document_id"] for s in segs] == [d.id for d in ds_entry.corpus]
            for seg, doc in zip(segs, ds_entry.corpus, strict=True):
                assert seg["char_start"] == 0 and seg["char_end"] == len(doc.text)
            budget = as_object(fc["budget_check"])
            assert budget["method"] == "utf8-bytes-div4-v1"
            assert budget["compatible"] is True
            assert (
                int(as_number(budget["estimated_prompt_tokens"]))
                + int(as_number(budget["max_output_tokens"]))
                <= 8192
            )

        # Verify Hybrid effective route disclosure is preserved
        assert len(as_array(rep["hybrid_route_summaries"])) >= 1

    # Unevaluated run omits evaluation and code reports cleanly
    out_uneval = tmp_path / "uneval"
    with block_network_sockets(monkeypatch):
        uneval = run_suite("code", out_uneval, evaluate=False)
    for entry in uneval.entries:
        assert entry.evaluation_status == "omitted_evaluation_not_requested"
        assert not (out_uneval / entry.entry_id / "code").exists()
        assert not (out_uneval / entry.entry_id / "evaluation").exists()


def test_small_window_incompatibility_hybrid_routes_and_cag(tmp_path: Path) -> None:
    ds_name = "ref007-python-r1-v1"
    # Small budget proves incompatibility without truncation + Hybrid lexical fallback route
    small_cfg = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": ds_name},
            "strategies": {"enabled": ["full_context", "lexical_rag", "hybrid", "cag"]},
            "budget": {"context_window_tokens": 1200},
            "hybrid": {"full_context_max_tokens": 100},
            "rag": {"top_k": 2},
            "prompt": {"instructions": CODE_SYSTEM_PROMPT},
            "provider": {"kind": "offline"},
        }
    )
    small_res = run_experiment(small_cfg, output_dir=tmp_path / "small")
    obs = rows(small_res)
    fc = [o for o in obs if o["strategy_id"] == "full_context"]
    cag = [o for o in obs if o["strategy_id"] == "cag"]
    rag = [o for o in obs if o["strategy_id"] == "lexical_rag"]
    hyb = [o for o in obs if o["strategy_id"] == "hybrid"]
    assert all(o["status"] == "incompatible" for o in fc)
    assert all(o["status"] == "incompatible" for o in cag)
    assert all(o["status"] == "completed" for o in rag)
    assert all(
        o["status"] == "completed" and as_object(o["routing"])["route"] == "lexical_rag"
        for o in hyb
    )

    # Large budget proves Hybrid full_context route and CAG compatibility
    big_cfg = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": ds_name},
            "strategies": {"enabled": ["hybrid", "cag"]},
            "budget": {"context_window_tokens": 8192},
            "hybrid": {"full_context_max_tokens": 4000},
            "prompt": {"instructions": CODE_SYSTEM_PROMPT},
            "provider": {"kind": "offline"},
        }
    )
    big_res = run_experiment(big_cfg, output_dir=tmp_path / "big")
    big_obs = rows(big_res)
    assert all(
        as_object(o["routing"])["route"] == "full_context"
        for o in big_obs
        if o["strategy_id"] == "hybrid"
    )
    assert all(o["status"] == "completed" for o in big_obs if o["strategy_id"] == "cag")

    # Verify zero-denominator "unavailable" state on pure-incompatible full_context rows
    small_path = tmp_path / "small" / str(small_res.run["run_id"]) / "result.json"
    ds = load_builtin_dataset(ds_name)
    rp = load_builtin_reference_profile(ds_name, dataset=ds)
    cp = load_builtin_code_profile(ds_name, dataset=ds, reference_profile=rp)
    small_report = derive_code_report(small_path, dataset=ds, reference_profile=rp, code_profile=cp)
    small_json = small_report.to_dict()
    fc_sum = next(
        as_object(s)
        for s in as_array(small_json["strategy_summaries"])
        if as_object(s)["strategy_id"] == "full_context"
    )
    acc_cell = as_object(as_object(fc_sum["rates"])["completed_answerable_exact_accuracy"])
    assert acc_cell["state"] == "unavailable"
    assert acc_cell["denominator"] == 0


def _make_counterfactual_bundle(tmp_path: Path) -> dict[str, Any]:
    """Build a 4-category schema-2 test bundle + canary strings to test outcomes and leakage."""
    ds_dir = tmp_path / "cf_ds"
    ds_dir.mkdir(parents=True, exist_ok=True)
    docs_spec = [
        (
            "src/CANARY_SECRET_PATH.py",
            "python",
            "source",
            'CANARY_SOURCE_LINE = "CANARY_SECRET_VAL"\n',
        ),
        ("src/helper.py", "python", "source", 'PART_ONE = "FirstVal"\n'),
        ("src/main.py", "python", "source", 'PART_TWO = "SecondVal"\n'),
    ]
    doc_texts = {p: t for p, _, _, t in docs_spec}
    docs_lines = []
    inv = []
    for p, lang, role, txt in docs_spec:
        digest = hashlib.sha256(txt.encode("utf-8")).hexdigest()
        meta = {
            "repository_id": "cf-repo",
            "revision": "r1",
            "programming_language": lang,
            "file_role": role,
            "license": "Apache-2.0",
            "source_sha256": digest,
        }
        docs_lines.append(json.dumps({"id": p, "text": txt, "title": p, "metadata": meta}))
        inv.append({"path": p, **meta})

    manifest = {
        "schema_version": 2,
        "dataset_id": "CANARY_DATASET_ID_9911",
        "version": "1.0.0",
        "title": "Counterfactual Bundle",
        "description": "Test-only code fixture.",
        "license": "Apache-2.0",
        "provenance": "Test fixture",
        "language": "en",
        "files": {
            "documents": "documents.jsonl",
            "questions": "questions.jsonl",
            "annotations": "annotations.jsonl",
        },
    }
    (ds_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (ds_dir / "documents.jsonl").write_text("\n".join(docs_lines) + "\n", encoding="utf-8")
    q_specs = [
        (
            "CANARY_Q1_ID",
            "exact_lookup",
            True,
            ["value"],
            [{"value": "CANARY_SECRET_VAL"}],
            ["CANARY_SECRET_VAL"],
            "CANARY_RATIONALE_Q1",
            "Question CANARY_Q1_TEXT? Return key value.",
        ),
        (
            "q2",
            "semantic_retrieval",
            True,
            ["part"],
            [{"part": "FirstVal"}],
            ["FirstVal"],
            "CANARY_RATIONALE_Q2",
            "Which helper part? Return key part.",
        ),
        (
            "q3",
            "cross_file_reasoning",
            True,
            ["combo"],
            [{"combo": "FirstVal+SecondVal"}],
            ["FirstVal+SecondVal"],
            "CANARY_RATIONALE_Q3",
            "Combine helper and main. Return key combo.",
        ),
        (
            "q4",
            "implementation_understanding",
            False,
            ["out"],
            [],
            [],
            "CANARY_RATIONALE_Q4",
            "External hook output? Return key out.",
        ),
        (
            "q5",
            "semantic_retrieval",
            False,
            ["token"],
            [],
            [],
            "CANARY_RATIONALE_Q5",
            "Absent token algorithm? Return key token.",
        ),
    ]
    (ds_dir / "questions.jsonl").write_text(
        "\n".join(json.dumps({"id": qid, "text": qtxt}) for qid, _, _, _, _, _, _, qtxt in q_specs)
        + "\n",
        encoding="utf-8",
    )
    ann_objs = [
        {
            "question_id": "CANARY_Q1_ID",
            "answerable": True,
            "category": "exact_lookup",
            "expected_answers": ["CANARY_SECRET_VAL"],
            "evidence": [
                {
                    "document_id": "src/CANARY_SECRET_PATH.py",
                    "passage_id": "src/CANARY_SECRET_PATH.py#1",
                    "quote": 'CANARY_SOURCE_LINE = "CANARY_SECRET_VAL"',
                }
            ],
        },
        {
            "question_id": "q2",
            "answerable": True,
            "category": "semantic_retrieval",
            "expected_answers": ["FirstVal"],
            "evidence": [
                {
                    "document_id": "src/helper.py",
                    "passage_id": "src/helper.py#1",
                    "quote": 'PART_ONE = "FirstVal"',
                }
            ],
        },
        {
            "question_id": "q3",
            "answerable": True,
            "category": "cross_file_reasoning",
            "expected_answers": ["FirstVal+SecondVal"],
            "evidence": [
                {
                    "document_id": "src/helper.py",
                    "passage_id": "src/helper.py#1",
                    "quote": 'PART_ONE = "FirstVal"',
                },
                {
                    "document_id": "src/main.py",
                    "passage_id": "src/main.py#1",
                    "quote": 'PART_TWO = "SecondVal"',
                },
            ],
        },
        {
            "question_id": "q4",
            "answerable": False,
            "category": "implementation_understanding",
            "expected_answers": [],
            "evidence": [],
        },
        {
            "question_id": "q5",
            "answerable": False,
            "category": "semantic_retrieval",
            "expected_answers": [],
            "evidence": [],
        },
    ]
    (ds_dir / "annotations.jsonl").write_text(
        "\n".join(json.dumps(a) for a in ann_objs) + "\n", encoding="utf-8"
    )
    ds = load_dataset(ds_dir)
    ds_ident = DatasetIdentity.from_dataset(ds).to_dict()
    ref_obj = {
        "schema": "contextra.reference-profile/2",
        "profile_id": "cf-ref",
        "revision": 1,
        "dataset": ds_ident,
        "provenance": {"author": "Test", "basis": "Counterfactual unit/integration fixture"},
        "questions": [
            {
                "question_id": "CANARY_Q1_ID",
                "components": [
                    {"component_id": "c1", "variants": ["CANARY_SECRET_VAL"], "gold_refs": [1]}
                ],
                "sufficient_routes": [
                    {
                        "route_id": "r1",
                        "groups": [
                            {
                                "group_id": "g1",
                                "atoms": [
                                    {
                                        "atom_id": "a1",
                                        "document_id": "src/CANARY_SECRET_PATH.py",
                                        "passage_id": "src/CANARY_SECRET_PATH.py#1",
                                        "char_start": 0,
                                        "char_end": len(
                                            doc_texts["src/CANARY_SECRET_PATH.py"].strip()
                                        ),
                                        "quote": doc_texts["src/CANARY_SECRET_PATH.py"].strip(),
                                    }
                                ],
                            }
                        ],
                    }
                ],
            },
            {
                "question_id": "q2",
                "components": [{"component_id": "c1", "variants": ["FirstVal"], "gold_refs": [1]}],
                "sufficient_routes": [
                    {
                        "route_id": "r1",
                        "groups": [
                            {
                                "group_id": "g1",
                                "atoms": [
                                    {
                                        "atom_id": "a1",
                                        "document_id": "src/helper.py",
                                        "passage_id": "src/helper.py#1",
                                        "char_start": 0,
                                        "char_end": len(doc_texts["src/helper.py"].strip()),
                                        "quote": doc_texts["src/helper.py"].strip(),
                                    }
                                ],
                            }
                        ],
                    }
                ],
            },
            {
                "question_id": "q3",
                "components": [
                    {"component_id": "c1", "variants": ["FirstVal+SecondVal"], "gold_refs": [1, 2]}
                ],
                "sufficient_routes": [
                    {
                        "route_id": "r1",
                        "groups": [
                            {
                                "group_id": "g1",
                                "atoms": [
                                    {
                                        "atom_id": "a1",
                                        "document_id": "src/helper.py",
                                        "passage_id": "src/helper.py#1",
                                        "char_start": 0,
                                        "char_end": len(doc_texts["src/helper.py"].strip()),
                                        "quote": doc_texts["src/helper.py"].strip(),
                                    }
                                ],
                            },
                            {
                                "group_id": "g2",
                                "atoms": [
                                    {
                                        "atom_id": "a1",
                                        "document_id": "src/main.py",
                                        "passage_id": "src/main.py#1",
                                        "char_start": 0,
                                        "char_end": len(doc_texts["src/main.py"].strip()),
                                        "quote": doc_texts["src/main.py"].strip(),
                                    }
                                ],
                            },
                        ],
                    }
                ],
            },
            {"question_id": "q4", "components": []},
            {"question_id": "q5", "components": []},
        ],
    }
    ref_path = ds_dir / "profile.json"
    ref_path.write_text(json.dumps(ref_obj), encoding="utf-8")
    rp = load_reference_profile(ref_path, dataset=ds)
    code_obj = {
        "schema": "contextra.code-profile/1",
        "profile_id": "cf-code",
        "revision": 1,
        "dataset": ds_ident,
        "reference_profile": {
            "schema": "contextra.reference-profile/2",
            "profile_id": rp.profile_id,
            "revision": rp.revision,
            "fingerprint": rp.fingerprint,
        },
        "repository": {
            "repository_id": "cf-repo",
            "revision": "r1",
            "snapshot_sha256": compute_snapshot_sha256(inv),
        },
        "provenance": {"author": "Test", "basis": "Counterfactual", "review_status": "provisional"},
        "questions": [
            {
                "question_id": qid,
                "category": cat,
                "answer_keys": keys,
                "alternatives": alts,
                "rationale": rat,
            }
            for qid, cat, _, keys, alts, _, rat, _ in q_specs
        ],
    }
    code_path = ds_dir / "code-profile.json"
    code_path.write_text(json.dumps(code_obj), encoding="utf-8")
    cp = load_code_profile(code_path, dataset=ds, reference_profile=rp)
    return {"dir": ds_dir, "dataset": ds, "ref_profile": rp, "code_profile": cp}


def test_counterfactual_metrics_hand_worked_and_canary_isolation(tmp_path: Path) -> None:
    bundle = _make_counterfactual_bundle(tmp_path)
    cfg = ExperimentConfig.from_dict(
        {
            "dataset": {"path": str(bundle["dir"])},
            "strategies": {"enabled": ["full_context", "lexical_rag"]},
            "rag": {"top_k": 1},
            "prompt": {"instructions": "CANARY_PROMPT_TOKEN_8877"},
            "provider": {"authorize_injected_provider": True},
        }
    )

    def _cf_behavior(req: GenerationRequest) -> GenerationResponse:
        msg = req.user
        # Evidence-dependent synthetic response on delivered prompt text only
        if "CANARY_Q1_TEXT?" in msg:
            if "CANARY_SECRET_VAL" in msg:
                return GenerationResponse(text='{"value": "CANARY_SECRET_VAL"}')
            return GenerationResponse(text='```json\n{"value": "CANARY_SECRET_VAL"}\n```')
        if "Which helper part?" in msg:
            return GenerationResponse(text='{"part": "WrongVal"}')
        if "Combine helper and main." in msg:
            return GenerationResponse(text="INSUFFICIENT_INFORMATION")
        if "External hook output?" in msg:
            return GenerationResponse(text="INSUFFICIENT_INFORMATION")
        return GenerationResponse(text='{"token": "FAKE"}')

    provider = RecordingProvider(cfg, behavior=_cf_behavior)
    result = run_experiment(cfg, output_dir=tmp_path / "cf_runs", provider=provider)
    result_path = tmp_path / "cf_runs" / str(result.run["run_id"]) / "result.json"

    # Execution isolation: neither rationale nor code-profile answer_keys/structure touched requests
    for call in provider.calls:
        for rat in ("CANARY_RATIONALE_Q1", "CANARY_RATIONALE_Q3", "CANARY_RATIONALE_Q5"):
            assert rat not in call.system and rat not in call.user

    report = derive_code_report(
        result_path,
        dataset=bundle["dataset"],
        reference_profile=bundle["ref_profile"],
        code_profile=bundle["code_profile"],
    )
    verified = verify_code_report(
        report,
        result_path,
        dataset=bundle["dataset"],
        reference_profile=bundle["ref_profile"],
        code_profile=bundle["code_profile"],
    )
    assert verified.content_sha256 == report.content_sha256

    rep_dict = report.to_dict()
    by_strat = {
        as_string(as_object(s)["strategy_id"]): as_object(s)
        for s in as_array(rep_dict["strategy_summaries"])
    }
    fc_rates = as_object(by_strat["full_context"]["rates"])
    # On full_context:
    # - Q1: exact_match (sufficient)
    # - Q2: exact_mismatch
    # - Q3: unjustified_abstention (sentinel)
    # - Q4: justified_abstention (sentinel)
    # - Q5: non_abstention_on_unanswerable (valid JSON)
    # Answerable exact accuracy: 1 / 3; unanswerable abstention: 1 / 2;
    # Format invalid: 0 / 3 (3 non-sentinel rows).
    assert as_object(fc_rates["completed_answerable_exact_accuracy"])["numerator"] == 1
    assert as_object(fc_rates["completed_answerable_exact_accuracy"])["denominator"] == 3
    assert as_object(fc_rates["completed_unanswerable_abstention_rate"])["numerator"] == 1
    assert as_object(fc_rates["completed_unanswerable_abstention_rate"])["denominator"] == 2
    assert as_object(fc_rates["format_invalid_rate"])["numerator"] == 0
    assert as_object(fc_rates["format_invalid_rate"])["denominator"] == 3
    assert as_object(fc_rates["completed_answerable_exact_accuracy"])["value"] == pytest.approx(
        float(Fraction(1, 3))
    )

    # On lexical_rag with top_k=1, retrieving the wrong chunk produces a fenced JSON
    # invalid_format outcome (1 invalid out of 3 non-sentinel rows).
    rag_counts = as_object(as_object(by_strat["lexical_rag"]["population"])["outcome_counts"])
    assert sum(int(v) for v in rag_counts.values() if isinstance(v, int)) == 5

    # Safe export canary verification on BOTH code-report and standard restricted export bundle
    comp_dir = tmp_path / "code_out"
    write_code_report(report, comp_dir)
    code_json_text = (comp_dir / "code-report.json").read_text(encoding="utf-8")
    code_md_text = (comp_dir / "code-report.md").read_text(encoding="utf-8")
    bundle_dir = tmp_path / "bundle_out"
    proj = project_run(
        result_path,
        dataset=bundle["dataset"],
        evaluator="eval-v2",
        profile=bundle["ref_profile"],
        evaluation=evaluate_result(
            result_path,
            dataset=bundle["dataset"],
            profile=bundle["ref_profile"],
            evaluator="eval-v2",
        ),
    )
    write_export_bundle(proj, bundle_dir)
    bundle_blobs = [
        p.read_text(encoding="utf-8") for p in sorted(bundle_dir.rglob("*")) if p.is_file()
    ]

    forbidden_canaries = (
        "CANARY_SECRET_PATH",
        "CANARY_SOURCE_LINE",
        "CANARY_SECRET_VAL",
        "CANARY_DATASET_ID_9911",
        "CANARY_Q1_ID",
        "CANARY_Q1_TEXT",
        "CANARY_RATIONALE_Q1",
        "CANARY_RATIONALE_Q5",
        "CANARY_PROMPT_TOKEN_8877",
    )
    for blob in [code_json_text, code_md_text, *bundle_blobs]:
        for canary in forbidden_canaries:
            assert canary not in blob, f"Canary leaked into exported artifact: {canary}"


def test_verify_code_report_rejects_tamper_wrong_revision_and_symlinks(tmp_path: Path) -> None:
    r1 = load_builtin_dataset("ref007-python-r1-v1")
    r2 = load_builtin_dataset("ref007-python-r2-v1")
    rp1 = load_builtin_reference_profile("ref007-python-r1-v1", dataset=r1)
    rp2 = load_builtin_reference_profile("ref007-python-r2-v1", dataset=r2)
    cp1 = load_builtin_code_profile("ref007-python-r1-v1", dataset=r1, reference_profile=rp1)
    cp2 = load_builtin_code_profile("ref007-python-r2-v1", dataset=r2, reference_profile=rp2)

    cfg = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "ref007-python-r1-v1"},
            "strategies": {"enabled": ["full_context"]},
            "prompt": {"instructions": CODE_SYSTEM_PROMPT},
            "provider": {"kind": "offline"},
        }
    )
    res = run_experiment(cfg, output_dir=tmp_path / "r1_run")
    res_path = tmp_path / "r1_run" / str(res.run["run_id"]) / "result.json"
    rep = derive_code_report(res_path, dataset=r1, reference_profile=rp1, code_profile=cp1)
    out_dir = tmp_path / "rep_dir"
    json_path = write_code_report(rep, out_dir)

    # Pre-existing directory rejected
    with pytest.raises(ReportingError):
        write_code_report(rep, out_dir)

    # Symlink file verification rejected
    link_path = tmp_path / "link-code-report.json"
    os.symlink(json_path, link_path)
    with pytest.raises(ReportingError):
        verify_code_report(link_path, res_path, dataset=r1, reference_profile=rp1, code_profile=cp1)

    # Tampered metric rejected
    raw = _read_json(json_path)
    raw["rows"] = []
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ReportingError, match="hash mismatch|contradicts"):
        verify_code_report(
            tampered_path, res_path, dataset=r1, reference_profile=rp1, code_profile=cp1
        )

    # Wrong revision verification rejected
    with pytest.raises((ReportingError, EvaluationError)):
        verify_code_report(json_path, res_path, dataset=r2, reference_profile=rp2, code_profile=cp2)

    # Repository revision digest distinguishes r1 vs r2 but ignores annotation revision bumps
    rep2 = derive_code_report(res_path, dataset=r1, reference_profile=rp1, code_profile=cp1)
    assert rep2.to_dict()["scope"] == rep.to_dict()["scope"]
    r2_cfg = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "ref007-python-r2-v1"},
            "strategies": {"enabled": ["full_context"]},
            "prompt": {"instructions": CODE_SYSTEM_PROMPT},
            "provider": {"kind": "offline"},
        }
    )
    res_r2 = run_experiment(r2_cfg, output_dir=tmp_path / "r2_run")
    res_r2_path = tmp_path / "r2_run" / str(res_r2.run["run_id"]) / "result.json"
    rep_r2 = derive_code_report(res_r2_path, dataset=r2, reference_profile=rp2, code_profile=cp2)
    s_r1 = as_object(rep.to_dict()["scope"])
    s_r2 = as_object(rep_r2.to_dict()["scope"])
    assert s_r1["repository_match_digest"] == s_r2["repository_match_digest"]
    assert s_r1["revision_match_digest"] != s_r2["revision_match_digest"]

    bumped_raw = cp1.to_dict()
    bumped_raw["revision"] = 2
    bumped_path = tmp_path / "cp1_v2.json"
    bumped_path.write_text(json.dumps(bumped_raw), encoding="utf-8")
    cp1_v2 = load_code_profile(bumped_path, dataset=r1, reference_profile=rp1)
    rep_v2 = derive_code_report(res_path, dataset=r1, reference_profile=rp1, code_profile=cp1_v2)
    assert (
        as_object(rep_v2.to_dict()["scope"])["revision_match_digest"]
        == s_r1["revision_match_digest"]
    )
    assert as_object(rep_v2.to_dict()["bindings"])["code_profile_revision"] == 2
    verify_code_report(rep_v2, res_path, dataset=r1, reference_profile=rp1, code_profile=cp1_v2)


def test_mixed_failures_zero_denominators_hardlinks_and_malicious_canary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Inert malicious-looking payload & comment canary + non-exec + hardlink/interruption checks
    mal_dir = tmp_path / "mal_ds"
    mal_dir.mkdir()
    mal_text = (
        "PAYLOAD = \"__import__('os').system('echo PWNED')\"\n"
        "# eval(compile('raise SystemExit(1)', 'x', 'exec'))\n"
    )
    mal_meta = {
        "repository_id": "mal-repo",
        "revision": "r1",
        "programming_language": "python",
        "file_role": "source",
        "license": "Apache-2.0",
        "source_sha256": hashlib.sha256(mal_text.encode("utf-8")).hexdigest(),
    }
    (mal_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "dataset_id": "mal-canary-v1",
                "version": "1.0.0",
                "title": "Inert Malicious Canary",
                "description": "Inert static payload check.",
                "license": "Apache-2.0",
                "provenance": "Test fixture",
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
    (mal_dir / "documents.jsonl").write_text(
        json.dumps(
            {"id": "src/evil.py", "text": mal_text, "title": "src/evil.py", "metadata": mal_meta}
        )
        + "\n",
        encoding="utf-8",
    )
    (mal_dir / "questions.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"id": "q1", "text": 'What is PAYLOAD? Return JSON with key "v".'}),
                json.dumps({"id": "q2", "text": 'What is MISSING? Return JSON with key "v".'}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (mal_dir / "annotations.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "question_id": "q1",
                        "answerable": True,
                        "category": "exact_lookup",
                        "expected_answers": ["payload"],
                        "evidence": [
                            {
                                "document_id": "src/evil.py",
                                "passage_id": "src/evil.py#1",
                                "quote": mal_text.strip(),
                            }
                        ],
                    }
                ),
                json.dumps(
                    {
                        "question_id": "q2",
                        "answerable": False,
                        "category": "exact_lookup",
                        "expected_answers": [],
                        "evidence": [],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    mal_ds = load_dataset(mal_dir)
    ds_ident = DatasetIdentity.from_dataset(mal_ds).to_dict()
    ref_path = mal_dir / "profile.json"
    ref_path.write_text(
        json.dumps(
            {
                "schema": "contextra.reference-profile/2",
                "profile_id": "mal-ref",
                "revision": 1,
                "dataset": ds_ident,
                "provenance": {"author": "Test", "basis": "Non-exec safety check"},
                "questions": [
                    {
                        "question_id": "q1",
                        "components": [
                            {"component_id": "c1", "variants": ["payload"], "gold_refs": [1]}
                        ],
                        "sufficient_routes": [
                            {
                                "route_id": "r1",
                                "groups": [
                                    {
                                        "group_id": "g1",
                                        "atoms": [
                                            {
                                                "atom_id": "a1",
                                                "document_id": "src/evil.py",
                                                "passage_id": "src/evil.py#1",
                                                "char_start": 0,
                                                "char_end": len(mal_text.strip()),
                                                "quote": mal_text.strip(),
                                            }
                                        ],
                                    }
                                ],
                            }
                        ],
                    },
                    {"question_id": "q2", "components": []},
                ],
            }
        ),
        encoding="utf-8",
    )
    mal_rp = load_reference_profile(ref_path, dataset=mal_ds)
    snap_sha = compute_snapshot_sha256([{"path": "src/evil.py", **mal_meta}])
    code_path = mal_dir / "code-profile.json"
    code_path.write_text(
        json.dumps(
            {
                "schema": "contextra.code-profile/1",
                "profile_id": "mal-code",
                "revision": 1,
                "dataset": ds_ident,
                "reference_profile": {
                    "schema": "contextra.reference-profile/2",
                    "profile_id": mal_rp.profile_id,
                    "revision": mal_rp.revision,
                    "fingerprint": mal_rp.fingerprint,
                },
                "repository": {
                    "repository_id": "mal-repo",
                    "revision": "r1",
                    "snapshot_sha256": snap_sha,
                },
                "provenance": {
                    "author": "Test",
                    "basis": "Safety test",
                    "review_status": "provisional",
                },
                "questions": [
                    {
                        "question_id": "q1",
                        "category": "exact_lookup",
                        "answer_keys": ["v"],
                        "alternatives": [{"v": mal_text.splitlines()[0]}],
                        "rationale": "Static canary literal.",
                    },
                    {
                        "question_id": "q2",
                        "category": "exact_lookup",
                        "answer_keys": ["v"],
                        "alternatives": [],
                        "rationale": "Absent symbol.",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    mal_cp = load_code_profile(code_path, dataset=mal_ds, reference_profile=mal_rp)
    mal_cfg = ExperimentConfig.from_dict(
        {
            "dataset": {"path": str(mal_dir)},
            "strategies": {"enabled": ["full_context"]},
            "prompt": {"instructions": CODE_SYSTEM_PROMPT},
            "provider": {"kind": "offline"},
        }
    )
    with _forbid_code_execution(monkeypatch):
        mal_res = run_experiment(mal_cfg, output_dir=tmp_path / "mal_run")
        mal_res_path = tmp_path / "mal_run" / str(mal_res.run["run_id"]) / "result.json"
        mal_rep = derive_code_report(
            mal_res_path, dataset=mal_ds, reference_profile=mal_rp, code_profile=mal_cp
        )

    # Hardlink rejection on custom code-profile and code-report inputs
    hard_cp = tmp_path / "hardlink-cp.json"
    os.link(code_path, hard_cp)
    with pytest.raises(EvaluationError):
        load_code_profile(hard_cp, dataset=mal_ds, reference_profile=mal_rp)

    mal_out = tmp_path / "mal_out"
    mal_rep_path = write_code_report(mal_rep, mal_out)
    hard_rep = tmp_path / "hardlink-rep.json"
    os.link(mal_rep_path, hard_rep)
    with pytest.raises(ReportingError):
        verify_code_report(
            hard_rep, mal_res_path, dataset=mal_ds, reference_profile=mal_rp, code_profile=mal_cp
        )

    # Mutated original source rejects matching report
    alt_dir = tmp_path / "mutated_src"
    alt_dir.mkdir()
    mut_text = mal_text + "# extra\n"
    mut_meta = {**mal_meta, "source_sha256": hashlib.sha256(mut_text.encode("utf-8")).hexdigest()}
    (alt_dir / "manifest.json").write_bytes((mal_dir / "manifest.json").read_bytes())
    (alt_dir / "documents.jsonl").write_text(
        json.dumps(
            {"id": "src/evil.py", "text": mut_text, "title": "src/evil.py", "metadata": mut_meta}
        )
        + "\n",
        encoding="utf-8",
    )
    (alt_dir / "questions.jsonl").write_bytes((mal_dir / "questions.jsonl").read_bytes())
    (alt_dir / "annotations.jsonl").write_bytes((mal_dir / "annotations.jsonl").read_bytes())
    mut_ds = load_dataset(alt_dir)
    with pytest.raises((ReportingError, EvaluationError)):
        verify_code_report(
            mal_rep_path,
            mal_res_path,
            dataset=mut_ds,
            reference_profile=mal_rp,
            code_profile=mal_cp,
        )

    # Controlled publication interruption leaves no partial final file or directory behind
    int_dir = tmp_path / "interrupted_out"

    def _interrupt_write(directory: int, name: str, data: bytes) -> None:
        if name.startswith("."):
            raise OSError("simulated disk full during temp file write")

    monkeypatch.setattr("contextra.language_report._write_new", _interrupt_write)
    with pytest.raises(ReportingError, match="failed to publish companion"):
        write_code_report(mal_rep, int_dir)
    assert not int_dir.exists()
    monkeypatch.undo()

    # 2. Mixed attempted failures & zero-denominator conditional rates
    cf_bundle = _make_counterfactual_bundle(tmp_path / "mixed_fail")
    mix_cfg = ExperimentConfig.from_dict(
        {
            "dataset": {"path": str(cf_bundle["dir"])},
            "strategies": {"enabled": ["full_context", "lexical_rag"]},
            "rag": {"top_k": 1},
            "prompt": {"instructions": CODE_SYSTEM_PROMPT},
            "provider": {"authorize_injected_provider": True},
        }
    )

    def _mixed_fail_behavior(req: GenerationRequest) -> GenerationResponse:
        if "CANARY_Q1_TEXT?" in req.user:
            raise ProviderError("timeout", diagnostic="simulated timeout after request attempt")
        if "Which helper part?" in req.user:
            return GenerationResponse(text='{"part": "FirstVal"}')
        if "Combine helper and main." in req.user:
            raise ProviderError("provider_error", diagnostic="simulated backend failure")
        return GenerationResponse(text="INSUFFICIENT_INFORMATION")

    fail_prov = RecordingProvider(mix_cfg, behavior=_mixed_fail_behavior)
    mix_res = run_experiment(mix_cfg, output_dir=tmp_path / "mix_run", provider=fail_prov)
    mix_res_path = tmp_path / "mix_run" / str(mix_res.run["run_id"]) / "result.json"
    mix_rep = derive_code_report(
        mix_res_path,
        dataset=cf_bundle["dataset"],
        reference_profile=cf_bundle["ref_profile"],
        code_profile=cf_bundle["code_profile"],
    )
    by_strat = {
        as_string(as_object(s)["strategy_id"]): as_object(s)
        for s in as_array(mix_rep.to_dict()["strategy_summaries"])
    }
    fc_sum = as_object(by_strat["full_context"])
    fc_pop = as_object(fc_sum["population"])
    fc_rates = as_object(fc_sum["rates"])
    # 3 answerable: q1 failed (attempted), q2 exact_match, q3 failed (attempted)
    assert fc_pop["failed"] == 2
    assert fc_pop["attempted"] == 5
    # Conditional accuracy excludes failed rows (1/1); scheduled yield retains all 3 (1/3)
    assert as_object(fc_rates["completed_answerable_exact_accuracy"])["numerator"] == 1
    assert as_object(fc_rates["completed_answerable_exact_accuracy"])["denominator"] == 1
    assert as_object(fc_rates["scheduled_answerable_success"])["numerator"] == 1
    assert as_object(fc_rates["scheduled_answerable_success"])["denominator"] == 3
    # Attempted failed rows still have sufficiency measured on Full Context (3/3)
    assert as_object(fc_rates["sufficiency_rate"])["numerator"] == 3
    assert as_object(fc_rates["sufficiency_rate"])["denominator"] == 3
    # Joint excludes non-completed failed rows (1/1)
    assert as_object(fc_rates["joint_exact_sufficient_rate"])["numerator"] == 1
    assert as_object(fc_rates["joint_exact_sufficient_rate"])["denominator"] == 1
    # Full Context retains no fabricated ranking metrics
    fc_rank = as_object(as_object(fc_sum["legacy_eval_v2"])["ranking"])
    assert as_array(fc_rank["by_cutoff"]) == []

    # Pure failure across completed answerable rows yields "unavailable" conditional accuracy
    zero_cfg = ExperimentConfig.from_dict(
        {
            "dataset": {"path": str(cf_bundle["dir"])},
            "strategies": {"enabled": ["full_context"]},
            "prompt": {"instructions": CODE_SYSTEM_PROMPT},
            "provider": {"authorize_injected_provider": True},
        }
    )

    def _all_fail(_: GenerationRequest) -> GenerationResponse:
        raise ProviderError("provider_error", diagnostic="all attempted fail")

    zero_res = run_experiment(
        zero_cfg, output_dir=tmp_path / "zero_run", provider=RecordingProvider(zero_cfg, _all_fail)
    )
    zero_path = tmp_path / "zero_run" / str(zero_res.run["run_id"]) / "result.json"
    zero_rep = derive_code_report(
        zero_path,
        dataset=cf_bundle["dataset"],
        reference_profile=cf_bundle["ref_profile"],
        code_profile=cf_bundle["code_profile"],
    )
    z_rates = as_object(as_object(as_array(zero_rep.to_dict()["strategy_summaries"])[0])["rates"])
    assert as_object(z_rates["completed_answerable_exact_accuracy"])["state"] == "unavailable"
    assert as_object(z_rates["completed_unanswerable_abstention_rate"])["state"] == "unavailable"
    assert as_object(z_rates["scheduled_answerable_success"])["numerator"] == 0
    assert as_object(z_rates["scheduled_answerable_success"])["denominator"] == 3
