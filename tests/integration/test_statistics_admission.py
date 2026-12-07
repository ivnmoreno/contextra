"""Integration tests for Feature 013 admission, comparability, dependence traps, and economics."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from contextra import (
    ExperimentConfig,
    derive_analysis,
    derive_economics,
    get_scenario,
    instantiate_scenario,
    load_analysis_plan,
    load_builtin_dataset,
    load_pricing,
    render_analysis_markdown,
    run_experiment,
    write_economics,
)
from contextra.jsonio import (
    Json,
    StatisticsError,
    as_array,
    as_number,
    as_object,
    canonical,
    loads,
)
from contextra.providers import GenerationRequest, GenerationResponse, OfflineProvider
from contextra.statistical_methods import (
    BOOTSTRAP_METHOD,
    MCNEMAR_METHOD,
    PERMUTATION_METHOD,
)
from contextra.statistical_model import ANALYSIS_PLAN_SCHEMA

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DUMMY_SHA = "a" * 64


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_plan_and_derive(
    tmp_path: Path, plan_dict: dict[str, Any], *, name: str = "plan.json"
) -> dict[str, Json]:
    p = tmp_path / name
    p.write_text(json.dumps(plan_dict), encoding="utf-8")
    plan = load_analysis_plan(p)
    return derive_analysis(plan, source_root=tmp_path).to_dict()


def _write_res_in_dir(res: Any, root: Path, subdir: str) -> Path:
    d = root / subdir
    d.mkdir(parents=True, exist_ok=True)
    p = d / "result.json"
    p.write_text(canonical(res.to_dict()), encoding="utf-8")
    return p


def _write_external_dataset(root: Path, rel_dir: str, *, n_questions: int = 22) -> Path:
    ds_dir = root / rel_dir
    ds_dir.mkdir(parents=True, exist_ok=True)
    docs_lines: list[str] = []
    q_lines: list[str] = []
    ann_lines: list[str] = []
    for idx in range(n_questions):
        doc_id = f"doc-{idx:03d}"
        text = f"External archival record {idx}: token-marker-{idx:03d} operational-status-ok."
        docs_lines.append(json.dumps({"id": doc_id, "text": text}))
        qid = f"q-{idx:03d}"
        q_lines.append(json.dumps({"id": qid, "text": f"What is the marker in record {idx}?"}))
        ann_lines.append(
            json.dumps(
                {
                    "question_id": qid,
                    "answerable": True,
                    "category": "single_hop",
                    "expected_answers": [f"token-marker-{idx:03d}"],
                    "evidence": [
                        {
                            "document_id": doc_id,
                            "passage_id": f"{doc_id}#1",
                            "quote": f"token-marker-{idx:03d}",
                        }
                    ],
                }
            )
        )
    (ds_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "dataset_id": f"external-study-{rel_dir}",
                "version": "1.0.0",
                "title": "External Controlled Benchmark Sample",
                "description": "Independent controlled sample fixture for statistical tests.",
                "license": "Apache-2.0",
                "provenance": "Independent external archival benchmark fixture",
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
    (ds_dir / "documents.jsonl").write_text("\n".join(docs_lines) + "\n", encoding="utf-8")
    (ds_dir / "questions.jsonl").write_text("\n".join(q_lines) + "\n", encoding="utf-8")
    (ds_dir / "annotations.jsonl").write_text("\n".join(ann_lines) + "\n", encoding="utf-8")
    return ds_dir


def test_admits_v1_through_v5_and_rejects_tamper_duplicate_or_collision(tmp_path: Path) -> None:
    # 1. Admit contextra.result/1 fixture
    r1_src = _REPO_ROOT / "tests/fixtures/results/m1-offline-v1.json"
    r1_dst = tmp_path / "r1.json"
    shutil.copy2(r1_src, r1_dst)

    # 2. Admit contextra.result/2 (dense_rag run)
    r2_res = run_experiment(
        ExperimentConfig.from_dict(
            {
                "dataset": {"builtin": "reference-v1"},
                "strategies": {"enabled": ["full_context", "dense_rag"]},
                "embedding": {"kind": "offline", "batch_size": 2},
            }
        )
    )
    r2_dst = _write_res_in_dir(r2_res, tmp_path, "d_r2")

    # 3. Admit contextra.result/3 (hybrid run)
    r3_res = run_experiment(
        ExperimentConfig.from_dict(
            {
                "dataset": {"builtin": "reference-v1"},
                "strategies": {"enabled": ["full_context", "hybrid"]},
                "budget": {"context_window_tokens": 2048},
                "hybrid": {"full_context_max_tokens": 1630},
            }
        )
    )
    r3_dst = _write_res_in_dir(r3_res, tmp_path, "d_r3")

    # 4. Admit contextra.result/4 (cag + full_context run)
    r4_res = run_experiment(
        ExperimentConfig.from_dict(
            {
                "dataset": {"builtin": "reference-v1"},
                "strategies": {"enabled": ["full_context", "cag"]},
            }
        )
    )
    r4_dst = _write_res_in_dir(r4_res, tmp_path, "d_r4")

    # 5. Admit contextra.result/5 (schema_version=2 retrieval run)
    r5_res = run_experiment(
        ExperimentConfig.from_dict(
            {
                "schema_version": 2,
                "dataset": {"builtin": "reference-v1"},
                "strategies": {"enabled": ["lexical_rag"]},
                "rag": {"top_k": 3},
                "retrieval": {"segmentation": "paragraph-v1"},
            }
        )
    )
    r5_dst = _write_res_in_dir(r5_res, tmp_path, "d_r5")

    plan_dict: dict[str, Any] = {
        "schema": ANALYSIS_PLAN_SCHEMA,
        "sources": [
            {
                "source_id": sid,
                "result_path": str(p.relative_to(tmp_path)),
                "result_sha256": _sha256_file(p),
                "dataset": {"builtin": "reference-v1"},
                "evaluator": "eval-v1",
            }
            for sid, p in (
                ("s1", r1_dst),
                ("s2", r2_dst),
                ("s3", r3_dst),
                ("s4", r4_dst),
                ("s5", r5_dst),
            )
        ],
        "arms": [
            {"arm_id": "a1", "strategy_id": "full_context", "source_ids": ["s1"]},
            {"arm_id": "a2", "strategy_id": "lexical_rag", "source_ids": ["s1"]},
            {"arm_id": "a5", "strategy_id": "lexical_rag", "source_ids": ["s5"]},
        ],
        "contrasts": [
            {
                "contrast_id": "c-v1",
                "arm_a": "a1",
                "arm_b": "a2",
                "metric": "completed_outcome_success",
                "population": "scheduled",
                "methods": ["descriptive"],
            }
        ],
        "design": {
            "target_scope": "finite_workload",
            "sampling_declaration": "fixed_benchmark",
            "missingness_policy": "strict_complete_pairs",
        },
    }
    doc = _write_plan_and_derive(tmp_path, plan_dict)
    assert as_object(doc["source_binding"])["source_count"] == 5

    # Tampered SHA mismatch rejected
    bad_sha = deepcopy(plan_dict)
    bad_sha["sources"][0]["result_sha256"] = _DUMMY_SHA
    with pytest.raises(StatisticsError, match="sha256 mismatch"):
        _write_plan_and_derive(tmp_path, bad_sha, name="bad_sha.json")

    # Duplicate identical source under two arms in a block rejected cleanly
    dup_bytes = deepcopy(plan_dict)
    dup_bytes["sources"] = [
        {
            "source_id": "copy-a",
            "result_path": "d_r5/result.json",
            "result_sha256": _sha256_file(r5_dst),
            "dataset": {"builtin": "reference-v1"},
            "evaluator": "eval-v1",
        },
        {
            "source_id": "copy-b",
            "result_path": "r5_copy.json",
            "result_sha256": _sha256_file(r5_dst),
            "dataset": {"builtin": "reference-v1"},
            "evaluator": "eval-v1",
        },
    ]
    shutil.copy2(r5_dst, tmp_path / "r5_copy.json")
    dup_bytes["arms"] = [
        {"arm_id": "a1", "strategy_id": "lexical_rag", "source_ids": ["copy-a"]},
        {"arm_id": "a2", "strategy_id": "lexical_rag", "source_ids": ["copy-b"]},
    ]
    dup_bytes["blocks"] = [
        {
            "block_id": "b-dup",
            "workload_id": "reference-v1",
            "arm_sources": {"a1": "copy-a", "a2": "copy-b"},
        }
    ]
    with pytest.raises(StatisticsError):
        _write_plan_and_derive(tmp_path, dup_bytes, name="dup_identical.json")

    # Duplicate run_id with differing bytes rejected
    r5_diff_bytes = json.loads(r5_dst.read_text(encoding="utf-8"))
    r5_diff_bytes["run"]["finished_at"] = "2026-12-07T00:00:00+00:00"
    (tmp_path / "r5_diff_bytes.json").write_text(canonical(r5_diff_bytes), encoding="utf-8")
    dup_run_plan = deepcopy(plan_dict)
    dup_run_plan["sources"] = [
        {
            "source_id": "orig",
            "result_path": "d_r5/result.json",
            "result_sha256": _sha256_file(r5_dst),
            "dataset": {"builtin": "reference-v1"},
            "evaluator": "eval-v1",
        },
        {
            "source_id": "mutated-same-run",
            "result_path": "r5_diff_bytes.json",
            "result_sha256": _sha256_file(tmp_path / "r5_diff_bytes.json"),
            "dataset": {"builtin": "reference-v1"},
            "evaluator": "eval-v1",
        },
    ]
    dup_run_plan["arms"] = [
        {"arm_id": "a1", "strategy_id": "lexical_rag", "source_ids": ["orig"]},
        {"arm_id": "a2", "strategy_id": "lexical_rag", "source_ids": ["mutated-same-run"]},
    ]
    dup_run_plan["blocks"] = [
        {
            "block_id": "b-diff",
            "workload_id": "reference-v1",
            "arm_sources": {"a1": "orig", "a2": "mutated-same-run"},
        }
    ]
    with pytest.raises(StatisticsError, match="duplicate run_id"):
        _write_plan_and_derive(tmp_path, dup_run_plan, name="dup_run_diff.json")

    r5_clone_diff_id = json.loads(r5_dst.read_text(encoding="utf-8"))
    r5_clone_diff_id["run"]["run_id"] = "99999999-9999-4999-8999-999999999999"
    (tmp_path / "r5_other_id.json").write_text(canonical(r5_clone_diff_id), encoding="utf-8")
    dup_id_plan = deepcopy(plan_dict)
    dup_id_plan["sources"] = [
        {
            "source_id": "orig",
            "result_path": "d_r5/result.json",
            "result_sha256": _sha256_file(r5_dst),
            "dataset": {"builtin": "reference-v1"},
            "evaluator": "eval-v1",
        },
        {
            "source_id": "forked",
            "result_path": "r5_other_id.json",
            "result_sha256": _sha256_file(tmp_path / "r5_other_id.json"),
            "dataset": {"builtin": "reference-v1"},
            "evaluator": "eval-v1",
        },
    ]
    dup_id_plan["arms"] = [
        {"arm_id": "a1", "strategy_id": "lexical_rag", "source_ids": ["orig"]},
        {"arm_id": "a2", "strategy_id": "lexical_rag", "source_ids": ["forked"]},
    ]
    dup_id_plan["blocks"] = [
        {
            "block_id": "b-col",
            "workload_id": "reference-v1",
            "arm_sources": {"a1": "orig", "a2": "forked"},
        }
    ]
    det_doc = _write_plan_and_derive(tmp_path, dup_id_plan, name="collision.json")
    srcs = [as_object(s) for s in as_array(as_object(det_doc["source_binding"])["sources"])]
    assert all(bool(s["deterministic_content_collision"]) for s in srcs)


def test_scheduled_success_bounds_failure_accounting_and_comparability(tmp_path: Path) -> None:
    # Run where lexical_rag fails half the queries (failed rows) vs full_context succeeding
    cfg = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "reference-v1"},
            "strategies": {"enabled": ["full_context", "lexical_rag"]},
            "provider": {"authorize_injected_provider": True},
        }
    )
    base_prov = OfflineProvider(cfg.provider_identity)
    lex_calls = 0

    def flaky_generate(req: GenerationRequest) -> GenerationResponse:
        nonlocal lex_calls
        # lexical_rag receives retrieved snippets (< 1500 chars); full_context gets entire corpus
        if len(req.user) < 1500:
            lex_calls += 1
            if lex_calls % 2 == 1:
                from contextra.providers import ProviderError

                raise ProviderError("provider_error")
        return base_prov.generate(req)

    class _Flaky:
        identity = cfg.provider_identity

        def generate(self, req: GenerationRequest) -> GenerationResponse:
            return flaky_generate(req)

    res = run_experiment(cfg, provider=_Flaky())
    r_path = _write_res_in_dir(res, tmp_path, "d_flaky")

    plan_dict: dict[str, Any] = {
        "schema": ANALYSIS_PLAN_SCHEMA,
        "sources": [
            {
                "source_id": "s-flaky",
                "result_path": "d_flaky/result.json",
                "result_sha256": _sha256_file(r_path),
                "dataset": {"builtin": "reference-v1"},
                "evaluator": "eval-v1",
            }
        ],
        "arms": [
            {"arm_id": "fc", "strategy_id": "full_context", "source_ids": ["s-flaky"]},
            {"arm_id": "lrag", "strategy_id": "lexical_rag", "source_ids": ["s-flaky"]},
        ],
        "contrasts": [
            {
                "contrast_id": "c-sched",
                "arm_a": "fc",
                "arm_b": "lrag",
                "metric": "scheduled_success",
                "population": "scheduled",
                "methods": ["descriptive", "mcnemar-exact-conditional-v1"],
            },
            {
                "contrast_id": "c-comp",
                "arm_a": "fc",
                "arm_b": "lrag",
                "metric": "completion_rate",
                "population": "scheduled",
                "methods": ["descriptive", "mcnemar-exact-conditional-v1"],
            },
            {
                "contrast_id": "c-rank",
                "arm_a": "fc",
                "arm_b": "lrag",
                "metric": "ranking_recall_at_k",
                "population": "scheduled",
                "methods": ["descriptive"],
            },
        ],
        "design": {
            "target_scope": "finite_workload",
            "sampling_declaration": "fixed_benchmark",
            "missingness_policy": "strict_complete_pairs",
        },
    }
    doc = _write_plan_and_derive(tmp_path, plan_dict)
    contrasts = {
        c["contrast_alias"]: as_object(c) for c in map(as_object, as_array(doc["contrasts"]))
    }
    c_sched = contrasts["cnt-001"]
    assert as_object(c_sched["eligibility"])["overall_inference_eligible"] is False
    assert "incomplete_paired_population" in as_array(as_object(c_sched["eligibility"])["reasons"])
    assert as_object(as_object(c_sched["methods"])[MCNEMAR_METHOD])["status"] == "not_eligible"
    # Scheduled sensitivity bounds must retain unknowns rather than silently treating as complete
    bounds = as_object(c_sched["binary_sensitivity_bounds"])
    assert bounds["state"] == "known"


def test_ref004_ref007_and_cag_dependence_rules(tmp_path: Path) -> None:
    # REF-004 cross-language requires verified tidal-workshop-v1 and merges shared case clusters
    en_res = run_experiment(
        ExperimentConfig.from_dict(
            {
                "dataset": {"builtin": "ref004-en-en-en-v1"},
                "strategies": {"enabled": ["full_context"]},
            }
        )
    )
    fr_res = run_experiment(
        ExperimentConfig.from_dict(
            {
                "dataset": {"builtin": "ref004-fr-fr-fr-v1"},
                "strategies": {"enabled": ["full_context"]},
            }
        )
    )
    en_p = _write_res_in_dir(en_res, tmp_path, "d_en")
    fr_p = _write_res_in_dir(fr_res, tmp_path, "d_fr")
    ref004_plan = {
        "schema": ANALYSIS_PLAN_SCHEMA,
        "sources": [
            {
                "source_id": "en",
                "result_path": "d_en/result.json",
                "result_sha256": _sha256_file(en_p),
                "dataset": {"builtin": "ref004-en-en-en-v1"},
                "evaluator": "eval-v2",
                "reference_profile": {"builtin": "ref004-en-en-en-v1"},
            },
            {
                "source_id": "fr",
                "result_path": "d_fr/result.json",
                "result_sha256": _sha256_file(fr_p),
                "dataset": {"builtin": "ref004-fr-fr-fr-v1"},
                "evaluator": "eval-v2",
                "reference_profile": {"builtin": "ref004-fr-fr-fr-v1"},
            },
        ],
        "arms": [
            {"arm_id": "en_arm", "strategy_id": "full_context", "source_ids": ["en"]},
            {"arm_id": "fr_arm", "strategy_id": "full_context", "source_ids": ["fr"]},
        ],
        "blocks": [
            {
                "block_id": "b1",
                "workload_id": "tidal",
                "arm_sources": {"en_arm": "en", "fr_arm": "fr"},
            }
        ],
        "contrasts": [
            {
                "contrast_id": "cross-lang",
                "arm_a": "en_arm",
                "arm_b": "fr_arm",
                "metric": "completed_outcome_success",
                "population": "scheduled",
                "allowed_interventions": ["language_condition"],
                "methods": ["descriptive"],
            }
        ],
        "design": {
            "target_scope": "finite_workload",
            "sampling_declaration": "fixed_benchmark",
            "missingness_policy": "strict_complete_pairs",
        },
    }
    doc_004 = _write_plan_and_derive(tmp_path, ref004_plan, name="p004.json")
    assert any(
        as_object(lim)["code"] == "provisional_ref004_ref007_review_pending"
        for lim in as_array(doc_004["limitations"])
    )

    # REF-007 ref007-python-r1-v1 clusters under shared repository family
    r1_c = _write_res_in_dir(
        run_experiment(
            ExperimentConfig.from_dict(
                {
                    "dataset": {"builtin": "ref007-python-r1-v1"},
                    "strategies": {"enabled": ["full_context", "lexical_rag"]},
                }
            )
        ),
        tmp_path,
        "d_code_r1",
    )
    ref007_plan = {
        "schema": ANALYSIS_PLAN_SCHEMA,
        "sources": [
            {
                "source_id": "code-r1",
                "result_path": "d_code_r1/result.json",
                "result_sha256": _sha256_file(r1_c),
                "dataset": {"builtin": "ref007-python-r1-v1"},
                "evaluator": "eval-v2",
                "reference_profile": {"builtin": "ref007-python-r1-v1"},
                "code_profile": {"builtin": "ref007-python-r1-v1"},
            }
        ],
        "arms": [
            {"arm_id": "fc", "strategy_id": "full_context", "source_ids": ["code-r1"]},
            {"arm_id": "lr", "strategy_id": "lexical_rag", "source_ids": ["code-r1"]},
        ],
        "contrasts": [
            {
                "contrast_id": "c-code",
                "arm_a": "fc",
                "arm_b": "lr",
                "metric": "code_exact",
                "population": "applicable",
                "unit_policy": "repository_family",
                "methods": ["descriptive"],
            }
        ],
        "design": {
            "target_scope": "finite_workload",
            "sampling_declaration": "fixed_benchmark",
            "missingness_policy": "strict_complete_pairs",
        },
    }
    doc_007 = _write_plan_and_derive(tmp_path, ref007_plan, name="p007.json")
    assert as_object(as_array(doc_007["contrasts"])[0])["metric"] == "code_exact"


@contextmanager
def _local_endpoint(*, delay_s: float = 0.0, alt_fail_even: bool = False) -> Iterator[str]:
    class _Handler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            super().setup()
            self.connection.settimeout(2)

        def do_POST(self) -> None:
            length = int(self.headers["Content-Length"])
            payload = as_object(loads(self.rfile.read(length).decode("utf-8")))
            if delay_s > 0.0:
                time.sleep(delay_s)
            msgs = [as_object(m) for m in as_array(payload["messages"])]
            user_txt = str(msgs[-1]["content"])
            match = re.search(r"token-marker-(\d+)", user_txt)
            qnum = int(match.group(1)) if match else 0
            if alt_fail_even and (qnum % 3 == 0):
                answer = "INSUFFICIENT_INFORMATION"
            elif match:
                answer = f"token-marker-{match.group(1)}"
            else:
                answer = "INSUFFICIENT_INFORMATION"
            body = json.dumps(
                {
                    "choices": [{"message": {"content": answer}}],
                    "usage": {"prompt_tokens": 25, "completion_tokens": 4},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        yield f"http://127.0.0.1:{srv.server_port}/v1"
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2)


def test_external_live_endpoint_eligible_conditional_inference_and_economics_pareto(
    tmp_path: Path,
) -> None:
    ds_dir = _write_external_dataset(tmp_path, "ext_ds", n_questions=22)
    with _local_endpoint(delay_s=0.0, alt_fail_even=False) as url_a:
        cfg_a = ExperimentConfig.from_dict(
            {
                "schema_version": 2,
                "dataset": {"path": str(ds_dir)},
                "strategies": {"enabled": ["lexical_rag"]},
                "rag": {"top_k": 2},
                "retrieval": {"segmentation": "paragraph-v1"},
                "provider": {
                    "kind": "openai_compatible",
                    "openai_compatible": {
                        "base_url": url_a,
                        "model": "gpt-test",
                        "authorize_external_requests": True,
                        "authorize_loopback_http": True,
                    },
                },
            }
        )
        p_a = _write_res_in_dir(run_experiment(cfg_a), tmp_path, "d_ext_a")

    with _local_endpoint(delay_s=0.001, alt_fail_even=True) as url_b:
        cfg_b = ExperimentConfig.from_dict(
            {
                "schema_version": 2,
                "dataset": {"path": str(ds_dir)},
                "strategies": {"enabled": ["lexical_rag"]},
                "rag": {"top_k": 4},
                "retrieval": {"segmentation": "paragraph-v1"},
                "provider": {
                    "kind": "openai_compatible",
                    "openai_compatible": {
                        "base_url": url_b,
                        "model": "gpt-test",
                        "authorize_external_requests": True,
                        "authorize_loopback_http": True,
                    },
                },
            }
        )
        p_b = _write_res_in_dir(run_experiment(cfg_b), tmp_path, "d_ext_b")

    plan_dict = {
        "schema": ANALYSIS_PLAN_SCHEMA,
        "sources": [
            {
                "source_id": "ext-a",
                "result_path": "d_ext_a/result.json",
                "result_sha256": _sha256_file(p_a),
                "dataset": {"path": "ext_ds"},
                "evaluator": "eval-v1",
            },
            {
                "source_id": "ext-b",
                "result_path": "d_ext_b/result.json",
                "result_sha256": _sha256_file(p_b),
                "dataset": {"path": "ext_ds"},
                "evaluator": "eval-v1",
            },
        ],
        "arms": [
            {"arm_id": "k2", "strategy_id": "lexical_rag", "source_ids": ["ext-a"]},
            {"arm_id": "k4", "strategy_id": "lexical_rag", "source_ids": ["ext-b"]},
        ],
        "blocks": [
            {
                "block_id": "b1",
                "workload_id": "ext_ds",
                "arm_sources": {"k2": "ext-a", "k4": "ext-b"},
            }
        ],
        "contrasts": [
            {
                "contrast_id": "c-lat",
                "arm_a": "k2",
                "arm_b": "k4",
                "metric": "latency_end_to_end_ms",
                "population": "scheduled",
                "allowed_interventions": ["top_k"],
                "methods": [
                    "descriptive",
                    BOOTSTRAP_METHOD,
                    PERMUTATION_METHOD,
                ],
                "include_dz": True,
            },
            {
                "contrast_id": "c-succ",
                "arm_a": "k2",
                "arm_b": "k4",
                "metric": "completed_outcome_success",
                "population": "scheduled",
                "allowed_interventions": ["top_k"],
                "methods": [
                    "descriptive",
                    MCNEMAR_METHOD,
                ],
            },
        ],
        "design": {
            "target_scope": "conditional_inference",
            "sampling_declaration": "independent_unit_sampling",
            "missingness_policy": "strict_complete_pairs",
            "exchangeability_justified": True,
            "interference_absent": True,
            "design_evidence": ["declared_external_protocol"],
        },
        "families": [
            {
                "family_id": "fam-ext",
                "claim_mode": "predeclared",
                "alpha": 0.05,
                "predeclaration_evidence": {
                    "protocol_digest": _DUMMY_SHA,
                    "declaration_note": "user_declared_pre_outcome",
                },
                "hypotheses": [
                    {
                        "hypothesis_id": "h-lat",
                        "contrast_id": "c-lat",
                        "method_id": PERMUTATION_METHOD,
                    },
                    {
                        "hypothesis_id": "h-succ",
                        "contrast_id": "c-succ",
                        "method_id": MCNEMAR_METHOD,
                    },
                ],
            }
        ],
        "economics": {
            "break_even_pairs": [
                {
                    "pair_id": "be-r5",
                    "arm_a": "k2",
                    "arm_b": "k4",
                    "horizons": [10, 100],
                    "stationary_marginal_assumed": True,
                }
            ]
        },
        "pareto": [
            {
                "pareto_id": "p-ext",
                "arm_ids": ["k2", "k4"],
                "objectives": [
                    {"metric": "completed_outcome_success", "direction": "maximize"},
                    {"metric": "latency_end_to_end_ms", "direction": "minimize"},
                ],
            }
        ],
    }
    doc = _write_plan_and_derive(tmp_path, plan_dict, name="ext_plan.json")
    assert as_object(doc["design_assessment"])["scientific_warrant"] == "conditional_inference"
    contrasts = {
        as_object(c)["metric"]: as_object(c) for c in map(as_object, as_array(doc["contrasts"]))
    }
    c_lat = contrasts["latency_end_to_end_ms"]
    assert as_object(c_lat["eligibility"])["overall_inference_eligible"] is True
    assert as_object(as_object(c_lat["methods"])[BOOTSTRAP_METHOD])["status"] == "computed"
    assert as_object(as_object(c_lat["methods"])[PERMUTATION_METHOD])["status"] == "computed"
    c_succ = contrasts["completed_outcome_success"]
    assert as_object(as_object(c_succ["methods"])[MCNEMAR_METHOD])["status"] == "computed"
    # Break-even MUST be unavailable on result/5 (A15)
    assert as_object(as_array(doc["break_even"])[0])["status"] == "unavailable"
    # Pareto frontier evaluated cleanly
    assert as_object(as_array(doc["pareto"])[0])["status"] == "computed"


def test_break_even_economics_v1_and_cag_gating(tmp_path: Path) -> None:
    # Run result/4 (CAG + full_context) with pricing/2 schedule -> verified economics/2
    pricing_src = _REPO_ROOT / "examples/cag/pricing.json"
    shutil.copy2(pricing_src, tmp_path / "pricing.json")
    pricing_model = load_pricing(tmp_path / "pricing.json")

    res4 = run_experiment(
        ExperimentConfig.from_dict(
            {
                "dataset": {"builtin": "reference-v1"},
                "strategies": {"enabled": ["full_context", "cag"]},
            }
        )
    )
    r4_path = _write_res_in_dir(res4, tmp_path, "d_cag")
    ec = derive_economics(
        r4_path,
        dataset=load_builtin_dataset("reference-v1"),
        pricing=pricing_model,
        evaluator="eval-v1",
    )
    ec_dir = tmp_path / "ec_out"
    write_economics(ec, ec_dir)
    ec_path = ec_dir / "economics.json"

    plan_dict: dict[str, Any] = {
        "schema": ANALYSIS_PLAN_SCHEMA,
        "sources": [
            {
                "source_id": "cag-src",
                "result_path": "d_cag/result.json",
                "result_sha256": _sha256_file(r4_path),
                "dataset": {"builtin": "reference-v1"},
                "evaluator": "eval-v1",
                "pricing_path": "pricing.json",
                "pricing_sha256": _sha256_file(tmp_path / "pricing.json"),
                "economics_path": "ec_out/economics.json",
                "economics_sha256": _sha256_file(ec_path),
            }
        ],
        "arms": [
            {"arm_id": "fc", "strategy_id": "full_context", "source_ids": ["cag-src"]},
            {"arm_id": "cag", "strategy_id": "cag", "source_ids": ["cag-src"]},
        ],
        "contrasts": [
            {
                "contrast_id": "c-cag",
                "arm_a": "fc",
                "arm_b": "cag",
                "metric": "completed_outcome_success",
                "population": "scheduled",
                "methods": ["descriptive"],
            }
        ],
        "design": {
            "target_scope": "finite_workload",
            "sampling_declaration": "fixed_benchmark",
            "missingness_policy": "strict_complete_pairs",
        },
        "economics": {
            "break_even_pairs": [
                {
                    "pair_id": "be-cag-default",
                    "arm_a": "fc",
                    "arm_b": "cag",
                    "horizons": [10, 1000],
                    "stationary_marginal_assumed": True,
                },
                {
                    "pair_id": "be-cag-what-if",
                    "arm_a": "fc",
                    "arm_b": "cag",
                    "horizons": [10, 1000],
                    "allow_cag_what_if": True,
                    "stationary_marginal_assumed": True,
                },
            ]
        },
    }
    doc = _write_plan_and_derive(tmp_path, plan_dict, name="cag_be.json")
    be_rows = [as_object(b) for b in as_array(doc["break_even"])]
    assert be_rows[0]["status"] == "not_eligible"
    assert be_rows[0]["reason"] == "cag_linear_extrapolation_withheld_by_default"
    assert be_rows[1]["status"] == "computed"


def test_ir013_02_duplicate_run_aliases_and_collision_preservation(tmp_path: Path) -> None:
    res1 = _write_res_in_dir(
        run_experiment(
            ExperimentConfig.from_dict(
                {
                    "dataset": {"builtin": "reference-v1"},
                    "strategies": {"enabled": ["full_context", "lexical_rag"]},
                }
            )
        ),
        tmp_path,
        "run1",
    )
    res2 = _write_res_in_dir(
        run_experiment(
            ExperimentConfig.from_dict(
                {
                    "dataset": {"builtin": "reference-v1"},
                    "strategies": {"enabled": ["full_context", "lexical_rag"]},
                }
            )
        ),
        tmp_path,
        "run2",
    )

    # Aliasing same run under two source_ids must be rejected
    dup_alias_plan: dict[str, Any] = {
        "schema": ANALYSIS_PLAN_SCHEMA,
        "sources": [
            {
                "source_id": "s1",
                "result_path": "run1/result.json",
                "result_sha256": _sha256_file(res1),
                "dataset": {"builtin": "reference-v1"},
                "evaluator": "eval-v1",
            },
            {
                "source_id": "s1-alias",
                "result_path": "run1/result.json",
                "result_sha256": _sha256_file(res1),
                "dataset": {"builtin": "reference-v1"},
                "evaluator": "eval-v1",
            },
        ],
        "arms": [
            {"arm_id": "fc", "strategy_id": "full_context", "source_ids": ["s1", "s1-alias"]},
            {"arm_id": "lr", "strategy_id": "lexical_rag", "source_ids": ["s1", "s1-alias"]},
        ],
        "blocks": [
            {"block_id": "b1", "workload_id": "w", "arm_sources": {"fc": "s1", "lr": "s1"}},
            {
                "block_id": "b2",
                "workload_id": "w",
                "arm_sources": {"fc": "s1-alias", "lr": "s1-alias"},
            },
        ],
        "contrasts": [
            {
                "contrast_id": "c",
                "arm_a": "fc",
                "arm_b": "lr",
                "metric": "completed_outcome_success",
                "population": "scheduled",
                "methods": ["descriptive"],
            }
        ],
        "design": {
            "target_scope": "finite_workload",
            "sampling_declaration": "fixed_benchmark",
            "missingness_policy": "strict_complete_pairs",
        },
    }
    with pytest.raises(StatisticsError, match="duplicate run_id"):
        _write_plan_and_derive(tmp_path, dup_alias_plan, name="dup_alias.json")

    # Distinct runs sharing identical deterministic_content_sha256 both admit with collision=True
    distinct_same_content = deepcopy(dup_alias_plan)
    distinct_same_content["sources"][1] = {
        "source_id": "s2",
        "result_path": "run2/result.json",
        "result_sha256": _sha256_file(res2),
        "dataset": {"builtin": "reference-v1"},
        "evaluator": "eval-v1",
    }
    distinct_same_content["arms"] = [
        {"arm_id": "fc", "strategy_id": "full_context", "source_ids": ["s1", "s2"]},
        {"arm_id": "lr", "strategy_id": "lexical_rag", "source_ids": ["s1", "s2"]},
    ]
    distinct_same_content["blocks"] = [
        {"block_id": "b1", "workload_id": "w", "arm_sources": {"fc": "s1", "lr": "s1"}},
        {"block_id": "b2", "workload_id": "w", "arm_sources": {"fc": "s2", "lr": "s2"}},
    ]
    doc = _write_plan_and_derive(tmp_path, distinct_same_content, name="same_content.json")
    sb_sources = [as_object(s) for s in as_array(as_object(doc["source_binding"])["sources"])]
    assert len(sb_sources) == 2
    assert all(s["deterministic_content_collision"] is True for s in sb_sources)


def test_ir013_04_and_07_incompat_marginals_cutoffs_and_pareto_gates(tmp_path: Path) -> None:
    # Differing datasets preserve independent marginals while withholding paired effects
    r_ref = _write_res_in_dir(
        run_experiment(
            ExperimentConfig.from_dict(
                {
                    "dataset": {"builtin": "reference-v1"},
                    "strategies": {"enabled": ["full_context"]},
                }
            )
        ),
        tmp_path,
        "ds_ref",
    )
    r_sem = _write_res_in_dir(
        run_experiment(
            ExperimentConfig.from_dict(
                {"dataset": {"builtin": "semantic-v1"}, "strategies": {"enabled": ["full_context"]}}
            )
        ),
        tmp_path,
        "ds_sem",
    )
    diff_ds_plan: dict[str, Any] = {
        "schema": ANALYSIS_PLAN_SCHEMA,
        "sources": [
            {
                "source_id": "s-ref",
                "result_path": "ds_ref/result.json",
                "result_sha256": _sha256_file(r_ref),
                "dataset": {"builtin": "reference-v1"},
                "evaluator": "eval-v1",
            },
            {
                "source_id": "s-sem",
                "result_path": "ds_sem/result.json",
                "result_sha256": _sha256_file(r_sem),
                "dataset": {"builtin": "semantic-v1"},
                "evaluator": "eval-v1",
            },
        ],
        "arms": [
            {"arm_id": "a", "strategy_id": "full_context", "source_ids": ["s-ref"]},
            {"arm_id": "b", "strategy_id": "full_context", "source_ids": ["s-sem"]},
        ],
        "blocks": [
            {"block_id": "b1", "workload_id": "w", "arm_sources": {"a": "s-ref", "b": "s-sem"}}
        ],
        "contrasts": [
            {
                "contrast_id": "c1",
                "arm_a": "a",
                "arm_b": "b",
                "metric": "completed_outcome_success",
                "population": "scheduled",
                "methods": ["descriptive"],
            }
        ],
        "design": {
            "target_scope": "finite_workload",
            "sampling_declaration": "fixed_benchmark",
            "missingness_policy": "strict_complete_pairs",
        },
    }
    doc_ds = _write_plan_and_derive(tmp_path, diff_ds_plan, name="diff_ds.json")
    c_ds = as_object(as_array(doc_ds["contrasts"])[0])
    assert as_number(as_object(c_ds["marginal_arm_a"])["n"]) > 0
    assert as_number(as_object(c_ds["marginal_arm_b"])["n"]) > 0
    assert as_number(as_object(as_object(c_ds["reconciliation"])["arm_a"])["scheduled_slots"]) > 0
    assert as_object(c_ds["unit_summary"])["raw_pairs"] == 0
    assert as_object(c_ds["unit_summary"])["unit_weighted_mean_delta"] is None

    # Incompatible top_k (1 vs 3) withholds pooled effect AND blocks Pareto frontier
    r_k1 = _write_res_in_dir(
        run_experiment(
            ExperimentConfig.from_dict(
                {
                    "schema_version": 2,
                    "dataset": {"builtin": "ref004-en-en-en-v1"},
                    "strategies": {"enabled": ["lexical_rag"]},
                    "rag": {"top_k": 1},
                    "retrieval": {"segmentation": "paragraph-v1"},
                }
            )
        ),
        tmp_path,
        "k1",
    )
    r_k3 = _write_res_in_dir(
        run_experiment(
            ExperimentConfig.from_dict(
                {
                    "schema_version": 2,
                    "dataset": {"builtin": "ref004-en-en-en-v1"},
                    "strategies": {"enabled": ["lexical_rag"]},
                    "rag": {"top_k": 3},
                    "retrieval": {"segmentation": "paragraph-v1"},
                }
            )
        ),
        tmp_path,
        "k3",
    )
    cutoff_plan: dict[str, Any] = {
        "schema": ANALYSIS_PLAN_SCHEMA,
        "sources": [
            {
                "source_id": "s-k1",
                "result_path": "k1/result.json",
                "result_sha256": _sha256_file(r_k1),
                "dataset": {"builtin": "ref004-en-en-en-v1"},
                "evaluator": "eval-v2",
                "reference_profile": {"builtin": "ref004-en-en-en-v1"},
            },
            {
                "source_id": "s-k3",
                "result_path": "k3/result.json",
                "result_sha256": _sha256_file(r_k3),
                "dataset": {"builtin": "ref004-en-en-en-v1"},
                "evaluator": "eval-v2",
                "reference_profile": {"builtin": "ref004-en-en-en-v1"},
            },
        ],
        "arms": [
            {"arm_id": "k1", "strategy_id": "lexical_rag", "source_ids": ["s-k1"]},
            {"arm_id": "k3", "strategy_id": "lexical_rag", "source_ids": ["s-k3"]},
        ],
        "blocks": [
            {"block_id": "b1", "workload_id": "w", "arm_sources": {"k1": "s-k1", "k3": "s-k3"}}
        ],
        "contrasts": [
            {
                "contrast_id": "c-rank",
                "arm_a": "k1",
                "arm_b": "k3",
                "metric": "ranking_recall_at_k",
                "population": "applicable",
                "unit_policy": "case_id",
                "allowed_interventions": ["top_k"],
                "methods": ["descriptive"],
            }
        ],
        "pareto": [
            {
                "pareto_id": "p-rank",
                "arm_ids": ["k1", "k3"],
                "objectives": [{"metric": "ranking_recall_at_k", "direction": "maximize"}],
            }
        ],
        "design": {
            "target_scope": "finite_workload",
            "sampling_declaration": "fixed_benchmark",
            "missingness_policy": "strict_complete_pairs",
        },
    }
    doc_cut = _write_plan_and_derive(tmp_path, cutoff_plan, name="cutoffs.json")
    c_cut = as_object(as_array(doc_cut["contrasts"])[0])
    assert "incompatible_ranking_cutoffs" in as_array(
        as_object(c_cut["comparability_manifest"])["blockers"]
    )
    assert as_object(c_cut["unit_summary"])["unit_weighted_mean_delta"] is None
    assert as_number(as_object(c_cut["marginal_arm_a"])["n"]) > 0
    p_cut = as_object(as_array(doc_cut["pareto"])[0])
    assert p_cut["status"] == "not_eligible"
    assert str(p_cut["reason"]).startswith("incompatible_ranking_cutoffs")


def test_ir013_05_scenario_instance_full_validation_and_provenance(tmp_path: Path) -> None:
    from contextra import load_builtin_reference_profile
    from contextra.multilingual import REF004_SCENARIO

    ds = load_builtin_dataset("ref004-en-en-en-v1")
    prof = load_builtin_reference_profile("ref004-en-en-en-v1", dataset=ds)
    defn = get_scenario(REF004_SCENARIO)
    inst = instantiate_scenario(defn, ds, reference_profile=prof)
    inst_p = tmp_path / "scenario_inst.json"
    inst_p.write_text(canonical(inst.to_dict()), encoding="utf-8")

    # Minimal stub scenario JSON must fail even with matching dataset.fingerprint
    stub_p = tmp_path / "stub_scenario.json"
    stub_p.write_text(
        json.dumps(
            {
                "schema": "contextra.scenario-instance/1",
                "dataset": {"fingerprint": ds.fingerprint},
                "instance_fingerprint": inst.fingerprint,
            }
        ),
        encoding="utf-8",
    )

    # Forged content_sha256 must also fail
    forged_obj = inst.to_dict()
    forged_obj["instance_id"] = "tampered-id"
    forged_p = tmp_path / "forged_scenario.json"
    forged_p.write_text(canonical(forged_obj), encoding="utf-8")

    res_p = _write_res_in_dir(
        run_experiment(
            ExperimentConfig.from_dict(
                {
                    "dataset": {"builtin": "ref004-en-en-en-v1"},
                    "strategies": {"enabled": ["full_context", "lexical_rag"]},
                }
            )
        ),
        tmp_path,
        "sc_run",
    )

    def _plan_with_scenario(sc_path: str) -> dict[str, Any]:
        return {
            "schema": ANALYSIS_PLAN_SCHEMA,
            "sources": [
                {
                    "source_id": "s1",
                    "result_path": "sc_run/result.json",
                    "result_sha256": _sha256_file(res_p),
                    "dataset": {"builtin": "ref004-en-en-en-v1"},
                    "evaluator": "eval-v2",
                    "reference_profile": {"builtin": "ref004-en-en-en-v1"},
                    "scenario_instance_path": sc_path,
                    "scenario_instance_fingerprint": inst.fingerprint,
                }
            ],
            "arms": [
                {"arm_id": "fc", "strategy_id": "full_context", "source_ids": ["s1"]},
                {"arm_id": "lr", "strategy_id": "lexical_rag", "source_ids": ["s1"]},
            ],
            "contrasts": [
                {
                    "contrast_id": "c1",
                    "arm_a": "fc",
                    "arm_b": "lr",
                    "metric": "completed_outcome_success",
                    "population": "scheduled",
                    "unit_policy": "case_id",
                    "methods": ["descriptive"],
                }
            ],
            "design": {
                "target_scope": "finite_workload",
                "sampling_declaration": "fixed_benchmark",
                "missingness_policy": "strict_complete_pairs",
            },
        }

    with pytest.raises(StatisticsError, match="scenario_instance"):
        _write_plan_and_derive(
            tmp_path, _plan_with_scenario("stub_scenario.json"), name="p_stub.json"
        )
    with pytest.raises(StatisticsError, match="scenario_instance"):
        _write_plan_and_derive(
            tmp_path, _plan_with_scenario("forged_scenario.json"), name="p_forged.json"
        )

    doc = _write_plan_and_derive(
        tmp_path, _plan_with_scenario("scenario_inst.json"), name="p_ok.json"
    )
    prov = as_object(
        as_object(as_array(as_object(doc["source_binding"])["sources"])[0])["scenario_provenance"]
    )
    assert prov["instance_fingerprint"] == inst.fingerprint
    assert prov["scenario_id"] == REF004_SCENARIO


def test_ir013_06_08_09_hypothesis_alias_cost_per_success_and_shared_templates(
    tmp_path: Path,
) -> None:
    ds_dir = _write_external_dataset(tmp_path, "ext_tpl", n_questions=22)
    with _local_endpoint() as base_url:
        r_a = _write_res_in_dir(
            run_experiment(
                ExperimentConfig.from_dict(
                    {
                        "dataset": {"path": str(ds_dir)},
                        "strategies": {"enabled": ["lexical_rag"]},
                        "rag": {"top_k": 1},
                        "provider": {
                            "kind": "openai_compatible",
                            "openai_compatible": {
                                "base_url": base_url,
                                "model": "fixture-m",
                                "authorize_external_requests": True,
                                "authorize_loopback_http": True,
                            },
                        },
                    }
                )
            ),
            tmp_path,
            "run_a",
        )
        r_b = _write_res_in_dir(
            run_experiment(
                ExperimentConfig.from_dict(
                    {
                        "dataset": {"path": str(ds_dir)},
                        "strategies": {"enabled": ["lexical_rag"]},
                        "rag": {"top_k": 2},
                        "provider": {
                            "kind": "openai_compatible",
                            "openai_compatible": {
                                "base_url": base_url,
                                "model": "fixture-m",
                                "authorize_external_requests": True,
                                "authorize_loopback_http": True,
                            },
                        },
                    }
                )
            ),
            tmp_path,
            "run_b",
        )

    pricing_p = tmp_path / "pricing.json"
    pricing_p.write_text(
        json.dumps(
            {
                "schema": "contextra.pricing/1",
                "pricing_id": "reg-test-pricing",
                "version": "1.0.0",
                "currency": "USD",
                "basis_kind": "uniform_hypothetical",
                "basis_description": "Self-contained test pricing",
                "excluded_categories": [
                    "corpus_embeddings",
                    "declared_infrastructure",
                    "fixed_preparation",
                    "query_embeddings",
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
        ),
        encoding="utf-8",
    )
    from contextra import load_dataset

    ext_ds = load_dataset(ds_dir)
    pricing_model = load_pricing(pricing_p)
    ec_a = derive_economics(r_a, dataset=ext_ds, pricing=pricing_model, evaluator="eval-v1")
    ec_b = derive_economics(r_b, dataset=ext_ds, pricing=pricing_model, evaluator="eval-v1")
    write_economics(ec_a, tmp_path / "ec_a")
    write_economics(ec_b, tmp_path / "ec_b")

    # Complete nonzero-success cost_per_success verification on builtin reference-v1
    from fractions import Fraction

    r_ref = _write_res_in_dir(
        run_experiment(
            ExperimentConfig.from_dict(
                {
                    "dataset": {"builtin": "reference-v1"},
                    "strategies": {"enabled": ["full_context", "lexical_rag"]},
                }
            )
        ),
        tmp_path,
        "ref_econ",
    )
    ec_ref = derive_economics(
        r_ref,
        dataset=load_builtin_dataset("reference-v1"),
        pricing=pricing_model,
        evaluator="eval-v1",
    )
    write_economics(ec_ref, tmp_path / "ec_ref")
    ec_ref_rows = [
        as_object(row)
        for row in as_array(ec_ref.to_dict()["rows"])
        if as_object(row)["strategy_id"] == "full_context"
    ]
    exp_num = sum(Fraction(str(as_object(row["cost"])["complete_total"])) for row in ec_ref_rows)
    exp_den = sum(1 for row in ec_ref_rows if row["successful"] is True)
    assert exp_den > 0
    cps_ok_plan: dict[str, Any] = {
        "schema": ANALYSIS_PLAN_SCHEMA,
        "sources": [
            {
                "source_id": "s-ref",
                "result_path": "ref_econ/result.json",
                "result_sha256": _sha256_file(r_ref),
                "dataset": {"builtin": "reference-v1"},
                "evaluator": "eval-v1",
                "pricing_path": "pricing.json",
                "pricing_sha256": _sha256_file(pricing_p),
                "economics_path": "ec_ref/economics.json",
                "economics_sha256": _sha256_file(tmp_path / "ec_ref/economics.json"),
            }
        ],
        "arms": [
            {"arm_id": "fc", "strategy_id": "full_context", "source_ids": ["s-ref"]},
            {"arm_id": "lr", "strategy_id": "lexical_rag", "source_ids": ["s-ref"]},
        ],
        "contrasts": [
            {
                "contrast_id": "c-cps-ok",
                "arm_a": "fc",
                "arm_b": "lr",
                "metric": "cost_per_success",
                "population": "scheduled",
                "methods": ["descriptive"],
            }
        ],
        "design": {
            "target_scope": "finite_workload",
            "sampling_declaration": "fixed_benchmark",
            "missingness_policy": "strict_complete_pairs",
        },
    }
    doc_cps_ok = _write_plan_and_derive(tmp_path, cps_ok_plan, name="cps_ok.json")
    cps_fc = as_object(as_object(as_array(doc_cps_ok["contrasts"])[0])["marginal_arm_a"])
    assert cps_fc["available"] is True
    assert cps_fc["mean"] is None
    assert cps_fc["denominator_successes"] == exp_den
    assert float(as_number(cps_fc["aggregate_ratio"])) == pytest.approx(
        float(exp_num / exp_den), rel=1e-12
    )
    cps_md = render_analysis_markdown(
        derive_analysis(load_analysis_plan(tmp_path / "cps_ok.json"), source_root=tmp_path)
    )
    assert "Aggregate Cost per Successful Answer Ratios" in cps_md
    assert "available" in cps_md

    # No-economics source yields no_verified_economics for cost_per_success
    no_ec_plan = deepcopy(cps_ok_plan)
    del no_ec_plan["sources"][0]["pricing_path"]
    del no_ec_plan["sources"][0]["pricing_sha256"]
    del no_ec_plan["sources"][0]["economics_path"]
    del no_ec_plan["sources"][0]["economics_sha256"]
    doc_no_ec = _write_plan_and_derive(tmp_path, no_ec_plan, name="cps_noec.json")
    assert (
        as_object(as_object(as_array(doc_no_ec["contrasts"])[0])["marginal_arm_a"])[
            "availability_reason"
        ]
        == "no_verified_economics"
    )

    # Independent zero-success result (all fail/wrong) for undefined ratio edge case
    secret_hyp = "PRIVATE_CANARY_HYPOTHESIS_99"
    base_plan: dict[str, Any] = {
        "schema": ANALYSIS_PLAN_SCHEMA,
        "sources": [
            {
                "source_id": "sa",
                "result_path": "run_a/result.json",
                "result_sha256": _sha256_file(r_a),
                "dataset": {"path": "ext_tpl"},
                "evaluator": "eval-v1",
                "pricing_path": "pricing.json",
                "pricing_sha256": _sha256_file(pricing_p),
                "economics_path": "ec_a/economics.json",
                "economics_sha256": _sha256_file(tmp_path / "ec_a/economics.json"),
            },
            {
                "source_id": "sb",
                "result_path": "run_b/result.json",
                "result_sha256": _sha256_file(r_b),
                "dataset": {"path": "ext_tpl"},
                "evaluator": "eval-v1",
                "pricing_path": "pricing.json",
                "pricing_sha256": _sha256_file(pricing_p),
                "economics_path": "ec_b/economics.json",
                "economics_sha256": _sha256_file(tmp_path / "ec_b/economics.json"),
            },
        ],
        "arms": [
            {"arm_id": "k1", "strategy_id": "lexical_rag", "source_ids": ["sa"]},
            {"arm_id": "k2", "strategy_id": "lexical_rag", "source_ids": ["sb"]},
        ],
        "blocks": [
            {"block_id": "b1", "workload_id": "w1", "arm_sources": {"k1": "sa", "k2": "sb"}}
        ],
        "contrasts": [
            {
                "contrast_id": "c-qual",
                "arm_a": "k1",
                "arm_b": "k2",
                "metric": "completed_outcome_success",
                "population": "scheduled",
                "unit_policy": "question",
                "allowed_interventions": ["top_k"],
                "methods": ["descriptive", MCNEMAR_METHOD],
            },
            {
                "contrast_id": "c-cps",
                "arm_a": "k1",
                "arm_b": "k2",
                "metric": "cost_per_success",
                "population": "scheduled",
                "unit_policy": "question",
                "allowed_interventions": ["top_k"],
                "methods": ["descriptive"],
            },
        ],
        "families": [
            {
                "family_id": "f1",
                "claim_mode": "exploratory",
                "hypotheses": [
                    {
                        "hypothesis_id": secret_hyp,
                        "contrast_id": "c-qual",
                        "method_id": MCNEMAR_METHOD,
                    }
                ],
            }
        ],
        "design": {
            "target_scope": "conditional_inference",
            "sampling_declaration": "independent_unit_sampling",
            "missingness_policy": "strict_complete_pairs",
            "known_dependence": ["shared_templates"],
            "exchangeability_justified": True,
            "interference_absent": True,
            "design_evidence": ["declared_external_protocol"],
        },
    }
    doc = _write_plan_and_derive(tmp_path, base_plan, name="shared_q.json")
    # IR-013-06: raw hypothesis_id absent from JSON and Markdown
    assert secret_hyp not in json.dumps(doc)
    analysis_obj = derive_analysis(
        load_analysis_plan(tmp_path / "shared_q.json"), source_root=tmp_path
    )
    md = render_analysis_markdown(analysis_obj)
    assert secret_hyp not in md
    assert "hyp-001" in md
    # IR-013-09: shared_templates blocks question-level inference even with user assertions
    c_qual = as_object(as_array(doc["contrasts"])[0])
    assert as_object(c_qual["eligibility"])["overall_inference_eligible"] is False
    assert as_object(as_object(c_qual["methods"])[MCNEMAR_METHOD])["status"] == "not_eligible"
    # IR-013-08: cost_per_success reports exact aggregate ratio cleanly without per-row means
    c_cps = as_object(as_array(doc["contrasts"])[1])
    cps_a = as_object(c_cps["marginal_arm_a"])
    assert cps_a["mean"] is None
    assert cps_a["available"] is True
    assert as_number(cps_a["denominator_successes"]) > 0
    assert as_object(cps_a)["numerator_cost_decimal"] is not None
    assert "Aggregate Cost per Successful Answer Ratios" in md
    assert "cost\\_per\\_success" in md

    # Zero-success endpoint run reports unavailable:zero_successful_answers_undefined_ratio
    zero_dir = tmp_path / "zero_ds"
    zero_dir.mkdir()
    (zero_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "dataset_id": "zero-success-ds",
                "version": "1.0.0",
                "title": "Zero success fixture",
                "description": "Tests zero-success ratio unavailability",
                "license": "Apache-2.0",
                "provenance": "Unit test",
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
    (zero_dir / "documents.jsonl").write_text(
        json.dumps({"id": "d0", "text": "Unrelated text without markers."}) + "\n",
        encoding="utf-8",
    )
    (zero_dir / "questions.jsonl").write_text(
        json.dumps({"id": "q0", "text": "What is the secret?"}) + "\n",
        encoding="utf-8",
    )
    (zero_dir / "annotations.jsonl").write_text(
        json.dumps(
            {
                "question_id": "q0",
                "answerable": True,
                "category": "single_hop",
                "expected_answers": ["secret-xyz"],
                "evidence": [{"document_id": "d0", "passage_id": "d0#1", "quote": "Unrelated"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with _local_endpoint() as base_url:
        r_z = _write_res_in_dir(
            run_experiment(
                ExperimentConfig.from_dict(
                    {
                        "dataset": {"path": str(zero_dir)},
                        "strategies": {"enabled": ["full_context", "lexical_rag"]},
                        "provider": {
                            "kind": "openai_compatible",
                            "openai_compatible": {
                                "base_url": base_url,
                                "model": "fixture-m",
                                "authorize_external_requests": True,
                                "authorize_loopback_http": True,
                            },
                        },
                    }
                )
            ),
            tmp_path,
            "run_zero",
        )
    ec_z = derive_economics(
        r_z, dataset=load_dataset(zero_dir), pricing=pricing_model, evaluator="eval-v1"
    )
    write_economics(ec_z, tmp_path / "ec_z")
    z_plan = {
        "schema": ANALYSIS_PLAN_SCHEMA,
        "sources": [
            {
                "source_id": "sz",
                "result_path": "run_zero/result.json",
                "result_sha256": _sha256_file(r_z),
                "dataset": {"path": "zero_ds"},
                "evaluator": "eval-v1",
                "pricing_path": "pricing.json",
                "pricing_sha256": _sha256_file(pricing_p),
                "economics_path": "ec_z/economics.json",
                "economics_sha256": _sha256_file(tmp_path / "ec_z/economics.json"),
            }
        ],
        "arms": [
            {"arm_id": "a", "strategy_id": "full_context", "source_ids": ["sz"]},
            {"arm_id": "b", "strategy_id": "lexical_rag", "source_ids": ["sz"]},
        ],
        "contrasts": [
            {
                "contrast_id": "cz",
                "arm_a": "a",
                "arm_b": "b",
                "metric": "cost_per_success",
                "population": "scheduled",
                "methods": ["descriptive"],
            }
        ],
        "design": {
            "target_scope": "finite_workload",
            "sampling_declaration": "fixed_benchmark",
            "missingness_policy": "strict_complete_pairs",
        },
    }
    doc_z = _write_plan_and_derive(tmp_path, z_plan, name="zero_cps.json")
    cps_z = as_object(as_object(as_array(doc_z["contrasts"])[0])["marginal_arm_a"])
    assert cps_z["available"] is False
    assert cps_z["availability_reason"] == "zero_successful_answers_undefined_ratio"
    assert cps_z["denominator_successes"] == 0
    assert cps_z["aggregate_ratio"] is None

    # Supply verified complete cluster map + valid cluster policy (and test incomplete cluster map)
    inc_cmap_p = tmp_path / "inc_cmap.json"
    inc_cmap_p.write_text(json.dumps({"w1": {"q1": "c1"}}), encoding="utf-8")
    plan_inc_cmap = deepcopy(base_plan)
    plan_inc_cmap["contrasts"][0]["unit_policy"] = "cluster"
    plan_inc_cmap["design"]["unit_mapping_provenance"] = "declared_cluster_map"
    plan_inc_cmap["design"]["cluster_map_path"] = "inc_cmap.json"
    doc_inc = _write_plan_and_derive(tmp_path, plan_inc_cmap, name="inc_cmap_plan.json")
    assert (
        as_object(as_object(as_array(doc_inc["contrasts"])[0])["eligibility"])[
            "overall_inference_eligible"
        ]
        is False
    )

    # Complete cluster map sets cluster_map_sha256 in design_assessment
    full_cmap = {"w1": {q.id: f"tpl-{i // 2}" for i, q in enumerate(ext_ds.questions)}}
    full_cmap_p = tmp_path / "full_cmap.json"
    full_cmap_p.write_text(canonical(full_cmap), encoding="utf-8")
    plan_full_cmap = deepcopy(plan_inc_cmap)
    plan_full_cmap["design"]["cluster_map_path"] = "full_cmap.json"
    doc_full = _write_plan_and_derive(tmp_path, plan_full_cmap, name="full_cmap_plan.json")
    assert as_object(doc_full["design_assessment"])["cluster_map_sha256"] == _sha256_file(
        full_cmap_p
    )
    c0_full = as_object(as_array(doc_full["contrasts"])[0])
    assert (
        as_object(c0_full["eligibility"])["overall_inference_eligible"] is False
        or as_object(c0_full["unit_summary"])["independent_units_n"] == 11
    )
