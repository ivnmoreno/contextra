"""End-to-end tests for ``contextra analyze`` CLI, security boundaries, and M0-M9 compatibility."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

from contextra import (
    ExperimentConfig,
    derive_analysis,
    derive_economics,
    load_analysis,
    load_analysis_plan,
    load_builtin_dataset,
    load_pricing,
    load_result,
    project_run,
    render_analysis_markdown,
    run_experiment,
    verify_analysis,
    write_analysis,
)
from contextra.cli import main as cli_main
from contextra.jsonio import (
    EconomicsError,
    ReportingError,
    StatisticsError,
    as_object,
    canonical,
    loads,
)
from contextra.providers import GenerationRequest, GenerationResponse, OfflineProvider, Usage
from contextra.statistical_model import ANALYSIS_PLAN_SCHEMA
from tests.helpers import RecordingProvider

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_sample_fixture(root: Path) -> tuple[Path, Path]:
    res = run_experiment(
        ExperimentConfig.from_dict(
            {
                "dataset": {"builtin": "reference-v1"},
                "strategies": {"enabled": ["full_context", "lexical_rag"]},
            }
        )
    )
    r_path = root / "run.json"
    r_path.write_text(canonical(res.to_dict()), encoding="utf-8")
    plan_dict: dict[str, Any] = {
        "schema": ANALYSIS_PLAN_SCHEMA,
        "sources": [
            {
                "source_id": "s1",
                "result_path": "run.json",
                "result_sha256": _sha256_file(r_path),
                "dataset": {"builtin": "reference-v1"},
                "evaluator": "eval-v1",
            }
        ],
        "arms": [
            {"arm_id": "fc", "strategy_id": "full_context", "source_ids": ["s1"]},
            {"arm_id": "lr", "strategy_id": "lexical_rag", "source_ids": ["s1"]},
        ],
        "contrasts": [
            {
                "contrast_id": "c-succ",
                "arm_a": "fc",
                "arm_b": "lr",
                "metric": "completed_outcome_success",
                "population": "scheduled",
                "methods": ["descriptive", "mcnemar-exact-conditional-v1"],
            }
        ],
        "design": {
            "target_scope": "finite_workload",
            "sampling_declaration": "fixed_benchmark",
            "missingness_policy": "strict_complete_pairs",
        },
        "families": [
            {
                "family_id": "f1",
                "claim_mode": "exploratory",
                "hypotheses": [
                    {
                        "hypothesis_id": "hyp-1",
                        "contrast_id": "c-succ",
                        "method_id": "mcnemar-exact-conditional-v1",
                    }
                ],
            }
        ],
    }
    p_path = root / "plan.json"
    p_path.write_text(json.dumps(plan_dict), encoding="utf-8")
    return p_path, r_path


def test_analyze_cli_roundtrip_verify_and_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plan_p, _ = _make_sample_fixture(tmp_path)
    out_dir = tmp_path / "cli_out"

    rc = cli_main(
        [
            "analyze",
            str(plan_p),
            "--source-root",
            str(tmp_path),
            "--output-dir",
            str(out_dir),
            "--format",
            "json",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    out_doc = as_object(loads(captured.out.strip()))
    assert out_doc["schema"] == "contextra.statistical-analysis/1"
    assert (out_dir / "analysis.json").is_file()
    assert (out_dir / "analysis.md").is_file()

    # Check Markdown table renders opaque aliased hypothesis without leaking raw hypothesis_id
    md_text = (out_dir / "analysis.md").read_text(encoding="utf-8")
    assert "hyp-001" in md_text
    assert "hyp-1" not in md_text
    assert "hyp-1" not in json.dumps(out_doc)
    assert "Limitations and Scientific Disclaimers" in md_text

    # --verify succeeds (exit 0)
    rc_v = cli_main(
        [
            "analyze",
            str(plan_p),
            "--source-root",
            str(tmp_path),
            "--verify",
            str(out_dir / "analysis.json"),
            "--format",
            "summary",
        ]
    )
    assert rc_v == 0
    assert "status=verified" in capsys.readouterr().out

    # Existing output_dir fails (exit 2)
    rc_dup = cli_main(
        [
            "analyze",
            str(plan_p),
            "--source-root",
            str(tmp_path),
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc_dup == 2

    # Invalid arguments fail (exit 2)
    assert cli_main(["analyze", "--unknown-flag"]) == 2

    # Tampered saved analysis fails verify (exit 2)
    tampered = json.loads((out_dir / "analysis.json").read_text(encoding="utf-8"))
    tampered["resampling"]["seed"] = 999
    tampered_p = tmp_path / "tampered.json"
    tampered_p.write_text(canonical(tampered), encoding="utf-8")
    rc_bad = cli_main(
        [
            "analyze",
            str(plan_p),
            "--source-root",
            str(tmp_path),
            "--verify",
            str(tampered_p),
        ]
    )
    assert rc_bad == 2

    # Unsafe identifier characters for Markdown injection are rejected at plan load time
    bad_id = json.loads(plan_p.read_text(encoding="utf-8"))
    bad_id["families"][0]["hypotheses"][0]["hypothesis_id"] = "h|pipe\nline"
    bad_id_p = tmp_path / "bad_id.json"
    bad_id_p.write_text(json.dumps(bad_id), encoding="utf-8")
    with pytest.raises(StatisticsError, match="unsafe"):
        load_analysis_plan(bad_id_p)


def test_security_symlinks_fifo_traversal_and_canary_isolation(tmp_path: Path) -> None:
    src_root = tmp_path / "real_root"
    src_root.mkdir()
    plan_p, r_p = _make_sample_fixture(src_root)
    plan = load_analysis_plan(plan_p)

    # Symlinked source_root rejected
    sym_root = tmp_path / "sym_root"
    sym_root.symlink_to(src_root)
    with pytest.raises(StatisticsError):
        derive_analysis(plan, source_root=sym_root)

    # Symlinked plan file rejected
    sym_plan = tmp_path / "sym_plan.json"
    sym_plan.symlink_to(plan_p)
    with pytest.raises(StatisticsError):
        load_analysis_plan(sym_plan)

    # Symlinked result file under source_root rejected
    sym_res = src_root / "sym_run.json"
    sym_res.symlink_to(r_p)
    p_sym = json.loads(plan_p.read_text(encoding="utf-8"))
    p_sym["sources"][0]["result_path"] = "sym_run.json"
    p_sym_file = tmp_path / "p_sym.json"
    p_sym_file.write_text(json.dumps(p_sym), encoding="utf-8")
    with pytest.raises(StatisticsError):
        derive_analysis(load_analysis_plan(p_sym_file), source_root=src_root)

    # FIFO file substituted for plan / result rejected immediately without hanging
    fifo_p = tmp_path / "fifo_plan.json"
    os.mkfifo(fifo_p)
    with pytest.raises(StatisticsError):
        load_analysis_plan(fifo_p)

    # Symlinked saved analysis rejected on load_analysis & verify_analysis
    analysis = derive_analysis(plan, source_root=src_root)
    pub = write_analysis(analysis, tmp_path / "out_ok")
    sym_ana = tmp_path / "sym_analysis.json"
    sym_ana.symlink_to(pub)
    with pytest.raises(StatisticsError):
        load_analysis(sym_ana)
    with pytest.raises(StatisticsError):
        verify_analysis(sym_ana, plan=plan, source_root=src_root)

    # Canary isolation across external dataset text, expected answers, and provider endpoint string
    canaries = [
        "CANARY_CORPUS_BODY_991122",
        "CANARY_GOLD_ANSWER_883344",
        "CANARY_PROVIDER_SECRET_775566",
    ]
    c_root = tmp_path / "canary_root"
    ds_dir = c_root / "ds"
    ds_dir.mkdir(parents=True)
    (ds_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "dataset_id": "canary-ds",
                "version": "1.0.0",
                "title": "Canary Check",
                "description": "Canary isolation check.",
                "license": "Apache-2.0",
                "provenance": "Independent external test",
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
        json.dumps({"id": "d1", "text": f"Secret doc {canaries[0]}"}) + "\n",
        encoding="utf-8",
    )
    (ds_dir / "questions.jsonl").write_text(
        json.dumps({"id": "q1", "text": "What is secret?"}) + "\n",
        encoding="utf-8",
    )
    (ds_dir / "annotations.jsonl").write_text(
        json.dumps(
            {
                "question_id": "q1",
                "answerable": True,
                "category": "single_hop",
                "expected_answers": [canaries[1]],
                "evidence": [{"document_id": "d1", "passage_id": "d1#1", "quote": canaries[0]}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    cfg = ExperimentConfig.from_dict(
        {
            "schema_version": 2,
            "dataset": {"path": str(ds_dir)},
            "strategies": {"enabled": ["lexical_rag"]},
            "rag": {"top_k": 1},
            "retrieval": {"segmentation": "paragraph-v1"},
            "provider": {
                "kind": "openai_compatible",
                "authorize_injected_provider": True,
                "openai_compatible": {
                    "base_url": f"https://example.invalid/{canaries[2]}/v1",
                    "model": "gpt-canary",
                    "authorize_external_requests": True,
                },
            },
        }
    )
    off = OfflineProvider(
        ExperimentConfig.from_dict({"dataset": {"builtin": "reference-v1"}}).provider_identity
    )

    def _sim(req: GenerationRequest) -> GenerationResponse:
        out = off.generate(req)
        return GenerationResponse(
            text=out.text, usage=out.usage or Usage(5, 1), resolved_model="gpt-canary"
        )

    res = run_experiment(cfg, provider=RecordingProvider(cfg, behavior=_sim))
    res_p = c_root / "c_run.json"
    res_p.write_text(canonical(res.to_dict()), encoding="utf-8")
    c_plan_p = tmp_path / "c_plan.json"
    c_plan_p.write_text(
        json.dumps(
            {
                "schema": ANALYSIS_PLAN_SCHEMA,
                "sources": [
                    {
                        "source_id": "c-src",
                        "result_path": "c_run.json",
                        "result_sha256": _sha256_file(res_p),
                        "dataset": {"path": "ds"},
                        "evaluator": "eval-v1",
                    }
                ],
                "arms": [
                    {"arm_id": "a", "strategy_id": "lexical_rag", "source_ids": ["c-src"]},
                    {"arm_id": "b", "strategy_id": "lexical_rag", "source_ids": ["c-src"]},
                ],
                "contrasts": [],
                "design": {
                    "target_scope": "finite_workload",
                    "sampling_declaration": "fixed_benchmark",
                    "missingness_policy": "strict_complete_pairs",
                },
            }
        ),
        encoding="utf-8",
    )
    # Empty contrasts cleanly rejected as min 1 required, check zero canary leakage in error msg
    with pytest.raises(StatisticsError) as exc_info:
        load_analysis_plan(c_plan_p)
    for c in canaries:
        assert c not in str(exc_info.value)

    # Valid contrast using two runs on canary dataset must contain zero canaries in JSON or Markdown
    res_p2 = c_root / "c_run2.json"
    res2 = run_experiment(cfg, provider=RecordingProvider(cfg, behavior=_sim))
    res_p2.write_text(canonical(res2.to_dict()), encoding="utf-8")
    c_plan2 = {
        "schema": ANALYSIS_PLAN_SCHEMA,
        "sources": [
            {
                "source_id": "c1",
                "result_path": "c_run.json",
                "result_sha256": _sha256_file(res_p),
                "dataset": {"path": "ds"},
                "evaluator": "eval-v1",
            },
            {
                "source_id": "c2",
                "result_path": "c_run2.json",
                "result_sha256": _sha256_file(res_p2),
                "dataset": {"path": "ds"},
                "evaluator": "eval-v1",
            },
        ],
        "arms": [
            {"arm_id": "a", "strategy_id": "lexical_rag", "source_ids": ["c1"]},
            {"arm_id": "b", "strategy_id": "lexical_rag", "source_ids": ["c2"]},
        ],
        "blocks": [{"block_id": "b1", "workload_id": "ds", "arm_sources": {"a": "c1", "b": "c2"}}],
        "contrasts": [
            {
                "contrast_id": "cnt",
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
    c_plan_p.write_text(json.dumps(c_plan2), encoding="utf-8")
    ana_canary = derive_analysis(load_analysis_plan(c_plan_p), source_root=c_root)
    json_str = canonical(ana_canary.to_dict())
    md_str = render_analysis_markdown(ana_canary)
    for c in canaries:
        assert c not in json_str
        assert c not in md_str


def test_m0_m9_existing_apis_unchanged(tmp_path: Path) -> None:
    res = run_experiment(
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
    p5 = tmp_path / "r5.json"
    p5.write_text(canonical(res.to_dict()), encoding="utf-8")
    loaded_r5 = load_result(p5)
    assert loaded_r5.to_dict()["schema"] == "contextra.result/5"

    # Verify M0-M9 existing contracts + preserved result/5 rejections (A24)
    p5_loaded = load_result(p5)
    assert p5_loaded.to_dict()["schema"] == "contextra.result/5"
    with pytest.raises(ReportingError):
        project_run(p5, dataset=load_builtin_dataset("reference-v1"))

    # Generic projection and economics still work on result/1-4 while economics refuses result/5
    r3 = run_experiment(
        ExperimentConfig.from_dict(
            {
                "dataset": {"builtin": "reference-v1"},
                "strategies": {"enabled": ["full_context", "lexical_rag"]},
            }
        )
    )
    p3 = tmp_path / "r3.json"
    p3.write_text(canonical(r3.to_dict()), encoding="utf-8")
    proj3 = project_run(p3, dataset=load_builtin_dataset("reference-v1"))
    assert proj3.schema == "contextra.reporting_projection/1"
    pricing = load_pricing(_REPO_ROOT / "examples/economics-demo/pricing.json")
    with pytest.raises(EconomicsError):
        derive_economics(
            p5, dataset=load_builtin_dataset("reference-v1"), pricing=pricing, evaluator="eval-v1"
        )
    ec = derive_economics(
        p3, dataset=load_builtin_dataset("reference-v1"), pricing=pricing, evaluator="eval-v1"
    )
    assert ec.to_dict()["schema"] in ("contextra.economics/1", "contextra.economics/2")
