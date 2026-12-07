"""Integration tests for M9 retrieval treatments, replay, evaluation, security, and parity."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, cast

import pytest

import contextra.results as results_mod
import contextra.runner as runner_mod
from contextra import (
    ConfigError,
    Dataset,
    EconomicsError,
    EvaluationError,
    ExperimentConfig,
    OutputError,
    ReportingError,
    ResultError,
    ScenarioError,
    compare_runs,
    derive_code_report,
    derive_economics,
    derive_language_report,
    evaluate_result,
    generate_scenario_dataset,
    get_scenario,
    instantiate_scenario,
    load_builtin_code_profile,
    load_builtin_dataset,
    load_builtin_reference_profile,
    load_pricing,
    load_result,
    project_run,
    render_report,
    run_experiment,
    verify_code_report,
)
from contextra.dataset import Document, QuestionAnnotation
from contextra.embeddings import (
    EmbeddingError,
    EmbeddingIdentity,
    EmbeddingRequest,
    EmbeddingResponse,
    ResolvedIdentity,
)
from contextra.expanded_metrics import sufficiency_for_segments
from contextra.jsonio import Json, canonical, loads
from contextra.providers import (
    AuthorizationError,
    GenerationRequest,
    GenerationResponse,
    ProviderError,
    ProviderIdentity,
    Usage,
)
from contextra.reference_profile import EvidenceAtom, EvidenceGroup, SufficientRoute
from contextra.replay_source import read_replay_source
from contextra.results import (
    deterministic_fingerprint,
    reserve_output,
    save_reserved,
    write_result,
)
from contextra.retrieval_study import _extract_cell_resources
from contextra.retrieval_treatments import (
    MAX_V5_ARTIFACT_BYTES,
    MAX_V5_CHUNKS,
    build_chunk_manifest,
)
from contextra.strategies import Segment
from contextra.suites import run_suite


class _StubEmbedding:
    def __init__(
        self,
        identity: EmbeddingIdentity,
        *,
        canary_leak: str | None = None,
        fail_query: bool = False,
        fail_prep: bool = False,
    ) -> None:
        self.identity = identity
        self.canary_leak = canary_leak
        self.fail_query = fail_query
        self.fail_prep = fail_prep
        self.calls: list[tuple[str, ...]] = []

    def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
        self.calls.append(request.inputs)
        is_query = len(request.inputs) == 1 and request.inputs[0].startswith("search_query: ")
        if not is_query and self.fail_prep:
            raise EmbeddingError("timeout")
        if is_query and self.fail_query:
            raise EmbeddingError("timeout")
        vecs: list[tuple[float, ...]] = []
        dim = 64 if self.identity.kind == "offline" else 2
        for idx, text in enumerate(request.inputs):
            # Deterministic synthetic embedding varying by model name.
            bias = 1.0 if "alpha" in self.identity.model else -1.0
            vecs.append((bias * (idx + 1.0), float(len(text) % 7 + 1), *(0.0,) * (dim - 2)))
        resolved = ResolvedIdentity(
            model=self.identity.model,
            digest=self.canary_leak if self.canary_leak else "sha256:stub",
            version="1",
            tokenizer="stub-tok",
        )
        return EmbeddingResponse(
            tuple(vecs), tokens=len(request.inputs) * 4, resolved_identity=resolved
        )


class _FailingProvider:
    def __init__(self, identity: ProviderIdentity, *, fail_on: int = 1) -> None:
        self.identity = identity
        self.fail_on = fail_on
        self.calls = 0

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.calls += 1
        if self.calls == self.fail_on:
            raise ProviderError("timeout")
        return GenerationResponse("INSUFFICIENT_INFORMATION", resolved_model=self.identity.model)


def test_schema1_vs_schema2_parity_lexical_and_dense_f012_02(tmp_path: Path) -> None:
    for strat in ("lexical_rag", "dense_rag"):
        base_dict: dict[str, Json] = {
            "dataset": {"builtin": "semantic-v1"},
            "strategies": {"enabled": [strat]},
            "rag": {"top_k": 3},
            "generation": {"temperature": 0.0, "max_output_tokens": 256, "seed": 0},
        }
        v5_dict: dict[str, Json] = {
            **base_dict,
            "schema_version": 2,
            "retrieval": {
                "segmentation": "paragraph-v1",
                "candidate_depth": 6,
                "reranker": "none",
                **({"lexical_analyzer": "lexical-v1"} if strat == "lexical_rag" else {}),
            },
        }
        if strat == "dense_rag":
            base_dict["embedding"] = {"kind": "offline"}
            v5_dict["embedding"] = {"kind": "offline"}

        cfg1 = ExperimentConfig.from_dict(base_dict)
        cfg2 = ExperimentConfig.from_dict(v5_dict)
        res1 = cast(
            dict[str, Any], run_experiment(cfg1, output_dir=tmp_path / f"{strat}_v1").to_dict()
        )
        res2 = cast(
            dict[str, Any], run_experiment(cfg2, output_dir=tmp_path / f"{strat}_v5").to_dict()
        )
        assert res1["schema"] == "contextra.result/2"
        assert res2["schema"] == "contextra.result/5"

        for o1, o2, e1, e2 in zip(
            res1["observations"],
            res2["observations"],
            res1["evaluation"],
            res2["evaluation"],
            strict=True,
        ):
            t1 = o1["trace"]
            t2 = o2["trace"]
            assert t1["selected"] == t2["selected"]
            rank_key = "lexical_candidates" if strat == "lexical_rag" else "dense_candidates"
            k = len(t1["selected"])
            assert [
                (item["passage_id"], item["score"], item["rank"]) for item in t1["ranked"][:k]
            ] == [(item["chunk_id"], item["score"], item["rank"]) for item in t2[rank_key][:k]]
            assert o1["delivered_context"] == o2["delivered_context"]
            assert o1.get("answer") == o2.get("answer")
            assert o1["tokens"] == o2["tokens"]
            assert o1["cost"] == o2["cost"]
            assert e1 == e2


def test_evidence_union_oracle_and_noncanonical_ranking_f012_09(tmp_path: Path) -> None:
    route_single = SufficientRoute(
        "r1",
        (EvidenceGroup("g1", (EvidenceAtom("a1", "D", 2, 8, "234567"),)),),
    )
    # Two slices [0,5) and [5,9) cover [2,8) despite neither covering it alone.
    sat = sufficiency_for_segments(
        (
            Segment("D", 0, 5, "h1"),
            Segment("D", 5, 9, "h2"),
        ),
        (route_single,),
        answerable=True,
        status="completed",
        request_attempted=True,
    )
    assert sat["state"] == "measured" and sat["sufficient"] is True

    # Gap [0,5) and [6,9) misses char 5.
    gap = sufficiency_for_segments(
        (
            Segment("D", 0, 5, "h1"),
            Segment("D", 6, 9, "h2"),
        ),
        (route_single,),
        answerable=True,
        status="completed",
        request_attempted=True,
    )
    assert gap["state"] == "measured" and gap["sufficient"] is False

    # Duplicate [0,5) cannot fill gap; wrong doc [0,10) never matches.
    dup_wrong = sufficiency_for_segments(
        (
            Segment("D", 0, 5, "h1"),
            Segment("D", 0, 5, "h1"),
            Segment("OTHER", 0, 10, "h3"),
        ),
        (route_single,),
        answerable=True,
        status="completed",
        request_attempted=True,
    )
    assert dup_wrong["sufficient"] is False

    # Two-group conjunctive route with 1 satisfied = 0.5, alternative route sufficient.
    conj_routes = (
        SufficientRoute(
            "conj",
            (
                EvidenceGroup("g1", (EvidenceAtom("a1", "D", 0, 2, "01"),)),
                EvidenceGroup("g2", (EvidenceAtom("a2", "D", 8, 10, "89"),)),
            ),
        ),
        SufficientRoute(
            "alt",
            (EvidenceGroup("g_alt", (EvidenceAtom("a3", "E", 0, 3, "xyz"),)),),
        ),
    )
    partial_only = sufficiency_for_segments(
        (Segment("D", 0, 5, "h1"),),
        (conj_routes[0],),
        answerable=True,
        status="completed",
        request_attempted=True,
    )
    assert partial_only["best_route_group_coverage"] == 0.5
    assert partial_only["sufficient"] is False

    alt_ok = sufficiency_for_segments(
        (Segment("D", 0, 5, "h1"), Segment("E", 0, 3, "h2")),
        conj_routes,
        answerable=True,
        status="completed",
        request_attempted=True,
    )
    assert alt_ok["sufficient"] is True
    assert alt_ok["best_route_id"] == "alt"

    # Window segmentation marks eval-v2 ranking not_applicable (noncanonical_segmentation).
    wl = generate_scenario_dataset(
        "ref-002-semantic-search",
        seed=12001,
        split="tuning",
        dimensions={"document_count": 8, "unanswerable_count": 2, "corpus_size_band": "tiny"},
    )
    cfg_w = ExperimentConfig.from_dict(
        {
            "schema_version": 2,
            "dataset": {"builtin": "ref007-python-r1-v1"},
            "strategies": {"enabled": ["lexical_rag"]},
            "rag": {"top_k": 3},
            "retrieval": {
                "segmentation": "whitespace-window-v1",
                "chunk_size": 32,
                "chunk_overlap": 8,
                "lexical_analyzer": "identifier-v1",
                "candidate_depth": 12,
                "reranker": "none",
            },
            "output": {"retain_delivered_context": True},
        }
    )
    res_w = run_experiment(cfg_w, output_dir=tmp_path / "win_run")
    res_w_path = tmp_path / "win_run" / str(res_w.run["run_id"]) / "result.json"
    ds_code = load_builtin_dataset("ref007-python-r1-v1")
    prof_code = load_builtin_reference_profile("ref007-python-r1-v1", dataset=ds_code)
    ev_w = cast(
        dict[str, Any],
        evaluate_result(
            res_w_path, dataset=ds_code, profile=prof_code, evaluator="eval-v2"
        ).to_dict(),
    )
    for row in ev_w["rows"]:
        assert row["ranking"] == {"state": "not_applicable", "reason": "noncanonical_segmentation"}

    # Code companion report works on v5 code results.
    cprof = load_builtin_code_profile(
        "ref007-python-r1-v1", dataset=ds_code, reference_profile=prof_code
    )
    crep = derive_code_report(
        res_w_path, dataset=ds_code, reference_profile=prof_code, code_profile=cprof
    )
    verify_code_report(
        crep, res_w_path, dataset=ds_code, reference_profile=prof_code, code_profile=cprof
    )
    assert wl.split == "tuning"


def test_capacity_boundary_and_overlap_f012_08(tmp_path: Path) -> None:
    base_cfg: dict[str, Json] = {
        "schema_version": 2,
        "dataset": {"builtin": "reference-v1"},
        "strategies": {"enabled": ["lexical_rag"]},
        "rag": {"top_k": 2},
        "retrieval": {
            "segmentation": "whitespace-window-v1",
            "chunk_size": 16,
            "chunk_overlap": 4,
            "lexical_analyzer": "lexical-v1",
            "candidate_depth": 6,
            "reranker": "none",
        },
        "generation": {"temperature": 0.0, "max_output_tokens": 64, "seed": 0},
        "budget": {"context_window_tokens": 8192},
        "output": {"retain_delivered_context": True},
    }
    res_fit = cast(
        dict[str, Any],
        run_experiment(ExperimentConfig.from_dict(base_cfg), output_dir=tmp_path / "fit").to_dict(),
    )
    max_req = max(
        int(o["budget_check"]["estimated_prompt_tokens"]) + 64 for o in res_fit["observations"]
    )

    # Exact boundary fits; one token smaller causes incompatible without generation.
    at_bound = deepcopy(base_cfg)
    at_bound["budget"] = {"context_window_tokens": max_req}
    one_under = deepcopy(base_cfg)
    one_under["budget"] = {"context_window_tokens": max_req - 1}

    res_ok = cast(
        dict[str, Any],
        run_experiment(ExperimentConfig.from_dict(at_bound), output_dir=tmp_path / "ok").to_dict(),
    )
    res_over = cast(
        dict[str, Any],
        run_experiment(
            ExperimentConfig.from_dict(one_under), output_dir=tmp_path / "over"
        ).to_dict(),
    )
    assert all(o["status"] == "completed" for o in res_ok["observations"])
    incomp = [o for o in res_over["observations"] if o["status"] == "incompatible"]
    assert incomp
    for o in incomp:
        assert o["request_attempted"] is False
        assert o["budget_check"]["compatible"] is False
        assert o["timings"]["generation_ms"]["origin"] == "not_applicable"


def test_identity_tampering_and_replay_verification_f012_10_11(tmp_path: Path) -> None:
    ds = load_builtin_dataset("ref007-python-r1-v1")
    base: dict[str, Json] = {
        "schema_version": 2,
        "dataset": {"builtin": "ref007-python-r1-v1"},
        "strategies": {"enabled": ["fusion_rag"]},
        "rag": {"top_k": 3},
        "retrieval": {
            "segmentation": "whitespace-window-v1",
            "chunk_size": 32,
            "chunk_overlap": 8,
            "lexical_analyzer": "identifier-v1",
            "candidate_depth": 12,
            "reranker": "exact-token-coverage-v1",
        },
        "embedding": {"kind": "offline"},
    }
    cfg_a = ExperimentConfig.from_dict(base)
    cfg_k = ExperimentConfig.from_dict(deepcopy(base) | {"rag": {"top_k": 4}})
    res_a1 = cast(dict[str, Any], run_experiment(cfg_a, output_dir=tmp_path / "r1").to_dict())
    res_a2 = cast(dict[str, Any], run_experiment(cfg_a, output_dir=tmp_path / "r2").to_dict())
    res_k = cast(dict[str, Any], run_experiment(cfg_k, output_dir=tmp_path / "rk").to_dict())

    assert res_a1["run"]["run_id"] != res_a2["run"]["run_id"]
    assert res_a1["deterministic_content_sha256"] == res_a2["deterministic_content_sha256"]
    assert (
        res_a1["retrieval_treatment"]["treatment_fingerprint"]
        != res_k["retrieval_treatment"]["treatment_fingerprint"]
    )
    assert (
        res_a1["retrieval_treatment"]["retrieval_index_sha256"]
        == res_k["retrieval_treatment"]["retrieval_index_sha256"]
    )

    res_path = tmp_path / "r1" / str(res_a1["run"]["run_id"]) / "result.json"
    replay = read_replay_source(res_path, ds)
    assert replay.dense_scores_verified is True

    # Mutate fields AND recompute deterministic_content_sha256 -> replay/loader MUST reject forgery.
    raw_doc = json.loads(res_path.read_text(encoding="utf-8"))

    def _assert_result_rejected(mutator: object) -> None:
        doc = deepcopy(raw_doc)
        assert callable(mutator)
        mutator(doc)
        doc["deterministic_content_sha256"] = deterministic_fingerprint(doc)
        bad_path = tmp_path / "tampered.json"
        bad_path.write_text(canonical(doc), encoding="utf-8")
        with pytest.raises((ResultError, EvaluationError)):
            load_result(bad_path)

    def _assert_replay_rejected(mutator: object) -> None:
        doc = deepcopy(raw_doc)
        assert callable(mutator)
        mutator(doc)
        doc["deterministic_content_sha256"] = deterministic_fingerprint(doc)
        bad_path = tmp_path / "tampered_replay.json"
        bad_path.write_text(canonical(doc), encoding="utf-8")
        with pytest.raises((ResultError, EvaluationError)):
            read_replay_source(bad_path, ds)

    _assert_result_rejected(
        lambda d: d["observations"][0]["trace"]["lexical_candidates"][0].__setitem__("score", 0.0)
    )
    _assert_result_rejected(
        lambda d: d["observations"][0]["trace"]["dense_candidates"][0].__setitem__("score", 1.5)
    )
    _assert_result_rejected(
        lambda d: d["observations"][0]["trace"]["fusion_union"][0].__setitem__("score", 0.5)
    )
    _assert_result_rejected(
        lambda d: d["observations"][0]["trace"]["reranked_pool"][0].__setitem__("match_count", 99)
    )
    _assert_result_rejected(lambda d: d["retrieval_manifest"][0].__setitem__("sha256", "0" * 64))
    _assert_result_rejected(
        lambda d: d["observations"][0]["delivered_context"]["segments"][0].__setitem__(
            "char_end", 1
        )
    )
    _assert_result_rejected(
        lambda d: d["observations"][0]["budget_check"].__setitem__("estimated_prompt_tokens", 99999)
    )
    # Source-bound replay rejects subtle score/budget forgery that remains internally consistent!
    _assert_replay_rejected(
        lambda d: d["observations"][0]["budget_check"].__setitem__("estimated_prompt_tokens", 1)
    )
    _assert_replay_rejected(
        lambda d: d["observations"][0]["trace"]["lexical_candidates"][0].__setitem__("score", 99.0)
    )
    _assert_replay_rejected(
        lambda d: d["observations"][0]["trace"]["dense_candidates"][-1].__setitem__(
            "score", d["observations"][0]["trace"]["dense_candidates"][-1]["score"] - 0.0001
        )
    )


def test_injected_embeddings_failures_and_canary_isolation_f012_05_12_13(tmp_path: Path) -> None:
    ds = load_builtin_dataset("reference-v1")
    canary = "CANARY_SECRET_GOLD_VALUE_XYZ"

    def _cfg_for(model_name: str, *, strat: str = "fusion_rag") -> ExperimentConfig:
        return ExperimentConfig.from_dict(
            {
                "schema_version": 2,
                "dataset": {"builtin": "reference-v1"},
                "strategies": {"enabled": [strat]},
                "rag": {"top_k": 2},
                "retrieval": {
                    "segmentation": "paragraph-v1",
                    "candidate_depth": 4,
                    "reranker": "none",
                    **({"lexical_analyzer": "lexical-v1"} if strat == "fusion_rag" else {}),
                },
                "embedding": {
                    "kind": "ollama",
                    "authorize_injected_provider": True,
                    "ollama": {
                        "model": model_name,
                        "base_url": "http://127.0.0.1:11434/api/embed",
                        "authorize_external_requests": True,
                        "authorize_loopback_http": True,
                    },
                },
            }
        )

    cfg_a = _cfg_for("alpha-embed-v1")
    cfg_b = _cfg_for("beta-embed-v1")
    stub_a = _StubEmbedding(cfg_a.embedding_identity)
    stub_b = _StubEmbedding(cfg_b.embedding_identity)

    r_a = cast(
        dict[str, Any],
        run_experiment(cfg_a, embedding_provider=stub_a, output_dir=tmp_path / "ea").to_dict(),
    )
    r_b = cast(
        dict[str, Any],
        run_experiment(cfg_b, embedding_provider=stub_b, output_dir=tmp_path / "eb").to_dict(),
    )
    assert (
        r_a["retrieval_treatment"]["treatment_fingerprint"]
        != r_b["retrieval_treatment"]["treatment_fingerprint"]
    )
    # Non-offline replay discloses dense_scores_verified = False cleanly.
    pa = tmp_path / "ea" / str(r_a["run"]["run_id"]) / "result.json"
    assert read_replay_source(pa, ds).dense_scores_verified is False

    # Canary leaked back in resolved metadata triggers EmbeddingError on prep -> failure retained.
    canary_stub = _StubEmbedding(cfg_a.embedding_identity, canary_leak=canary)
    ds_canary = Dataset(
        ds.manifest,
        (Document(ds.corpus[0].id, ds.corpus[0].text + f"\n\n{canary}"), *ds.corpus[1:]),
        ds.questions,
        ds.annotations,
    )
    r_canary = cast(
        dict[str, Any],
        run_experiment(
            cfg_a, dataset=ds_canary, embedding_provider=canary_stub, output_dir=tmp_path / "ec"
        ).to_dict(),
    )
    assert r_canary["retrieval_preparation"]["status"] == "failed"
    assert all(
        o["status"] == "failed" and o["request_attempted"] is False
        for o in r_canary["observations"]
    )
    assert canary not in canonical(r_canary)

    # Query embedding failure in fusion_rag retains partial lexical stage & never falls back.
    q_fail_stub = _StubEmbedding(cfg_a.embedding_identity, fail_query=True)
    r_qf = cast(
        dict[str, Any],
        run_experiment(
            cfg_a,
            embedding_provider=q_fail_stub,
            output_dir=tmp_path / "qf",
        ).to_dict(),
    )
    for obs in r_qf["observations"]:
        assert obs["status"] == "failed"
        assert obs["failure_stage"] == "query_embedding"
        assert obs["request_attempted"] is False
        stages = obs["trace"]["stages"]
        assert stages["lexical_search"]["completed"] is True
        assert stages["dense_query_embedding"]["attempted"] is True
        assert stages["dense_query_embedding"]["completed"] is False

    # Provider failure on generation retains prior retrieval trace and marks generation failed.
    cfg_gen_fail = ExperimentConfig.from_dict(
        {
            "schema_version": 2,
            "dataset": {"builtin": "reference-v1"},
            "strategies": {"enabled": ["lexical_rag"]},
            "rag": {"top_k": 2},
            "retrieval": {"segmentation": "paragraph-v1", "candidate_depth": 4, "reranker": "none"},
            "provider": {"kind": "offline", "authorize_injected_provider": True},
        }
    )
    r_gf = cast(
        dict[str, Any],
        run_experiment(
            cfg_gen_fail,
            provider=_FailingProvider(cfg_gen_fail.provider_identity, fail_on=1),
            output_dir=tmp_path / "gf",
        ).to_dict(),
    )
    assert r_gf["observations"][0]["status"] == "failed"
    assert r_gf["observations"][0]["failure_stage"] == "generation"
    assert r_gf["observations"][1]["status"] == "completed"


def test_scenario_dimension_isolation_and_fail_closed_legacy_consumers(tmp_path: Path) -> None:
    sc = get_scenario("ref-002-semantic-search")
    ds_sem = load_builtin_dataset("semantic-v1")
    for forbidden_key in (
        "segmentation",
        "chunk_size",
        "chunk_overlap",
        "lexical_analyzer",
        "candidate_depth",
        "fusion",
        "retrieval",
    ):
        with pytest.raises(ScenarioError):
            instantiate_scenario(sc, ds_sem, dimensions={forbidden_key: "x"})

    # Run v5 and legacy v2 on ref007-python-r1-v1 and check fail-closed boundaries.
    cfg_v5 = ExperimentConfig.from_dict(
        {
            "schema_version": 2,
            "dataset": {"builtin": "ref007-python-r1-v1"},
            "strategies": {"enabled": ["lexical_rag"]},
            "rag": {"top_k": 3},
            "retrieval": {"segmentation": "paragraph-v1", "candidate_depth": 6, "reranker": "none"},
        }
    )
    cfg_v2 = ExperimentConfig.from_dict(
        {
            "schema_version": 1,
            "dataset": {"builtin": "ref007-python-r1-v1"},
            "strategies": {"enabled": ["lexical_rag"]},
        }
    )
    res_v5 = run_experiment(cfg_v5, output_dir=tmp_path / "v5")
    res_v2 = run_experiment(cfg_v2, output_dir=tmp_path / "v2")
    p_v5 = tmp_path / "v5" / str(res_v5.run["run_id"]) / "result.json"
    p_v2 = tmp_path / "v2" / str(res_v2.run["run_id"]) / "result.json"

    # Native report works on v5.
    md = render_report(load_result(p_v5))
    assert "Retrieval treatment" in md

    ds_code = load_builtin_dataset("ref007-python-r1-v1")
    pricing = load_pricing("examples/economics-demo/pricing.json")
    with pytest.raises(EconomicsError, match="contextra.result/5"):
        derive_economics(p_v5, dataset=ds_code, pricing=pricing, evaluator="eval-v1")

    with pytest.raises(ReportingError, match="contextra.result/5"):
        project_run(p_v5)
    with pytest.raises(ReportingError, match="contextra.result/5"):
        project_run(p_v5, dataset=ds_code)
    with pytest.raises(ReportingError, match="contextra.result/5"):
        compare_runs([p_v2, p_v5])

    ds_mul = load_builtin_dataset("ref004-mul-en-en-v1")
    prof_mul = load_builtin_reference_profile("ref004-mul-en-en-v1", dataset=ds_mul)
    cfg_mul = ExperimentConfig.from_dict(
        {
            "schema_version": 2,
            "dataset": {"builtin": "ref004-mul-en-en-v1"},
            "strategies": {"enabled": ["lexical_rag"]},
            "rag": {"top_k": 3},
            "retrieval": {"segmentation": "paragraph-v1", "candidate_depth": 6, "reranker": "none"},
        }
    )
    res_mul = run_experiment(cfg_mul, output_dir=tmp_path / "mul")
    p_mul = tmp_path / "mul" / str(res_mul.run["run_id"]) / "result.json"
    # Generic eval-v2 works on REF-004 v5, while language-report explicitly rejects v5.
    ev_mul = evaluate_result(p_mul, dataset=ds_mul, profile=prof_mul, evaluator="eval-v2")
    assert ev_mul.to_dict()["schema"] == "contextra.evaluation/2"
    with pytest.raises(ReportingError, match="contextra.result/5"):
        derive_language_report(p_mul, dataset=ds_mul, profile=prof_mul)


class _SpyGenerator:
    def __init__(self, identity: ProviderIdentity) -> None:
        self.identity = identity
        self.calls = 0

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.calls += 1
        return GenerationResponse("INSUFFICIENT_INFORMATION", Usage(11, 2), "spy-resolved-v1")


def test_no_duplicate_manifest_prep_and_preflight_bounds_ir012_07(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    def _counting_manifest(corpus: object, treatment: object) -> object:
        nonlocal calls
        calls += 1
        return build_chunk_manifest(corpus, treatment)  # type: ignore[arg-type]

    monkeypatch.setattr(runner_mod, "build_chunk_manifest", _counting_manifest)
    for strat in ("lexical_rag", "dense_rag", "fusion_rag"):
        calls = 0
        raw_cfg: dict[str, Json] = {
            "schema_version": 2,
            "dataset": {"builtin": "semantic-v1"},
            "strategies": {"enabled": [strat]},
            "rag": {"top_k": 3},
            "retrieval": {
                "segmentation": "whitespace-window-v1",
                "chunk_size": 32,
                "chunk_overlap": 8,
                "candidate_depth": 6,
                "reranker": "none",
            },
        }
        if strat != "dense_rag":
            cast(dict[str, Json], raw_cfg["retrieval"])["lexical_analyzer"] = "lexical-v1"
        if strat != "lexical_rag":
            raw_cfg["embedding"] = {"kind": "offline"}
        cfg = ExperimentConfig.from_dict(raw_cfg)
        res = cast(
            dict[str, Any],
            run_experiment(cfg, output_dir=tmp_path / f"once_{strat}").to_dict(),
        )
        assert calls == 1
        seg_ms = res["retrieval_preparation"]["segmentation_ms"]
        assert seg_ms["origin"] == "measured" and seg_ms["value"] >= 0.0
        strat_ms = res["strategy_preparation_ms"][strat]
        assert strat_ms["origin"] == "measured" and strat_ms["value"] >= seg_ms["value"]

    # Preflight rejects oversized chunk manifests BEFORE resolving provider or touching disk.
    ds = load_builtin_dataset("reference-v1")
    big_doc = Document("d-big", " ".join("tok" for _ in range(MAX_V5_CHUNKS + 25)))
    big_ann = QuestionAnnotation(ds.questions[0].id, False, (), (), None)
    oversized_ds = Dataset(ds.manifest, (big_doc,), ds.questions[:1], (big_ann,))
    bad_cfg = ExperimentConfig.from_dict(
        {
            "schema_version": 2,
            "dataset": {"builtin": "reference-v1"},
            "strategies": {"enabled": ["fusion_rag"]},
            "rag": {"top_k": 2},
            "retrieval": {
                "segmentation": "whitespace-window-v1",
                "chunk_size": 8,
                "chunk_overlap": 7,
                "lexical_analyzer": "lexical-v1",
                "candidate_depth": 4,
                "reranker": "none",
            },
            "embedding": {
                "kind": "ollama",
                "ollama": {
                    "model": "nomic-embed-text",
                    "base_url": "http://127.0.0.1:11434",
                    "authorize_external_requests": False,
                },
            },
        }
    )
    out_dir = tmp_path / "should_not_exist"
    with pytest.raises(ConfigError, match="preflight"):
        run_experiment(bad_cfg, dataset=oversized_ds, output_dir=out_dir)
    assert not out_dir.exists()


def test_bounded_publication_and_safe_io_ir012_06_10(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = ExperimentConfig.from_dict(
        {
            "schema_version": 2,
            "dataset": {"builtin": "ref007-python-r1-v1"},
            "strategies": {"enabled": ["lexical_rag"]},
            "rag": {"top_k": 3},
            "retrieval": {
                "segmentation": "paragraph-v1",
                "candidate_depth": 6,
                "reranker": "none",
            },
        }
    )
    res = run_experiment(cfg, output_dir=tmp_path / "src")
    res_path = tmp_path / "src" / str(res.run["run_id"]) / "result.json"
    ds_code = load_builtin_dataset("ref007-python-r1-v1")
    prof_code = load_builtin_reference_profile("ref007-python-r1-v1", dataset=ds_code)
    code_prof = load_builtin_code_profile(
        "ref007-python-r1-v1", dataset=ds_code, reference_profile=prof_code
    )

    # Parent symlink and parent traversal ("..") rejected on both output and input.
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(real_dir, target_is_directory=True)
    with pytest.raises(OutputError):
        run_experiment(cfg, output_dir=sym_parent / "sub")
    with pytest.raises(OutputError):
        write_result(res, sym_parent / "sub2")
    assert not list(real_dir.iterdir())
    with pytest.raises(OutputError):
        reserve_output(
            tmp_path / "sub" / ".." / "escape", str(res.run["run_id"]), reject_symlinks=True
        )

    with pytest.raises(ScenarioError):
        run_suite("retrieval", sym_parent / "suite_sym")
    with pytest.raises(AuthorizationError):
        no_auth_cfg = ExperimentConfig.from_dict(
            {
                "schema_version": 2,
                "dataset": {"builtin": "ref007-python-r1-v1"},
                "strategies": {"enabled": ["lexical_rag"]},
                "rag": {"top_k": 3},
                "retrieval": {
                    "segmentation": "paragraph-v1",
                    "candidate_depth": 6,
                    "reranker": "none",
                },
                "provider": {"kind": "offline"},
            }
        )
        run_experiment(no_auth_cfg, provider=_SpyGenerator(no_auth_cfg.provider_identity))

    # Publication rejects payloads exceeding MAX_V5_ARTIFACT_BYTES BEFORE writing any bytes.
    monkeypatch.setattr(results_mod, "MAX_V5_ARTIFACT_BYTES", 256)
    pub_dir = tmp_path / "too_big"
    with pytest.raises(OutputError):
        write_result(res, pub_dir)
    created_json = list(pub_dir.glob("*/result.json"))
    assert created_json and created_json[0].read_bytes() == b""
    reserved = reserve_output(
        tmp_path / "reserved_big", str(res.run["run_id"]), reject_symlinks=True
    )
    with pytest.raises(OutputError):
        save_reserved(res, reserved)
    assert (reserved[0] / "result.json").read_bytes() == b""
    monkeypatch.undo()

    # Oversized (> 32 MiB) raw input is rejected BEFORE json.loads is called.
    oversized = tmp_path / "oversized_v5.json"
    with oversized.open("wb") as handle:
        handle.write(res_path.read_bytes())
        handle.write(b" " * MAX_V5_ARTIFACT_BYTES)
    parse_calls = 0

    def _fail_loads(text: str) -> Json:
        nonlocal parse_calls
        parse_calls += 1
        return loads(text)

    monkeypatch.setattr(results_mod, "loads", _fail_loads)
    with pytest.raises(ResultError):
        load_result(oversized)
    with pytest.raises(EvaluationError):
        read_replay_source(oversized, ds_code)
    with pytest.raises(ReportingError):
        derive_code_report(
            oversized, dataset=ds_code, reference_profile=prof_code, code_profile=code_prof
        )
    assert parse_calls == 0

    # Deep nesting rejected cleanly before publication.
    deep_doc = res.to_dict()
    deep_doc["provider"] = {"a": {}}  # mutated dummy replaced cleanly via MAX_REPORTING_DEPTH check
    cur: dict[str, Json] = {}
    leaf = cur
    for _ in range(70):
        nxt: dict[str, Json] = {}
        leaf["n"] = nxt
        leaf = nxt
    bad_path = tmp_path / "deep.json"
    bad_path.write_text(canonical(deep_doc | {"provider": cur}), encoding="utf-8")
    with pytest.raises(ResultError):
        load_result(bad_path)


def test_strict_validation_state_transitions_and_provenance_ir012_03_04_05(
    tmp_path: Path,
) -> None:
    ds_sem = load_builtin_dataset("semantic-v1")
    ds_code = load_builtin_dataset("ref007-python-r1-v1")
    prof_code = load_builtin_reference_profile("ref007-python-r1-v1", dataset=ds_code)
    cprof_code = load_builtin_code_profile(
        "ref007-python-r1-v1", dataset=ds_code, reference_profile=prof_code
    )

    # Injected provider + injected embedding under kind='offline' preserve exact provenance.
    cfg_inj = ExperimentConfig.from_dict(
        {
            "schema_version": 2,
            "dataset": {"builtin": "ref007-python-r1-v1"},
            "strategies": {"enabled": ["fusion_rag"]},
            "rag": {"top_k": 3},
            "retrieval": {
                "segmentation": "paragraph-v1",
                "lexical_analyzer": "lexical-v1",
                "candidate_depth": 6,
                "reranker": "none",
            },
            "provider": {"kind": "offline", "authorize_injected_provider": True},
            "embedding": {"kind": "offline", "authorize_injected_provider": True},
        }
    )
    gen_inj = _SpyGenerator(cfg_inj.provider_identity)
    emb_inj = _StubEmbedding(cfg_inj.embedding_identity)
    res_inj = run_experiment(
        cfg_inj, provider=gen_inj, embedding_provider=emb_inj, output_dir=tmp_path / "inj"
    )
    inj_dict = cast(dict[str, Any], res_inj.to_dict())
    assert inj_dict["generation_execution_source"] == "injected_provider"
    assert inj_dict["embedding"]["fixture"] is False
    assert inj_dict["embedding"]["execution_source"] == "injected_provider"
    assert inj_dict["embedding_preparation"]["tokens"]["source"] == "injected_provider"
    obs0 = inj_dict["observations"][0]
    assert obs0["resolved_model"] == "spy-resolved-v1"
    assert obs0["tokens"]["prompt"]["source"] == "injected_provider"
    assert obs0["embedding"]["tokens"]["source"] == "injected_provider"

    inj_path = tmp_path / "inj" / str(inj_dict["run"]["run_id"]) / "result.json"
    assert read_replay_source(inj_path, ds_code).dense_scores_verified is False
    assert "injected_provider" in render_report(load_result(inj_path))
    crep = derive_code_report(
        inj_path, dataset=ds_code, reference_profile=prof_code, code_profile=cprof_code
    ).to_dict()
    assert cast(dict[str, Any], crep["provenance"])["execution_mode"] == "mixed_or_unknown"

    # Adversarial float/bool types, extra fields, and impossible stage transitions must be rejected.
    cfg_fuse = ExperimentConfig.from_dict(
        {
            "schema_version": 2,
            "dataset": {"builtin": "semantic-v1"},
            "strategies": {"enabled": ["fusion_rag"]},
            "rag": {"top_k": 3},
            "retrieval": {
                "segmentation": "paragraph-v1",
                "lexical_analyzer": "lexical-v1",
                "candidate_depth": 6,
                "reranker": "none",
            },
            "embedding": {"kind": "offline"},
        }
    )
    base_doc = cast(
        dict[str, Any], run_experiment(cfg_fuse, output_dir=tmp_path / "base").to_dict()
    )
    lex_idx = next(
        i for i, obs in enumerate(base_doc["observations"]) if obs["trace"]["lexical_candidates"]
    )
    lex_cid = base_doc["observations"][lex_idx]["trace"]["lexical_candidates"][0]["chunk_id"]
    fus_lex_idx = next(
        i
        for i, entry in enumerate(base_doc["observations"][lex_idx]["trace"]["fusion_union"])
        if entry["chunk_id"] == lex_cid
    )

    def _reject(mutator: object) -> None:
        doc = deepcopy(base_doc)
        assert callable(mutator)
        mutator(doc)
        doc["deterministic_content_sha256"] = deterministic_fingerprint(doc)
        p = tmp_path / "bad_v5.json"
        p.write_text(canonical(doc), encoding="utf-8")
        with pytest.raises((ResultError, EvaluationError)):
            load_result(p)
        with pytest.raises((ResultError, EvaluationError)):
            read_replay_source(p, ds_sem)

    _reject(lambda d: d["observations"][0]["trace"].__setitem__("candidate_depth", 6.0))
    _reject(lambda d: d["observations"][0]["trace"].__setitem__("lexical_qualifying_count", True))
    _reject(
        lambda d: d["observations"][lex_idx]["trace"]["lexical_candidates"][0].__setitem__(
            "rank", 1.0
        )
    )
    _reject(
        lambda d: d["observations"][lex_idx]["trace"]["fusion_union"][fus_lex_idx].__setitem__(
            "lexical_rank", 1.0
        )
    )
    _reject(
        lambda d: d["observations"][0]["delivered_context"]["segments"][0].__setitem__(
            "char_start", 0.0
        )
    )
    _reject(lambda d: d["evaluation"][0].__setitem__("extra_eval_key", 1))
    _reject(
        lambda d: d["retrieval_preparation"].__setitem__("reason", "should not exist when complete")
    )
    _reject(
        lambda d: d["observations"][0]["trace"]["stages"]["rerank"].update(
            applicable=False, attempted=False, completed=False
        )
    )
    _reject(
        lambda d: (
            d["observations"][0].__setitem__("resolved_model", "x")
            or d["observations"][0].__setitem__("request_attempted", False)
        )
    )
    _reject(lambda d: d.__setitem__("generation_execution_source", "endpoint"))

    # Verify _extract_cell_resources handles mixed complete + incompatible + missing observations.
    est_prompts = sorted(
        int(o["budget_check"]["estimated_prompt_tokens"]) for o in base_doc["observations"]
    )
    assert est_prompts[0] < est_prompts[-1]
    mid_window = ((est_prompts[0] + est_prompts[-1]) // 2) + 64
    incomp_cfg = ExperimentConfig.from_dict(
        {
            "schema_version": 2,
            "dataset": {"builtin": "semantic-v1"},
            "strategies": {"enabled": ["fusion_rag"]},
            "rag": {"top_k": 3},
            "retrieval": {
                "segmentation": "paragraph-v1",
                "lexical_analyzer": "lexical-v1",
                "candidate_depth": 6,
                "reranker": "none",
            },
            "embedding": {"kind": "offline"},
            "provider": {"kind": "offline", "offline": {"simulate_missing_usage": True}},
            "pricing": {
                "pricing_id": "p1",
                "currency": "USD",
                "input_per_million_tokens": 1.0,
                "output_per_million_tokens": 2.0,
            },
            "generation": {"temperature": 0.0, "max_output_tokens": 64, "seed": 0},
            "budget": {"context_window_tokens": mid_window},
        }
    )
    part_res = cast(dict[str, Any], run_experiment(incomp_cfg).to_dict())
    res_block = _extract_cell_resources(part_res, "fusion_rag", True, uses_dense=True)
    planned = cast(dict[str, Any], res_block["planned_prompt_tokens"])
    submitted = cast(dict[str, Any], res_block["submitted_prompt_tokens"])
    emb_q = cast(dict[str, Any], res_block["embedding_query_tokens"])
    gen_ms = cast(dict[str, Any], res_block["generation_ms"])
    gen_cost = cast(dict[str, Any], res_block["generation_cost"])
    assert planned["completeness"] == "complete"
    assert planned["n"] == len(part_res["observations"])
    assert 0 < submitted["n"] < planned["n"]
    assert submitted["unattempted_count"] > 0
    assert submitted["completeness"] == "partial"
    assert submitted["origin"] == "estimated"
    assert emb_q["completeness"] == "complete"
    assert gen_ms["completeness"] == "partial"
    assert gen_cost["labeling"] == "illustrative_offline"
