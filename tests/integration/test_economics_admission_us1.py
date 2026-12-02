import hashlib
import json
import socket
from pathlib import Path
from typing import Any, cast

import pytest

from contextra import evaluate_result, load_config, load_dataset, run_experiment
from contextra.dataset import Dataset
from contextra.economics import (
    _admit_source_and_eval_v1,
    _bind_eval_v1_outcomes,
    _validate_pricing_bindings,
)
from contextra.jsonio import EconomicsError, canonical
from contextra.pricing import PricingModel, load_pricing
from contextra.reference_profile import load_reference_profile
from tests.helpers import RecordingEmbedding, RecordingProvider, dense_config

ROOT = Path(__file__).parents[2]
DEMO = ROOT / "examples/evaluation-demo"


def _write_demo_run(tmp_path: Path, *, with_dense: bool = False) -> tuple[Path, Dataset]:
    if with_dense:
        cfg = dense_config()
        from contextra import load_builtin_dataset

        dataset = load_builtin_dataset("reference-v1")
    else:
        cfg = load_config(DEMO / "config.toml")
        dataset = load_dataset(DEMO / "dataset")
    result = run_experiment(cfg)
    src = tmp_path / "source.json"
    src.write_text(canonical(result.to_dict()), encoding="utf-8")
    return src, dataset


def test_single_read_eval_v1_admission_and_zero_network_or_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, dataset = _write_demo_run(tmp_path, with_dense=False)
    pricing = load_pricing(ROOT / "examples/economics-demo/pricing.json")
    before_src = hashlib.sha256(src.read_bytes()).hexdigest()

    open_reads = 0
    real_open = open

    def spy_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        nonlocal open_reads
        if isinstance(file, (str, Path)) and Path(file) == src and "b" in mode:
            open_reads += 1
        return real_open(file, mode, *args, **kwargs)

    def blocked_socket(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("network blocked during economics admission")

    def forbidden_provider(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("provider must not run during economics admission")

    monkeypatch.setattr("builtins.open", spy_open)
    monkeypatch.setattr(socket, "socket", blocked_socket)
    monkeypatch.setattr("contextra.runner.resolve_provider", forbidden_provider)
    monkeypatch.setattr("contextra.runner.resolve_embedding", forbidden_provider)
    monkeypatch.setattr("contextra.runner.run_experiment", forbidden_provider)

    admitted = _admit_source_and_eval_v1(src, dataset=dataset, pricing=pricing)
    assert open_reads == 1
    assert hashlib.sha256(src.read_bytes()).hexdigest() == before_src
    assert admitted.replay.identity.sha256 == before_src
    assert admitted.outcomes_by_pair == {
        ("q01", "full_context"): "incorrect",
        ("q01", "lexical_rag"): "incorrect",
        ("q02", "full_context"): "justified_abstention",
        ("q02", "lexical_rag"): "justified_abstention",
    }


def test_eval_v1_rejects_profile_or_evaluation(tmp_path: Path) -> None:
    src, dataset = _write_demo_run(tmp_path, with_dense=False)
    pricing = load_pricing(ROOT / "examples/economics-demo/pricing.json")
    profile = load_reference_profile(DEMO / "profile.json", dataset=dataset)
    eval_art = evaluate_result(src, dataset=dataset, profile=profile, evaluator="eval-v2")

    with pytest.raises(EconomicsError):
        _admit_source_and_eval_v1(src, dataset=dataset, pricing=pricing, profile=profile)
    with pytest.raises(EconomicsError):
        _admit_source_and_eval_v1(src, dataset=dataset, pricing=pricing, evaluation=eval_art)


def test_provider_model_bound_generation_and_embedding_checks(tmp_path: Path) -> None:
    def _pricing(
        name: str, bindings: dict[str, Any], excluded: list[str] | None = None
    ) -> PricingModel:
        p = tmp_path / name
        p.write_text(
            json.dumps(
                {
                    "schema": "contextra.pricing/1",
                    "pricing_id": name,
                    "version": "1",
                    "currency": "USD",
                    "basis_kind": "provider_model_bound",
                    "basis_description": "Bound admission test.",
                    "bindings": bindings,
                    "excluded_categories": excluded or [],
                    "excluded_triggers": [],
                    "token_rates": {},
                    "fixed_charges": [],
                }
            ),
            encoding="utf-8",
        )
        return load_pricing(p)

    # Active dense source has both offline generation & offline hash-bow-v1 embedding
    provider_meta = {"kind": "offline", "model": "extractive-v1"}
    emb_meta = {"kind": "offline", "requested_model": "hash-bow-v1"}

    matched_both = _pricing(
        "m_both.json",
        {
            "generation": {"provider_kind": "offline", "model": "extractive-v1"},
            "embedding": {"provider_kind": "offline", "model": "hash-bow-v1"},
        },
    )
    _validate_pricing_bindings(matched_both, ("full_context", "dense_rag"), provider_meta, emb_meta)

    # Mismatched generation model rejects
    bad_gen = _pricing(
        "bad_gen.json",
        {
            "generation": {"provider_kind": "offline", "model": "wrong-model"},
            "embedding": {"provider_kind": "offline", "model": "hash-bow-v1"},
        },
    )
    with pytest.raises(EconomicsError):
        _validate_pricing_bindings(bad_gen, ("full_context", "dense_rag"), provider_meta, emb_meta)

    # Missing generation binding rejects unless both generation_input & generation_output excluded
    emb_only = _pricing(
        "emb_only.json", {"embedding": {"provider_kind": "offline", "model": "hash-bow-v1"}}
    )
    with pytest.raises(EconomicsError):
        _validate_pricing_bindings(emb_only, ("dense_rag",), provider_meta, emb_meta)
    emb_only_excl = _pricing(
        "emb_only_excl.json",
        {"embedding": {"provider_kind": "offline", "model": "hash-bow-v1"}},
        excluded=["generation_input", "generation_output"],
    )
    _validate_pricing_bindings(emb_only_excl, ("dense_rag",), provider_meta, emb_meta)

    # Missing embedding binding when dense_rag active and embedding categories not excluded rejects
    gen_only = _pricing(
        "gen_only.json", {"generation": {"provider_kind": "offline", "model": "extractive-v1"}}
    )
    with pytest.raises(EconomicsError):
        _validate_pricing_bindings(gen_only, ("dense_rag",), provider_meta, emb_meta)
    # Unused embedding binding allowed when dense_rag is not configured
    _validate_pricing_bindings(matched_both, ("full_context",), provider_meta, None)

    # Persisted Dense source admission round trip
    src_dense, ds_dense = _write_demo_run(tmp_path, with_dense=True)
    admitted = _admit_source_and_eval_v1(src_dense, dataset=ds_dense, pricing=matched_both)
    assert _bind_eval_v1_outcomes(admitted.replay) == admitted.outcomes_by_pair
    with pytest.raises(EconomicsError):
        _admit_source_and_eval_v1(src_dense, dataset=ds_dense, pricing=gen_only)


def test_projected_count_and_dataset_object_bounds(tmp_path: Path) -> None:
    src, dataset = _write_demo_run(tmp_path, with_dense=False)
    pricing = load_pricing(ROOT / "examples/economics-demo/pricing.json")
    with pytest.raises(EconomicsError, match="^source: workload exceeds entry limit$"):
        _admit_source_and_eval_v1(src, dataset=dataset, pricing=pricing, max_entries=25)
    with pytest.raises(EconomicsError, match="^dataset: expected a Dataset$"):
        _admit_source_and_eval_v1(
            src,
            dataset=cast(Dataset, {}),
            pricing=pricing,
        )


def test_recording_doubles_unused_check(tmp_path: Path) -> None:
    # Ensure RecordingProvider / RecordingEmbedding work cleanly if imported by derived fixtures
    cfg = dense_config()
    _ = RecordingProvider(cfg)
    _ = RecordingEmbedding(cfg)
    assert True
