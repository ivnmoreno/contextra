from pathlib import Path
from typing import Any, cast

import pytest

from contextra import evaluate_result, load_config, load_dataset, run_experiment
from contextra.dataset import Dataset
from contextra.economics import _admit_source_and_binding
from contextra.jsonio import EconomicsError, as_array, as_object, canonical, fingerprint
from contextra.pricing import load_pricing
from contextra.reference_profile import ReferenceProfile, load_reference_profile
from contextra.replay import EvaluationArtifact

ROOT = Path(__file__).parents[2]
DEMO = ROOT / "examples/evaluation-demo"


def _setup_demo(tmp_path: Path) -> tuple[Path, Dataset, ReferenceProfile, EvaluationArtifact]:
    dataset = load_dataset(DEMO / "dataset")
    profile = load_reference_profile(DEMO / "profile.json", dataset=dataset)
    result = run_experiment(load_config(DEMO / "config.toml"))
    src = tmp_path / "source.json"
    src.write_text(canonical(result.to_dict()), encoding="utf-8")
    eval_art = evaluate_result(src, dataset=dataset, profile=profile, evaluator="eval-v2")
    return src, dataset, profile, eval_art


def test_eval_v2_binding_single_read_and_private_outcomes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, dataset, profile, eval_art = _setup_demo(tmp_path)
    pricing = load_pricing(ROOT / "examples/economics-demo/pricing.json")
    eval_path = tmp_path / "evaluation.json"
    eval_path.write_text(canonical(eval_art.to_dict()), encoding="utf-8")

    # Binary reads on source must be exactly 1 even under eval-v2 path evaluation
    src_reads = 0
    real_open = open

    def spy_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        nonlocal src_reads
        if isinstance(file, (str, Path)) and Path(file) == src and "b" in mode:
            src_reads += 1
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr("builtins.open", spy_open)
    bound_from_path = _admit_source_and_binding(
        src,
        dataset=dataset,
        pricing=pricing,
        evaluator="eval-v2",
        profile=profile,
        evaluation=eval_path,
    )
    assert src_reads == 1

    bound_from_obj = _admit_source_and_binding(
        src,
        dataset=dataset,
        pricing=pricing,
        evaluator="eval-v2",
        profile=profile,
        evaluation=eval_art,
    )
    assert src_reads == 2
    assert bound_from_path.binding.evaluator == "eval-v2"
    assert bound_from_path.binding.evaluation_source == "validated_derived_eval_v2"
    assert bound_from_path.binding == bound_from_obj.binding
    assert dict(bound_from_path.binding.outcomes_by_pair) == {
        ("q01", "full_context"): "strict_component_match",
        ("q01", "lexical_rag"): "strict_component_match",
        ("q02", "full_context"): "justified_abstention",
        ("q02", "lexical_rag"): "justified_abstention",
    }
    wire = bound_from_path.binding.to_dict()
    assert "outcomes_by_pair" not in wire
    assert wire["profile"] == {
        "schema": profile.schema,
        "profile_id": profile.profile_id,
        "revision": profile.revision,
        "fingerprint": profile.fingerprint,
    }
    assert wire["evaluation_artifact"] == {
        "schema": "contextra.evaluation/1",
        "content_sha256": eval_art.to_dict()["content_sha256"],
    }


def test_eval_v2_requires_validated_profile_object_and_rejects_forgery(tmp_path: Path) -> None:
    src, dataset, profile, eval_art = _setup_demo(tmp_path)
    pricing = load_pricing(ROOT / "examples/economics-demo/pricing.json")

    # Unsupported evaluator & missing required inputs
    for bad_eval in ("eval-v3", "", "default"):
        with pytest.raises(EconomicsError, match="^evaluation: unsupported evaluator$"):
            _admit_source_and_binding(src, dataset=dataset, pricing=pricing, evaluator=bad_eval)
    with pytest.raises(EconomicsError):
        _admit_source_and_binding(src, dataset=dataset, pricing=pricing, evaluator="eval-v2")
    with pytest.raises(EconomicsError):
        _admit_source_and_binding(
            src, dataset=dataset, pricing=pricing, evaluator="eval-v2", profile=profile
        )
    # Profile path rejected in API
    with pytest.raises(EconomicsError):
        _admit_source_and_binding(
            src,
            dataset=dataset,
            pricing=pricing,
            evaluator="eval-v2",
            profile=cast(ReferenceProfile, DEMO / "profile.json"),
            evaluation=eval_art,
        )
    # Raw dict evaluation rejected
    with pytest.raises(EconomicsError):
        _admit_source_and_binding(
            src,
            dataset=dataset,
            pricing=pricing,
            evaluator="eval-v2",
            profile=profile,
            evaluation=cast(EvaluationArtifact, eval_art.to_dict()),
        )

    # Tampered + rehashed EvaluationArtifact rejected
    for field_target in ("outcome", "digest", "schema", "depth_or_count"):
        payload = eval_art.to_dict()
        if field_target == "outcome":
            as_object(as_array(payload["rows"])[0])["outcome"] = "no_component_match"
        elif field_target == "digest":
            as_object(payload["profile"])["fingerprint"] = "0" * 64
        elif field_target == "schema":
            payload["schema"] = "contextra.evaluation/9"
        else:
            as_array(payload["rows"]).pop()
        del payload["content_sha256"]
        payload["content_sha256"] = fingerprint(payload)
        bad_eval_path = tmp_path / f"bad_{field_target}.json"
        bad_eval_path.write_text(canonical(payload), encoding="utf-8")
        with pytest.raises(EconomicsError):
            _admit_source_and_binding(
                src,
                dataset=dataset,
                pricing=pricing,
                evaluator="eval-v2",
                profile=profile,
                evaluation=bad_eval_path,
            )


def test_eval_v2_bounded_snapshot_and_file_caps(tmp_path: Path) -> None:
    src, dataset, profile, eval_art = _setup_demo(tmp_path)
    pricing = load_pricing(ROOT / "examples/economics-demo/pricing.json")
    eval_path = tmp_path / "eval.json"
    eval_raw = canonical(eval_art.to_dict()).encode()
    eval_path.write_bytes(eval_raw)

    with pytest.raises(EconomicsError, match="^evaluation: input exceeds byte limit$"):
        _admit_source_and_binding(
            src,
            dataset=dataset,
            pricing=pricing,
            evaluator="eval-v2",
            profile=profile,
            evaluation=eval_path,
            max_eval_bytes=len(eval_raw) - 1,
        )
    with pytest.raises(EconomicsError, match="^profile: input exceeds byte limit$"):
        _admit_source_and_binding(
            src,
            dataset=dataset,
            pricing=pricing,
            evaluator="eval-v2",
            profile=profile,
            evaluation=eval_art,
            max_profile_bytes=10,
        )
