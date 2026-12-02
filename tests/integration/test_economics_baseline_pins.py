import hashlib
from pathlib import Path

import pytest

from contextra import load_builtin_dataset, load_result, render_report, run_experiment
from contextra.jsonio import ContextraError, EvaluationError, as_array, as_object, canonical
from contextra.reference_profile import load_reference_profile, validate_profile
from contextra.replay import evaluate_result, load_evaluation
from contextra.replay_source import read_replay_source
from tests.helpers import config

ROOT = Path(__file__).parents[2]
FIXTURES = ROOT / "tests/fixtures/results"
EVAL_DEMO = ROOT / "examples/evaluation-demo"
M1_RESULT = FIXTURES / "m1-offline-v1.json"
M1_REPORT = FIXTURES / "m1-offline-v1-report.md"
M2_RESULT = FIXTURES / "m2-offline-v2.json"
M2_REPORT = FIXTURES / "m2-offline-v2-report.md"
M1_PROFILE = EVAL_DEMO / "reference-v1-profile.json"

M1_SHA256 = "1908b472b6e3b4af3806d8430fa83409f7ec67763c391f395e804666cafa2a9d"
M2_SHA256 = "c12d08dc47ac2687d4c254b4b2b24d6cbd8cb79a459e32a31826db1859febde8"


def test_exception_hierarchy_and_replay_publication_targets() -> None:
    import contextra.replay as replay_mod

    assert issubclass(EvaluationError, ContextraError)
    assert issubclass(ContextraError, ValueError)
    replay_os = getattr(replay_mod, "os", None)
    assert replay_os is not None
    assert hasattr(replay_os, "link")
    assert hasattr(replay_os, "open")
    assert hasattr(replay_os, "unlink")


def test_pinned_m1_and_m2_bytes_and_legacy_read_report() -> None:
    m1_bytes = M1_RESULT.read_bytes()
    m2_bytes = M2_RESULT.read_bytes()
    assert hashlib.sha256(m1_bytes).hexdigest() == M1_SHA256
    assert hashlib.sha256(m2_bytes).hexdigest() == M2_SHA256

    m1_doc = load_result(M1_RESULT)
    assert render_report(m1_doc) == M1_REPORT.read_text()
    assert M1_RESULT.read_bytes() == m1_bytes

    m2_doc = load_result(M2_RESULT)
    assert m2_doc.to_dict()["schema"] == "contextra.result/2"
    assert render_report(m2_doc) == M2_REPORT.read_text()
    assert M2_RESULT.read_bytes() == m2_bytes


def test_pinned_m1_admitted_replay_and_eval_v2_round_trip(tmp_path: Path) -> None:
    dataset = load_builtin_dataset("reference-v1")
    profile = load_reference_profile(M1_PROFILE, dataset=dataset)
    validate_profile(profile, dataset)

    replay = read_replay_source(M1_RESULT, dataset)
    assert replay.identity.schema == "contextra.result/1"
    assert replay.identity.sha256 == M1_SHA256
    assert len(replay.observations) == 24

    evaluated = evaluate_result(M1_RESULT, dataset=dataset, profile=profile, evaluator="eval-v2")
    payload = evaluated.to_dict()
    assert len(as_array(payload["rows"])) == 24

    artifact_path = tmp_path / "m1-eval-v2.json"
    artifact_path.write_text(canonical(payload))
    loaded = load_evaluation(
        artifact_path,
        source=M1_RESULT,
        dataset=dataset,
        profile=profile,
        evaluator="eval-v2",
    )
    assert loaded.to_dict() == payload


def test_matched_synthetic_v2_source_eval_v1_vs_eval_v2(tmp_path: Path) -> None:
    dataset_path = EVAL_DEMO / "dataset"
    dataset = load_builtin_dataset("reference-v1")
    assert dataset.manifest.to_dict()["dataset_id"] == "reference-v1"

    from contextra import load_config, load_dataset

    demo_dataset = load_dataset(dataset_path)
    demo_profile = load_reference_profile(EVAL_DEMO / "profile.json", dataset=demo_dataset)
    run_doc = run_experiment(load_config(EVAL_DEMO / "config.toml"))
    source_path = tmp_path / "demo-v2-result.json"
    source_path.write_text(canonical(run_doc.to_dict()))

    replay = read_replay_source(source_path, demo_dataset)
    assert replay.identity.schema == "contextra.result/2"
    original_eval_rows = [as_object(row) for row in as_array(run_doc.to_dict()["evaluation"])]
    assert {
        (row["question_id"], row["strategy_id"]): row["outcome"] for row in original_eval_rows
    } == {(obs.key[0], obs.key[1]): obs.legacy_outcome for obs in replay.observations}

    artifact = evaluate_result(
        source_path, dataset=demo_dataset, profile=demo_profile, evaluator="eval-v2"
    )
    assert len(as_array(artifact.to_dict()["rows"])) == len(original_eval_rows)


def test_m2_fixture_missing_dataset_rejected_cleanly() -> None:
    for builtin_name in ("reference-v1", "semantic-v1"):
        dataset = load_builtin_dataset(builtin_name)
        with pytest.raises(EvaluationError, match="^source: invalid or inconsistent result$"):
            read_replay_source(M2_RESULT, dataset)
    ref_dataset = load_builtin_dataset("reference-v1")
    ref_profile = load_reference_profile(M1_PROFILE, dataset=ref_dataset)
    with pytest.raises(EvaluationError, match="^source: invalid or inconsistent result$"):
        evaluate_result(
            M2_RESULT,
            dataset=ref_dataset,
            profile=ref_profile,
            evaluator="eval-v2",
        )
    with pytest.raises(EvaluationError, match="^evaluation: unsupported evaluator$"):
        evaluate_result(
            M2_RESULT,
            dataset=ref_dataset,
            profile=ref_profile,
            evaluator="eval-v1",
        )


def test_synthetic_offline_experiment_helper_unchanged() -> None:
    result = run_experiment(config())
    assert result.to_dict()["schema"] == "contextra.result/2"
