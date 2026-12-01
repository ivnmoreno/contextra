from importlib import import_module
from pathlib import Path

import pytest

from contextra import load_builtin_dataset
from contextra.jsonio import EvaluationError, Json, as_array, as_object, canonical, fingerprint
from contextra.reference_profile import load_reference_profile

ROOT = Path(__file__).parents[2]
PROFILE = ROOT / "examples/evaluation-demo/reference-v1-profile.json"
SOURCE = ROOT / "tests/fixtures/results/m1-offline-v1.json"


@pytest.mark.parametrize("target", ["score", "aggregate", "source", "profile", "bool", "schema"])
def test_rehashed_artifact_is_recomputed(tmp_path: Path, target: str) -> None:
    api = import_module("contextra.replay")
    dataset = load_builtin_dataset()
    profile = load_reference_profile(PROFILE, dataset=dataset)
    options = dict(dataset=dataset, profile=profile, evaluator="eval-v2")
    snapshot = api.evaluate_result(SOURCE, **options)
    candidate = snapshot.to_dict()
    match target:
        case "score":
            as_object(as_object(as_array(candidate["rows"])[0])["component"])["coverage"] = 0.5
        case "aggregate":
            summary = as_object(as_array(candidate["summaries"])[0])
            rate = as_object(as_object(summary["rates"])["completed_outcome_rate"])
            rate["denominator"] = 999
        case "source":
            as_object(candidate["source"])["sha256"] = "0" * 64
        case "profile":
            as_object(candidate["profile"])["fingerprint"] = "0" * 64
        case "bool":
            as_object(as_array(candidate["rows"])[0])["request_attempted"] = 1
        case "schema":
            candidate["schema"] = "contextra.evaluation/9"
    del candidate["content_sha256"]
    candidate["content_sha256"] = fingerprint(candidate)
    path = tmp_path / "candidate.json"
    path.write_text(canonical(candidate))
    with pytest.raises(EvaluationError):
        api.load_evaluation(path, source=SOURCE, **options)


def test_location_and_reformatting(tmp_path: Path) -> None:
    api = import_module("contextra.replay")
    d = load_builtin_dataset()
    p = load_reference_profile(PROFILE, dataset=d)
    other = tmp_path / "relocated.json"
    original = SOURCE.read_bytes()

    def eval_at(path: Path) -> dict[str, Json]:
        result = api.evaluate_result(path, dataset=d, profile=p, evaluator="eval-v2")
        return as_object(result.to_dict())

    other.write_bytes(original)
    expected = eval_at(SOURCE)
    assert eval_at(other) == expected
    other.write_bytes(b" \n" + original)
    new = eval_at(other)
    assert new["content_sha256"] != expected["content_sha256"]
    assert new["rows"] == expected["rows"]
