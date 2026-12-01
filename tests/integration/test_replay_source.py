from importlib import import_module
from pathlib import Path

import pytest

from contextra import load_builtin_dataset, load_dataset
from contextra.jsonio import EvaluationError

ROOT = Path(__file__).parents[2]
BASE = ROOT / "examples/evaluation-demo"
PIN = ROOT / "tests/fixtures/results/m1-offline-v1.json"


def test_replay_reads_source_once(monkeypatch: pytest.MonkeyPatch) -> None:
    loader = import_module("contextra.replay_source")
    original = Path.read_bytes
    reads = []

    def recorded(path: Path) -> bytes:
        if path == PIN:
            reads.append(path)
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", recorded)
    replay = loader.read_replay_source(PIN, load_builtin_dataset())
    assert len(reads) == 1
    assert len(replay.observations) == 24
    assert replay.observations[0].key == ("q-001", "full_context")


def test_wrong_dataset_rejects() -> None:
    with pytest.raises(EvaluationError, match="^source: invalid or inconsistent result$"):
        import_module("contextra.replay_source").read_replay_source(
            PIN, load_dataset(BASE / "dataset")
        )


@pytest.mark.parametrize("change", ["missing-answer", "reference", "grid", "answers"])
def test_historical_reader_can_accept_source_with_inconsistent_replay_facts(
    tmp_path: Path,
    change: str,
) -> None:
    from contextra import load_result
    from contextra.jsonio import as_array, as_object, canonical
    from contextra.replay_source import read_replay_source
    from contextra.results import aggregate, deterministic_fingerprint

    data = load_result(PIN).to_dict()
    rows = [as_object(row) for row in as_array(data["observations"])]
    evaluations = [as_object(row) for row in as_array(data["evaluation"])]
    if change == "missing-answer":
        del rows[0]["answer"]
    elif change == "reference":
        as_object(evaluations[0]["reference"])["expected_answers"] = ["historical contradiction"]
    elif change == "answers":
        rows[0]["answer"] = "Lexically unrelated"
    else:
        rows.pop()
        evaluations.pop()
    data["observations"] = list(rows)
    data["evaluation"] = list(evaluations)
    if change == "grid":
        data["aggregates"] = aggregate(rows, evaluations)
    data["deterministic_content_sha256"] = deterministic_fingerprint(data)
    local = tmp_path / "source.json"
    local.write_text(canonical(data))
    load_result(local)
    with pytest.raises(EvaluationError, match="source: invalid or inconsistent result"):
        read_replay_source(local, load_builtin_dataset())
