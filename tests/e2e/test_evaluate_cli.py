from pathlib import Path

from contextra.cli import main
from contextra.jsonio import as_array, as_object, loads

ROOT = Path(__file__).parents[2]
BASE = ROOT / "examples/evaluation-demo"
PIN = ROOT / "tests/fixtures/results/m1-offline-v1.json"


def test_portable_new_and_historical_evaluation(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    assert main(["run", str(BASE / "config.toml"), "--output-dir", str(runs)]) == 0
    source = next(runs.glob("*/result.json"))
    for name, result, profile, dataset_args in (
        ("new", source, "profile.json", ["--dataset", str(BASE / "dataset")]),
        ("historical", PIN, "reference-v1-profile.json", ["--builtin", "reference-v1"]),
    ):
        original = result.read_bytes()
        dest = tmp_path / name
        args = [
            "evaluate",
            str(result),
            "--evaluator",
            "eval-v2",
            "--reference-profile",
            str(BASE / profile),
            *dataset_args,
            "--output-dir",
            str(dest),
        ]
        assert main(args) == 0
        data = as_object(loads((dest / "evaluation.json").read_text()))
        assert data["schema"] == "contextra.evaluation/1"
        assert (dest / "evaluation.md").is_file()
        rows = [as_object(row) for row in as_array(data["rows"])]
        strict = sum(row["outcome"] == "strict_component_match" for row in rows)
        assert strict == (2 if name == "new" else 19)
        assert result.read_bytes() == original
        assert main(args) == 2


def test_dataset_selector_and_explicit_evaluator(tmp_path: Path) -> None:
    base = [
        "evaluate",
        str(PIN),
        "--reference-profile",
        str(BASE / "reference-v1-profile.json"),
        "--output-dir",
        str(tmp_path / "new"),
    ]
    assert main(base + ["--builtin", "reference-v1"]) == 2
    assert main(base + ["--evaluator", "eval-v2"]) == 2
    assert (
        main(base + ["--evaluator", "eval-v2", "--builtin", "reference-v1", "--dataset", str(BASE)])
        == 2
    )
