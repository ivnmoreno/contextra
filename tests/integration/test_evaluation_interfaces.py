from importlib import import_module
from pathlib import Path

import pytest

from contextra import load_builtin_dataset
from contextra.cli import main
from contextra.reference_profile import load_reference_profile

ROOT = Path(__file__).parents[2]
PROFILE = ROOT / "examples/evaluation-demo/reference-v1-profile.json"
SOURCE = ROOT / "tests/fixtures/results/m1-offline-v1.json"


def prohibit(*_: object, **__: object) -> None:
    raise AssertionError("evaluation accessed execution or a network")


def test_api_and_cli_are_equivalent_and_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = import_module("contextra")
    dataset = load_builtin_dataset()
    options = dict(
        dataset=dataset,
        profile=load_reference_profile(PROFILE, dataset=dataset),
        evaluator="eval-v2",
    )
    for target in (
        "socket.socket",
        "contextra.runner.resolve_provider",
        "contextra.runner.resolve_embedding",
        "contextra.cli.run_experiment",
    ):
        monkeypatch.setattr(target, prohibit)
    first = api.evaluate_result(SOURCE, **options)
    saved = api.write_evaluation(first, tmp_path / "api")
    assert api.load_evaluation(saved, source=SOURCE, **options).to_dict() == first.to_dict()
    cli = tmp_path / "cli"
    assert (
        main(
            [
                "evaluate",
                str(SOURCE),
                "--builtin",
                "reference-v1",
                "--evaluator",
                "eval-v2",
                "--reference-profile",
                str(PROFILE),
                "--output-dir",
                str(cli),
            ]
        )
        == 0
    )
    assert saved.read_bytes() == (cli / "evaluation.json").read_bytes()
    assert api.render_evaluation_report(first).encode() == (cli / "evaluation.md").read_bytes()


def test_alternate_reference_changes_only_the_derived_evaluation(tmp_path: Path) -> None:
    from contextra import evaluate_result, run_experiment
    from contextra.jsonio import as_array, as_object, canonical, loads
    from tests.helpers import RecordingProvider, config

    dataset = load_builtin_dataset()
    settings = config()
    first, second = RecordingProvider(settings), RecordingProvider(settings)
    before = run_experiment(settings, dataset=dataset, provider=first, output_dir=tmp_path)
    raw = as_object(loads(PROFILE.read_text()))
    q = as_object(as_array(raw["questions"])[0])
    as_object(as_array(q["components"])[0])["variants"] = ["different-lexical-value"]
    changed = tmp_path / "alternate.json"
    changed.write_text(canonical(raw))
    source = next(tmp_path.glob("*/result.json"))
    whole = source.read_bytes()
    original = load_reference_profile(PROFILE, dataset=dataset)
    alternate = load_reference_profile(changed, dataset=dataset)
    outputs = [
        evaluate_result(source, dataset=dataset, profile=p, evaluator="eval-v2").to_dict()
        for p in (original, alternate)
    ]
    after = run_experiment(settings, dataset=dataset, provider=second)
    assert source.read_bytes() == whole
    assert first.calls == second.calls
    assert (
        before.to_dict()["deterministic_content_sha256"]
        == (after.to_dict()["deterministic_content_sha256"])
    )
    assert outputs[0]["content_sha256"] != outputs[1]["content_sha256"]
    assert outputs[0]["rows"] != outputs[1]["rows"]
