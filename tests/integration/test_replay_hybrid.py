from importlib import import_module
from pathlib import Path

import pytest

from contextra import load_dataset, run_experiment
from contextra.jsonio import as_array, as_object
from contextra.providers import GenerationRequest, GenerationResponse, ProviderError
from contextra.reference_profile import load_reference_profile
from tests.helpers import RecordingProvider, hybrid_config

BASE = Path(__file__).parents[2] / "examples/evaluation-demo"


@pytest.mark.parametrize(
    ("cap", "window", "mode", "status", "route", "measured"),
    [
        (8192, 8192, "normal", "completed", "full_context", False),
        (1, 8192, "normal", "completed", "lexical_rag", True),
        (1, 257, "normal", "incompatible", "lexical_rag", True),
        (1, 8192, "failed", "failed", "lexical_rag", True),
        (8192, 8192, "interrupted", "interrupted", None, False),
        (1, 8192, "interrupted-ranking", "interrupted", "lexical_rag", False),
    ],
)
def test_public_v3_hybrid(
    tmp_path: Path,
    cap: int,
    window: int,
    mode: str,
    status: str,
    route: str | None,
    measured: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = load_dataset(BASE / "dataset")
    settings = hybrid_config(
        {"budget": {"context_window_tokens": window}, "hybrid": {"full_context_max_tokens": cap}}
    )
    provider = None
    if mode == "failed":

        def fail(_: GenerationRequest) -> GenerationResponse:
            raise ProviderError("timeout")

        provider = RecordingProvider(settings, fail)
    elif mode.startswith("interrupted"):

        def interrupt(*_: object) -> None:
            raise KeyboardInterrupt

        target = (
            "contextra.strategies.HybridRAG.decide"
            if mode == "interrupted"
            else "contextra.strategies.LexicalRAG.build_context"
        )
        monkeypatch.setattr(target, interrupt)
    run_experiment(settings, dataset=dataset, provider=provider, output_dir=tmp_path)
    source = next(tmp_path.glob("*/result.json"))
    profile = load_reference_profile(BASE / "profile.json", dataset=dataset)
    artifact = (
        import_module("contextra")
        .evaluate_result(source, dataset=dataset, profile=profile, evaluator="eval-v2")
        .to_dict()
    )
    assert as_object(artifact["source"])["schema"] == "contextra.result/3"
    row = as_object(as_array(artifact["rows"])[0])
    assert (row["status"], row["effective_route"]) == (status, route)
    assert (as_object(row["ranking"])["state"] == "measured") is measured
    if measured:
        assert as_object(row["ranking"])["precision_fixed_k"] == 1 / 3
    if mode != "interrupted":
        assert len(as_array(artifact["summaries"])) == 2
    if mode == "interrupted-ranking":
        assert row["ranking"] == {"state": "not_evaluated", "reason": "ranking_not_completed"}
    if mode == "incompatible":
        assert as_object(as_object(row["evidence"])["passage"])["state"] == "not_applicable"
    if mode == "failed":
        assert as_object(as_object(row["evidence"])["passage"])["value"] == 1
