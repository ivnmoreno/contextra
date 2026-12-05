from pathlib import Path

import pytest

from contextra import OutputError, load_result, run_experiment
from contextra.dataset import ExecutionQuestion
from contextra.embeddings import (
    EmbeddingError,
    EmbeddingRequest,
    EmbeddingResponse,
    OfflineEmbeddingProvider,
)
from contextra.jsonio import as_object
from contextra.providers import GenerationRequest, GenerationResponse
from contextra.strategies import DenseRAG, FullContext, LexicalRAG, Strategy
from tests.helpers import RecordingEmbedding, RecordingProvider, dense_config, rows


@pytest.mark.parametrize("phase", ["preparation", "query", "search", "generation"])
def test_interruption_persists_all_pairs_and_actual_work(
    tmp_path: Path, phase: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = dense_config()
    offline = OfflineEmbeddingProvider(settings.embedding_identity)

    def interrupted(request: EmbeddingRequest) -> EmbeddingResponse:
        query = request.inputs[0].startswith("search_query: ")
        if (phase == "query" and query) or (phase == "preparation" and not query):
            raise KeyboardInterrupt
        return offline.embed(request)

    def interrupted_generation(request: GenerationRequest) -> GenerationResponse:
        raise KeyboardInterrupt

    if phase == "search":

        def stop_search(*args: object) -> None:
            raise KeyboardInterrupt

        monkeypatch.setattr("contextra.strategies.rank_dense", stop_search)
    embedding = RecordingEmbedding(settings, interrupted)
    generation = RecordingProvider(
        settings,
        interrupted_generation if phase == "generation" else None,
    )
    dense = DenseRAG(embedding)
    result = run_experiment(
        settings,
        strategies=[FullContext(), LexicalRAG(), dense],
        provider=generation,
        output_dir=tmp_path,
    )
    actual = load_result(next(tmp_path.glob("*/result.json")))
    assert result.run["status"] == actual.run["status"] == "interrupted"
    assert len(rows(actual)) == 36
    assert sum(row["status"] == "completed" for row in rows(actual)) == (
        2 if phase in ("query", "search") else 0
    )
    if phase in ("query", "search"):
        assert as_object(rows(result)[2]["embedding"])["attempted"] is True
    with pytest.raises(EmbeddingError):
        dense.build_context(ExecutionQuestion("q", "question"))


def test_dense_index_released_after_storage_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def storage_error(*args: object) -> None:
        raise OutputError("simulated storage failure")

    settings = dense_config()
    dense = DenseRAG(RecordingEmbedding(settings))
    strategies: list[Strategy] = [FullContext(), LexicalRAG(), dense]
    with monkeypatch.context() as patch, pytest.raises(OutputError):
        patch.setattr("contextra.runner.save_reserved", storage_error)
        run_experiment(settings, strategies=strategies, output_dir=tmp_path)
    with pytest.raises(EmbeddingError):
        dense.build_context(ExecutionQuestion("q", "question"))
    rerun = run_experiment(settings, strategies=strategies)
    assert rerun.run["status"] == "complete"


@pytest.mark.parametrize("phase", ["preparation", "query"])
def test_remote_contextual_interruption_persists_partial_groups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    import base64
    import json
    import urllib.request

    from contextra import load_builtin_dataset
    from contextra.config import ExperimentConfig
    from contextra.remote_embeddings import PerplexityEmbeddingProvider

    monkeypatch.setenv("PPLX_KEY", "pplx-interrupt-key")
    cfg = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "semantic-v1"},
            "strategies": {"enabled": ["full_context", "lexical_rag", "dense_rag"]},
            "provider": {"authorize_injected_provider": True},
            "embedding": {
                "kind": "perplexity",
                "mode": "contextual",
                "batch_size": 2,
                "authorize_injected_provider": True,
                "perplexity": {
                    "model": "pplx-embed-v2-context-0.6b",
                    "api_key_env": "PPLX_KEY",
                    "authorize_external_requests": True,
                },
            },
        }
    )
    dataset = load_builtin_dataset("semantic-v1")

    def _b64(vals: list[int]) -> str:
        return base64.b64encode(bytes(v & 0xFF for v in vals)).decode("ascii")

    prep_calls = 0

    def transport(req: urllib.request.Request, _t: float) -> bytes:
        nonlocal prep_calls
        assert isinstance(req.data, bytes)
        body = json.loads(req.data.decode("utf-8"))
        if body["input_type"] == "query":
            if phase == "query":
                raise KeyboardInterrupt
            return json.dumps(
                {
                    "object": "list",
                    "model": body["model"],
                    "data": [
                        {"object": "embedding", "index": 0, "embedding": _b64([1] + [0] * 1023)}
                    ],
                    "usage": {"prompt_tokens": 5, "total_tokens": 5},
                }
            ).encode("utf-8")
        prep_calls += 1
        if phase == "preparation" and prep_calls == 2:
            raise KeyboardInterrupt
        return json.dumps(
            {
                "object": "list",
                "model": body["model"],
                "data": [
                    {
                        "object": "list",
                        "index": gi,
                        "data": [
                            {
                                "object": "embedding",
                                "index": ci,
                                "embedding": _b64([1] + [0] * 1023),
                            }
                            for ci, _ in enumerate(grp)
                        ],
                    }
                    for gi, grp in enumerate(body["input"])
                ],
                "usage": {"prompt_tokens": 20, "total_tokens": 20},
            }
        ).encode("utf-8")

    dense = DenseRAG(PerplexityEmbeddingProvider(cfg.embedding_identity, transport=transport))
    result = run_experiment(
        cfg,
        dataset=dataset,
        strategies=[FullContext(), LexicalRAG(), dense],
        output_dir=tmp_path,
    )
    loaded = load_result(next(tmp_path.glob("*/result.json")))
    data = loaded.to_dict()
    assert result.run["status"] == as_object(data["run"])["status"] == "interrupted"
    prep = as_object(data["embedding_preparation"])
    if phase == "preparation":
        assert prep["status"] == "interrupted"
        assert prep["groups_attempted"] == 4 and prep["groups_completed"] == 2
    else:
        assert prep["status"] == "completed"
        assert prep["groups_completed"] == prep["groups_attempted"]
    with pytest.raises(EmbeddingError):
        dense.build_context(ExecutionQuestion("q", "question"))
