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
