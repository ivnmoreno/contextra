import pytest

from contextra import load_builtin_dataset, run_experiment
from contextra.embeddings import (
    EmbeddingError,
    EmbeddingRequest,
    EmbeddingResponse,
    OfflineEmbeddingProvider,
    ResolvedIdentity,
)
from contextra.jsonio import as_object
from contextra.providers import GenerationRequest, GenerationResponse, ProviderError
from tests.helpers import RecordingEmbedding, RecordingProvider, dense_config, rows

CATEGORIES = (
    "timeout",
    "authentication",
    "access_denied",
    "rate_limit",
    "input_too_long",
    "model_unavailable",
    "provider_error",
    "malformed_response",
)


@pytest.mark.parametrize("category", CATEGORIES)
@pytest.mark.parametrize("phase", ["first_batch", "second_batch", "query"])
def test_dense_only_failure_scope(category: str, phase: str) -> None:
    settings = dense_config()
    dataset = load_builtin_dataset()
    control = run_experiment(settings)
    offline = OfflineEmbeddingProvider(settings.embedding_identity)
    calls = 0
    expected = 0 if phase == "first_batch" else 1
    first_query = "search_query: " + dataset.questions[0].text

    def fail(request: EmbeddingRequest) -> EmbeddingResponse:
        nonlocal calls
        failed = request.inputs[0] == first_query if phase == "query" else calls == expected
        calls += 1
        if failed:
            raise EmbeddingError(category)
        return offline.embed(request)

    embedding = RecordingEmbedding(settings, fail)
    provider = RecordingProvider(settings)
    result = run_experiment(settings, provider=provider, embedding_provider=embedding)
    assert result.run["status"] == "partial"
    records = rows(result)
    dense = [row for row in records if row["strategy_id"] == "dense_rag"]
    assert dense[0]["status"] == "failed" and dense[0]["failure_category"] == category
    assert dense[0]["request_attempted"] is False
    assert dense[0]["failure_stage"] == (
        "query_embedding" if phase == "query" else "corpus_embedding"
    )
    if category in ("authentication", "access_denied"):
        assert all(row["status"] == "skipped" for row in dense[1:])
        assert dense[1]["reason"] == f"aborted after embedding {category.replace('_', ' ')} failure"
    elif phase == "query":
        assert all(row["status"] == "completed" for row in dense[1:])
    else:
        assert all(row["status"] == "failed" for row in dense)
    for before, after in zip(rows(control), records, strict=True):
        if before["strategy_id"] != "dense_rag":
            assert {k: v for k, v in before.items() if k != "timings"} == {
                k: v for k, v in after.items() if k != "timings"
            }
    prep = as_object(result.to_dict()["embedding_preparation"])
    if phase == "second_batch":
        assert prep["batches_completed"] == 1 and prep["batches_attempted"] == 2
        assert as_object(prep["tokens"])["origin"] == "estimated"
        assert as_object(prep["corpus_vector_sha256"])["origin"] == "unavailable"


def test_model_and_dimension_change_reject_only_affected_query() -> None:
    settings = dense_config()
    offline = OfflineEmbeddingProvider(settings.embedding_identity)

    def change(request: EmbeddingRequest) -> EmbeddingResponse:
        if request.inputs[0].startswith("search_document: "):
            return offline.embed(request)
        return EmbeddingResponse(((1.0,),), ResolvedIdentity("different-model"))

    result = run_experiment(settings, embedding_provider=RecordingEmbedding(settings, change))
    assert result.run["status"] == "partial"
    assert all(
        row.get("failure_category") == "malformed_response"
        for row in rows(result)
        if row["strategy_id"] == "dense_rag"
    )


def test_generation_authentication_remains_global() -> None:
    settings = dense_config()

    def fail(request: GenerationRequest) -> GenerationResponse:
        raise ProviderError("authentication")

    result = run_experiment(settings, provider=RecordingProvider(settings, fail))
    all_rows = rows(result)
    assert all_rows[0]["status"] == "failed"
    assert all(row["status"] == "skipped" for row in all_rows[1:])
    assert all(row["reason"] == "aborted after authentication failure" for row in all_rows[1:])
