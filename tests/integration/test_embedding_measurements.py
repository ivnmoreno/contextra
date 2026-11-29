from pathlib import Path

from contextra import load_result, render_report, run_experiment
from contextra.jsonio import as_number, as_object
from tests.helpers import dense_config, rows


def test_embedding_measurements_and_hash_do_not_depend_on_the_clock() -> None:
    settings = dense_config()
    left = iter(range(0, 10**12, 1_000_000))
    right = iter(range(0, 10**12, 2_000_000))
    a = run_experiment(settings, clock=lambda: next(left))
    b = run_experiment(settings, clock=lambda: next(right))
    first, second = a.to_dict(), b.to_dict()
    assert first["deterministic_content_sha256"] == second["deterministic_content_sha256"]
    assert first["embedding_preparation_timings"] != second["embedding_preparation_timings"]
    prep = as_object(first["embedding_preparation"])
    assert prep["batches_attempted"] == prep["batches_completed"]
    assert as_object(prep["tokens"])["origin"] == "estimated"
    assert as_object(prep["cost"])["origin"] == "unavailable"
    embedding = as_object(first["embedding"])
    assert embedding["resolved_model"] == "hash-bow-v1" and embedding["dimension"] == 64
    assert embedding["tokenizer"] == "lexical-v1"
    assert "Embedding tokenizer: lexical-v1." in render_report(a)
    for row in rows(a):
        times = as_object(row["timings"])
        info = as_object(row["embedding"])
        if row["strategy_id"] == "dense_rag":
            assert times["retrieval_ms"] == times["similarity_search_ms"]
            assert as_number(as_object(times["query_embedding_ms"])["value"]) > 0
            assert info["attempted"] is True and info["completed"] is True
        else:
            assert info["origin"] == "not_applicable"
    totals = as_object(as_object(as_object(first["aggregates"])["dense_rag"])["embedding"])
    tokens = as_object(totals["tokens"])
    assert as_number(as_object(tokens["total"])["value"]) == (
        as_number(as_object(tokens["corpus"])["value"])
        + as_number(as_object(tokens["query"])["value"])
    )


def test_failed_attempt_can_preserve_reported_usage() -> None:
    from contextra.embeddings import EmbeddingError, EmbeddingRequest, EmbeddingResponse
    from tests.helpers import RecordingEmbedding

    settings = dense_config(
        {
            "embedding": {
                "kind": "ollama",
                "authorize_injected_provider": True,
                "ollama": {
                    "base_url": "http://127.0.0.1:11434",
                    "model": "test",
                    "authorize_external_requests": True,
                    "authorize_loopback_http": True,
                },
            },
        }
    )

    def fail(request: EmbeddingRequest) -> EmbeddingResponse:
        raise EmbeddingError("provider_error", usage=7, attempted=True)

    result = run_experiment(settings, embedding_provider=RecordingEmbedding(settings, fail))
    prep = as_object(result.to_dict()["embedding_preparation"])
    tokens = as_object(prep["tokens"])
    assert tokens["origin"] == "provider_reported" and tokens["value"] == 7
    assert prep["attempted"] is True and prep["items_completed"] == 0


def test_earlier_v2_without_tokenizer_remains_readable(tmp_path: Path) -> None:
    from contextra.jsonio import canonical, fingerprint
    from contextra.results import deterministic_fingerprint

    data = run_experiment(dense_config()).to_dict()
    embedding = as_object(data["embedding"])
    del embedding["tokenizer"]
    experiment = as_object(data["experiment"])
    experiment["experiment_fingerprint"] = fingerprint(
        {
            "dataset_fingerprint": as_object(data["dataset"])["fingerprint"],
            "config_fingerprint": experiment["config_fingerprint"],
            "contextra_version": as_object(data["run"])["contextra_version"],
            "methods": experiment["methods"],
            "provider": data["provider"],
            "embedding": embedding,
        }
    )
    data["deterministic_content_sha256"] = deterministic_fingerprint(data)
    path = tmp_path / "earlier-v2.json"
    path.write_text(canonical(data))
    result = load_result(path)
    assert result.to_dict() == data
    assert "Embedding tokenizer: unavailable (not recorded in this result)." in render_report(
        result
    )
