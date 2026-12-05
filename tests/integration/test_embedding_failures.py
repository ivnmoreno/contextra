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


@pytest.mark.parametrize(
    ("category", "phase"),
    [
        ("authentication", "first_batch"),
        ("access_denied", "first_batch"),
        ("rate_limit", "second_batch"),
        ("timeout", "second_batch"),
        ("provider_error", "query"),
        ("malformed_response", "query"),
    ],
)
def test_remote_contextual_failure_isolation_and_partial_batches(
    monkeypatch: pytest.MonkeyPatch, category: str, phase: str
) -> None:
    import base64
    import json
    import urllib.request

    from contextra.config import ExperimentConfig
    from contextra.remote_embeddings import PerplexityEmbeddingProvider

    monkeypatch.setenv("PPLX_KEY", "pplx-secret-fail")
    dataset = load_builtin_dataset("semantic-v1")
    control = run_experiment(
        ExperimentConfig.from_dict(
            {
                "dataset": {"builtin": "semantic-v1"},
                "strategies": {"enabled": ["full_context", "lexical_rag"]},
                "provider": {"authorize_injected_provider": True},
            }
        ),
        dataset=dataset,
    )
    settings = ExperimentConfig.from_dict(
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

    def _b64(vals: list[int]) -> str:
        return base64.b64encode(bytes(v & 0xFF for v in vals)).decode("ascii")

    calls = 0
    q_calls = 0

    def transport(req: urllib.request.Request, _t: float) -> tuple[int, bytes] | bytes:
        nonlocal calls, q_calls
        assert isinstance(req.data, bytes)
        body = json.loads(req.data.decode("utf-8"))
        is_query = body["input_type"] == "query"
        if is_query:
            should_fail = phase == "query" and q_calls == 0
            q_calls += 1
        else:
            should_fail = (phase == "first_batch" and calls == 0) or (
                phase == "second_batch" and calls == 1
            )
            calls += 1
        if should_fail:
            if category == "authentication":
                return 401, b"{}"
            if category == "access_denied":
                return 402, b"{}"
            if category == "rate_limit":
                return 429, b"{}"
            if category == "timeout":
                raise TimeoutError("simulated timeout")
            if category == "malformed_response":
                return b"not-json"
            return 502, b"{}"
        if is_query:
            items: list[object] = [
                {"object": "embedding", "index": 0, "embedding": _b64([5] + [0] * 1023)}
            ]
        else:
            items = [
                {
                    "object": "list",
                    "index": gi,
                    "data": [
                        {
                            "object": "embedding",
                            "index": ci,
                            "embedding": _b64([gi + ci + 1] + [0] * 1023),
                        }
                        for ci, _ in enumerate(grp)
                    ],
                }
                for gi, grp in enumerate(body["input"])
            ]
        return json.dumps(
            {
                "object": "list",
                "model": body["model"],
                "data": items,
                "usage": {
                    "prompt_tokens": 30,
                    "total_tokens": 30,
                    "cost": {"total_cost": 0.0006, "currency": "USD"},
                },
            }
        ).encode("utf-8")

    provider = PerplexityEmbeddingProvider(settings.embedding_identity, transport=transport)
    result = run_experiment(settings, dataset=dataset, embedding_provider=provider)
    assert result.run["status"] == "partial"
    dense = [row for row in rows(result) if row["strategy_id"] == "dense_rag"]
    assert dense[0]["status"] == "failed" and dense[0]["failure_category"] == category
    assert dense[0]["request_attempted"] is False
    assert dense[0]["failure_stage"] == (
        "query_embedding" if phase == "query" else "corpus_embedding"
    )
    if category in ("authentication", "access_denied"):
        assert all(row["status"] == "skipped" for row in dense[1:])
    elif phase == "query":
        assert any(row["status"] == "completed" for row in dense[1:])
    else:
        assert all(row["status"] == "failed" for row in dense)
    # Non-dense strategies match control run identically (other than measured timings).
    control_rows = rows(control)
    actual_non_dense = [r for r in rows(result) if r["strategy_id"] != "dense_rag"]
    for before, after in zip(control_rows, actual_non_dense, strict=True):
        assert {k: v for k, v in before.items() if k != "timings"} == {
            k: v for k, v in after.items() if k != "timings"
        }
    prep = as_object(result.to_dict()["embedding_preparation"])
    assert prep["attempted"] is True
    if phase == "second_batch":
        assert prep["batches_completed"] == 1 and prep["batches_attempted"] == 2
        assert int(prep["groups_completed"]) < int(prep["groups_attempted"])  # type: ignore[arg-type]
        cost_obs = as_object(prep["provider_reported_cost"])
        assert cost_obs["completeness"] == "partial" and cost_obs["non_invoice"] is True
    elif phase == "query":
        assert prep["status"] == "completed"
        assert prep["groups_completed"] == prep["groups_attempted"]


def test_mixed_provider_cost_currencies_fail_isolated_not_crash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextra.config import ExperimentConfig
    from contextra.embeddings import (
        EmbeddingRequest,
        EmbeddingResponse,
        GroupedEmbeddingRequest,
        GroupedEmbeddingResponse,
        ProviderCostObservation,
        ResolvedIdentity,
    )

    monkeypatch.setenv("PPLX_KEY", "pplx-mixed-currency")
    cfg = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "semantic-v1"},
            "strategies": {"enabled": ["full_context", "dense_rag"]},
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

    class _MixedCurrencyProvider:
        def __init__(self) -> None:
            self.identity = cfg.embedding_identity
            self.is_simulated = True
            self._calls = 0

        def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
            raise AssertionError("grouped path expected")

        def embed_grouped(self, request: GroupedEmbeddingRequest) -> GroupedEmbeddingResponse:
            self._calls += 1
            curr = "USD" if self._calls == 1 else "EUR"
            vecs = tuple(tuple((1.0,) * 1024 for _ in grp) for grp in request.groups)
            return GroupedEmbeddingResponse(
                vecs,
                ResolvedIdentity("pplx-embed-v2-context-0.6b"),
                tokens=12,
                provider_cost=ProviderCostObservation(0.0001, curr),
            )

    dataset = load_builtin_dataset("semantic-v1")
    result = run_experiment(cfg, dataset=dataset, embedding_provider=_MixedCurrencyProvider())
    assert result.run["status"] == "partial"
    dense = [row for row in rows(result) if row["strategy_id"] == "dense_rag"]
    full = [row for row in rows(result) if row["strategy_id"] == "full_context"]
    assert all(row["status"] == "failed" for row in dense)
    assert all(row["failure_category"] == "malformed_response" for row in dense)
    assert all(row["status"] == "completed" for row in full)
    prep = as_object(result.to_dict()["embedding_preparation"])
    assert as_object(prep["provider_reported_cost"])["currency"] == "USD"
