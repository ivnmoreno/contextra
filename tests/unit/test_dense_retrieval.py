import pytest

from contextra.retrieval import Passage, normalize_vector, rank_dense


def test_cosine_known_values_and_corpus_ties() -> None:
    passages = tuple(Passage("d", i, 0, 1, str(i)) for i in range(1, 7))
    vectors = tuple(
        normalize_vector(v)
        for v in (
            (1e-300, -0.0),
            (3.0, 4.0),
            (0.0, 4.0),
            (-1e300, 0.0),
            (1e300, 0.0),
            (0.0, -1.0),
        )
    )
    ranking = rank_dense(passages, vectors, (1.0, 0.0))
    assert [p.position for p, _ in ranking] == [1, 5, 2, 3, 6, 4]
    assert [score for _, score in ranking] == pytest.approx([1, 1, 0.6, 0, 0, -1])


def test_dense_cosine_oracle_ties_and_release_between_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import math

    from contextra import load_builtin_dataset, run_experiment
    from contextra.dataset import ExecutionQuestion
    from contextra.embeddings import (
        EmbeddingError,
        EmbeddingRequest,
        EmbeddingResponse,
        GroupedEmbeddingRequest,
        GroupedEmbeddingResponse,
        OfflineEmbeddingProvider,
        ResolvedIdentity,
    )
    from contextra.jsonio import as_array, as_object
    from contextra.strategies import DenseRAG, FullContext, LexicalRAG, Strategy
    from tests.helpers import config, dense_config

    monkeypatch.setenv("PPLX_DIM_KEY", "pplx-dim-secret")

    def _oracle_cosine(left: tuple[float, ...], right: tuple[float, ...]) -> float:
        l_norm = math.sqrt(sum(x * x for x in left))
        r_norm = math.sqrt(sum(y * y for y in right))
        return sum((x / l_norm) * (y / r_norm) for x, y in zip(left, right, strict=True))

    p1 = Passage("doc1", 1, 0, 9, "first tie")
    p2 = Passage("doc1", 2, 11, 21, "second tie")
    p3 = Passage("doc2", 1, 0, 8, "opposite")
    p4 = Passage("doc2", 2, 10, 18, "orthogonal")
    vectors = ((3.0, 4.0), (6.0, 8.0), (-3.0, -4.0), (-4.0, 3.0))
    query = (3.0, 4.0)
    normalized = tuple(normalize_vector(v) for v in vectors)
    ranked = rank_dense((p1, p2, p3, p4), normalized, query)
    assert [p.passage_id for p, _ in ranked] == ["doc1#1", "doc1#2", "doc2#2", "doc2#1"]
    for passage, score in ranked:
        orig_idx = (p1, p2, p3, p4).index(passage)
        assert math.isclose(score, _oracle_cosine(vectors[orig_idx], query), rel_tol=1e-12)
    with pytest.raises(ZeroDivisionError):
        normalize_vector((0.0, 0.0))

    # Dimension shift between batches fails with malformed_response.
    ds = load_builtin_dataset("semantic-v1")
    cfg = config(
        {
            "strategies": {"enabled": ["dense_rag"]},
            "embedding": {
                "kind": "perplexity",
                "mode": "contextual",
                "batch_size": 1,
                "authorize_injected_provider": True,
                "perplexity": {
                    "model": "pplx-embed-v2-context-0.6b",
                    "dimensions": 1024,
                    "api_key_env": "PPLX_DIM_KEY",
                    "authorize_external_requests": True,
                },
            },
        }
    )

    class _ShiftingDimProvider:
        def __init__(self) -> None:
            self.identity = cfg.embedding_identity
            self.is_simulated = True
            self._calls = 0

        def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
            raise AssertionError("grouped path should be used")

        def embed_grouped(self, request: GroupedEmbeddingRequest) -> GroupedEmbeddingResponse:
            self._calls += 1
            dim = 1024 if self._calls == 1 else 512
            vecs = tuple(tuple((1.0,) * dim for _ in grp) for grp in request.groups)
            return GroupedEmbeddingResponse(
                vecs, ResolvedIdentity("pplx-embed-v2-context-0.6b"), tokens=10
            )

    res = run_experiment(cfg, dataset=ds, embedding_provider=_ShiftingDimProvider())
    assert res.run["status"] == "partial"
    assert (
        as_object(as_array(res.to_dict()["observations"])[0])["failure_category"]
        == "malformed_response"
    )

    # DenseRAG releases vectors between runs.
    d_cfg = dense_config()
    dense = DenseRAG(OfflineEmbeddingProvider(d_cfg.embedding_identity))
    strategies: list[Strategy] = [FullContext(), LexicalRAG(), dense]
    assert run_experiment(d_cfg, strategies=strategies).run["status"] == "complete"
    with pytest.raises(EmbeddingError):
        dense.build_context(ExecutionQuestion("q", "query"))
