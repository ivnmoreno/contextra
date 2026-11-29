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
