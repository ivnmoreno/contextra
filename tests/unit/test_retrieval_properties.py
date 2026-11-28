from hypothesis import given, settings
from hypothesis import strategies as st

from contextra.dataset import Document, ExecutionQuestion
from contextra.retrieval import rank, segment
from contextra.strategies import LexicalRAG


@settings(max_examples=40)
@given(
    st.lists(st.sampled_from(["cat", "dog", "the", "KX-1"]), min_size=1, max_size=12),
    st.integers(min_value=1, max_value=8),
)
def test_determinism_and_prefix(words: list[str], k: int) -> None:
    corpus = tuple(Document(str(i), word) for i, word in enumerate(words))
    passages = segment(corpus)
    assert rank(passages, "cat dog") == rank(passages, "cat dog")
    small, large = LexicalRAG(k), LexicalRAG(k + 1)
    small.prepare(corpus)
    large.prepare(corpus)
    q = ExecutionQuestion("q", "cat dog")
    assert small.build_context(q).segments == large.build_context(q).segments[:k]
