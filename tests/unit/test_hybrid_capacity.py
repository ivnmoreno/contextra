from contextra.dataset import Document, ExecutionQuestion
from contextra.strategies import HybridRAG


def test_hybrid_uses_exact_utf8_messages_and_inclusive_cap() -> None:
    questions = [
        ExecutionQuestion(str(i), q) for i, q in enumerate(("alpha", "alpha?", "alpha?éé"))
    ]
    for cap, routes in (
        (19, ["full_context", "lexical_rag", "lexical_rag"]),
        (20, ["full_context", "full_context", "lexical_rag"]),
        (21, ["full_context", "full_context", "full_context"]),
    ):
        strategy = HybridRAG(3, "é", 2, cap, 24)
        strategy.prepare((Document("d", "alpha beta"),))
        decisions = [strategy.decide(q) for q in questions]
        assert [d.total_tokens for d in decisions] == [19, 20, 21]
        assert [d.route for d in decisions] == routes
        question = ExecutionQuestion("other", "qqqqqqqqqqqqqq")
        assert strategy.build_context(question).segments == ()
