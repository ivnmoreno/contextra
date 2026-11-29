import pytest

from contextra.dataset import Document, Evidence, QuestionAnnotation
from contextra.evaluation import evaluate
from contextra.jsonio import as_object
from contextra.passages import segment
from contextra.strategies import Segment


@pytest.mark.parametrize(
    ("delivered_a", "documents", "passages"), [((3, 4), 0.5, 1 / 3), ((0, 4), 0.5, 2 / 3)]
)
def test_distinct_passage_and_document_denominators(
    delivered_a: tuple[int, int], documents: float, passages: float
) -> None:
    corpus = (Document("A", "x\n\ny"), Document("B", "z"))
    gold = QuestionAnnotation(
        "q",
        True,
        ("y",),
        (
            Evidence("A", "x", "A#1"),
            Evidence("A", "y", "A#2"),
            Evidence("A", "y", "A#2"),
            Evidence("B", "z", "B#1"),
        ),
        "multi_passage",
    )
    a, b = delivered_a
    result = evaluate(
        "completed",
        "y",
        gold,
        (("A", corpus[0].text[a:b]),),
        True,
        delivered_segments=(Segment("A", a, b, ""),),
        passages={p.passage_id: p for p in segment(corpus)},
    )
    document = as_object(result["document_coverage"])
    passage = as_object(result["passage_coverage"])
    assert document["gold_count"] == 2 and document["value"] == documents
    assert passage["gold_count"] == 3 and passage["value"] == passages
