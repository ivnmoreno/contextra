from importlib import import_module

import pytest

from contextra.replay_source import SavedRanking


@pytest.mark.parametrize(
    ("selected", "recall", "precision", "rr"),
    [
        (("p9", "p5", "p2"), 1, 2 / 3, 1 / 2),
        (("p5",), 1 / 2, 1 / 3, 1),
        ((), 0, 0, 0),
        (("p9",), 0, 0, 0),
    ],
)
def test_known_ranking(
    selected: tuple[str, ...], recall: float, precision: float, rr: float
) -> None:
    measure = import_module("contextra.expanded_metrics").rank_values(
        SavedRanking(3, selected), {"p2", "p5"}
    )
    assert measure["recall"] == recall
    assert measure["precision_fixed_k"] == precision
    assert measure["reciprocal_rank"] == rr
    assert measure["returned_count"] == len(selected)


def test_document_credit_does_not_require_the_annotated_passage() -> None:
    from contextra.dataset import Evidence, QuestionAnnotation
    from contextra.expanded_metrics import retrieval_and_delivery
    from contextra.passages import Passage
    from contextra.replay_source import ReplayObservation
    from contextra.strategies import Segment

    documents = {"doc": "Evidence.\n\nOther passage."}
    gold = Passage("doc", 1, 0, 9, "Evidence.")
    other = Passage("doc", 2, 11, 25, "Other passage.")
    annotation = QuestionAnnotation(
        "q", True, ("Evidence",), (Evidence("doc", "Evidence.", "doc#1"),), "paraphrase"
    )
    observation = ReplayObservation(
        ("q", "lexical_rag"),
        "completed",
        True,
        "Evidence",
        annotation,
        None,
        "correct",
        SavedRanking(3, ("doc#1", "doc#2")),
        "",
        (Segment("doc", 11, 25, other.sha256, "doc#2"),),
    )
    result = retrieval_and_delivery(observation, documents, {"doc#1": gold, "doc#2": other})
    assert result["evidence"] == {
        "span": {"state": "measured", "gold_count": 1, "delivered_count": 0, "value": 0.0},
        "document": {"state": "measured", "gold_count": 1, "delivered_count": 1, "value": 1.0},
        "passage": {"state": "measured", "gold_count": 1, "delivered_count": 0, "value": 0.0},
    }
    assert result["delivery_comparison"] == {
        "state": "measured",
        "gold_count": 1,
        "returned_gold_count": 1,
        "delivered_gold_count": 0,
        "returned_gold_missing_from_delivery_count": 1,
    }
