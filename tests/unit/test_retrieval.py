import math

from contextra.dataset import Document
from contextra.retrieval import rank, segment, tokenize


def test_rank_known_values_and_ties() -> None:
    passages = segment((Document("a", "cat dog"), Document("b", "cat cat")))
    ranked = rank(passages, "cat cat")
    idf = math.log(1 + 0.5 / 2.5)
    assert [(p.document_id, score) for p, score in ranked] == [
        ("b", round(idf * 2 * 2.5 / 3.5, 9)),
        ("a", round(idf, 9)),
    ]
    assert (
        rank(segment((Document("a", "cat"), Document("b", "cat"))), "cat")[0][0].document_id == "a"
    )


def test_segments_and_empty_cases() -> None:
    doc = Document("x", "  first paragraph\r\n\r\nsecond.\n\n  ")
    passages = segment((doc,))
    assert len(passages) == 2
    assert all(doc.text[p.char_start : p.char_end] == p.text for p in passages)
    assert tokenize("ＫＸ-4471-B and cat") == ("kx-4471-b", "cat")
    assert rank(passages, "the and") == ()
    assert rank(segment((Document("x", "the and"),)), "cat") == ()
    assert len(segment((Document("x", "cat\n\n \n\n"),))) == 1
    assert rank((), "cat") == ()
    assert rank(passages, "zebra") == ()
