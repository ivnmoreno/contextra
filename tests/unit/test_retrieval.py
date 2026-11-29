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


def test_paragraph_offsets_and_identity_with_repeated_text() -> None:
    corpus = (Document("x", "  same\r\n\t\r\n same  "), Document("y", "third"))
    passages = segment(corpus)
    assert [(p.passage_id, p.char_start, p.char_end) for p in passages] == [
        ("x#1", 2, 6),
        ("x#2", 12, 16),
        ("y#1", 0, 5),
    ]
    assert passages[0].sha256 == passages[1].sha256
