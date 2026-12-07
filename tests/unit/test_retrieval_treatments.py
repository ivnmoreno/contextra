"""Unit tests for M9 retrieval treatment primitives and schema-2 configuration."""

from __future__ import annotations

import math
from fractions import Fraction
from types import SimpleNamespace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from contextra.config import ConfigError, ExperimentConfig
from contextra.dataset import Document
from contextra.retrieval import normalize_vector, rank, rank_dense, tokenize
from contextra.retrieval_treatments import (
    MAX_V5_CHUNKS,
    RetrievalTreatment,
    build_lexical_index,
    canonical_manifest_entry_order,
    compute_span_totals,
    fuse_rrf,
    rank_lexical_index,
    rerank_candidates,
    segment_whitespace_window,
    tokenize_identifier,
)


def _docs(*texts: str) -> tuple[Document, ...]:
    return tuple(Document(f"doc_{i + 1}", text) for i, text in enumerate(texts))


def test_whitespace_window_exact_intervals_f012_03() -> None:
    docs = _docs(" a b c d e ")
    chunks = segment_whitespace_window(docs, 3, 1, min_chunk_size=1)
    assert [(c.char_start, c.char_end, c.text, c.unit_count) for c in chunks] == [
        (0, 7, " a b c ", 3),
        (5, 11, "c d e ", 3),
    ]
    totals = compute_span_totals(
        (c.document_id, c.char_start, c.char_end, docs[0].text) for c in chunks
    )
    assert totals == {
        "total_chars": 13,
        "unique_chars": 11,
        "redundant_chars": 2,
        "total_utf8_bytes": 13,
        "unique_utf8_bytes": 11,
        "redundant_utf8_bytes": 2,
    }

    no_overlap = segment_whitespace_window(docs, 3, 0, min_chunk_size=1)
    assert [(c.char_start, c.char_end, c.text) for c in no_overlap] == [
        (0, 7, " a b c "),
        (7, 11, "d e "),
    ]

    pub_docs = _docs("0 1 2 3 4 5 6 7 8 9")
    pub_chunks = segment_whitespace_window(pub_docs, 8, 2)
    assert [(c.char_start, c.char_end) for c in pub_chunks] == [(0, 16), (12, 19)]
    pub_totals = compute_span_totals(
        (c.document_id, c.char_start, c.char_end, pub_docs[0].text) for c in pub_chunks
    )
    assert pub_totals["total_chars"] == 23
    assert pub_totals["unique_chars"] == 19
    assert pub_totals["redundant_chars"] == 4


def test_whitespace_window_edge_cases_and_unicode() -> None:
    empty_doc = SimpleNamespace(id="d_empty", text="")
    ws_doc = SimpleNamespace(id="d_ws", text="  \t\r\n ")
    crlf_doc = Document("d_crlf", "alpha\r\nbeta\r\ngamma")
    unicode_doc = Document("d_uni", "🚀 αβγ café 🚀")
    dup_a = Document("dup_a", "same text here")
    dup_b = Document("dup_b", "same text here")

    assert segment_whitespace_window((empty_doc,), 8, 0) == ()  # type: ignore[arg-type]
    ws_chunks = segment_whitespace_window((ws_doc,), 8, 0)  # type: ignore[arg-type]
    assert len(ws_chunks) == 1
    assert (ws_chunks[0].char_start, ws_chunks[0].char_end, ws_chunks[0].unit_count) == (
        0,
        len(ws_doc.text),
        0,
    )
    crlf_chunks = segment_whitespace_window((crlf_doc,), 2, 0, min_chunk_size=1)
    assert "".join(c.text for c in crlf_chunks) == crlf_doc.text
    assert "\r\n" in crlf_chunks[0].text

    uni_chunks = segment_whitespace_window((unicode_doc,), 2, 1, min_chunk_size=1)
    for c in uni_chunks:
        assert c.text == unicode_doc.text[c.char_start : c.char_end]
        assert c.char_length == len(c.text)
        assert c.utf8_bytes == len(c.text.encode("utf-8"))
        assert c.utf8_bytes > c.char_length

    dup_chunks = segment_whitespace_window((dup_a, dup_b), 8, 0)
    assert dup_chunks[0].sha256 == dup_chunks[1].sha256
    assert dup_chunks[0].chunk_id != dup_chunks[1].chunk_id
    assert dup_chunks[0].chunk_id.startswith("chunk-v1:")


def test_whitespace_window_preflight_bounds() -> None:
    huge = Document("d1", " ".join("w" for _ in range(MAX_V5_CHUNKS + 20)))
    with pytest.raises(ValueError, match="preflight chunk count"):
        segment_whitespace_window((huge,), 8, 7)

    with pytest.raises(ValueError, match="chunk_size"):
        segment_whitespace_window(_docs("a b"), True, 0)
    with pytest.raises(ValueError, match="chunk_overlap"):
        segment_whitespace_window(_docs("a b"), 8, 8)
    with pytest.raises(ValueError, match="chunk_overlap"):
        segment_whitespace_window(_docs("a b"), 8, True)


def test_identifier_analyzer_and_bm25_oracle_f012_04() -> None:
    t1 = tokenize_identifier("getRate")
    assert "folded:getrate" in t1
    assert "exact:getRate" in t1
    assert "part:get" in t1
    assert "part:rate" in t1

    t2 = tokenize_identifier("get_rate")
    assert "part:get" in t2 and "part:rate" in t2
    assert "exact:getRate" not in t2 and "exact:get_rate" in t2

    t3 = tokenize_identifier("HTTPServer2")
    assert "exact:HTTPServer2" in t3
    assert "folded:httpserver2" in t3
    assert "part:http" in t3 and "part:server" in t3 and "part:2" in t3

    assert "exact:Rate" in tokenize_identifier("Rate")
    assert "exact:rate" in tokenize_identifier("rate")
    assert "exact:Rate" not in tokenize_identifier("rate")

    # Stopwords omitted, code tokens id/API/numbers kept; within-match dedup, across-match kept.
    assert tokenize_identifier("the and for") == ()
    id_api = tokenize_identifier("id API 42")
    assert "exact:id" in id_api and "exact:API" in id_api and "exact:42" in id_api
    dedup_within = tokenize_identifier("rate_rate")
    assert dedup_within.count("part:rate") == 1
    kept_across = tokenize_identifier("rate rate")
    assert kept_across.count("part:rate") == 2

    # Legacy tokenizer remains untouched.
    assert tokenize("getRate HTTPServer2") == ("getrate", "httpserver2")

    # Hand-computed BM25 oracle: N=2 equal lengths, query single term in doc A once -> ln(2).
    chunks = segment_whitespace_window(_docs("alpha omega", "beta gamma"), 8, 0)
    idx = build_lexical_index(chunks, "lexical-v1")
    _, ranked = rank_lexical_index(idx, "alpha")
    assert len(ranked) == 1
    assert ranked[0][0].document_id == "doc_1"
    assert ranked[0][1] == round(math.log(2.0), 9)

    # Verify tie breaking preserves corpus order and matches retrieval.rank.
    tie_chunks = segment_whitespace_window(_docs("alpha beta", "alpha gamma"), 8, 0)
    tie_idx = build_lexical_index(tie_chunks, "lexical-v1")
    _, tie_ranked = rank_lexical_index(tie_idx, "alpha")
    assert [c.document_id for c, _ in tie_ranked] == ["doc_1", "doc_2"]
    passages = tuple(c.to_passage() for c in tie_chunks)
    assert [(p.document_id, s) for p, s in rank(passages, "alpha")] == [
        (c.document_id, s) for c, s in tie_ranked
    ]


def test_dense_cosine_oracle_f012_05() -> None:
    chunks = segment_whitespace_window(_docs("one", "two", "three"), 8, 0)
    passages = tuple(c.to_passage() for c in chunks)
    normed = tuple(normalize_vector(v) for v in ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)))
    ranked = rank_dense(passages, normed, (2.0, 0.0))
    assert [(p.document_id, s) for p, s in ranked] == [
        ("doc_1", 1.0),
        ("doc_2", 0.0),
        ("doc_3", -1.0),
    ]
    # Squared L2 equals 2 - 2*cos on unit-normalized vectors.
    qn = normalize_vector((2.0, 0.0))
    for (_, score), vec in zip(ranked, normed, strict=True):
        sq_l2 = sum((a - b) ** 2 for a, b in zip(qn, vec, strict=True))
        assert math.isclose(sq_l2, 2.0 - 2.0 * score, rel_tol=1e-12, abs_tol=1e-12)

    # Scaled magnitude tie preserves corpus order.
    tied = tuple(normalize_vector(v) for v in ((2.0, 0.0), (5.0, 0.0)))
    tied_ranked = rank_dense(passages[:2], tied, (3.0, 0.0))
    assert [p.document_id for p, _ in tied_ranked] == ["doc_1", "doc_2"]

    with pytest.raises(ZeroDivisionError):
        normalize_vector((0.0, 0.0))


def test_rrf_exact_oracle_f012_06() -> None:
    chunks = segment_whitespace_window(_docs("A", "B", "C"), 8, 0)
    order = canonical_manifest_entry_order(chunks)
    a, b, c = (ch.chunk_id for ch in chunks)
    res = fuse_rrf([a, b], [b, c], candidate_depth=2, corpus_order=order)
    assert [e.chunk_id for e in res.union] == [b, a, c]
    assert res.union[0].exact_score == Fraction(1, 62) + Fraction(1, 61)
    assert res.union[1].exact_score == Fraction(1, 61)
    assert res.union[2].exact_score == Fraction(1, 62)
    assert [e.chunk_id for e in res.pool] == [b, a]
    assert [e.chunk_id for e in res.pool[:1]] == [b]

    # Single-list ties with no common candidates break by canonical corpus order.
    res_tie = fuse_rrf([c], [a], candidate_depth=2, corpus_order=order)
    assert [e.chunk_id for e in res_tie.union] == [a, c]

    with pytest.raises(ValueError, match="duplicate chunk_id"):
        fuse_rrf([a, a], [b], candidate_depth=2, corpus_order=order)


def test_reranker_exact_token_coverage_oracle_f012_07() -> None:
    chunks = segment_whitespace_window(_docs("rate limit", "Rate limit", "Rate"), 8, 0)
    by_id = {c.chunk_id: c for c in chunks}
    a, b, c = (ch.chunk_id for ch in chunks)

    reranked = rerank_candidates([a, b, c], "Rate limit", by_id, reranker="exact-token-coverage-v1")
    assert [(r.chunk_id, r.match_count, r.query_token_count, r.score) for r in reranked] == [
        (b, 2, 2, 1.0),
        (a, 1, 2, 0.5),
        (c, 1, 2, 0.5),
    ]
    assert reranked[0].chunk_id == b

    no_rerank = rerank_candidates([a, b, c], "Rate limit", by_id, reranker="none")
    assert [r.chunk_id for r in no_rerank] == [a, b, c]

    empty_q = rerank_candidates([c, a], "the and", by_id, reranker="exact-token-coverage-v1")
    assert [(r.chunk_id, r.score, r.match_count, r.query_token_count) for r in empty_q] == [
        (c, 0.0, 0, 0),
        (a, 0.0, 0, 0),
    ]


def test_schema_2_config_validation_and_schema_1_stability() -> None:
    s1_a = ExperimentConfig.from_dict({"dataset": {"builtin": "reference-v1"}})
    s1_b = ExperimentConfig.from_dict({"schema_version": 1, "dataset": {"builtin": "reference-v1"}})
    assert s1_a.fingerprint() == s1_b.fingerprint()
    assert s1_a.schema_version == 1

    s2 = ExperimentConfig.from_dict(
        {
            "schema_version": 2,
            "dataset": {"builtin": "ref007-python-r1-v1"},
            "strategies": {"enabled": ["fusion_rag"]},
            "rag": {"top_k": 3},
            "retrieval": {
                "segmentation": "whitespace-window-v1",
                "chunk_size": 32,
                "chunk_overlap": 8,
                "lexical_analyzer": "identifier-v1",
                "candidate_depth": 12,
                "reranker": "exact-token-coverage-v1",
            },
            "embedding": {"kind": "offline"},
        }
    )
    assert s2.schema_version == 2
    assert s2.validated().fingerprint() == s2.fingerprint()
    assert s2.retrieval_treatment == RetrievalTreatment(
        strategy_id="fusion_rag",
        segmentation="whitespace-window-v1",
        chunk_size=32,
        chunk_overlap=8,
        lexical_analyzer="identifier-v1",
        candidate_depth=12,
        reranker="exact-token-coverage-v1",
        top_k=3,
    )

    invalid_payloads: list[dict[str, object]] = [
        {"schema_version": 2, "dataset": {"builtin": "reference-v1"}},  # missing retrieval
        {
            "schema_version": 2,
            "dataset": {"builtin": "reference-v1"},
            "strategies": {"enabled": ["full_context"]},
            "retrieval": {"segmentation": "paragraph-v1"},
        },
        {
            "schema_version": 2,
            "dataset": {"builtin": "reference-v1"},
            "strategies": {"enabled": ["lexical_rag", "dense_rag"]},
            "retrieval": {"segmentation": "paragraph-v1"},
        },
        {
            "schema_version": 2,
            "dataset": {"builtin": "reference-v1"},
            "strategies": {"enabled": ["lexical_rag"]},
            "retrieval": {"segmentation": "paragraph-v1", "chunk_size": 32},
        },
        {
            "schema_version": 2,
            "dataset": {"builtin": "reference-v1"},
            "strategies": {"enabled": ["lexical_rag"]},
            "retrieval": {"segmentation": "whitespace-window-v1", "chunk_size": 32},
        },
        {
            "schema_version": 2,
            "dataset": {"builtin": "reference-v1"},
            "strategies": {"enabled": ["lexical_rag"]},
            "retrieval": {
                "segmentation": "whitespace-window-v1",
                "chunk_size": 7,
                "chunk_overlap": 0,
            },
        },
        {
            "schema_version": 2,
            "dataset": {"builtin": "reference-v1"},
            "strategies": {"enabled": ["lexical_rag"]},
            "retrieval": {
                "segmentation": "whitespace-window-v1",
                "chunk_size": 32,
                "chunk_overlap": 32,
            },
        },
        {
            "schema_version": 2,
            "dataset": {"builtin": "reference-v1"},
            "strategies": {"enabled": ["dense_rag"]},
            "retrieval": {"segmentation": "paragraph-v1", "lexical_analyzer": "lexical-v1"},
            "embedding": {"kind": "offline"},
        },
        {
            "schema_version": 2,
            "dataset": {"builtin": "reference-v1"},
            "strategies": {"enabled": ["lexical_rag"]},
            "rag": {"top_k": 5},
            "retrieval": {"segmentation": "paragraph-v1", "candidate_depth": 4},
        },
        {
            "schema_version": 2,
            "dataset": {"builtin": "reference-v1"},
            "strategies": {"enabled": ["lexical_rag"]},
            "rag": {"top_k": True},
            "retrieval": {"segmentation": "paragraph-v1"},
        },
        {
            "schema_version": 2,
            "dataset": {"builtin": "reference-v1"},
            "strategies": {"enabled": ["lexical_rag"]},
            "retrieval": {"segmentation": "paragraph-v1", "unknown_key": 1},
        },
        {
            "schema_version": 2,
            "dataset": {"builtin": "reference-v1"},
            "strategies": {"enabled": ["fusion_rag"]},
            "retrieval": {"segmentation": "paragraph-v1"},
            "embedding": {
                "kind": "perplexity",
                "mode": "contextual",
                "perplexity": {"model": "pplx-embed-context-v1-0.6b"},
            },
        },
        {
            "schema_version": 2,
            "dataset": {"builtin": "reference-v1"},
            "strategies": {"enabled": ["lexical_rag"]},
            "retrieval": {"segmentation": "paragraph-v1"},
            "provider": {"kind": "anthropic", "anthropic": {"model": "claude-sonnet-4-5"}},
        },
    ]
    for bad in invalid_payloads:
        with pytest.raises(ConfigError):
            ExperimentConfig.from_dict(bad)  # type: ignore[arg-type]


@given(
    words=st.lists(
        st.text(alphabet="abcdefghij0123456789", min_size=1, max_size=6), min_size=1, max_size=40
    ),
    chunk_size=st.integers(min_value=8, max_value=20),
    overlap=st.integers(min_value=0, max_value=7),
)
def test_window_segmentation_properties(words: list[str], chunk_size: int, overlap: int) -> None:
    text = " " + "  ".join(words) + " "
    doc = Document("prop_doc", text)
    chunks = segment_whitespace_window((doc,), chunk_size, overlap)
    assert chunks
    assert chunks[0].char_start == 0
    assert chunks[-1].char_end == len(text)
    for idx, ch in enumerate(chunks, 1):
        assert ch.position == idx
        assert ch.text == text[ch.char_start : ch.char_end]
    totals = compute_span_totals((c.document_id, c.char_start, c.char_end, text) for c in chunks)
    assert totals["unique_chars"] == len(text)
    assert totals["redundant_chars"] == totals["total_chars"] - len(text)
