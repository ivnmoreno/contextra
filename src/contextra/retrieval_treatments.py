"""Pure M9 retrieval treatment primitives: segmentation, analyzers, RRF, reranking, bounds."""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

from .jsonio import Json, canonical, fingerprint
from .passages import Passage, segment
from .retrieval import STOPWORDS, tokenize

if TYPE_CHECKING:
    from .dataset import Corpus

RESULT_V5_SCHEMA = "contextra.result/5"
TREATMENT_ASSEMBLY_METHOD = "rank-order-exact-slice-v1"
RRF_METHOD = "rrf-v1"
RRF_K = 60
RERANK_EXACT_METHOD = "exact-token-coverage-v1"
BM25_METHOD = "bm25(k1=1.5,b=0.75)"
DENSE_SCORING_METHOD = "cosine-f64-v1"

SEGMENTATION_METHODS = ("paragraph-v1", "whitespace-window-v1")
LEXICAL_ANALYZERS = ("lexical-v1", "identifier-v1")
RERANKERS = ("none", "exact-token-coverage-v1")
V5_STRATEGIES = ("lexical_rag", "dense_rag", "fusion_rag")

MAX_V5_DOCUMENTS = 64
MAX_V5_QUESTIONS = 128
MAX_V5_SOURCE_BYTES = 262_144
MAX_V5_DOC_BYTES = 32_768
MAX_V5_QUESTION_BYTES = 4_096
MAX_V5_CHUNKS = 512
MAX_V5_CHUNK_BYTES = 2_097_152
MAX_V5_CANDIDATES = 64
MAX_V5_FUSION_UNION = 128
MAX_V5_SELECTED = 64
MAX_V5_STUDY_RUNS = 64
MAX_V5_STUDY_OBSERVATIONS = 1024
MAX_V5_ARTIFACT_BYTES = 33_554_432
MIN_PUBLIC_CHUNK_SIZE = 8
MAX_PUBLIC_CHUNK_SIZE = 256

_NON_WS_RE = re.compile(r"\S+")
_RAW_TOKEN_RE = re.compile(r"\w+(?:[-_./]\w+)*")
_SEP_SPLIT_RE = re.compile(r"[._/-]+")
_SUBWORD_SPLIT_RE = re.compile(
    r"(?<=[a-z0-9])(?=[A-Z])"
    r"|(?<=[A-Z])(?=[A-Z][a-z])"
    r"|(?<=[A-Za-z])(?=[0-9])"
    r"|(?<=[0-9])(?=[A-Za-z])"
)


@dataclass(frozen=True, slots=True)
class ChunkRecord:
    """Deterministic source slice produced by a configured retrieval segmentation."""

    chunk_id: str
    document_id: str
    position: int
    char_start: int
    char_end: int
    text: str
    sha256: str
    char_length: int
    utf8_bytes: int
    unit_count: int | None = None

    def to_manifest_dict(self) -> dict[str, Json]:
        payload: dict[str, Json] = {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "position": self.position,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "sha256": self.sha256,
            "char_length": self.char_length,
            "utf8_bytes": self.utf8_bytes,
        }
        if self.unit_count is not None:
            payload["unit_count"] = self.unit_count
        return payload

    def to_passage(self) -> Passage:
        return Passage(self.document_id, self.position, self.char_start, self.char_end, self.text)


@dataclass(frozen=True, slots=True)
class RetrievalTreatment:
    """Validated, immutable schema-2 retrieval treatment specification."""

    strategy_id: str
    segmentation: str
    chunk_size: int | None
    chunk_overlap: int | None
    lexical_analyzer: str | None
    candidate_depth: int
    reranker: str
    top_k: int

    def __post_init__(self) -> None:
        if self.strategy_id not in V5_STRATEGIES:
            raise ValueError(f"unsupported v5 strategy: {self.strategy_id}")
        if self.segmentation not in SEGMENTATION_METHODS:
            raise ValueError(f"unsupported retrieval.segmentation: {self.segmentation}")
        if type(self.top_k) is not int or not 1 <= self.top_k <= MAX_V5_SELECTED:
            raise ValueError(f"rag.top_k must be integer in [1, {MAX_V5_SELECTED}]")
        if (
            type(self.candidate_depth) is not int
            or not self.top_k <= self.candidate_depth <= MAX_V5_CANDIDATES
        ):
            raise ValueError(
                f"retrieval.candidate_depth must be integer in [top_k, {MAX_V5_CANDIDATES}]"
            )
        if self.segmentation == "paragraph-v1":
            if self.chunk_size is not None or self.chunk_overlap is not None:
                raise ValueError("chunk_size and chunk_overlap are forbidden for paragraph-v1")
        else:
            if (
                type(self.chunk_size) is not int
                or not MIN_PUBLIC_CHUNK_SIZE <= self.chunk_size <= MAX_PUBLIC_CHUNK_SIZE
            ):
                raise ValueError(
                    f"retrieval.chunk_size must be integer in "
                    f"[{MIN_PUBLIC_CHUNK_SIZE}, {MAX_PUBLIC_CHUNK_SIZE}]"
                )
            if type(self.chunk_overlap) is not int or not 0 <= self.chunk_overlap < self.chunk_size:
                raise ValueError("retrieval.chunk_overlap must be integer in [0, chunk_size)")
        if self.strategy_id == "dense_rag":
            if self.lexical_analyzer is not None:
                raise ValueError("retrieval.lexical_analyzer is inapplicable for dense_rag")
        elif self.lexical_analyzer not in LEXICAL_ANALYZERS:
            raise ValueError(f"unsupported retrieval.lexical_analyzer: {self.lexical_analyzer}")
        if self.reranker not in RERANKERS:
            raise ValueError(f"unsupported retrieval.reranker: {self.reranker}")

    @property
    def scoring(self) -> str:
        if self.strategy_id == "lexical_rag":
            return BM25_METHOD
        if self.strategy_id == "dense_rag":
            return DENSE_SCORING_METHOD
        return RRF_METHOD

    @property
    def fusion_constant(self) -> int | None:
        return RRF_K if self.strategy_id == "fusion_rag" else None

    @property
    def uses_lexical(self) -> bool:
        return self.strategy_id in ("lexical_rag", "fusion_rag")

    @property
    def uses_dense(self) -> bool:
        return self.strategy_id in ("dense_rag", "fusion_rag")

    @property
    def is_canonical_paragraphs(self) -> bool:
        return self.segmentation == "paragraph-v1"

    def to_payload(self, embedding_identity: Mapping[str, Json] | None = None) -> dict[str, Json]:
        payload: dict[str, Json] = {
            "strategy_id": self.strategy_id,
            "segmentation": self.segmentation,
            "candidate_depth": self.candidate_depth,
            "top_k": self.top_k,
            "reranker": self.reranker,
            "scoring": self.scoring,
            "assembly": TREATMENT_ASSEMBLY_METHOD,
        }
        if self.chunk_size is not None:
            payload["chunk_size"] = self.chunk_size
        if self.chunk_overlap is not None:
            payload["chunk_overlap"] = self.chunk_overlap
        if self.lexical_analyzer is not None:
            payload["lexical_analyzer"] = self.lexical_analyzer
        if self.fusion_constant is not None:
            payload["fusion_constant"] = self.fusion_constant
        if embedding_identity is not None:
            payload["embedding_identity"] = dict(embedding_identity)
        return payload

    def treatment_fingerprint(self, embedding_identity: Mapping[str, Json] | None = None) -> str:
        return fingerprint(self.to_payload(embedding_identity))


def check_v5_corpus_bounds(corpus: Corpus, questions: Sequence[object] = ()) -> None:
    """Enforce bounded source document, question, and aggregate byte limits before work."""
    if len(corpus) > MAX_V5_DOCUMENTS:
        raise ValueError(f"v5 corpus exceeds {MAX_V5_DOCUMENTS} documents")
    if len(questions) > MAX_V5_QUESTIONS:
        raise ValueError(f"v5 dataset exceeds {MAX_V5_QUESTIONS} questions")
    total_bytes = 0
    for doc in corpus:
        doc_bytes = len(doc.text.encode("utf-8"))
        if doc_bytes > MAX_V5_DOC_BYTES:
            raise ValueError(f"document {doc.id!r} exceeds {MAX_V5_DOC_BYTES} UTF-8 bytes")
        total_bytes += doc_bytes
    if total_bytes > MAX_V5_SOURCE_BYTES:
        raise ValueError(f"v5 aggregate corpus exceeds {MAX_V5_SOURCE_BYTES} UTF-8 bytes")
    for question in questions:
        text = getattr(question, "text", None)
        if isinstance(text, str) and len(text.encode("utf-8")) > MAX_V5_QUESTION_BYTES:
            raise ValueError(f"question exceeds {MAX_V5_QUESTION_BYTES} UTF-8 bytes")


def window_chunk_id(
    *,
    chunk_size: int,
    chunk_overlap: int,
    document_id: str,
    position: int,
    char_start: int,
    char_end: int,
    text_sha256: str,
) -> str:
    """Compute opaque deterministic treatment-qualified ID for a windowed chunk."""
    digest = fingerprint(
        {
            "schema": "chunk-v1",
            "segmentation": "whitespace-window-v1",
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "document_id": document_id,
            "position": position,
            "char_start": char_start,
            "char_end": char_end,
            "sha256": text_sha256,
        }
    )
    return f"chunk-v1:{digest}"


def _window_spans(
    text: str, chunk_size: int, chunk_overlap: int
) -> tuple[list[tuple[int, int]], int]:
    if not text:
        return [], 0
    spans = [(m.start(), m.end()) for m in _NON_WS_RE.finditer(text)]
    if not spans:
        return [], 1
    n = len(spans)
    if n <= chunk_size:
        return spans, 1
    step = chunk_size - chunk_overlap
    return spans, 1 + math.ceil((n - chunk_size) / step)


def segment_whitespace_window(
    corpus: Corpus,
    chunk_size: int,
    chunk_overlap: int,
    *,
    min_chunk_size: int = MIN_PUBLIC_CHUNK_SIZE,
    max_chunks: int = MAX_V5_CHUNKS,
    max_chunk_bytes: int = MAX_V5_CHUNK_BYTES,
) -> tuple[ChunkRecord, ...]:
    """Segment corpus into deterministic non-whitespace sliding-window character slices."""
    if type(chunk_size) is not int or not min_chunk_size <= chunk_size <= MAX_PUBLIC_CHUNK_SIZE:
        raise ValueError(
            f"chunk_size must be integer in [{min_chunk_size}, {MAX_PUBLIC_CHUNK_SIZE}]"
        )
    if type(chunk_overlap) is not int or not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be integer in [0, chunk_size)")

    doc_spans: list[tuple[list[tuple[int, int]], int]] = []
    preflight_chunks = 0
    for doc in corpus:
        spans, count = _window_spans(doc.text, chunk_size, chunk_overlap)
        preflight_chunks += count
        if preflight_chunks > max_chunks:
            raise ValueError(f"preflight chunk count exceeds {max_chunks}")
        doc_spans.append((spans, count))

    chunks: list[ChunkRecord] = []
    total_bytes = 0
    step = chunk_size - chunk_overlap
    for doc, (spans, count) in zip(corpus, doc_spans, strict=True):
        if count == 0:
            continue
        text = doc.text
        if not spans:
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            utf8_len = len(text.encode("utf-8"))
            total_bytes += utf8_len
            if total_bytes > max_chunk_bytes:
                raise ValueError(f"aggregate chunk UTF-8 bytes exceeds {max_chunk_bytes}")
            chunks.append(
                ChunkRecord(
                    chunk_id=window_chunk_id(
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        document_id=doc.id,
                        position=1,
                        char_start=0,
                        char_end=len(text),
                        text_sha256=digest,
                    ),
                    document_id=doc.id,
                    position=1,
                    char_start=0,
                    char_end=len(text),
                    text=text,
                    sha256=digest,
                    char_length=len(text),
                    utf8_bytes=utf8_len,
                    unit_count=0,
                )
            )
            continue

        n = len(spans)
        i = 0
        pos = 0
        while True:
            pos += 1
            end_unit = min(i + chunk_size, n)
            char_start = 0 if i == 0 else spans[i][0]
            char_end = len(text) if end_unit == n else spans[end_unit][0]
            slice_text = text[char_start:char_end]
            encoded = slice_text.encode("utf-8")
            utf8_len = len(encoded)
            total_bytes += utf8_len
            if total_bytes > max_chunk_bytes:
                raise ValueError(f"aggregate chunk UTF-8 bytes exceeds {max_chunk_bytes}")
            digest = hashlib.sha256(encoded).hexdigest()
            chunks.append(
                ChunkRecord(
                    chunk_id=window_chunk_id(
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        document_id=doc.id,
                        position=pos,
                        char_start=char_start,
                        char_end=char_end,
                        text_sha256=digest,
                    ),
                    document_id=doc.id,
                    position=pos,
                    char_start=char_start,
                    char_end=char_end,
                    text=slice_text,
                    sha256=digest,
                    char_length=len(slice_text),
                    utf8_bytes=utf8_len,
                    unit_count=end_unit - i,
                )
            )
            if end_unit >= n:
                break
            i += step
    return tuple(chunks)


def build_chunk_manifest(corpus: Corpus, treatment: RetrievalTreatment) -> tuple[ChunkRecord, ...]:
    """Build bounded deterministic chunk manifest for a schema-2 treatment."""
    check_v5_corpus_bounds(corpus)
    if treatment.segmentation == "paragraph-v1":
        passages = segment(corpus)
        if len(passages) > MAX_V5_CHUNKS:
            raise ValueError(f"chunk count exceeds {MAX_V5_CHUNKS}")
        records: list[ChunkRecord] = []
        total_bytes = 0
        for p in passages:
            encoded = p.text.encode("utf-8")
            utf8_len = len(encoded)
            total_bytes += utf8_len
            if total_bytes > MAX_V5_CHUNK_BYTES:
                raise ValueError(f"aggregate chunk UTF-8 bytes exceeds {MAX_V5_CHUNK_BYTES}")
            records.append(
                ChunkRecord(
                    chunk_id=p.passage_id,
                    document_id=p.document_id,
                    position=p.position,
                    char_start=p.char_start,
                    char_end=p.char_end,
                    text=p.text,
                    sha256=hashlib.sha256(encoded).hexdigest(),
                    char_length=len(p.text),
                    utf8_bytes=utf8_len,
                    unit_count=None,
                )
            )
        return tuple(records)

    assert treatment.chunk_size is not None and treatment.chunk_overlap is not None
    return segment_whitespace_window(corpus, treatment.chunk_size, treatment.chunk_overlap)


def manifest_index_sha256(
    corpus_fingerprint: str,
    manifest: Sequence[ChunkRecord],
    treatment: RetrievalTreatment,
) -> str:
    """Compute index identity from corpus, ordered manifest, and segmentation/analyzer."""
    payload: dict[str, Json] = {
        "corpus_fingerprint": corpus_fingerprint,
        "segmentation": treatment.segmentation,
        "chunk_size": treatment.chunk_size,
        "chunk_overlap": treatment.chunk_overlap,
        "lexical_analyzer": treatment.lexical_analyzer,
        "manifest": [c.to_manifest_dict() for c in manifest],
    }
    return fingerprint(payload)


def compute_span_totals(
    slices: Iterable[tuple[str, int, int, str]],
) -> dict[str, int]:
    """Compute total vs per-document interval-union char and UTF-8 byte counts."""
    total_chars = 0
    total_bytes = 0
    grouped: dict[str, list[tuple[int, int, str]]] = {}
    for doc_id, start, end, doc_text in slices:
        if end < start or start < 0 or end > len(doc_text):
            raise ValueError("invalid slice span")
        excerpt = doc_text[start:end]
        total_chars += len(excerpt)
        total_bytes += len(excerpt.encode("utf-8"))
        if end > start:
            grouped.setdefault(doc_id, []).append((start, end, doc_text))
    unique_chars = 0
    unique_bytes = 0
    for intervals in grouped.values():
        intervals.sort(key=lambda item: (item[0], item[1]))
        doc_text = intervals[0][2]
        cur_start, cur_end, _ = intervals[0]
        for start, end, _ in intervals[1:]:
            if start > cur_end:
                seg_text = doc_text[cur_start:cur_end]
                unique_chars += len(seg_text)
                unique_bytes += len(seg_text.encode("utf-8"))
                cur_start, cur_end = start, end
            elif end > cur_end:
                cur_end = end
        seg_text = doc_text[cur_start:cur_end]
        unique_chars += len(seg_text)
        unique_bytes += len(seg_text.encode("utf-8"))
    return {
        "total_chars": total_chars,
        "unique_chars": unique_chars,
        "redundant_chars": total_chars - unique_chars,
        "total_utf8_bytes": total_bytes,
        "unique_utf8_bytes": unique_bytes,
        "redundant_utf8_bytes": total_bytes - unique_bytes,
    }


def tokenize_identifier(text: str) -> tuple[str, ...]:
    """Identifier-aware static lexical tokenizer (`identifier-v1`)."""
    out: list[str] = []
    for raw in _RAW_TOKEN_RE.findall(text):
        folded_whole = unicodedata.normalize("NFKC", raw).casefold()
        if folded_whole in STOPWORDS:
            continue
        emitted: list[str] = [f"folded:{folded_whole}", f"exact:{raw}"]
        for sep_part in _SEP_SPLIT_RE.split(raw):
            if not sep_part:
                continue
            for sub in _SUBWORD_SPLIT_RE.split(sep_part):
                if not sub:
                    continue
                folded_part = unicodedata.normalize("NFKC", sub).casefold()
                if folded_part and folded_part not in STOPWORDS:
                    emitted.append(f"part:{folded_part}")
        out.extend(dict.fromkeys(emitted))
    return tuple(out)


def analyze_text(text: str, analyzer: str) -> tuple[str, ...]:
    if analyzer == "lexical-v1":
        return tokenize(text)
    if analyzer == "identifier-v1":
        return tokenize_identifier(text)
    raise ValueError(f"unsupported lexical analyzer: {analyzer}")


@dataclass(frozen=True, slots=True)
class LexicalIndex:
    """Precomputed BM25 term-frequency and document-frequency index over a chunk manifest."""

    analyzer: str
    chunks: tuple[ChunkRecord, ...]
    term_counts: tuple[Counter[str], ...]
    lengths: tuple[int, ...]
    doc_freq: Counter[str]
    avg_length: float


def build_lexical_index(chunks: tuple[ChunkRecord, ...], analyzer: str) -> LexicalIndex:
    term_counts = tuple(Counter(analyze_text(chunk.text, analyzer)) for chunk in chunks)
    lengths = tuple(sum(counts.values()) for counts in term_counts)
    avg_length = sum(lengths) / len(term_counts) if term_counts else 0.0
    doc_freq: Counter[str] = Counter(term for counts in term_counts for term in counts)
    return LexicalIndex(analyzer, chunks, term_counts, lengths, doc_freq, avg_length)


def rank_lexical_index(
    index: LexicalIndex, question: str
) -> tuple[tuple[str, ...], tuple[tuple[ChunkRecord, float], ...]]:
    """Rank chunks using exact BM25(k1=1.5, b=0.75) math and stable corpus tie-breaking."""
    query_tokens = analyze_text(question, index.analyzer)
    query = sorted(set(query_tokens))
    if not query or index.avg_length == 0:
        return query_tokens, ()
    n_chunks = len(index.chunks)
    scored: list[tuple[ChunkRecord, float, int]] = []
    for i, (chunk, counts, length) in enumerate(
        zip(index.chunks, index.term_counts, index.lengths, strict=True)
    ):
        score = 0.0
        for term in query:
            frequency = counts[term]
            if frequency:
                df = index.doc_freq[term]
                idf = math.log(1 + (n_chunks - df + 0.5) / (df + 0.5))
                score += (
                    idf
                    * frequency
                    * 2.5
                    / (frequency + 1.5 * (0.25 + 0.75 * length / index.avg_length))
                )
        if not math.isfinite(score):
            raise ValueError("non-finite BM25 score")
        if score > 0:
            scored.append((chunk, round(score, 9), i))
    scored.sort(key=lambda item: (-item[1], item[2]))
    return query_tokens, tuple((chunk, score) for chunk, score, _ in scored)


@dataclass(frozen=True, slots=True)
class FusionEntry:
    chunk_id: str
    rank: int
    score: float
    exact_score: Fraction
    lexical_rank: int | None
    dense_rank: int | None


@dataclass(frozen=True, slots=True)
class FusionResult:
    union: tuple[FusionEntry, ...]
    pool: tuple[FusionEntry, ...]


def fuse_rrf(
    lexical_ids: Sequence[str],
    dense_ids: Sequence[str],
    *,
    candidate_depth: int,
    corpus_order: Mapping[str, int],
    k: int = RRF_K,
) -> FusionResult:
    """Compute unweighted Reciprocal Rank Fusion sorted by exact Fraction then corpus order."""
    if len(set(lexical_ids)) != len(lexical_ids):
        raise ValueError("duplicate chunk_id in lexical candidate list")
    if len(set(dense_ids)) != len(dense_ids):
        raise ValueError("duplicate chunk_id in dense candidate list")
    if len(lexical_ids) > MAX_V5_CANDIDATES or len(dense_ids) > MAX_V5_CANDIDATES:
        raise ValueError("candidate list exceeds MAX_V5_CANDIDATES")

    lex_ranks = {cid: idx for idx, cid in enumerate(lexical_ids, 1)}
    dense_ranks = {cid: idx for idx, cid in enumerate(dense_ids, 1)}
    union_ids = set(lex_ranks) | set(dense_ranks)
    if len(union_ids) > MAX_V5_FUSION_UNION:
        raise ValueError("fusion union exceeds MAX_V5_FUSION_UNION")

    scored: list[tuple[Fraction, int, str, int | None, int | None]] = []
    for cid in union_ids:
        if cid not in corpus_order:
            raise ValueError(f"unknown chunk_id in fusion input: {cid!r}")
        lr = lex_ranks.get(cid)
        dr = dense_ranks.get(cid)
        exact = (Fraction(1, k + lr) if lr is not None else Fraction(0)) + (
            Fraction(1, k + dr) if dr is not None else Fraction(0)
        )
        scored.append((exact, corpus_order[cid], cid, lr, dr))
    scored.sort(key=lambda item: (-item[0], item[1]))
    union = tuple(
        FusionEntry(
            chunk_id=cid,
            rank=rank,
            score=float(exact),
            exact_score=exact,
            lexical_rank=lr,
            dense_rank=dr,
        )
        for rank, (exact, _, cid, lr, dr) in enumerate(scored, 1)
    )
    return FusionResult(union=union, pool=union[:candidate_depth])


@dataclass(frozen=True, slots=True)
class RerankEntry:
    chunk_id: str
    original_rank: int
    final_rank: int
    score: float
    match_count: int | None
    query_token_count: int | None


def extract_rerank_query_tokens(question: str) -> tuple[str, ...]:
    """Extract distinct case-sensitive non-stopword raw tokens for exact-token-coverage-v1."""
    seen: set[str] = set()
    tokens: list[str] = []
    for raw in _RAW_TOKEN_RE.findall(question):
        folded = unicodedata.normalize("NFKC", raw).casefold()
        if folded in STOPWORDS:
            continue
        if raw not in seen:
            seen.add(raw)
            tokens.append(raw)
    return tuple(tokens)


def rerank_candidates(
    pool_ids: Sequence[str],
    question: str,
    chunks_by_id: Mapping[str, ChunkRecord],
    *,
    reranker: str,
) -> tuple[RerankEntry, ...]:
    """Deterministically rerank a candidate pool (or preserve order when reranker='none')."""
    if len(set(pool_ids)) != len(pool_ids):
        raise ValueError("duplicate chunk_id in candidate pool")
    if reranker == "none":
        return tuple(
            RerankEntry(
                chunk_id=cid,
                original_rank=idx,
                final_rank=idx,
                score=0.0,
                match_count=None,
                query_token_count=None,
            )
            for idx, cid in enumerate(pool_ids, 1)
        )
    if reranker != RERANK_EXACT_METHOD:
        raise ValueError(f"unsupported reranker: {reranker}")

    query_tokens = frozenset(extract_rerank_query_tokens(question))
    q_count = len(query_tokens)
    scored: list[tuple[int, int, str, float]] = []
    for incoming_rank, cid in enumerate(pool_ids, 1):
        chunk = chunks_by_id.get(cid)
        if chunk is None:
            raise ValueError(f"unknown chunk_id in reranker pool: {cid!r}")
        if q_count == 0:
            matches = 0
            score = 0.0
        else:
            chunk_raw = frozenset(_RAW_TOKEN_RE.findall(chunk.text))
            matches = len(query_tokens & chunk_raw)
            score = matches / q_count
        scored.append((matches, incoming_rank, cid, score))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return tuple(
        RerankEntry(
            chunk_id=cid,
            original_rank=incoming_rank,
            final_rank=final_rank,
            score=score,
            match_count=matches,
            query_token_count=q_count,
        )
        for final_rank, (matches, incoming_rank, cid, score) in enumerate(scored, 1)
    )


def summarize_manifest_redundancy(
    corpus: Corpus, manifest: Sequence[ChunkRecord]
) -> dict[str, int]:
    docs = {doc.id: doc.text for doc in corpus}
    return compute_span_totals(
        (c.document_id, c.char_start, c.char_end, docs[c.document_id]) for c in manifest
    )


def canonical_manifest_entry_order(manifest: Sequence[ChunkRecord]) -> dict[str, int]:
    return {chunk.chunk_id: idx for idx, chunk in enumerate(manifest)}


def format_canonical_manifest_check(manifest: Sequence[ChunkRecord]) -> str:
    return canonical([c.to_manifest_dict() for c in manifest])
