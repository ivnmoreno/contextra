"""Context construction; neither strategies nor their contract expose annotations."""

import hashlib
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from .accounting import (
    embedding_tokens,
    measured,
    missing,
    prompt_estimate,
    sum_embedding_measurements,
)
from .dataset import Corpus, ExecutionQuestion
from .embeddings import (
    EmbeddingError,
    EmbeddingIdentity,
    EmbeddingProvider,
    EmbeddingRequest,
    EmbeddingResponse,
    ResolvedIdentity,
    Vector,
    validate_response,
)
from .jsonio import Json, as_number, as_object, as_string, canonical, fingerprint, loads
from .retrieval import Passage, normalize_vector, rank, rank_dense, segment, tokenize


@dataclass(frozen=True)
class Segment:
    document_id: str
    char_start: int
    char_end: int
    sha256: str
    passage_id: str | None = None

    def to_dict(self) -> dict[str, Json]:
        result: dict[str, Json] = {
            "document_id": self.document_id,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "sha256": self.sha256,
        }
        if self.passage_id is not None:
            result["passage_id"] = self.passage_id
        return result


@dataclass(frozen=True)
class ContextResult:
    rendered_text: str
    segments: tuple[Segment, ...]
    trace_json: str
    retrieval_ms: float | None = None
    query_embedding_ms: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "segments", tuple(self.segments))
        as_object(loads(self.trace_json))

    @property
    def trace(self) -> dict[str, Json]:
        return as_object(loads(self.trace_json))


class Strategy(Protocol):
    @property
    def strategy_id(self) -> str: ...
    def describe(self) -> dict[str, Json]: ...
    def prepare(self, corpus: Corpus) -> None: ...
    def build_context(self, question: ExecutionQuestion) -> ContextResult: ...


class FullContext:
    strategy_id = "full_context"

    def __init__(self) -> None:
        self.corpus: Corpus = ()

    def describe(self) -> dict[str, Json]:
        return {"strategy": self.strategy_id, "policy": "complete_authorized_corpus"}

    def prepare(self, corpus: Corpus) -> None:
        self.corpus = tuple(corpus)

    def build_context(self, question: ExecutionQuestion) -> ContextResult:
        context = "\n\n".join(f"[DOCUMENT id={d.id}]\n{d.text}\n[/DOCUMENT]" for d in self.corpus)
        segments = tuple(
            Segment(d.id, 0, len(d.text), hashlib.sha256(d.text.encode()).hexdigest())
            for d in self.corpus
        )
        return ContextResult(
            context,
            segments,
            canonical(
                {
                    "strategy": self.strategy_id,
                    "document_order": [d.id for d in self.corpus],
                    "documents_delivered": len(self.corpus),
                    "documents_in_corpus": len(self.corpus),
                }
            ),
        )


class LexicalRAG:
    strategy_id = "lexical_rag"

    def __init__(self, top_k: int = 3, clock: Callable[[], int] = time.perf_counter_ns) -> None:
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        self.top_k = top_k
        self.clock = clock
        self.passages = segment(())

    def describe(self) -> dict[str, Json]:
        return {
            "strategy": self.strategy_id,
            "top_k": self.top_k,
            "segmentation": "paragraph-v1",
            "tokenizer": "lexical-v1",
            "scoring": "bm25(k1=1.5,b=0.75)",
        }

    def prepare(self, corpus: Corpus) -> None:
        self.passages = segment(tuple(corpus))

    def build_context(self, question: ExecutionQuestion) -> ContextResult:
        start = self.clock()
        ranked = rank(self.passages, question.text)
        elapsed = (self.clock() - start) / 1_000_000
        selected = ranked[: self.top_k]
        context, segments = _render_passages(tuple(p for p, _ in selected))
        return ContextResult(
            context,
            segments,
            canonical(
                self.describe()
                | {
                    "query_tokens": list(tokenize(question.text)),
                    "ranked": [
                        {"passage_id": p.passage_id, "score": score, "rank": i}
                        for i, (p, score) in enumerate(ranked, 1)
                    ],
                    "selected": [p.passage_id for p, _ in selected],
                    "qualifying_count": len(ranked),
                }
            ),
            elapsed,
        )


def _render_passages(passages: tuple[Passage, ...]) -> tuple[str, tuple[Segment, ...]]:
    return (
        "\n\n".join(
            f"[PASSAGE document={p.document_id} position={p.position}]\n{p.text}\n[/PASSAGE]"
            for p in passages
        ),
        tuple(
            Segment(p.document_id, p.char_start, p.char_end, p.sha256, p.passage_id)
            for p in passages
        ),
    )


HYBRID_POLICY = "context_capacity_router_v1"


@dataclass(frozen=True)
class HybridDecision:
    prompt_tokens: int
    total_tokens: int
    full_context: ContextResult | None
    full_user_message: str = field(repr=False)

    @property
    def route(self) -> str:
        return "full_context" if self.full_context is not None else "lexical_rag"


class HybridRAG:
    strategy_id = "hybrid"

    def __init__(
        self,
        top_k: int,
        system: str,
        output_tokens: int,
        cap: int,
        window: int,
        clock: Callable[[], int] = time.perf_counter_ns,
    ) -> None:
        self.full = FullContext()
        self.lexical = LexicalRAG(top_k, clock)
        self.system = system
        self.output_tokens = output_tokens
        self.cap = cap
        self.window = window

    def describe(self) -> dict[str, Json]:
        return {
            "strategy": self.strategy_id,
            "policy": HYBRID_POLICY,
            "fallback": "lexical_rag",
            "top_k": self.lexical.top_k,
            "full_context_max_tokens": self.cap,
            "partitions": missing("not_applicable", "single authorized corpus"),
        }

    def prepare(self, corpus: Corpus) -> None:
        self.full.prepare(corpus)
        self.lexical.prepare(corpus)

    def release(self) -> None:
        self.full.corpus = ()
        self.lexical.passages = ()

    def decide(self, question: ExecutionQuestion) -> HybridDecision:
        context = self.full.build_context(question)
        user = render_user(context.rendered_text, question.text)
        prompt_tokens = prompt_estimate(self.system, user)
        total = prompt_tokens + self.output_tokens
        if total <= self.cap:
            return HybridDecision(prompt_tokens, total, context, user)
        return HybridDecision(prompt_tokens, total, None, "")

    def build_context(self, question: ExecutionQuestion) -> ContextResult:
        decision = self.decide(question)
        return decision.full_context or self.lexical.build_context(question)


DENSE_METHOD = "cosine-f64-v1"


@dataclass
class EmbeddingWork:
    batches: list[dict[str, Json]] = field(default_factory=list)
    items_attempted: int = 0
    items_completed: int = 0
    batches_completed: int = 0
    embedding_ms: float | None = None

    @property
    def attempted(self) -> bool:
        return bool(self.batches)

    @property
    def tokens(self) -> dict[str, Json]:
        return sum_embedding_measurements(self.batches)

    @property
    def timing(self) -> dict[str, Json]:
        if self.embedding_ms is None:
            return missing("unavailable", "embedding stage did not start")
        return measured(self.embedding_ms)


@dataclass(frozen=True)
class _DenseIndex:
    passages: tuple[Passage, ...]
    normalized_vectors: tuple[Vector, ...] = field(repr=False)
    vector_sha256: str


class DenseRAG:
    strategy_id = "dense_rag"

    def __init__(
        self,
        provider: EmbeddingProvider,
        top_k: int = 3,
        clock: Callable[[], int] = time.perf_counter_ns,
    ) -> None:
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        self.provider = provider
        self.top_k = top_k
        self.clock = clock
        self._secrets: tuple[str, ...] = ()
        self._identity: EmbeddingIdentity | None = None
        self.preparation = EmbeddingWork()
        self.query = EmbeddingWork()
        self.segmentation_ms: float | None = None
        self.search_ms: float | None = None
        self.query_vector_sha256: str | None = None
        self._index: _DenseIndex | None = None
        self.resolved_identity: ResolvedIdentity | None = None
        self.dimension: int | None = None

    @property
    def identity(self) -> EmbeddingIdentity:
        return self._identity if self._identity is not None else self.provider.identity

    def configure_run(self, identity: EmbeddingIdentity, credentials: tuple[str, ...]) -> None:
        self.release()
        self._identity = identity
        self._secrets = credentials
        self.preparation = EmbeddingWork()
        self.segmentation_ms = None
        self.resolved_identity = None
        self.dimension = None
        self.reset_query()

    def reset_query(self) -> None:
        self.query = EmbeddingWork()
        self.query_vector_sha256 = None
        self.search_ms = None

    @property
    def corpus_vector_sha256(self) -> str | None:
        return self._index.vector_sha256 if self._index else None

    def release(self) -> None:
        self._index = None
        self._secrets = ()
        self._identity = None

    def describe(self) -> dict[str, Json]:
        settings = self.identity.settings
        return {
            "strategy": self.strategy_id,
            "top_k": self.top_k,
            "segmentation": "paragraph-v1",
            "scoring": DENSE_METHOD,
            "document_prefix": settings["document_prefix"],
            "query_prefix": settings["query_prefix"],
        }

    def _embed(self, inputs: tuple[str, ...], work: EmbeddingWork) -> EmbeddingResponse:
        identity = self.identity
        settings = identity.settings
        limit = as_number(settings["max_input_bytes"])
        if any(len(text.encode("utf-8")) > limit for text in inputs):
            raise EmbeddingError("input_too_long")
        request = EmbeddingRequest(
            identity.model, inputs, as_number(settings.get("timeout_seconds", 60.0))
        )
        offline = identity.kind == "offline"
        work.batches.append(embedding_tokens(inputs, None, offline))
        work.items_attempted += len(inputs)
        try:
            received = self.provider.embed(request)
        except EmbeddingError as error:
            if error.attempted is False:
                work.batches.pop()
                work.items_attempted -= len(inputs)
            elif error.usage is not None:
                work.batches[-1] = embedding_tokens(inputs, error.usage, offline)
            raise
        response = validate_response(received, len(inputs), self._secrets)
        work.batches[-1] = embedding_tokens(inputs, response.tokens, offline)
        if self.dimension is not None and response.dimension != self.dimension:
            raise EmbeddingError("malformed_response")
        merged = (
            response.resolved_identity
            if self.resolved_identity is None
            else self.resolved_identity.merged(response.resolved_identity)
        )
        self.resolved_identity = merged
        self.dimension = response.dimension
        work.batches_completed += 1
        work.items_completed += len(inputs)
        return response

    def prepare(self, corpus: Corpus) -> None:
        self._index = None
        self.resolved_identity = None
        self.dimension = None
        self.preparation = EmbeddingWork()
        start = self.clock()
        try:
            passages = segment(corpus)
        finally:
            self.segmentation_ms = (self.clock() - start) / 1_000_000
        if not passages:
            raise EmbeddingError("provider_error")
        settings = self.identity.settings
        prefix = as_string(settings["document_prefix"])
        batch_size = int(as_number(settings["batch_size"]))
        vectors: list[Vector] = []
        clock_start = self.clock()
        try:
            for start in range(0, len(passages), batch_size):
                inputs = tuple(prefix + p.text for p in passages[start : start + batch_size])
                vectors.extend(self._embed(inputs, self.preparation).vectors)
        finally:
            self.preparation.embedding_ms = (self.clock() - clock_start) / 1_000_000
        vector_sha256 = fingerprint(
            {
                "method": "embedding-vectors-v1",
                "dimension": self.dimension,
                "passages": [(p.passage_id, v) for p, v in zip(passages, vectors, strict=True)],
            }
        )
        self._index = _DenseIndex(
            passages, tuple(normalize_vector(vector) for vector in vectors), vector_sha256
        )

    def build_context(self, question: ExecutionQuestion) -> ContextResult:
        index = self._index
        if index is None:
            raise EmbeddingError("provider_error")
        if not question.text.strip():
            raise EmbeddingError("input_too_long")
        self.reset_query()
        prefix = as_string(self.identity.settings["query_prefix"])
        start = self.clock()
        try:
            vector = self._embed((prefix + question.text,), self.query).vectors[0]
        finally:
            self.query.embedding_ms = (self.clock() - start) / 1_000_000
        self.query_vector_sha256 = fingerprint(
            {
                "method": "embedding-vectors-v1",
                "dimension": self.dimension,
                "vector": vector,
            }
        )
        start = self.clock()
        try:
            ranked = rank_dense(index.passages, index.normalized_vectors, vector)
        finally:
            self.search_ms = (self.clock() - start) / 1_000_000
        selected = tuple(p for p, _ in ranked[: self.top_k])
        context, segments = _render_passages(selected)
        return ContextResult(
            context,
            segments,
            canonical(
                self.describe()
                | {
                    "ranked": [
                        {"passage_id": p.passage_id, "score": score, "rank": i}
                        for i, (p, score) in enumerate(ranked, 1)
                    ],
                    "selected": [p.passage_id for p in selected],
                    "candidate_count": len(ranked),
                    "query_vector_sha256": self.query_vector_sha256,
                }
            ),
            self.search_ms,
            self.query.embedding_ms,
        )


def render_user(context: str, question: str) -> str:
    return "Context:\n" + context + "\n\nQuestion: " + question
