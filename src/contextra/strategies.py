"""Context construction; neither strategies nor their contract expose annotations."""

import hashlib
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from .dataset import Corpus, ExecutionQuestion
from .jsonio import Json, as_object, canonical, loads
from .retrieval import rank, segment, tokenize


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
        context = "\n\n".join(
            f"[PASSAGE document={p.document_id} position={p.position}]\n{p.text}\n[/PASSAGE]"
            for p, _ in selected
        )
        segments = tuple(
            Segment(p.document_id, p.char_start, p.char_end, p.sha256, p.passage_id)
            for p, _ in selected
        )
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


def render_user(context: str, question: str) -> str:
    return "Context:\n" + context + "\n\nQuestion: " + question
