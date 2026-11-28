"""Deterministic paragraph-v1 / lexical-v1 BM25, independent of annotations."""

import hashlib
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

from .dataset import Corpus

STOPWORDS = frozenset(
    (
        "a an and are as at be by for from how in is it of on or that the this to was "
        "what when where which who with"
    ).split()
)


def tokenize(text: str) -> tuple[str, ...]:
    return tuple(
        t
        for t in re.findall(r"\w+(?:[-_.]\w+)*", unicodedata.normalize("NFKC", text).casefold())
        if t not in STOPWORDS
    )


@dataclass(frozen=True)
class Passage:
    document_id: str
    position: int
    char_start: int
    char_end: int
    text: str

    @property
    def passage_id(self) -> str:
        return f"{self.document_id}#{self.position}"

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()


def segment(corpus: Corpus) -> tuple[Passage, ...]:
    passages = []
    for doc in corpus:
        offset = 0
        position = 0
        for chunk in re.split(r"\r?\n[ \t]*\r?\n", doc.text):
            start = doc.text.find(chunk, offset)
            offset = start + len(chunk)
            text = chunk.strip()
            if text:
                position += 1
                left = start + len(chunk) - len(chunk.lstrip())
                passages.append(Passage(doc.id, position, left, left + len(text), text))
    return tuple(passages)


def rank(passages: tuple[Passage, ...], question: str) -> tuple[tuple[Passage, float], ...]:
    query = set(tokenize(question))
    terms = [Counter(tokenize(p.text)) for p in passages]
    lengths = [sum(t.values()) for t in terms]
    average = sum(lengths) / len(terms) if terms else 0
    if not query or average == 0:
        return ()
    frequencies = Counter(t for counts in terms for t in counts)
    scored = []
    for i, (passage, counts, length) in enumerate(zip(passages, terms, lengths, strict=True)):
        score = 0.0
        for term in sorted(query):
            frequency = counts[term]
            if frequency:
                idf = math.log(
                    1 + (len(passages) - frequencies[term] + 0.5) / (frequencies[term] + 0.5)
                )
                score += (
                    idf * frequency * 2.5 / (frequency + 1.5 * (0.25 + 0.75 * length / average))
                )
        if not math.isfinite(score):
            raise ValueError("non-finite BM25 score")
        if score > 0:
            scored.append((passage, round(score, 9), i))
    scored.sort(key=lambda value: (-value[1], value[2]))
    return tuple((p, score) for p, score, _ in scored)
