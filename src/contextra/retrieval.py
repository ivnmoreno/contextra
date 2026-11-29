"""Deterministic paragraph-v1 / lexical-v1 BM25, independent of annotations."""

import math
import re
import unicodedata
from collections import Counter

from .passages import Passage as Passage
from .passages import segment as segment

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


def normalize_vector(vector: tuple[float, ...]) -> tuple[float, ...]:
    """Scale by the largest magnitude before taking the binary64 norm."""
    scale = max(map(abs, vector))
    scaled = tuple(value / scale for value in vector)
    norm = math.sqrt(math.fsum(value * value for value in scaled))
    return tuple(value / norm for value in scaled)


def rank_dense(
    passages: tuple[Passage, ...],
    normalized_vectors: tuple[tuple[float, ...], ...],
    query: tuple[float, ...],
) -> tuple[tuple[Passage, float], ...]:
    normalized_query = normalize_vector(query)
    ranked = []
    for passage, vector in zip(passages, normalized_vectors, strict=True):
        score = math.fsum(a * b for a, b in zip(vector, normalized_query, strict=True))
        ranked.append((passage, max(-1.0, min(1.0, score)) if score else 0.0))
    # Python's stable sort retains corpus order for equal binary64 scores.
    ranked.sort(key=lambda pair: -pair[1])
    return tuple(ranked)
