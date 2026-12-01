"""Deterministic variant-containment, exact abstention and delivered-span coverage."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from .accounting import missing
from .dataset import QuestionAnnotation, normalize
from .jsonio import Json, as_object
from .passages import Passage

if TYPE_CHECKING:
    from .strategies import Segment


def is_abstention(answer: str) -> bool:
    return answer.strip().casefold() == "insufficient_information"


def answer_evaluation(
    answer: str, answerable: bool, expected_answers: tuple[str, ...]
) -> dict[str, Json]:
    """Apply the existing eval-v1 answer and abstention rules."""
    abstained = is_abstention(answer)
    normalized = f" {normalize(answer)} "
    matched = any(f" {normalize(variant)} " in normalized for variant in expected_answers)
    outcome = (
        ("unjustified_abstention" if answerable else "justified_abstention")
        if abstained
        else ("correct" if answerable and matched else "incorrect")
    )
    return {
        "outcome": outcome,
        "abstained": abstained,
        "answer_score": (
            {"value": int(matched), "origin": "calculated", "rule": "variant-containment"}
            if answerable and not abstained
            else missing("not_applicable", "abstention or unanswerable question")
        ),
    }


def evaluate(
    status: str,
    answer: str | None,
    annotation: QuestionAnnotation,
    delivered: tuple[tuple[str, str], ...],
    request_attempted: bool,
    *,
    delivered_segments: tuple[Segment, ...] = (),
    passages: Mapping[str, Passage] | None = None,
) -> dict[str, Json]:
    result: dict[str, Json] = {
        "outcome": "not_evaluated",
        "reason": f"execution {status}",
        "reference": {
            "answerable": annotation.answerable,
            "expected_answers": list(annotation.expected_answers),
            "gold_quotes": [
                {"document_id": e.document_id, "quote": e.quote} for e in annotation.evidence
            ],
        },
    }
    if status == "completed" and answer is not None:
        result.update(answer_evaluation(answer, annotation.answerable, annotation.expected_answers))
        result.pop("reason")
    if status in {"completed", "failed"} and request_attempted and annotation.evidence:
        count = sum(
            any(
                doc == e.document_id and " ".join(e.quote.split()) in " ".join(text.split())
                for doc, text in delivered
            )
            for e in annotation.evidence
        )
        result["evidence"] = {
            "origin": "calculated",
            "granularity": "span",
            "gold_count": len(annotation.evidence),
            "delivered_count": count,
            "coverage": count / len(annotation.evidence),
        }
    else:
        result["evidence"] = {
            "origin": "not_applicable",
            "reason": "no applicable request with gold evidence",
        }
    if annotation.category is not None:
        reference = as_object(result["reference"])
        reference["category"] = annotation.category
        reference["gold_quotes"] = [e.to_dict() for e in annotation.evidence]
        result.update(
            _passage_coverage(
                annotation,
                delivered_segments,
                passages,
                status,
                request_attempted,
            )
        )
    return result


def _passage_coverage(
    annotation: QuestionAnnotation,
    delivered: tuple[Segment, ...],
    passages: Mapping[str, Passage] | None,
    status: str,
    attempted: bool,
) -> dict[str, Json]:
    measures = ("document_coverage", "passage_coverage")
    if status not in {"completed", "failed"} or not attempted or not annotation.evidence:
        return {
            name: missing("not_applicable", "no applicable request with gold evidence")
            for name in measures
        }
    if passages is None:
        return {
            name: missing("unavailable", "delivered passage references not supplied")
            for name in measures
        }
    gold_docs = {entry.document_id for entry in annotation.evidence}
    gold_passages = {entry.passage_id for entry in annotation.evidence}
    covered = [
        passage
        for passage in passages.values()
        if passage.document_id in gold_docs
        and any(
            seg.document_id == passage.document_id
            and seg.char_start <= passage.char_start <= passage.char_end <= seg.char_end
            for seg in delivered
        )
    ]
    counts = (
        (len(gold_docs), len({p.document_id for p in covered})),
        (len(gold_passages), len({p.passage_id for p in covered} & gold_passages)),
    )
    return {
        key: {
            "origin": "calculated",
            "gold_count": gold,
            "delivered_count": delivered_count,
            "value": delivered_count / gold,
        }
        for key, (gold, delivered_count) in zip(measures, counts, strict=True)
    }
