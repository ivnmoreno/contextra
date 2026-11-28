"""Deterministic variant-containment, exact abstention and delivered-span coverage."""

from .dataset import QuestionAnnotation, normalize
from .jsonio import Json


def evaluate(
    status: str,
    answer: str | None,
    annotation: QuestionAnnotation,
    delivered: tuple[tuple[str, str], ...],
    request_attempted: bool,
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
        abstained = answer.strip().casefold() == "insufficient_information"
        matched = any(
            f" {normalize(v)} " in f" {normalize(answer)} " for v in annotation.expected_answers
        )
        outcome = (
            ("unjustified_abstention" if annotation.answerable else "justified_abstention")
            if abstained
            else ("correct" if annotation.answerable and matched else "incorrect")
        )
        result.update({"outcome": outcome, "abstained": abstained})
        result.pop("reason")
        result["answer_score"] = (
            {"value": int(matched), "origin": "calculated", "rule": "variant-containment"}
            if annotation.answerable and not abstained
            else {"origin": "not_applicable", "reason": "abstention or unanswerable question"}
        )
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
    return result
