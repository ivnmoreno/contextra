import pytest

from contextra.dataset import Evidence, QuestionAnnotation
from contextra.evaluation import evaluate
from contextra.jsonio import as_object


@pytest.mark.parametrize(
    "answer,answerable,outcome",
    [
        ("48 volts", True, "correct"),
        ("148 volts", True, "incorrect"),
        (" insufficient_information\n", True, "unjustified_abstention"),
        ("INSUFFICIENT_INFORMATION", False, "justified_abstention"),
        ("insufficient information", False, "incorrect"),
        ("INSUFFICIENT_INFORMATION but 48 volts", True, "correct"),
        ('"INSUFFICIENT_INFORMATION"', False, "incorrect"),
    ],
)
def test_outcomes(answer: str, answerable: bool, outcome: str) -> None:
    annotation = QuestionAnnotation(
        "q",
        answerable,
        ("48 volts",) if answerable else (),
        (Evidence("d", "48 volts"),) if answerable else (),
    )
    result = evaluate("completed", answer, annotation, (("d", "48 volts"),), True)
    assert result["outcome"] == outcome
    if answerable:
        assert as_object(result["evidence"])["coverage"] == 1.0


def test_evidence_granularity_and_failed_applicability() -> None:
    annotation = QuestionAnnotation("q", True, ("48 volts",), (Evidence("d", "48 volts"),))
    result = evaluate("failed", None, annotation, (("d", "unrelated"),), True)
    assert result["outcome"] == "not_evaluated"
    assert "answer_score" not in result
    assert as_object(result["evidence"])["coverage"] == 0
    interrupted = evaluate("interrupted", None, annotation, (("d", "48 volts"),), True)
    assert as_object(interrupted["evidence"])["origin"] == "not_applicable"


def test_span_boundaries_wrong_document_and_containment_limits() -> None:
    annotation = QuestionAnnotation("q", True, ("48 volts",), (Evidence("d", "48 volts"),))
    for delivered in ((("other", "48 volts"),), (("d", "48"), ("d", "volts"))):
        result = evaluate("completed", "Not 48 volts, actually 60", annotation, delivered, True)
        assert result["outcome"] == "correct"  # Documented negation/extra-text limitation.
        assert as_object(result["evidence"])["coverage"] == 0
    incompatible = evaluate("incompatible", None, annotation, (("d", "48 volts"),), False)
    assert "answer_score" not in incompatible
    assert as_object(incompatible["evidence"])["origin"] == "not_applicable"
