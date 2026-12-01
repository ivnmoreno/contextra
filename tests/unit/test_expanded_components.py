from importlib import import_module

import pytest


@pytest.mark.parametrize(
    ("answer", "expected", "outcome"),
    [
        ("BLUE LOCKER, ＲＴ-７; blue locker", 1, "strict_component_match"),
        ("blue locker but RT-70", 0.5, "incomplete_component_match"),
        ("storage cabinet RT-7", 1, "strict_component_match"),
        ("blue lockers RT-70", 0, "no_component_match"),
        ("It is not the blue locker and never RT-7", 1, "strict_component_match"),
        ("RT-7 stores blue locker", 1, "strict_component_match"),
        ("blue locker RT-7. Neither blue locker nor RT-7.", 1, "strict_component_match"),
        ("Unrelated vocabulary: blue locker; RT-7", 1, "strict_component_match"),
        (" RT–7 ", 0, "no_component_match"),
        ('"INSUFFICIENT_INFORMATION"', 0, "no_component_match"),
        ("  Insufficient_Information  ", None, "unjustified_abstention"),
    ],
)
def test_component_controls(answer: str, expected: float | None, outcome: str) -> None:
    m = import_module("contextra.expanded_metrics")
    p = import_module("contextra.reference_profile")
    components = (
        p.RequiredComponent("location", ("blue locker", "storage cabinet")),
        p.RequiredComponent("code", ("RT-7",)),
    )
    measure, observed = m.component_measure("completed", answer, True, components)
    assert observed == outcome
    assert measure.get("coverage") == expected


@pytest.mark.parametrize(
    ("status", "answer", "outcome", "state"),
    [
        ("completed", "INSUFFICIENT_INFORMATION", "justified_abstention", "not_applicable"),
        ("completed", "text", "non_abstention_on_unanswerable", "not_applicable"),
        ("failed", "retained text", "not_evaluated", "not_evaluated"),
        ("interrupted", "INSUFFICIENT_INFORMATION", "not_evaluated", "not_evaluated"),
    ],
)
def test_nonnumeric_answer(status: str, answer: str, outcome: str, state: str) -> None:
    measure, observed = import_module("contextra.expanded_metrics").component_measure(
        status, answer, False, ()
    )
    assert observed == outcome and measure["state"] == state
    assert set(measure) == {"state", "reason"}
