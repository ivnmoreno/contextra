from dataclasses import replace

import pytest

from contextra import load_builtin_dataset, run_experiment
from contextra.jsonio import as_array, as_object
from tests.helpers import RecordingProvider, hybrid_config, rows


@pytest.mark.parametrize("builtin", ["reference-v1", "semantic-v1"])
def test_eval_annotations_do_not_affect_hybrid_inputs(builtin: str) -> None:
    settings = hybrid_config(
        {
            "dataset": {"builtin": builtin},
            "hybrid": {"full_context_max_tokens": 2048},
            "strategies": {"enabled": ["full_context", "hybrid"]},
        }
    )
    dataset = load_builtin_dataset(builtin)
    altered = replace(
        dataset,
        annotations=tuple(
            replace(a, expected_answers=("UNIQUE_EVALUATOR_VARIANT",)) if a.answerable else a
            for a in dataset.annotations
        ),
    )
    p1, p2 = RecordingProvider(settings), RecordingProvider(settings)
    a = run_experiment(settings, dataset=dataset, provider=p1)
    b = run_experiment(settings, dataset=altered, provider=p2)
    assert p1.calls == p2.calls
    for left, right in zip(rows(a), rows(b), strict=True):
        assert left.get("routing") == right.get("routing")
        assert left["trace"] == right["trace"]
        assert left["delivered_context"] == right["delivered_context"]
    evidence = [as_object(e) for e in as_array(a.to_dict()["evaluation"])]
    for full, hybrid in zip(evidence[::2], evidence[1::2], strict=True):
        assert {k: v for k, v in full.items() if k != "strategy_id"} == {
            k: v for k, v in hybrid.items() if k != "strategy_id"
        }
