from dataclasses import replace

from contextra.dataset import Evidence, load_builtin_dataset
from contextra.jsonio import canonical
from contextra.runner import run_experiment
from contextra.strategies import LexicalRAG
from tests.helpers import RecordingProvider, config, rows


def test_annotations_never_enter_execution() -> None:
    settings = config()
    original = load_builtin_dataset()
    # Gold quotes/ids must reference legitimate corpus content. They cannot be made
    # annotation-only strings without invalidating the dataset; compare valid alternative
    # evidence spans and independently marked answer variants instead.
    annotations = tuple(
        replace(
            a,
            expected_answers=(f"EVALUATOR_ONLY_{i}",),
            evidence=(Evidence(original.corpus[0].id, "Harbor repair interval is 7 days."),),
        )
        if a.answerable
        else a
        for i, a in enumerate(original.annotations)
    )
    changed = replace(original, annotations=annotations)
    first, second = RecordingProvider(settings), RecordingProvider(settings)
    baseline = run_experiment(settings, dataset=original, provider=first)
    modified = run_experiment(settings, dataset=changed, provider=second)
    assert first.calls == second.calls
    assert original.fingerprint != changed.fingerprint
    for before, after in zip(rows(baseline), rows(modified), strict=True):
        assert before["trace"] == after["trace"]
        assert before["delivered_context"] == after["delivered_context"]
        assert before["answer"] == after["answer"]
        assert "EVALUATOR_ONLY_" not in canonical(before)
        assert not {"expected_answers", "answerable", "evidence"} & before.keys()
    assert "EVALUATOR_ONLY_" not in repr(first.calls) + canonical(settings.effective_config())
    rag = LexicalRAG()
    rag.prepare(original.corpus)
    assert not hasattr(rag, "annotations")
    assert "EVALUATOR_ONLY_" not in repr(rag.passages)
    assert (
        rag.build_context(original.questions[0]).trace
        == rag.build_context(changed.questions[0]).trace
    )
