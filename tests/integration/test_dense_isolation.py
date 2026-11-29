from dataclasses import replace

import pytest

from contextra import load_builtin_dataset, run_experiment
from contextra.jsonio import Json, canonical
from tests.helpers import RecordingEmbedding, RecordingProvider, dense_config, rows


@pytest.mark.parametrize("retain_text", [False, True])
def test_annotations_do_not_change_dense_requests_or_trace(retain_text: bool) -> None:
    settings = dense_config({"output": {"retain_delivered_context": retain_text}})
    dataset = load_builtin_dataset("semantic-v1")
    mark = "PRIVATE_EVALUATOR_VARIANT"
    annotations = tuple(
        replace(a, category=mark, expected_answers=(mark,) if a.answerable else ())
        for a in dataset.annotations
    )
    left, right = RecordingEmbedding(settings), RecordingEmbedding(settings)
    g1, g2 = RecordingProvider(settings), RecordingProvider(settings)
    before = run_experiment(settings, dataset=dataset, provider=g1, embedding_provider=left)
    after = run_experiment(
        settings,
        dataset=replace(dataset, annotations=annotations),
        provider=g2,
        embedding_provider=right,
    )
    assert left.calls == right.calls
    assert g1.calls == g2.calls
    assert all(mark not in item for call in right.calls for item in call.inputs)
    assert mark not in repr(g2.calls) + canonical(settings.effective_config())
    for old, new in zip(rows(before), rows(after), strict=True):
        assert old["trace"] == new["trace"]
        assert old["delivered_context"] == new["delivered_context"]
        assert mark not in canonical(new)
    assert mark in canonical(after.to_dict()["evaluation"])


def test_injected_dense_configuration_is_validated_before_use() -> None:
    options: dict[str, Json] = {"kind": "offline"}
    settings = dense_config({"embedding": options})
    provider = RecordingEmbedding(settings)
    from contextra.providers import AuthorizationError

    with pytest.raises(AuthorizationError):
        run_experiment(settings, embedding_provider=provider)
    assert not provider.calls
