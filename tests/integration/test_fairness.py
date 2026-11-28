from dataclasses import replace

from contextra.accounting import prompt_estimate
from contextra.dataset import load_builtin_dataset
from contextra.jsonio import as_object
from contextra.runner import run_experiment
from tests.helpers import RecordingProvider, config, rows


def test_equivalent_settings_and_complete_corpus() -> None:
    settings = config()
    data = load_builtin_dataset()
    provider = RecordingProvider(settings)
    result = run_experiment(settings, provider=provider)
    for i in range(0, len(provider.calls), 2):
        full, rag = provider.calls[i : i + 2]
        assert (full.system, full.model, full.temperature, full.max_output_tokens, full.seed) == (
            rag.system,
            rag.model,
            rag.temperature,
            rag.max_output_tokens,
            rag.seed,
        )
        cursor = -1
        for document in data.corpus:
            text = f"[DOCUMENT id={document.id}]\n{document.text}\n[/DOCUMENT]"
            position = full.user.index(text)
            assert position > cursor
            cursor = position
    for row in rows(result)[::2]:
        assert "ranked" not in as_object(row["trace"])
        assert as_object(as_object(row["timings"])["retrieval_ms"])["origin"] == "not_applicable"


def test_budget_boundary_and_no_truncation() -> None:
    settings = config(
        {"strategies": {"enabled": ["full_context"]}, "generation": {"max_output_tokens": 1}}
    )
    original = load_builtin_dataset()
    one = replace(
        original, questions=(original.questions[0],), annotations=(original.annotations[0],)
    )
    probe = RecordingProvider(settings)
    run_experiment(settings, dataset=one, provider=probe)
    needed = prompt_estimate(probe.calls[0].system, probe.calls[0].user) + 1
    exact = config(
        {
            "strategies": {"enabled": ["full_context"]},
            "generation": {"max_output_tokens": 1},
            "budget": {"context_window_tokens": needed},
        }
    )
    assert rows(run_experiment(exact, dataset=one))[0]["status"] == "completed"
    too_small = config(
        {
            "strategies": {"enabled": ["full_context"]},
            "generation": {"max_output_tokens": 1},
            "budget": {"context_window_tokens": needed - 1},
        }
    )
    provider = RecordingProvider(too_small)
    outcome = rows(run_experiment(too_small, dataset=one, provider=provider))[0]
    assert outcome["status"] == "incompatible"
    assert not provider.calls
    assert (
        outcome["delivered_context"]
        == rows(run_experiment(exact, dataset=one))[0]["delivered_context"]
    )


def test_empty_retrieval_is_still_submitted() -> None:
    data = load_builtin_dataset()
    q = replace(data.questions[0], text="XYZZYUNMATCHABLE")
    one = replace(data, questions=(q,), annotations=(data.annotations[0],))
    settings = config({"strategies": {"enabled": ["lexical_rag"]}})
    provider = RecordingProvider(settings)
    outcome = rows(run_experiment(settings, dataset=one, provider=provider))[0]
    assert as_object(outcome["trace"])["selected"] == []
    assert outcome["request_attempted"] is True
    assert len(provider.calls) == 1
