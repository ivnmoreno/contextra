from dataclasses import replace

from contextra import load_builtin_dataset, run_experiment
from contextra.jsonio import as_array, as_object
from contextra.passages import segment
from contextra.strategies import DenseRAG, FullContext, LexicalRAG
from tests.helpers import RecordingEmbedding, RecordingProvider, dense_config, rows


def test_exact_input_batches_and_common_generation_settings() -> None:
    settings = dense_config()
    dataset = load_builtin_dataset()
    first = dataset.corpus[0]
    # Two passages sharing text remain distinct items.
    dataset = replace(
        dataset, corpus=(replace(first, text=f"{first.text}\n\n{first.text}"), *dataset.corpus[1:])
    )
    embed = RecordingEmbedding(settings)
    generate = RecordingProvider(settings)
    strategies = (FullContext(), LexicalRAG(), DenseRAG(embed))
    expected = ["search_document: " + p.text for p in segment(dataset.corpus)]
    for _ in range(2):
        embed.calls.clear()
        generate.calls.clear()
        result = run_experiment(settings, dataset=dataset, provider=generate, strategies=strategies)
        docs = [
            text
            for req in embed.calls
            for text in req.inputs
            if text.startswith("search_document: ")
        ]
        queries = [
            text for req in embed.calls for text in req.inputs if text.startswith("search_query: ")
        ]
        assert docs == expected
        assert len(docs) > len(set(docs))
        assert queries == [f"search_query: {q.text}" for q in dataset.questions]
        assert all(len(req.inputs) <= 2 for req in embed.calls)
        first_generation = generate.calls[0]
        assert all(
            (r.system, r.model, r.seed, r.temperature, r.max_output_tokens)
            == (
                first_generation.system,
                first_generation.model,
                first_generation.seed,
                first_generation.temperature,
                first_generation.max_output_tokens,
            )
            for r in generate.calls
        )
        for row in rows(result):
            trace = as_object(row["trace"])
            if row["strategy_id"] == "dense_rag":
                ranking = as_array(trace["ranked"])
                assert len(ranking) == len(expected)
                assert [as_object(v)["rank"] for v in ranking] == list(range(1, len(expected) + 1))
                assert trace["selected"] == [as_object(r)["passage_id"] for r in ranking[:3]]
            if row["strategy_id"] == "full_context":
                assert "ranked" not in trace


def test_dense_budget_does_not_shorten_passages() -> None:
    settings = dense_config({"budget": {"context_window_tokens": 270}})
    result = run_experiment(settings)
    for row in rows(result):
        if row["strategy_id"] == "dense_rag":
            assert row["status"] == "incompatible"
            assert row["request_attempted"] is False
            assert len(as_array(as_object(row["trace"])["selected"])) == 3
