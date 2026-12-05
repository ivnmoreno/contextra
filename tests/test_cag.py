from dataclasses import replace
from pathlib import Path

import pytest

from contextra.accounting import cost
from contextra.cache import TTL_NS, CacheUsage, PrefixSimulator
from contextra.config import ConfigError, ExperimentConfig
from contextra.economics import derive_economics, load_economics, write_economics
from contextra.generators import GeneratedWorkload, generate_scenario_dataset
from contextra.jsonio import Json, as_array, as_object, as_string
from contextra.pricing import PricingModel, _parse_pricing
from contextra.providers import GenerationRequest, OfflineProvider
from contextra.replay import evaluate_result
from contextra.reporting import compare_runs, project_run, verify_bundle, write_export_bundle
from contextra.results import (
    _validate_result,
    add_cache_aggregates,
    deterministic_fingerprint,
    load_result,
)
from contextra.runner import run_experiment


def test_prefix_boundary() -> None:
    base = GenerationRequest(
        "fixture", "system", "stable\n\nQuestion: next", "next", 0, 20, None, 1
    )
    assert replace(base, user_prefix="stable", cache_policy="explicit_prefix").question_suffix == (
        "\n\nQuestion: next"
    )
    with pytest.raises(ValueError, match="prefix boundary"):
        replace(base, cache_policy="explicit_prefix")
    with pytest.raises(ValueError, match="prefix boundary"):
        replace(base, user_prefix="stale")


def test_exact_expiry_refresh_and_prefix_replacement() -> None:
    cache = PrefixSimulator()
    assert cache.observe(0, "a", 100, 110, 4) == CacheUsage(10, 100, 0, 4)
    assert cache.observe(TTL_NS - 1, None, 0, 110, 4) == CacheUsage(110, 0, 0, 4)
    assert cache.observe(TTL_NS - 1, "a", 100, 111, 4) == CacheUsage(11, 0, 100, 4)
    assert cache.observe(2 * TTL_NS - 1, "a", 100, 112, 5) == CacheUsage(12, 100, 0, 5)
    assert cache.observe(2 * TTL_NS, "b", 100, 110, 4) == CacheUsage(10, 100, 0, 4)
    assert cache.observe(2 * TTL_NS, "b", 2, 10, 4) == CacheUsage(10, 0, 0, 4)
    assert cache.observe(2 * TTL_NS, "b", 100, None, 4) == CacheUsage(output=4)


def test_paired_offline_run_and_provider_reuse() -> None:
    config = ExperimentConfig.from_dict(
        {"dataset": {"builtin": "reference-v1"}, "strategies": {"enabled": ["full_context", "cag"]}}
    )
    provider = OfflineProvider(config.provider_identity)
    for _ in range(2):
        result = run_experiment(config, provider=provider, clock=lambda: 0).to_dict()
        assert result["schema"] == "contextra.result/4"
        rows = [as_object(row) for row in as_array(result["observations"])]
        native = rows[1::2]
        prefix_ids = {as_object(row["cache"])["prefix_sha256"] for row in native}
        assert len(prefix_ids) == 1 and None not in prefix_ids
        assert [as_object(row["cache"])["attempt"] for row in native] == list(
            range(1, len(native) + 1)
        )
        for ordinary, cached in zip(rows[::2], native, strict=True):
            for key in ("answer", "delivered_context", "tokens", "budget_check"):
                assert ordinary[key] == cached[key]
            assert (
                as_object(cached["timings"])["retrieval_ms"]
                == as_object(ordinary["timings"])["retrieval_ms"]
            )


def test_cag_rejects_compatible_transport() -> None:
    with pytest.raises(ConfigError, match="cag requires"):
        ExperimentConfig.from_dict(
            {
                "dataset": {"builtin": "reference-v1"},
                "strategies": {"enabled": ["cag"]},
                "provider": {
                    "kind": "openai_compatible",
                    "openai_compatible": {"base_url": "https://example.test", "model": "fixture"},
                },
            }
        )


@pytest.fixture
def workload() -> GeneratedWorkload:
    return generate_scenario_dataset("ref-014-repeated-query-caching", seed=140)


def paired_config(**overrides: Json) -> ExperimentConfig:
    config: dict[str, Json] = {
        "dataset": {"path": "."},
        "strategies": {"enabled": ["full_context", "cag", "lexical_rag", "hybrid"]},
    }
    return ExperimentConfig.from_dict(config | overrides)


def cache_rows(data: dict[str, Json], strategy: str = "cag") -> list[dict[str, Json]]:
    return [
        row
        for value in as_array(data["observations"])
        if (row := as_object(value))["strategy_id"] == strategy
    ]


def test_repeated_workload_replay_bundle_and_exact_missingness(
    tmp_path: Path, workload: GeneratedWorkload
) -> None:
    dataset = workload.dataset
    assert len({q.text for q in dataset.questions}) == 4
    assert [a.answerable for a in dataset.annotations] == [True, True, True, False]
    result = run_experiment(paired_config(), dataset=dataset, clock=lambda: 0, output_dir=tmp_path)
    snapshot = result.to_dict()
    data_path = tmp_path / as_string(result.run["run_id"]) / "result.json"
    assert load_result(data_path).snapshot == result.snapshot
    rows = cache_rows(snapshot)
    cache = [as_object(row["cache"]) for row in rows]
    assert [item["activity"] for item in cache] == ["write", "read", "read", "read"]
    assert [
        as_object(row["cache"])["activity"] for row in cache_rows(snapshot, "full_context")
    ] == ["no_activity"] * 4
    assert all(
        as_object(item["tokens"])["prompt"] == as_object(obs["tokens"])["prompt"]
        for item, obs in zip(rows, cache_rows(snapshot, "full_context"), strict=True)
    )
    evaluation = evaluate_result(
        data_path, dataset=dataset, profile=workload.reference_profile, evaluator="eval-v2"
    )
    econ = derive_economics(
        data_path,
        dataset=dataset,
        pricing=pricing(),
        evaluator="eval-v2",
        profile=workload.reference_profile,
        evaluation=evaluation,
    )
    economy = econ.to_dict()
    assert economy["schema"] == "contextra.economics/2"
    assert len(as_array(economy["ledger"])) == 4 * (3 + 7 * 4)
    econ_path = write_economics(econ, tmp_path / "economics")
    assert (
        load_economics(
            econ_path,
            source=data_path,
            dataset=dataset,
            pricing=pricing(),
            evaluator="eval-v2",
            profile=workload.reference_profile,
            evaluation=evaluation,
        ).to_dict()
        == economy
    )
    projection = project_run(
        data_path,
        dataset=dataset,
        evaluator="eval-v2",
        profile=workload.reference_profile,
        evaluation=evaluation,
        pricing=pricing(),
    )
    comp = compare_runs([projection, projection], strategy_pairs=[("full_context", "cag")])
    assert comp.classification == "controlled"
    for artifact, path in ((projection, "projection"), (comp, "comparison")):
        dest = write_export_bundle(artifact, tmp_path / path)
        assert verify_bundle(dest).artifact_schema == artifact.schema
        for ext in ("json", "csv", "md", "html"):
            content = (dest / f"report.{ext}").read_text()
            assert "simulated_prefix" in content.replace("\\_", "_")
            assert dataset.questions[0].text not in content


def pricing(*, cache_rates: bool = True) -> PricingModel:
    rates: dict[str, Json] = {
        category: {"unit": "per_million_tokens", "state": "known", "rate": rate}
        for category, rate in (
            ("generation_input", "2"),
            ("generation_output", "10"),
            ("generation_cache_write", "2.5"),
            ("generation_cache_read", "0.2"),
        )
        if cache_rates or "_cache_" not in category
    }
    return _parse_pricing(
        {
            "schema": "contextra.pricing/2",
            "pricing_id": "illustrative-cache-rates",
            "version": "1",
            "effective_date": "2026-12-05",
            "currency": "USD",
            "basis_kind": "uniform_hypothetical",
            "basis_description": "Invented unit rates for verification",
            "excluded_categories": ["declared_infrastructure", "fixed_preparation"],
            "excluded_triggers": [],
            "token_rates": rates,
            "fixed_charges": [],
        }
    )


@pytest.mark.parametrize("field", ["attempt", "prefix_sha256", "usage", "activity", "counter"])
def test_cache_tampering_is_rejected_even_with_recomputed_fingerprint(
    field: str, workload: GeneratedWorkload
) -> None:
    data = run_experiment(paired_config(), dataset=workload.dataset, clock=lambda: 0).to_dict()
    rows = cache_rows(data)
    cache = as_object(rows[1]["cache"])
    if field == "counter":
        as_object(cache["usage"])["read"] = True
    elif field == "usage":
        usage = as_object(cache["usage"])
        usage["write"], usage["read"] = usage["read"], usage["write"]
        cache["activity"] = "write"
        add_cache_aggregates(
            as_object(data["aggregates"]), list(map(as_object, as_array(data["observations"])))
        )
        as_object(rows[1]["cost"]).update(
            cost(
                as_object(rows[1]["tokens"]),
                None,
                True,
                True,
                cache_usage=CacheUsage.from_dict(usage),
                cache_source="simulated_prefix",
            )
        )
    else:
        replacements: dict[str, Json] = {
            "attempt": 7,
            "prefix_sha256": "f" * 64,
            "activity": "write",
        }
        cache[field] = replacements[field]
    data["deterministic_content_sha256"] = deterministic_fingerprint(data)
    with pytest.raises(ValueError, match="cache|cost"):
        _validate_result(data)


def test_first_attempt_uses_dispatch_order_and_stable_prefix(workload: GeneratedWorkload) -> None:
    original = workload.dataset
    first = replace(original.questions[0], text="space " * 8000)
    changed_questions = replace(original, questions=(first, *original.questions[1:]))
    paired = paired_config()
    base = cache_rows(run_experiment(paired, dataset=original, clock=lambda: 0).to_dict())
    data = run_experiment(paired, dataset=changed_questions, clock=lambda: 0).to_dict()
    _validate_result(data)
    rows = cache_rows(data)
    assert rows[0]["status"] == "incompatible"
    assert rows[0]["request_attempted"] is False
    assert as_object(rows[0]["cache"])["attempt"] is None
    assert as_object(rows[1]["cache"])["attempt"] == 1
    assert as_object(rows[1]["cache"])["activity"] == "write"
    baseline_prefix = as_object(base[0]["cache"])["prefix_sha256"]
    assert {as_object(row["cache"])["prefix_sha256"] for row in rows} == {baseline_prefix}
    for config, dataset in (
        (paired_config(prompt={"instructions": "Different policy."}), original),
        (paired, replace(original, corpus=tuple(reversed(original.corpus)))),
        (paired, generate_scenario_dataset("ref-014-repeated-query-caching", seed=141).dataset),
    ):
        changed = cache_rows(run_experiment(config, dataset=dataset, clock=lambda: 0).to_dict())
        assert as_object(changed[0]["cache"])["prefix_sha256"] != baseline_prefix
