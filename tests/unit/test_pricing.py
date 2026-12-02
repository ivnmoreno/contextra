import json
from pathlib import Path
from typing import Any, cast

import pytest

from contextra.jsonio import MAX_PRICING_BYTES, EconomicsError, Json, as_array, as_object, canonical
from contextra.pricing import (
    FixedChargeSpec,
    PricingBindings,
    PricingModel,
    TokenRateSpec,
    load_pricing,
    validate_pricing,
)
from tests.helpers_economics import normalize_oracle_money

ROOT = Path(__file__).parents[2]


def _write_pricing(tmp_path: Path, name: str, payload: object) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _valid_uniform() -> dict[str, Any]:
    return {
        "schema": "contextra.pricing/1",
        "pricing_id": "common-usd-baseline",
        "version": "1.0.0",
        "currency": "USD",
        "basis_kind": "uniform_hypothetical",
        "basis_description": "Illustrative synthetic baseline pricing; not provider billing.",
        "excluded_categories": [],
        "excluded_triggers": ["query_started", "configured_strategy_workload"],
        "token_rates": {
            "corpus_embeddings": {"unit": "per_million_tokens", "state": "known", "rate": "0.10"},
            "query_embeddings": {"unit": "per_million_tokens", "state": "known", "rate": "0.10"},
            "generation_input": {"unit": "per_million_tokens", "state": "known", "rate": "2"},
            "generation_output": {"unit": "per_million_tokens", "state": "known", "rate": "6"},
        },
        "fixed_charges": [
            {
                "charge_id": "setup_prep",
                "category": "fixed_preparation",
                "trigger": "preparation_started",
                "unit": "per_preparation",
                "state": "known",
                "amount": "0.50",
            },
            {
                "charge_id": "gen_infra",
                "category": "declared_infrastructure",
                "trigger": "generation_attempted",
                "unit": "per_generation_attempt",
                "state": "known",
                "amount": "0.10",
            },
        ],
    }


def test_load_demo_pricing_and_immutability(tmp_path: Path) -> None:
    model = load_pricing(ROOT / "examples/economics-demo/pricing.json")
    assert model.schema == "contextra.pricing/1"
    assert model.currency == "USD"
    assert model.basis_kind == "uniform_hypothetical"
    assert model.bindings is None
    assert model.excluded_categories == (
        "corpus_embeddings",
        "declared_infrastructure",
        "fixed_preparation",
        "query_embeddings",
    )
    assert model.excluded_triggers == ()
    assert isinstance(model.token_rates["generation_input"], TokenRateSpec)
    assert model.token_rates["generation_input"].rate_scaled_18 == 2 * 10**18
    assert model.token_rates["generation_input"].reason is None
    assert "rate_scaled_18" not in as_object(
        as_object(model.to_dict()["token_rates"])["generation_input"]
    )

    with pytest.raises(TypeError):
        PricingModel()
    with pytest.raises(TypeError):
        cast(Any, model.token_rates)["generation_input"] = model.token_rates["generation_output"]

    validate_pricing(model)
    for bad_obj in ({}, object(), object.__new__(PricingModel)):
        with pytest.raises(EconomicsError):
            validate_pricing(cast(PricingModel, bad_obj))

    detached = model.to_dict()
    detached["pricing_id"] = "mutated"
    assert model.pricing_id == "economics-demo-usd"
    assert model.to_dict()["pricing_id"] == "economics-demo-usd"


def test_provider_model_bound_and_unavailable_entries(tmp_path: Path) -> None:
    payload: dict[str, Any] = {
        "schema": "contextra.pricing/1",
        "pricing_id": "bound-with-unavailable",
        "version": "1.0.0",
        "currency": "USD",
        "basis_kind": "provider_model_bound",
        "basis_description": "Model-bound test schedule.",
        "bindings": {
            "generation": {"provider_kind": "offline", "model": "extractive-v1"},
            "embedding": {"provider_kind": "offline", "model": "hashed-v1"},
        },
        "excluded_categories": ["corpus_embeddings", "query_embeddings", "declared_infrastructure"],
        "excluded_triggers": [],
        "token_rates": {
            "generation_input": {"unit": "per_million_tokens", "state": "known", "rate": "2.00"},
            "generation_output": {
                "unit": "per_million_tokens",
                "state": "unavailable",
                "reason": "vendor_rate_missing",
            },
        },
        "fixed_charges": [
            {
                "charge_id": "setup_unknown",
                "category": "fixed_preparation",
                "trigger": "preparation_started",
                "unit": "per_preparation",
                "state": "unavailable",
                "reason": "setup_fee_undetermined",
            }
        ],
    }
    model = load_pricing(_write_pricing(tmp_path, "bound.json", payload))
    assert isinstance(model.bindings, PricingBindings)
    assert model.bindings.generation is not None
    assert model.bindings.generation.provider_kind == "offline"
    assert model.bindings.generation.model == "extractive-v1"
    assert model.bindings.embedding is not None
    assert model.bindings.embedding.model == "hashed-v1"
    assert model.token_rates["generation_input"].rate_scaled_18 == 2 * 10**18
    assert model.token_rates["generation_output"].rate_scaled_18 is None
    assert model.token_rates["generation_output"].reason == "vendor_rate_missing"
    assert isinstance(model.fixed_charges[0], FixedChargeSpec)
    assert model.fixed_charges[0].amount_scaled_24 is None
    assert model.fixed_charges[0].reason == "setup_fee_undetermined"
    assert "amount_scaled_24" not in as_object(as_array(model.to_dict()["fixed_charges"])[0])


def test_omitted_categories_do_not_default_to_zero(tmp_path: Path) -> None:
    payload: dict[str, Any] = {
        "schema": "contextra.pricing/1",
        "pricing_id": "sparse-nonexcluded",
        "version": "1",
        "currency": "USD",
        "basis_kind": "uniform_hypothetical",
        "basis_description": "Omitted nonexcluded categories remain unavailable when applicable.",
        "excluded_categories": [],
        "excluded_triggers": [],
        "token_rates": {},
        "fixed_charges": [],
    }
    model = load_pricing(_write_pricing(tmp_path, "sparse.json", payload))
    assert model.token_rates == {}
    assert model.fixed_charges == ()


def test_money_normalization_equivalence_and_fingerprint_sensitivity(tmp_path: Path) -> None:
    base = _valid_uniform()
    variant = _valid_uniform()
    variant["excluded_triggers"] = ["configured_strategy_workload", "query_started"]
    variant["token_rates"]["generation_input"] = {
        "unit": "per_million_tokens",
        "state": "known",
        "rate": "2.00",
        "currency": "USD",
    }
    variant["token_rates"]["generation_output"]["rate"] = "6.000"
    variant["fixed_charges"] = [
        dict(base["fixed_charges"][1], currency="USD"),
        dict(base["fixed_charges"][0], amount="0.5000"),
    ]
    m1 = load_pricing(_write_pricing(tmp_path, "base.json", base))
    m2 = load_pricing(_write_pricing(tmp_path, "variant.json", variant))
    assert m1.fingerprint == m2.fingerprint
    assert m1.to_dict() == m2.to_dict()
    assert normalize_oracle_money("2.00") == "2"
    assert as_object(as_object(m1.to_dict()["token_rates"])["generation_input"])["rate"] == "2"

    # Zero variants & max 18+18 boundaries
    max_val = ("9" * 18) + "." + ("9" * 18)
    edge = _valid_uniform()
    edge["token_rates"]["generation_input"]["rate"] = "0.00"
    edge["token_rates"]["generation_output"]["rate"] = max_val
    edge["fixed_charges"][0]["amount"] = "0.0000"
    m_edge = load_pricing(_write_pricing(tmp_path, "edge.json", edge))
    assert as_object(as_object(m_edge.to_dict()["token_rates"])["generation_input"])["rate"] == "0"
    assert (
        as_object(as_object(m_edge.to_dict()["token_rates"])["generation_output"])["rate"]
        == max_val
    )
    assert m_edge.token_rates["generation_output"].rate_scaled_18 == 10**36 - 1

    # Fingerprint changes on ID, version, basis, description, exclusion, binding, or value edit
    for key, val in [
        ("pricing_id", "other-id"),
        ("version", "2.0.0"),
        ("currency", "EUR"),
        ("basis_description", "Updated basis."),
    ]:
        mut = _valid_uniform()
        mut[key] = val
        m_mut = load_pricing(_write_pricing(tmp_path, f"mut_{key}.json", mut))
        assert m_mut.fingerprint != m1.fingerprint


@pytest.mark.parametrize(
    "bad_money",
    [
        -1,
        2,
        2.0,
        True,
        False,
        None,
        "-1",
        "+1",
        " 1",
        "1 ",
        "01",
        "00",
        "00.5",
        ".5",
        "1.",
        "1e2",
        "1E-6",
        "NaN",
        "Infinity",
        "١",
        "1" * 19,
        "0." + ("0" * 18) + "1",
    ],
)
def test_invalid_supplied_money_rejected_ev016_m12(tmp_path: Path, bad_money: Any) -> None:
    payload = _valid_uniform()
    payload["token_rates"]["generation_input"]["rate"] = bad_money
    with pytest.raises(EconomicsError):
        load_pricing(_write_pricing(tmp_path, "bad_money.json", payload))

    payload2 = _valid_uniform()
    payload2["fixed_charges"][0]["amount"] = bad_money
    with pytest.raises(EconomicsError):
        load_pricing(_write_pricing(tmp_path, "bad_fixed.json", payload2))


def test_mixed_currency_ev015_and_structural_rejections(tmp_path: Path) -> None:
    # EV-015: mixed currency in token_rates or fixed_charges
    eur_token = _valid_uniform()
    eur_token["token_rates"]["generation_input"]["currency"] = "EUR"
    with pytest.raises(EconomicsError):
        load_pricing(_write_pricing(tmp_path, "eur_tok.json", eur_token))

    eur_fixed = _valid_uniform()
    eur_fixed["fixed_charges"][0]["currency"] = "EUR"
    with pytest.raises(EconomicsError):
        load_pricing(_write_pricing(tmp_path, "eur_fix.json", eur_fixed))

    # Schema / unknown / duplicate keys / > 1 MiB
    bad_schema = _valid_uniform()
    bad_schema["schema"] = "contextra.pricing/2"
    with pytest.raises(EconomicsError):
        load_pricing(_write_pricing(tmp_path, "v2.json", bad_schema))

    unknown_field = _valid_uniform()
    unknown_field["note"] = "extra"
    with pytest.raises(EconomicsError):
        load_pricing(_write_pricing(tmp_path, "extra.json", unknown_field))

    dup_path = tmp_path / "dup.json"
    dup_path.write_text(
        canonical(_valid_uniform()).replace('"currency":"USD"', '"currency":"USD","currency":"USD"')
    )
    with pytest.raises(EconomicsError):
        load_pricing(dup_path)

    huge = tmp_path / "huge.json"
    huge.write_bytes(b" " * (MAX_PRICING_BYTES + 1))
    with pytest.raises(EconomicsError):
        load_pricing(huge)


def test_bindings_exclusions_units_and_ownership_rejections(tmp_path: Path) -> None:
    # Unmarked uniform rate / contradictory bindings
    no_bindings = _valid_uniform()
    no_bindings["basis_kind"] = "provider_model_bound"
    with pytest.raises(EconomicsError):
        load_pricing(_write_pricing(tmp_path, "no_bind.json", no_bindings))

    empty_bindings = dict(no_bindings, bindings={})
    with pytest.raises(EconomicsError):
        load_pricing(_write_pricing(tmp_path, "empty_bind.json", empty_bindings))

    uniform_with_null_bind = dict(_valid_uniform(), bindings=None)
    with pytest.raises(EconomicsError):
        load_pricing(_write_pricing(tmp_path, "uni_null_bind.json", uniform_with_null_bind))

    uniform_with_empty_bind: dict[str, Json] = dict(_valid_uniform(), bindings={})
    with pytest.raises(EconomicsError):
        load_pricing(_write_pricing(tmp_path, "uni_empty_bind.json", uniform_with_empty_bind))

    # Missing state / invalid combinations
    missing_state = _valid_uniform()
    del missing_state["token_rates"]["generation_input"]["state"]
    with pytest.raises(EconomicsError):
        load_pricing(_write_pricing(tmp_path, "no_state.json", missing_state))

    known_with_reason = _valid_uniform()
    known_with_reason["token_rates"]["generation_input"]["reason"] = "unwanted"
    with pytest.raises(EconomicsError):
        load_pricing(_write_pricing(tmp_path, "known_reason.json", known_with_reason))

    unavail_with_rate = _valid_uniform()
    unavail_with_rate["token_rates"]["generation_input"] = {
        "unit": "per_million_tokens",
        "state": "unavailable",
        "rate": "1",
        "reason": "missing",
    }
    with pytest.raises(EconomicsError):
        load_pricing(_write_pricing(tmp_path, "unavail_rate.json", unavail_with_rate))

    # Conflicting exclusions & triggers
    conflict_cat = _valid_uniform()
    conflict_cat["excluded_categories"] = ["generation_input"]
    with pytest.raises(EconomicsError):
        load_pricing(_write_pricing(tmp_path, "conflict_cat.json", conflict_cat))

    conflict_infra = _valid_uniform()
    conflict_infra["excluded_categories"] = ["declared_infrastructure"]
    with pytest.raises(EconomicsError):
        load_pricing(_write_pricing(tmp_path, "conflict_infra.json", conflict_infra))

    all_three_triggers = _valid_uniform()
    all_three_triggers["fixed_charges"] = []
    all_three_triggers["excluded_triggers"] = [
        "query_started",
        "generation_attempted",
        "configured_strategy_workload",
    ]
    with pytest.raises(EconomicsError):
        load_pricing(_write_pricing(tmp_path, "all_three.json", all_three_triggers))

    # Wrong triple / duplicate (category, trigger) / duplicate charge_id / wrong unit
    bad_triple = _valid_uniform()
    bad_triple["fixed_charges"][0]["trigger"] = "query_started"
    with pytest.raises(EconomicsError):
        load_pricing(_write_pricing(tmp_path, "bad_triple.json", bad_triple))

    dup_charge_id = _valid_uniform()
    dup_charge_id["fixed_charges"][1]["charge_id"] = dup_charge_id["fixed_charges"][0]["charge_id"]
    with pytest.raises(EconomicsError):
        load_pricing(_write_pricing(tmp_path, "dup_cid.json", dup_charge_id))

    dup_pair = _valid_uniform()
    dup_pair["fixed_charges"].append(dict(dup_pair["fixed_charges"][0], charge_id="dup_setup"))
    with pytest.raises(EconomicsError):
        load_pricing(_write_pricing(tmp_path, "dup_pair.json", dup_pair))

    bad_unit = _valid_uniform()
    bad_unit["token_rates"]["generation_input"]["unit"] = "per_event"
    with pytest.raises(EconomicsError):
        load_pricing(_write_pricing(tmp_path, "bad_unit.json", bad_unit))

    # Length boundaries (128, 64, 1024, 256)
    too_long_id = _valid_uniform()
    too_long_id["pricing_id"] = "p" * 129
    with pytest.raises(EconomicsError):
        load_pricing(_write_pricing(tmp_path, "long_pid.json", too_long_id))

    too_long_desc = _valid_uniform()
    too_long_desc["basis_description"] = "d" * 1025
    with pytest.raises(EconomicsError):
        load_pricing(_write_pricing(tmp_path, "long_desc.json", too_long_desc))


def test_ir005_07_pricing_trimmed_text_and_field_limits(tmp_path: Path) -> None:
    import inspect

    assert list(inspect.signature(load_pricing).parameters) == ["path"]
    with pytest.raises(TypeError):
        cast(Any, load_pricing)(ROOT / "examples/economics-demo/pricing.json", max_bytes=1)

    exact = _valid_uniform()
    exact["pricing_id"] = "p" * 128
    exact["version"] = "v" * 64
    exact["basis_description"] = "b" * 1024
    exact["basis_kind"] = "provider_model_bound"
    exact["bindings"] = {
        "generation": {"provider_kind": "k" * 256, "model": "m" * 256},
        "embedding": {"provider_kind": "e" * 256, "model": "q" * 256},
    }
    exact["fixed_charges"] = [
        {
            "charge_id": "c" * 256,
            "category": "fixed_preparation",
            "trigger": "preparation_started",
            "unit": "per_preparation",
            "state": "unavailable",
            "reason": "r" * 256,
        }
    ]
    exact["token_rates"]["generation_output"] = {
        "unit": "per_million_tokens",
        "state": "unavailable",
        "reason": "u" * 256,
    }
    loaded_exact = load_pricing(_write_pricing(tmp_path, "exact_bounds.json", exact))
    assert len(loaded_exact.pricing_id) == 128

    bad_ver = _valid_uniform()
    bad_ver["version"] = "v" * 65
    with pytest.raises(EconomicsError):
        load_pricing(_write_pricing(tmp_path, "over_version.json", bad_ver))

    ws_cases: list[tuple[str, Any]] = [
        ("pricing_id_lead", lambda p: p.__setitem__("pricing_id", " lead")),
        ("pricing_id_trail", lambda p: p.__setitem__("pricing_id", "trail ")),
        ("version_tab", lambda p: p.__setitem__("version", "\t1.0")),
        ("desc_nl", lambda p: p.__setitem__("basis_description", "desc\n")),
        ("charge_id_ws", lambda p: p["fixed_charges"][0].__setitem__("charge_id", " setup ")),
        (
            "rate_reason_ws",
            lambda p: p["token_rates"].__setitem__(
                "generation_output",
                {"unit": "per_million_tokens", "state": "unavailable", "reason": " missing"},
            ),
        ),
        (
            "charge_reason_ws",
            lambda p: p["fixed_charges"].__setitem__(
                0,
                {
                    "charge_id": "prep",
                    "category": "fixed_preparation",
                    "trigger": "preparation_started",
                    "unit": "per_preparation",
                    "state": "unavailable",
                    "reason": "missing ",
                },
            ),
        ),
        (
            "binding_kind_ws",
            lambda p: (
                p.__setitem__("basis_kind", "provider_model_bound"),
                p.__setitem__(
                    "bindings", {"generation": {"provider_kind": " offline", "model": "m"}}
                ),
            ),
        ),
        (
            "binding_model_ws",
            lambda p: (
                p.__setitem__("basis_kind", "provider_model_bound"),
                p.__setitem__(
                    "bindings", {"embedding": {"provider_kind": "offline", "model": "m\t"}}
                ),
            ),
        ),
    ]
    for name, fn in ws_cases:
        cand = _valid_uniform()
        fn(cand)
        with pytest.raises(EconomicsError):
            load_pricing(_write_pricing(tmp_path, f"ws_{name}.json", cand))
