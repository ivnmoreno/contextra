"""Strict independent pricing model (`contextra.pricing/1`) with exact scaled storage."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from types import MappingProxyType

from .jsonio import (
    MAX_ECONOMIC_ID_CHARS,
    MAX_JSON_DEPTH,
    MAX_PRICING_BYTES,
    EconomicsError,
    Json,
    _check_economic_id,
    _loads_bounded_economics_json,
    _read_bounded_bytes,
    as_array,
    as_object,
    as_string,
    canonical,
    fields,
    loads,
)

PRICING_SCHEMA = "contextra.pricing/1"
CACHE_PRICING_SCHEMA = "contextra.pricing/2"
CACHE_TOKEN_CATEGORIES = frozenset({"generation_cache_write", "generation_cache_read"})
_SUPPLIED_MONEY_RE = re.compile(r"^(?:0|[1-9][0-9]{0,17})(?:\.[0-9]{1,18})?$", re.ASCII)
_CURRENCY_RE = re.compile(r"^[A-Z]{3}$", re.ASCII)

COST_CATEGORIES = frozenset(
    {
        "corpus_embeddings",
        "fixed_preparation",
        "query_embeddings",
        "generation_input",
        "generation_output",
        "declared_infrastructure",
    }
)
TOKEN_CATEGORIES = frozenset(
    {
        "corpus_embeddings",
        "query_embeddings",
        "generation_input",
        "generation_output",
    }
)
INFRA_TRIGGERS = frozenset(
    {
        "query_started",
        "generation_attempted",
        "configured_strategy_workload",
    }
)
ALLOWED_FIXED_TRIPLES: dict[tuple[str, str], str] = {
    ("fixed_preparation", "preparation_started"): "per_preparation",
    ("declared_infrastructure", "query_started"): "per_query_start",
    ("declared_infrastructure", "generation_attempted"): "per_generation_attempt",
    ("declared_infrastructure", "configured_strategy_workload"): "per_configured_strategy",
}

_SCALE_18 = 10**18
_SCALE_6 = 10**6
_MAX_SUPPLIED_MONEY_CHARS = 37


def format_scaled_18(scaled: int) -> str:
    """Format an exact integer scaled by ``10^18`` to canonical decimal string."""
    if type(scaled) is not int or scaled < 0:
        raise ValueError("invalid scaled amount")
    if scaled == 0:
        return "0"
    whole, frac = divmod(scaled, _SCALE_18)
    if frac == 0:
        return str(whole)
    return f"{whole}.{f'{frac:018d}'.rstrip('0')}"


def parse_supplied_money_scaled_18(value: object) -> tuple[int, str]:
    """Parse an unsigned ordinary decimal string into exact ``10^-18`` scaled int."""
    if not isinstance(value, str) or len(value) > _MAX_SUPPLIED_MONEY_CHARS:
        raise ValueError("invalid monetary string")
    if _SUPPLIED_MONEY_RE.fullmatch(value) is None:
        raise ValueError("invalid monetary format")
    if "." in value:
        whole, frac = value.split(".", 1)
    else:
        whole, frac = value, ""
    scaled = int(whole) * _SCALE_18 + int(frac.ljust(18, "0"))
    return scaled, format_scaled_18(scaled)


def _checked_bounded_text(value: Json, *, max_len: int) -> str:
    text = as_string(value)
    if not text or text != text.strip() or len(text) > max_len:
        raise ValueError("invalid string field length or whitespace")
    _check_economic_id(text, "pricing", max_chars=MAX_ECONOMIC_ID_CHARS)
    return text


@dataclass(frozen=True, slots=True)
class BindingTarget:
    """Provider or embedding model binding metadata."""

    provider_kind: str
    model: str

    def to_dict(self) -> dict[str, Json]:
        return {"provider_kind": self.provider_kind, "model": self.model}


@dataclass(frozen=True, slots=True)
class PricingBindings:
    """Provider/embedding bindings for ``provider_model_bound`` pricing schedules."""

    generation: BindingTarget | None = None
    embedding: BindingTarget | None = None

    def to_dict(self) -> dict[str, Json]:
        out: dict[str, Json] = {}
        if self.generation is not None:
            out["generation"] = self.generation.to_dict()
        if self.embedding is not None:
            out["embedding"] = self.embedding.to_dict()
        return out


@dataclass(frozen=True, slots=True)
class TokenRateSpec:
    """Explicit token-rate schedule entry in ``10^-18`` USD/currency units per million."""

    unit: str
    state: str
    rate_scaled_18: int | None
    reason: str | None

    def to_dict(self) -> dict[str, Json]:
        out: dict[str, Json] = {"unit": self.unit, "state": self.state}
        if self.state == "known":
            assert self.rate_scaled_18 is not None
            out["rate"] = format_scaled_18(self.rate_scaled_18)
        else:
            assert self.reason is not None
            out["reason"] = self.reason
        return out


@dataclass(frozen=True, slots=True)
class FixedChargeSpec:
    """Explicit event-triggered fixed-charge entry in ``10^-24`` internal units."""

    charge_id: str
    category: str
    trigger: str
    unit: str
    state: str
    amount_scaled_24: int | None
    reason: str | None

    def to_dict(self) -> dict[str, Json]:
        out: dict[str, Json] = {
            "charge_id": self.charge_id,
            "category": self.category,
            "trigger": self.trigger,
            "unit": self.unit,
            "state": self.state,
        }
        if self.state == "known":
            assert self.amount_scaled_24 is not None
            out["amount"] = format_scaled_18(self.amount_scaled_24 // _SCALE_6)
        else:
            assert self.reason is not None
            out["reason"] = self.reason
        return out


@dataclass(frozen=True, slots=True, init=False)
class PricingModel:
    """Validated, privately constructed immutable ``contextra.pricing/1`` snapshot."""

    schema: str
    pricing_id: str
    version: str
    currency: str
    basis_kind: str
    basis_description: str
    bindings: PricingBindings | None
    excluded_categories: tuple[str, ...]
    excluded_triggers: tuple[str, ...]
    token_rates: Mapping[str, TokenRateSpec]
    fixed_charges: tuple[FixedChargeSpec, ...]
    _snapshot: str
    _fingerprint: str

    def __init__(self) -> None:
        raise TypeError("use load_pricing")

    @property
    def fingerprint(self) -> str:
        """Canonical SHA-256 over normalized pricing fields."""
        return self._fingerprint

    def to_dict(self) -> dict[str, Json]:
        """Return a fresh detached normalized ``contextra.pricing/1`` representation."""
        return as_object(loads(self._snapshot))


def _parse_bindings(raw: Json) -> PricingBindings:
    obj = as_object(raw)
    fields(obj, frozenset(), {"generation", "embedding"})
    if not obj:
        raise ValueError("bindings must name generation or embedding")
    parsed: dict[str, BindingTarget | None] = {"generation": None, "embedding": None}
    for key in ("generation", "embedding"):
        if key in obj:
            entry = as_object(obj[key])
            fields(entry, {"provider_kind", "model"})
            parsed[key] = BindingTarget(
                provider_kind=_checked_bounded_text(entry["provider_kind"], max_len=256),
                model=_checked_bounded_text(entry["model"], max_len=256),
            )
    return PricingBindings(generation=parsed["generation"], embedding=parsed["embedding"])


def _check_entry_currency(entry: dict[str, Json], top_currency: str) -> None:
    if "currency" in entry:
        entry_currency = as_string(entry["currency"])
        if entry_currency != top_currency:
            raise EconomicsError("pricing: currency mismatch")


def _parse_token_rates(
    raw: Json,
    top_currency: str,
    excluded_categories: frozenset[str],
    cache_aware: bool = False,
) -> dict[str, TokenRateSpec]:
    rates_obj = as_object(raw)
    result: dict[str, TokenRateSpec] = {}
    for category, raw_entry in sorted(rates_obj.items()):
        allowed = TOKEN_CATEGORIES | CACHE_TOKEN_CATEGORIES if cache_aware else TOKEN_CATEGORIES
        if category not in allowed or category in excluded_categories:
            raise ValueError("invalid or excluded token rate category")
        entry = as_object(raw_entry)
        fields(entry, {"unit", "state"}, {"rate", "reason", "currency"})
        _check_entry_currency(entry, top_currency)
        unit = as_string(entry["unit"])
        if unit != "per_million_tokens":
            raise ValueError("invalid token rate unit")
        state = as_string(entry["state"])
        if state == "known":
            if "rate" not in entry or "reason" in entry:
                raise ValueError("known token rate requires rate and forbids reason")
            scaled_18, _ = parse_supplied_money_scaled_18(entry["rate"])
            result[category] = TokenRateSpec(
                unit=unit, state=state, rate_scaled_18=scaled_18, reason=None
            )
        elif state == "unavailable":
            if "reason" not in entry or "rate" in entry:
                raise ValueError("unavailable token rate requires reason and forbids rate")
            result[category] = TokenRateSpec(
                unit=unit,
                state=state,
                rate_scaled_18=None,
                reason=_checked_bounded_text(entry["reason"], max_len=256),
            )
        else:
            raise ValueError("invalid token rate state")
    return result


def _parse_fixed_charges(
    raw: Json,
    top_currency: str,
    excluded_categories: frozenset[str],
    excluded_triggers: frozenset[str],
) -> tuple[FixedChargeSpec, ...]:
    items = as_array(raw)
    if len(items) > 4:
        raise ValueError("too many fixed charges")
    seen_charge_ids: set[str] = set()
    seen_owners: set[tuple[str, str]] = set()
    parsed: list[FixedChargeSpec] = []
    for raw_entry in items:
        entry = as_object(raw_entry)
        fields(
            entry,
            {"charge_id", "category", "trigger", "unit", "state"},
            {"amount", "reason", "currency"},
        )
        _check_entry_currency(entry, top_currency)
        charge_id = _checked_bounded_text(entry["charge_id"], max_len=256)
        category = as_string(entry["category"])
        trigger = as_string(entry["trigger"])
        unit = as_string(entry["unit"])
        expected_unit = ALLOWED_FIXED_TRIPLES.get((category, trigger))
        if expected_unit is None or unit != expected_unit:
            raise ValueError("invalid fixed charge triple")
        if category in excluded_categories or trigger in excluded_triggers:
            raise ValueError("fixed charge excluded by pricing model")
        if charge_id in seen_charge_ids or (category, trigger) in seen_owners:
            raise ValueError("duplicate fixed charge owner or charge_id")
        seen_charge_ids.add(charge_id)
        seen_owners.add((category, trigger))
        state = as_string(entry["state"])
        if state == "known":
            if "amount" not in entry or "reason" in entry:
                raise ValueError("known fixed charge requires amount and forbids reason")
            scaled_18, _ = parse_supplied_money_scaled_18(entry["amount"])
            parsed.append(
                FixedChargeSpec(
                    charge_id=charge_id,
                    category=category,
                    trigger=trigger,
                    unit=unit,
                    state=state,
                    amount_scaled_24=scaled_18 * _SCALE_6,
                    reason=None,
                )
            )
        elif state == "unavailable":
            if "reason" not in entry or "amount" in entry:
                raise ValueError("unavailable fixed charge requires reason and forbids amount")
            parsed.append(
                FixedChargeSpec(
                    charge_id=charge_id,
                    category=category,
                    trigger=trigger,
                    unit=unit,
                    state=state,
                    amount_scaled_24=None,
                    reason=_checked_bounded_text(entry["reason"], max_len=256),
                )
            )
        else:
            raise ValueError("invalid fixed charge state")
    parsed.sort(key=lambda item: (item.category, item.trigger))
    return tuple(parsed)


def _parse_pricing(raw: Json) -> PricingModel:
    try:
        data = as_object(raw)
        schema = as_string(data.get("schema"))
        cache_aware = schema == CACHE_PRICING_SCHEMA
        if schema not in (PRICING_SCHEMA, CACHE_PRICING_SCHEMA):
            raise ValueError("unsupported pricing schema")
        basis_kind = as_string(data.get("basis_kind"))
        if basis_kind not in ("provider_model_bound", "uniform_hypothetical"):
            raise ValueError("invalid basis_kind")
        optional = {"bindings"} if basis_kind == "provider_model_bound" else frozenset()
        fields(
            data,
            {
                "schema",
                "pricing_id",
                "version",
                "currency",
                "basis_kind",
                "basis_description",
                "excluded_categories",
                "excluded_triggers",
                "token_rates",
                "fixed_charges",
            },
            optional | ({"effective_date"} if cache_aware else set()),
        )
        if basis_kind == "provider_model_bound" and "bindings" not in data:
            raise ValueError("missing bindings for provider_model_bound")

        effective_date = None
        if cache_aware:
            effective_date = as_string(data["effective_date"])
            if date.fromisoformat(effective_date).isoformat() != effective_date:
                raise ValueError("invalid effective_date")
        pricing_id = _checked_bounded_text(data["pricing_id"], max_len=128)
        version = _checked_bounded_text(data["version"], max_len=64)
        currency = as_string(data["currency"])
        if _CURRENCY_RE.fullmatch(currency) is None:
            raise ValueError("invalid currency")
        basis_description = _checked_bounded_text(data["basis_description"], max_len=1024)
        bindings = _parse_bindings(data["bindings"]) if "bindings" in data else None

        raw_excl_cats = as_array(data["excluded_categories"])
        if len(raw_excl_cats) > 6:
            raise ValueError("too many excluded categories")
        excl_cats = [as_string(x) for x in raw_excl_cats]
        if len(set(excl_cats)) != len(excl_cats) or any(
            c not in COST_CATEGORIES for c in excl_cats
        ):
            raise ValueError("invalid excluded_categories")
        excluded_categories = tuple(sorted(excl_cats))
        excluded_cat_set = frozenset(excluded_categories)

        raw_excl_triggers = as_array(data["excluded_triggers"])
        if len(raw_excl_triggers) > 2:
            raise ValueError("excluded_triggers count exceeded")
        excl_trigs = [as_string(x) for x in raw_excl_triggers]
        if len(set(excl_trigs)) != len(excl_trigs) or any(
            t not in INFRA_TRIGGERS for t in excl_trigs
        ):
            raise ValueError("invalid excluded_triggers")
        if "declared_infrastructure" in excluded_cat_set and excl_trigs:
            raise ValueError("conflicting declared_infrastructure exclusions")
        excluded_triggers = tuple(sorted(excl_trigs))
        excluded_trigger_set = frozenset(excluded_triggers)

        token_rates = _parse_token_rates(
            data["token_rates"], currency, excluded_cat_set, cache_aware
        )
        fixed_charges = _parse_fixed_charges(
            data["fixed_charges"], currency, excluded_cat_set, excluded_trigger_set
        )

        normalized_dict: dict[str, Json] = {
            "schema": schema,
            "pricing_id": pricing_id,
            "version": version,
            "currency": currency,
            "basis_kind": basis_kind,
            "basis_description": basis_description,
            "excluded_categories": list[Json](excluded_categories),
            "excluded_triggers": list[Json](excluded_triggers),
            "token_rates": {k: v.to_dict() for k, v in token_rates.items()},
            "fixed_charges": [item.to_dict() for item in fixed_charges],
        }
        if effective_date is not None:
            normalized_dict["effective_date"] = effective_date
        if bindings is not None:
            normalized_dict["bindings"] = bindings.to_dict()
        snapshot = canonical(normalized_dict)
        fp = hashlib.sha256(snapshot.encode("utf-8")).hexdigest()
    except EconomicsError:
        raise
    except (ValueError, KeyError, TypeError):
        raise EconomicsError("pricing: invalid input") from None

    model = object.__new__(PricingModel)
    object.__setattr__(model, "schema", schema)
    object.__setattr__(model, "pricing_id", pricing_id)
    object.__setattr__(model, "version", version)
    object.__setattr__(model, "currency", currency)
    object.__setattr__(model, "basis_kind", basis_kind)
    object.__setattr__(model, "basis_description", basis_description)
    object.__setattr__(model, "bindings", bindings)
    object.__setattr__(model, "excluded_categories", excluded_categories)
    object.__setattr__(model, "excluded_triggers", excluded_triggers)
    object.__setattr__(model, "token_rates", MappingProxyType(token_rates))
    object.__setattr__(model, "fixed_charges", fixed_charges)
    object.__setattr__(model, "_snapshot", snapshot)
    object.__setattr__(model, "_fingerprint", fp)
    return model


def _load_pricing_bytes(
    raw: bytes,
    *,
    max_bytes: int = MAX_PRICING_BYTES,
    max_depth: int = MAX_JSON_DEPTH,
) -> PricingModel:
    if type(max_bytes) is not int or max_bytes < 0 or len(raw) > max_bytes:
        raise EconomicsError("pricing: input exceeds byte limit")
    parsed = _loads_bounded_economics_json(raw, "pricing", max_depth=max_depth)
    return _parse_pricing(parsed)


def _load_pricing_with_limits(
    path: str | Path,
    *,
    max_bytes: int = MAX_PRICING_BYTES,
    max_depth: int = MAX_JSON_DEPTH,
) -> PricingModel:
    raw = _read_bounded_bytes(path, "pricing", max_bytes, error_cls=EconomicsError)
    return _load_pricing_bytes(raw, max_bytes=max_bytes, max_depth=max_depth)


def load_pricing(path: str | Path) -> PricingModel:
    """Read and strictly validate a local ``contextra.pricing/1`` schedule."""
    return _load_pricing_with_limits(path)


def validate_pricing(pricing: PricingModel) -> None:
    """Verify snapshot integrity and immutability of a ``PricingModel``."""
    try:
        if type(pricing) is not PricingModel or not isinstance(
            getattr(pricing, "_snapshot", None), str
        ):
            raise ValueError("expected a PricingModel")
        if len(pricing._snapshot.encode("utf-8")) > MAX_PRICING_BYTES:
            raise ValueError("oversized pricing snapshot")
        re_parsed = _parse_pricing(loads(pricing._snapshot))
        if (
            re_parsed._snapshot != pricing._snapshot
            or re_parsed._fingerprint != pricing.fingerprint
            or re_parsed != pricing
        ):
            raise ValueError("inconsistent pricing snapshot")
    except EconomicsError:
        raise
    except (ValueError, KeyError, TypeError, AttributeError):
        raise EconomicsError("pricing: invalid pricing model") from None
