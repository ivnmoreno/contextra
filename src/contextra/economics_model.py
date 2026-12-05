"""Pure deterministic workload economics domain model, arithmetic, and ledger reducer.

Zero filesystem I/O, network, CLI, or provider dependencies.
"""

from __future__ import annotations

import decimal
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType

from .cache import CACHE_SCHEMA, CacheUsage
from .jsonio import MAX_LEDGER_ENTRIES, EconomicsError, Json, as_object, as_string, fingerprint
from .pricing import CACHE_PRICING_SCHEMA, CACHE_TOKEN_CATEGORIES, PricingModel

MAX_TOKEN_QUANTITY = 10**18 - 1
MAX_SCALED_24_SUM = 10**60 - 1
_SCALE_24 = 10**24
ECONOMICS_SCHEMA = "contextra.economics/1"
ECONOMICS_METHOD = "workload-economics-v1"
CACHE_ECONOMICS_SCHEMA = "contextra.economics/2"
CACHE_ECONOMICS_METHOD = "workload-economics-v2"
CACHE_LEDGER_MODEL = "eight-category-nonoverlapping-v2"
_EXACT_CPS_CTX = decimal.Context(
    prec=80, rounding=decimal.ROUND_HALF_EVEN, Emin=-999999, Emax=999999, traps=[]
)
_CPS_CTX = decimal.Context(
    prec=34,
    rounding=decimal.ROUND_HALF_EVEN,
    Emin=-999999,
    Emax=999999,
    traps=[
        decimal.InvalidOperation,
        decimal.DivisionByZero,
        decimal.Overflow,
        decimal.Underflow,
    ],
)

LIMITATIONS: tuple[str, ...] = (
    "modeled_not_billed",
    "attempt_is_local",
    "simulation_not_empirical_usage",
    "no_tco_or_break_even",
    "no_cache_or_retry_extrapolation",
    "lexical_eval_not_semantic_truth",
    "historical_vectors_unverifiable",
    "scope_limited_to_source_workload",
)


class CostCategory(StrEnum):
    CORPUS_EMBEDDINGS = "corpus_embeddings"
    FIXED_PREPARATION = "fixed_preparation"
    QUERY_EMBEDDINGS = "query_embeddings"
    GENERATION_INPUT = "generation_input"
    GENERATION_OUTPUT = "generation_output"
    DECLARED_INFRASTRUCTURE = "declared_infrastructure"


class ChargeTrigger(StrEnum):
    PREPARATION_STARTED = "preparation_started"
    QUERY_STARTED = "query_started"
    GENERATION_ATTEMPTED = "generation_attempted"
    CONFIGURED_STRATEGY_WORKLOAD = "configured_strategy_workload"


class LedgerScope(StrEnum):
    STRATEGY_PREPARATION = "strategy_preparation"
    CONFIGURED_STRATEGY = "configured_strategy"
    OBSERVATION = "observation"


class EventTruth(StrEnum):
    TRUE = "true"
    FALSE = "false"
    UNKNOWN = "unknown"


class CompletenessState(StrEnum):
    KNOWN = "known"
    PARTIAL = "partial"
    UNAVAILABLE = "unavailable"
    NOT_APPLICABLE = "not_applicable"
    UNMODELED = "unmodeled"


class CpsState(StrEnum):
    KNOWN = "known"
    UNAVAILABLE = "unavailable"
    UNDEFINED = "undefined"


STATUS_ORDER: tuple[str, ...] = ("completed", "failed", "incompatible", "interrupted", "skipped")
EVAL_V1_OUTCOMES: tuple[str, ...] = (
    "correct",
    "incorrect",
    "justified_abstention",
    "unjustified_abstention",
    "not_evaluated",
)
EVAL_V1_SUCCESS_OUTCOMES = frozenset({"correct", "justified_abstention"})
EVAL_V2_OUTCOMES: tuple[str, ...] = (
    "strict_component_match",
    "incomplete_component_match",
    "no_component_match",
    "justified_abstention",
    "unjustified_abstention",
    "non_abstention_on_unanswerable",
    "not_evaluated",
)
EVAL_V2_SUCCESS_OUTCOMES = frozenset({"strict_component_match", "justified_abstention"})


class EffectiveRoute(StrEnum):
    FULL_CONTEXT = "full_context"
    LEXICAL_RAG = "lexical_rag"


class QuantityOrigin(StrEnum):
    PROVIDER_REPORTED = "provider_reported"
    ESTIMATED = "estimated"
    MIXED = "mixed"


class ExecutionSourceKind(StrEnum):
    OFFLINE_FIXTURE = "offline_fixture"
    ENDPOINT = "endpoint"


ALL_COST_CATEGORIES: tuple[str, ...] = tuple(c.value for c in CostCategory)
_STRATEGY_ENTRY_ORDER: dict[tuple[str, str], int] = {
    ("corpus_embeddings", "corpus_embeddings"): 0,
    ("fixed_preparation", "preparation_started"): 1,
    ("declared_infrastructure", "configured_strategy_workload"): 2,
}
_OBS_ENTRY_ORDER: dict[tuple[str, str], int] = {
    ("query_embeddings", "query_embeddings"): 0,
    ("generation_input", "generation_input"): 1,
    ("generation_output", "generation_output"): 2,
    ("declared_infrastructure", "query_started"): 3,
    ("declared_infrastructure", "generation_attempted"): 4,
    ("generation_cache_write", "generation_cache_write"): 5,
    ("generation_cache_read", "generation_cache_read"): 6,
}


def format_scaled_24(scaled: int) -> str:
    """Format an exact integer scaled by ``10^24`` to unrounded canonical string."""
    if type(scaled) is not int or scaled < 0:
        raise ValueError("invalid scaled_24 amount")
    if scaled == 0:
        return "0"
    whole, frac = divmod(scaled, _SCALE_24)
    if frac == 0:
        return str(whole)
    return f"{whole}.{f'{frac:024d}'.rstrip('0')}"


def token_cost_scaled_24(quantity: int, rate_scaled_18: int) -> int:
    """Compute exact token expenditure in ``10^-24`` units via bounded integer math."""
    if type(quantity) is not int or quantity < 0 or quantity > MAX_TOKEN_QUANTITY:
        raise EconomicsError("economics: invalid token quantity")
    if type(rate_scaled_18) is not int or rate_scaled_18 < 0 or rate_scaled_18 >= 10**36:
        raise EconomicsError("economics: invalid token rate")
    return quantity * rate_scaled_18


@dataclass(frozen=True, slots=True)
class ProviderProvenance:
    """Safe provider identity provenance (no raw settings, secrets, or endpoints)."""

    kind: str
    name: str
    model: str
    label: str
    simulated: bool

    def to_dict(self) -> dict[str, Json]:
        return {
            "kind": self.kind,
            "name": self.name,
            "model": self.model,
            "label": self.label,
            "simulated": self.simulated,
        }


@dataclass(frozen=True, slots=True)
class EmbeddingProvenance:
    """Safe Dense embedding identity provenance."""

    kind: str
    requested_model: str
    resolved_model: str | None
    fixture: bool
    simulated: bool
    mode: str | None = None
    execution_source: str | None = None

    def to_dict(self) -> dict[str, Json]:
        out: dict[str, Json] = {
            "kind": self.kind,
            "requested_model": self.requested_model,
            "resolved_model": self.resolved_model,
            "fixture": self.fixture,
            "simulated": self.simulated,
        }
        if self.mode is not None:
            out["mode"] = self.mode
        if self.execution_source is not None:
            out["execution_source"] = self.execution_source
        return out


@dataclass(frozen=True, slots=True)
class OriginalPricingProvenance:
    """Non-additive provenance markers retained from saved source cost records."""

    generation_pricing_id: str | None
    embedding_pricing_id: str | None
    any_saved_cost_present: bool

    def to_dict(self) -> dict[str, Json]:
        return {
            "generation_pricing_id": self.generation_pricing_id,
            "embedding_pricing_id": self.embedding_pricing_id,
            "any_saved_cost_present": self.any_saved_cost_present,
        }


@dataclass(frozen=True, slots=True)
class TokenUsageFact:
    """Admitted generation token fact independent of pricing."""

    state: str
    quantity: int | None
    origin: str | None
    execution_source: str | None

    def __post_init__(self) -> None:
        if self.state not in {"known", "unavailable", "not_applicable"}:
            raise EconomicsError("source: invalid token state")
        if self.state == "known":
            if (
                type(self.quantity) is not int
                or self.quantity < 0
                or self.quantity > MAX_TOKEN_QUANTITY
            ):
                raise EconomicsError("source: invalid token quantity")
            if self.origin not in {"provider_reported", "estimated"}:
                raise EconomicsError("source: invalid token origin")
        elif self.quantity is not None:
            raise EconomicsError("source: invalid token quantity")
        if self.execution_source not in {
            None,
            "offline_fixture",
            "endpoint",
            "simulated_transport",
        }:
            raise EconomicsError("source: invalid execution source")


@dataclass(frozen=True, slots=True)
class EmbeddingUsageFact:
    """Admitted embedding aggregate usage fact preserving origin breakdown."""

    state: str
    quantity: int | None
    origin: str | None
    quantity_by_origin: Mapping[str, int] | None
    unavailable_components: int
    execution_source: str | None

    def __post_init__(self) -> None:
        if self.state not in {"known", "partial", "unavailable", "not_applicable"}:
            raise EconomicsError("source: invalid embedding token state")
        if type(self.unavailable_components) is not int or self.unavailable_components < 0:
            raise EconomicsError("source: invalid unavailable component count")
        if self.state in {"known", "partial"}:
            if (
                type(self.quantity) is not int
                or self.quantity < 0
                or self.quantity > MAX_TOKEN_QUANTITY
            ):
                raise EconomicsError("source: invalid embedding token quantity")
            if self.origin not in {"provider_reported", "estimated", "mixed"}:
                raise EconomicsError("source: invalid embedding token origin")
            if self.state == "partial" and self.unavailable_components <= 0:
                raise EconomicsError("source: partial state requires missing components")
            if self.state == "known" and self.unavailable_components != 0:
                raise EconomicsError("source: known state forbids missing components")
            if self.quantity_by_origin is None:
                raise EconomicsError("source: embedding breakdown required")
            frozen_map: dict[str, int] = {}
            total = 0
            for k, v in sorted(self.quantity_by_origin.items()):
                if (
                    k not in {"provider_reported", "estimated"}
                    or type(v) is not int
                    or v < 0
                    or v > MAX_TOKEN_QUANTITY
                ):
                    raise EconomicsError("source: invalid embedding breakdown")
                frozen_map[k] = v
                total += v
            if total != self.quantity:
                raise EconomicsError("source: embedding breakdown mismatch")
            if self.origin == "mixed" and set(frozen_map) != {"provider_reported", "estimated"}:
                raise EconomicsError("source: mixed embedding origin requires both keys")
            if self.origin in {"provider_reported", "estimated"} and set(frozen_map) != {
                self.origin
            }:
                raise EconomicsError("source: embedding origin disagrees with breakdown")
            object.__setattr__(self, "quantity_by_origin", MappingProxyType(frozen_map))
        else:
            if self.quantity is not None or self.quantity_by_origin is not None:
                raise EconomicsError("source: unexpected embedding quantity")
        if self.execution_source not in {
            None,
            "offline_fixture",
            "simulated_transport",
            "endpoint",
        }:
            raise EconomicsError("source: invalid execution source")


@dataclass(frozen=True, slots=True)
class PreparationFact:
    """Admitted strategy preparation truth & Dense corpus usage."""

    strategy_id: str
    event_truth: str
    corpus_tokens: EmbeddingUsageFact | None
    uses_dense_embeddings: bool = False
    corpus_event_truth: str | None = None

    def __post_init__(self) -> None:
        if self.event_truth not in {"true", "false", "unknown"}:
            raise EconomicsError("source: invalid preparation truth")
        if self.corpus_event_truth not in {None, "true", "false", "unknown"}:
            raise EconomicsError("source: invalid corpus event truth")


@dataclass(frozen=True, slots=True)
class AdmittedObservation:
    """Admitted per-observation lifecycle & resource usage facts."""

    key: tuple[str, str]
    status: str
    effective_route: str | None
    query_started: str
    generation_attempted: str
    prompt_tokens: TokenUsageFact | None
    completion_tokens: TokenUsageFact | None
    query_embedding_tokens: EmbeddingUsageFact | None
    legacy_outcome: str
    uses_dense_embeddings: bool = False
    query_embedding_event_truth: str | None = None
    cache_usage: CacheUsage | None = None


@dataclass(frozen=True, slots=True)
class CostLedgerEntry:
    """Atomic, uniquely owned entry in the six-category workload ledger."""

    component_id: str
    category: str
    trigger: str | None
    scope: str
    strategy_id: str
    question_id: str | None
    effective_route: str | None
    unit: str
    event_state: str | None
    quantity_state: str | None
    quantity: int | None
    quantity_origin: str | None
    quantity_by_origin: Mapping[str, int] | None
    unavailable_components: int
    execution_source: str | None
    provenance_kind: str
    rate_or_charge_state: str
    rate_or_charge: str | None
    state: str
    amount: str | None
    known_amount: str | None
    reason: str | None
    _amount_24: int = 0
    _known_amount_24: int = 0

    def to_dict(self) -> dict[str, Json]:
        by_origin: Json = (
            dict[str, Json](self.quantity_by_origin)
            if self.quantity_by_origin is not None
            else None
        )
        return {
            "component_id": self.component_id,
            "category": self.category,
            "trigger": self.trigger,
            "scope": self.scope,
            "strategy_id": self.strategy_id,
            "question_id": self.question_id,
            "effective_route": self.effective_route,
            "unit": self.unit,
            "event_state": self.event_state,
            "quantity_state": self.quantity_state,
            "quantity": self.quantity,
            "quantity_origin": self.quantity_origin,
            "quantity_by_origin": by_origin,
            "unavailable_components": self.unavailable_components,
            "execution_source": self.execution_source,
            "provenance_kind": self.provenance_kind,
            "rate_or_charge_state": self.rate_or_charge_state,
            "rate_or_charge": self.rate_or_charge,
            "state": self.state,
            "amount": self.amount,
            "known_amount": self.known_amount,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class MissingReasonCount:
    reason: str
    count: int

    def to_dict(self) -> dict[str, Json]:
        return {"reason": self.reason, "count": self.count}


@dataclass(frozen=True, slots=True)
class Subtotal:
    """Non-recursive reduced cost summary over a slice of ledger entries."""

    state: str
    known_subtotal: str | None
    complete_total: str | None
    currency: str
    entry_count: int
    known_count: int
    partial_count: int
    unavailable_count: int
    not_applicable_count: int
    unmodeled_count: int
    missing_reasons: tuple[MissingReasonCount, ...]
    zero_origin: str | None
    reason: str | None

    def to_dict(self) -> dict[str, Json]:
        return {
            "state": self.state,
            "known_subtotal": self.known_subtotal,
            "complete_total": self.complete_total,
            "currency": self.currency,
            "entry_count": self.entry_count,
            "known_count": self.known_count,
            "partial_count": self.partial_count,
            "unavailable_count": self.unavailable_count,
            "not_applicable_count": self.not_applicable_count,
            "unmodeled_count": self.unmodeled_count,
            "missing_reasons": [m.to_dict() for m in self.missing_reasons],
            "zero_origin": self.zero_origin,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class CostTotalSummary:
    """Full six-category reduced cost summary with category subtotals and exclusions."""

    state: str
    known_subtotal: str | None
    complete_total: str | None
    currency: str
    entry_count: int
    known_count: int
    partial_count: int
    unavailable_count: int
    not_applicable_count: int
    unmodeled_count: int
    missing_reasons: tuple[MissingReasonCount, ...]
    zero_origin: str | None
    reason: str | None
    by_category: Mapping[str, Subtotal]
    excluded_categories: tuple[str, ...]
    excluded_triggers: tuple[str, ...]

    def to_dict(self) -> dict[str, Json]:
        return {
            "state": self.state,
            "known_subtotal": self.known_subtotal,
            "complete_total": self.complete_total,
            "currency": self.currency,
            "entry_count": self.entry_count,
            "known_count": self.known_count,
            "partial_count": self.partial_count,
            "unavailable_count": self.unavailable_count,
            "not_applicable_count": self.not_applicable_count,
            "unmodeled_count": self.unmodeled_count,
            "missing_reasons": [m.to_dict() for m in self.missing_reasons],
            "zero_origin": self.zero_origin,
            "reason": self.reason,
            "by_category": {k: v.to_dict() for k, v in self.by_category.items()},
            "excluded_categories": list[Json](self.excluded_categories),
            "excluded_triggers": list[Json](self.excluded_triggers),
        }


def _resolve_token_rate(category: str, pricing: PricingModel) -> tuple[str, str | None, int | None]:
    if category in pricing.excluded_categories:
        return "excluded", None, None
    spec = pricing.token_rates.get(category)
    if spec is None or spec.state != "known" or spec.rate_scaled_18 is None:
        return "unavailable", None, None
    rate_str = spec.to_dict()["rate"]
    assert isinstance(rate_str, str)
    return "known", rate_str, spec.rate_scaled_18


def _resolve_fixed_charge(
    category: str, trigger: str, pricing: PricingModel
) -> tuple[str, str | None, int | None, str | None]:
    if category in pricing.excluded_categories or trigger in pricing.excluded_triggers:
        return "excluded", None, None, None
    for spec in pricing.fixed_charges:
        if spec.category == category and spec.trigger == trigger:
            if spec.state == "known" and spec.amount_scaled_24 is not None:
                amt_str = spec.to_dict()["amount"]
                assert isinstance(amt_str, str)
                return "known", amt_str, spec.amount_scaled_24, None
            return "unavailable", None, None, "missing_charge_amount"
    return "unavailable", None, None, "charge_declaration_omitted"


def _evaluate_fixed_entry(
    *,
    category: str,
    trigger: str,
    scope: str,
    strategy_id: str,
    question_id: str | None,
    effective_route: str | None,
    unit: str,
    event_state: str,
    not_started_reason: str,
    pricing: PricingModel,
) -> CostLedgerEntry:
    rate_state, rate_str, amt_24, unavail_charge_reason = _resolve_fixed_charge(
        category, trigger, pricing
    )
    amount: str | None = None
    reason: str | None = None
    leaf_amt_24 = 0
    if rate_state == "excluded":
        state = "unmodeled"
        reason = "excluded_by_pricing_model"
    elif event_state == "false":
        state = "not_applicable"
        reason = not_started_reason
    elif event_state == "unknown":
        state = "unavailable"
        reason = "unknown_event_occurrence"
    elif rate_state == "unavailable":
        state = "unavailable"
        reason = unavail_charge_reason
    else:
        assert amt_24 is not None and rate_str is not None
        state = "known"
        amount = rate_str
        leaf_amt_24 = amt_24
    return CostLedgerEntry(
        component_id=trigger,
        category=category,
        trigger=trigger,
        scope=scope,
        strategy_id=strategy_id,
        question_id=question_id,
        effective_route=effective_route,
        unit=unit,
        event_state=event_state,
        quantity_state=None,
        quantity=None,
        quantity_origin=None,
        quantity_by_origin=None,
        unavailable_components=0,
        execution_source=None,
        provenance_kind="modeled_assumption",
        rate_or_charge_state=rate_state,
        rate_or_charge=rate_str,
        state=state,
        amount=amount,
        known_amount=None,
        reason=reason,
        _amount_24=leaf_amt_24,
        _known_amount_24=0,
    )


def _evaluate_embedding_entry(
    *,
    category: str,
    scope: str,
    strategy_id: str,
    question_id: str | None,
    effective_route: str | None,
    supported: bool,
    event_truth: str | None,
    fact: EmbeddingUsageFact | None,
    execution_source: str | None,
    not_applicable_reason: str,
    pricing: PricingModel,
) -> CostLedgerEntry:
    rate_state, rate_str, rate_18 = _resolve_token_rate(category, pricing)
    if not supported:
        ev_state: str | None = None
        q_state = "not_applicable"
        q_val: int | None = None
        q_orig: str | None = None
        q_by_orig: Mapping[str, int] | None = None
        unavail_comp = 0
        exec_src: str | None = None
    else:
        ev_state = event_truth if event_truth is not None else "unknown"
        exec_src = execution_source
        if fact is None:
            q_state = "not_applicable" if ev_state == "false" else "unavailable"
            q_val = None
            q_orig = None
            q_by_orig = None
            unavail_comp = 0
        else:
            q_state = fact.state
            q_val = fact.quantity
            q_orig = fact.origin
            q_by_orig = fact.quantity_by_origin
            unavail_comp = fact.unavailable_components
            if fact.execution_source is not None:
                exec_src = fact.execution_source

    amount: str | None = None
    known_amount: str | None = None
    reason: str | None = None
    leaf_amt_24 = 0
    leaf_known_24 = 0

    if rate_state == "excluded":
        state = "unmodeled"
        reason = "excluded_by_pricing_model"
    elif not supported or ev_state == "false" or q_state == "not_applicable":
        state = "not_applicable"
        reason = not_applicable_reason
    elif ev_state == "unknown":
        state = "unavailable"
        reason = "unknown_event_occurrence"
    elif q_state == "unavailable":
        state = "unavailable"
        reason = "missing_quantity"
    elif rate_state == "unavailable":
        state = "unavailable"
        reason = "missing_rate"
    else:
        assert q_val is not None and rate_18 is not None
        cost_24 = token_cost_scaled_24(q_val, rate_18)
        cost_str = format_scaled_24(cost_24)
        if q_state == "partial" or unavail_comp > 0:
            state = "partial"
            known_amount = cost_str
            leaf_known_24 = cost_24
            reason = "partial_embedding_tokens"
        else:
            state = "known"
            amount = cost_str
            leaf_amt_24 = cost_24

    return CostLedgerEntry(
        component_id=category,
        category=category,
        trigger=None,
        scope=scope,
        strategy_id=strategy_id,
        question_id=question_id,
        effective_route=effective_route,
        unit="per_million_tokens",
        event_state=ev_state,
        quantity_state=q_state,
        quantity=q_val,
        quantity_origin=q_orig,
        quantity_by_origin=q_by_orig,
        unavailable_components=unavail_comp,
        execution_source=exec_src,
        provenance_kind="observed_or_estimated_usage",
        rate_or_charge_state=rate_state,
        rate_or_charge=rate_str,
        state=state,
        amount=amount,
        known_amount=known_amount,
        reason=reason,
        _amount_24=leaf_amt_24,
        _known_amount_24=leaf_known_24,
    )


def _evaluate_generation_token_entry(
    *,
    category: str,
    strategy_id: str,
    question_id: str,
    effective_route: str | None,
    generation_attempted: str,
    fact: TokenUsageFact | None,
    execution_source: str,
    pricing: PricingModel,
) -> CostLedgerEntry:
    rate_state, rate_str, rate_18 = _resolve_token_rate(category, pricing)
    if generation_attempted == "false":
        q_state = "not_applicable"
        q_val: int | None = None
        q_orig: str | None = None
    elif generation_attempted == "unknown":
        q_state = "unavailable"
        q_val = None
        q_orig = None
    else:
        if fact is None or fact.state == "unavailable":
            q_state = "unavailable"
            q_val = None
            q_orig = fact.origin if fact is not None else None
        elif fact.state == "not_applicable":
            q_state = "not_applicable"
            q_val = None
            q_orig = None
        else:
            q_state = "known"
            q_val = fact.quantity
            q_orig = fact.origin
    exec_src = (
        fact.execution_source if (fact is not None and fact.execution_source) else execution_source
    )

    amount: str | None = None
    reason: str | None = None
    leaf_amt_24 = 0
    if (
        pricing.schema == CACHE_PRICING_SCHEMA
        and generation_attempted == "true"
        and q_val == 0
        and rate_state == "unavailable"
    ):
        amount = "0"
        state = "known"
    elif rate_state == "excluded":
        state = "unmodeled"
        reason = "excluded_by_pricing_model"
    elif generation_attempted == "false" or q_state == "not_applicable":
        state = "not_applicable"
        reason = "no_generation_attempt"
    elif generation_attempted == "unknown":
        state = "unavailable"
        reason = "unknown_event_occurrence"
    elif q_state == "unavailable":
        state = "unavailable"
        reason = "missing_quantity"
    elif rate_state == "unavailable":
        state = "unavailable"
        reason = "missing_rate"
    else:
        assert q_val is not None and rate_18 is not None
        leaf_amt_24 = token_cost_scaled_24(q_val, rate_18)
        amount = format_scaled_24(leaf_amt_24)
        state = "known"

    return CostLedgerEntry(
        component_id=category,
        category=category,
        trigger=None,
        scope="observation",
        strategy_id=strategy_id,
        question_id=question_id,
        effective_route=effective_route,
        unit="per_million_tokens",
        event_state=generation_attempted,
        quantity_state=q_state,
        quantity=q_val,
        quantity_origin=q_orig,
        quantity_by_origin=None,
        unavailable_components=0,
        execution_source=exec_src,
        provenance_kind="observed_or_estimated_usage",
        rate_or_charge_state=rate_state,
        rate_or_charge=rate_str,
        state=state,
        amount=amount,
        known_amount=None,
        reason=reason,
        _amount_24=leaf_amt_24,
        _known_amount_24=0,
    )


def build_strategy_prep_entries(
    prep: PreparationFact,
    pricing: PricingModel,
    *,
    embedding_execution_source: str | None,
) -> list[CostLedgerEntry]:
    """Emit ``corpus_embeddings`` and ``fixed_preparation`` strategy entries."""
    uses_dense = prep.uses_dense_embeddings or prep.strategy_id == "dense_rag"
    corp_truth = (
        prep.corpus_event_truth if prep.corpus_event_truth is not None else prep.event_truth
    )
    corpus_entry = _evaluate_embedding_entry(
        category="corpus_embeddings",
        scope="strategy_preparation",
        strategy_id=prep.strategy_id,
        question_id=None,
        effective_route=None,
        supported=uses_dense,
        event_truth=corp_truth if uses_dense else None,
        fact=prep.corpus_tokens,
        execution_source=embedding_execution_source if uses_dense else None,
        not_applicable_reason="no_embedding_request_attempted",
        pricing=pricing,
    )
    fixed_entry = _evaluate_fixed_entry(
        category="fixed_preparation",
        trigger="preparation_started",
        scope="strategy_preparation",
        strategy_id=prep.strategy_id,
        question_id=None,
        effective_route=None,
        unit="per_preparation",
        event_state=prep.event_truth,
        not_started_reason="preparation_not_started",
        pricing=pricing,
    )
    return [corpus_entry, fixed_entry]


def build_configured_workload_entry(
    strategy_id: str,
    event_truth: str,
    pricing: PricingModel,
) -> CostLedgerEntry:
    """Emit the single configured-strategy workload infrastructure entry."""
    return _evaluate_fixed_entry(
        category="declared_infrastructure",
        trigger="configured_strategy_workload",
        scope="configured_strategy",
        strategy_id=strategy_id,
        question_id=None,
        effective_route=None,
        unit="per_configured_strategy",
        event_state=event_truth,
        not_started_reason="workload_not_configured",
        pricing=pricing,
    )


def build_observation_entries(
    obs: AdmittedObservation,
    pricing: PricingModel,
    *,
    generation_execution_source: str,
    embedding_execution_source: str | None,
) -> list[CostLedgerEntry]:
    """Emit the 5 canonical observation-owned entries for ``(question_id, strategy_id)``."""
    qid, sid = obs.key
    uses_dense = obs.uses_dense_embeddings or sid == "dense_rag"
    if obs.query_embedding_event_truth is not None:
        qemb_truth: str | None = obs.query_embedding_event_truth
    elif not uses_dense:
        qemb_truth = None
    elif obs.query_embedding_tokens is None or obs.query_embedding_tokens.state == "not_applicable":
        qemb_truth = "false"
    else:
        qemb_truth = "true"

    if obs.cache_usage is None:
        token_facts = {
            "generation_input": obs.prompt_tokens,
            "generation_output": obs.completion_tokens,
        }
    else:
        token_facts = {}
        for category, count in (
            ("generation_input", obs.cache_usage.ordinary),
            ("generation_output", obs.cache_usage.output),
            ("generation_cache_write", obs.cache_usage.write),
            ("generation_cache_read", obs.cache_usage.read),
        ):
            token_facts[category] = TokenUsageFact(
                state="known" if count is not None else "unavailable",
                quantity=count,
                origin="provider_reported" if count is not None else None,
                execution_source=generation_execution_source,
            )
    generation_entries = [
        _evaluate_generation_token_entry(
            category=category,
            strategy_id=sid,
            question_id=qid,
            effective_route=obs.effective_route,
            generation_attempted=obs.generation_attempted,
            fact=fact,
            execution_source=generation_execution_source,
            pricing=pricing,
        )
        for category, fact in token_facts.items()
    ]
    return [
        _evaluate_embedding_entry(
            category="query_embeddings",
            scope="observation",
            strategy_id=sid,
            question_id=qid,
            effective_route=obs.effective_route,
            supported=uses_dense,
            event_truth=qemb_truth,
            fact=obs.query_embedding_tokens,
            execution_source=embedding_execution_source if uses_dense else None,
            not_applicable_reason="query_embedding_not_attempted",
            pricing=pricing,
        ),
        *generation_entries,
        _evaluate_fixed_entry(
            category="declared_infrastructure",
            trigger="query_started",
            scope="observation",
            strategy_id=sid,
            question_id=qid,
            effective_route=obs.effective_route,
            unit="per_query_start",
            event_state=obs.query_started,
            not_started_reason="query_not_started",
            pricing=pricing,
        ),
        _evaluate_fixed_entry(
            category="declared_infrastructure",
            trigger="generation_attempted",
            scope="observation",
            strategy_id=sid,
            question_id=qid,
            effective_route=obs.effective_route,
            unit="per_generation_attempt",
            event_state=obs.generation_attempted,
            not_started_reason="no_generation_attempt",
            pricing=pricing,
        ),
    ]


def canonical_sort_ledger(
    entries: Sequence[CostLedgerEntry],
    strategy_order: Sequence[str],
    question_order: Sequence[str],
) -> tuple[CostLedgerEntry, ...]:
    """Validate ownership uniqueness & entry ceiling and sort entries canonically."""
    if len(entries) < 1 or len(entries) > MAX_LEDGER_ENTRIES:
        raise EconomicsError("ledger: workload exceeds entry limit")
    s_rank = {sid: idx for idx, sid in enumerate(strategy_order)}
    q_rank = {qid: idx for idx, qid in enumerate(question_order)}
    seen_owners: set[tuple[str, str | None, str, str | None, str]] = set()

    def sort_key(e: CostLedgerEntry) -> tuple[int, int, int, int]:
        owner = (e.strategy_id, e.question_id, e.category, e.trigger, e.component_id)
        if owner in seen_owners:
            raise EconomicsError("ledger: duplicate entry owner")
        seen_owners.add(owner)
        si = s_rank.get(e.strategy_id)
        if si is None:
            raise EconomicsError("ledger: unknown strategy owner")
        pair = (e.category, e.component_id)
        if e.question_id is None:
            sub = _STRATEGY_ENTRY_ORDER.get(pair)
            if sub is None:
                raise EconomicsError("ledger: invalid strategy entry")
            return (si, 0, -1, sub)
        qi = q_rank.get(e.question_id)
        sub = _OBS_ENTRY_ORDER.get(pair)
        if qi is None or sub is None:
            raise EconomicsError("ledger: invalid observation entry")
        return (si, 1, qi, sub)

    return tuple(sorted(entries, key=sort_key))


def reduce_subtotal(entries: Sequence[CostLedgerEntry], currency: str) -> Subtotal:
    """Conservatively reduce a finite disjoint list/set of ledger entries."""
    if len(entries) > MAX_LEDGER_ENTRIES:
        raise EconomicsError("ledger: workload exceeds entry limit")
    if not entries:
        return Subtotal(
            state="unavailable",
            known_subtotal=None,
            complete_total=None,
            currency=currency,
            entry_count=0,
            known_count=0,
            partial_count=0,
            unavailable_count=0,
            not_applicable_count=0,
            unmodeled_count=0,
            missing_reasons=(),
            zero_origin=None,
            reason="empty_ledger",
        )

    n_known = 0
    n_partial = 0
    n_unavailable = 0
    n_not_applicable = 0
    n_unmodeled = 0
    subtotal_24 = 0
    reason_counts: dict[str, int] = {}

    for entry in entries:
        st = entry.state
        if st == "known":
            n_known += 1
            subtotal_24 += entry._amount_24
        elif st == "partial":
            n_partial += 1
            subtotal_24 += entry._known_amount_24
            r = entry.reason or "partial_embedding_tokens"
            reason_counts[r] = reason_counts.get(r, 0) + 1
        elif st == "unavailable":
            n_unavailable += 1
            r = entry.reason or "incomplete_workload_cost"
            reason_counts[r] = reason_counts.get(r, 0) + 1
        elif st == "not_applicable":
            n_not_applicable += 1
        elif st == "unmodeled":
            n_unmodeled += 1
        else:
            raise EconomicsError("ledger: invalid entry state")

    if subtotal_24 > MAX_SCALED_24_SUM:
        raise EconomicsError("ledger: monetary sum exceeds finite bound")

    n_total = len(entries)
    n_computable = n_known + n_partial
    n_undetermined = n_partial + n_unavailable
    n_in_scope = n_total - n_unmodeled
    missing = tuple(MissingReasonCount(r, c) for r, c in sorted(reason_counts.items()))

    if n_in_scope == 0:
        return Subtotal(
            state="unmodeled",
            known_subtotal=None,
            complete_total=None,
            currency=currency,
            entry_count=n_total,
            known_count=n_known,
            partial_count=n_partial,
            unavailable_count=n_unavailable,
            not_applicable_count=n_not_applicable,
            unmodeled_count=n_unmodeled,
            missing_reasons=(),
            zero_origin=None,
            reason="all_categories_excluded",
        )
    if n_computable == 0 and n_undetermined == 0:
        return Subtotal(
            state="not_applicable",
            known_subtotal="0",
            complete_total="0",
            currency=currency,
            entry_count=n_total,
            known_count=n_known,
            partial_count=n_partial,
            unavailable_count=n_unavailable,
            not_applicable_count=n_not_applicable,
            unmodeled_count=n_unmodeled,
            missing_reasons=(),
            zero_origin="no_consumption",
            reason="no_applicable_consumption_in_modeled_scope",
        )
    if n_undetermined == 0:
        total_str = format_scaled_24(subtotal_24)
        return Subtotal(
            state="known",
            known_subtotal=total_str,
            complete_total=total_str,
            currency=currency,
            entry_count=n_total,
            known_count=n_known,
            partial_count=n_partial,
            unavailable_count=n_unavailable,
            not_applicable_count=n_not_applicable,
            unmodeled_count=n_unmodeled,
            missing_reasons=(),
            zero_origin="measured_or_zero_price" if subtotal_24 == 0 else None,
            reason=None,
        )
    if n_computable > 0:
        return Subtotal(
            state="partial",
            known_subtotal=format_scaled_24(subtotal_24),
            complete_total=None,
            currency=currency,
            entry_count=n_total,
            known_count=n_known,
            partial_count=n_partial,
            unavailable_count=n_unavailable,
            not_applicable_count=n_not_applicable,
            unmodeled_count=n_unmodeled,
            missing_reasons=missing,
            zero_origin=None,
            reason="incomplete_workload_cost",
        )
    return Subtotal(
        state="unavailable",
        known_subtotal=None,
        complete_total=None,
        currency=currency,
        entry_count=n_total,
        known_count=n_known,
        partial_count=n_partial,
        unavailable_count=n_unavailable,
        not_applicable_count=n_not_applicable,
        unmodeled_count=n_unmodeled,
        missing_reasons=missing,
        zero_origin=None,
        reason="incomplete_workload_cost",
    )


def reduce_cost_summary(
    entries: Sequence[CostLedgerEntry], pricing: PricingModel
) -> CostTotalSummary:
    """Compute a complete six-category reduced summary over ``entries``."""
    base = reduce_subtotal(entries, pricing.currency)
    categories = set(ALL_COST_CATEGORIES)
    if pricing.schema == CACHE_PRICING_SCHEMA:
        categories.update(CACHE_TOKEN_CATEGORIES)
    grouped: dict[str, list[CostLedgerEntry]] = {cat: [] for cat in categories}
    for entry in entries:
        if entry.category not in grouped:
            raise EconomicsError("ledger: unknown cost category")
        grouped[entry.category].append(entry)
    by_category = {
        cat: reduce_subtotal(grouped[cat], pricing.currency) for cat in sorted(categories)
    }
    return CostTotalSummary(
        state=base.state,
        known_subtotal=base.known_subtotal,
        complete_total=base.complete_total,
        currency=base.currency,
        entry_count=base.entry_count,
        known_count=base.known_count,
        partial_count=base.partial_count,
        unavailable_count=base.unavailable_count,
        not_applicable_count=base.not_applicable_count,
        unmodeled_count=base.unmodeled_count,
        missing_reasons=base.missing_reasons,
        zero_origin=base.zero_origin,
        reason=base.reason,
        by_category=MappingProxyType(by_category),
        excluded_categories=pricing.excluded_categories,
        excluded_triggers=pricing.excluded_triggers,
    )


def _scaled_24_from_canonical(text: str) -> int:
    if "." in text:
        whole, frac = text.split(".", 1)
    else:
        whole, frac = text, ""
    return int(whole) * _SCALE_24 + int(frac.ljust(24, "0"))


def observed_cost_prefix(rows: Sequence[Json]) -> dict[str, Json]:
    """Accumulate the known part of costs owned by each scheduled observation."""
    series: dict[str, list[Json]] = {}
    totals: dict[str, int] = {}
    known_counts: dict[str, int] = {}
    missing_counts: dict[str, int] = {}
    for value in rows:
        row = as_object(value)
        sid = as_string(row["strategy_id"])
        costs = as_object(row["cost"])
        points = series.setdefault(sid, [])
        subtotal = costs["known_subtotal"]
        totals[sid] = totals.get(sid, 0) + (
            _scaled_24_from_canonical(as_string(subtotal)) if subtotal is not None else 0
        )
        known_counts[sid] = known_counts.get(sid, 0) + (subtotal is not None)
        missing_counts[sid] = missing_counts.get(sid, 0) + (
            costs["state"] not in ("known", "not_applicable")
        )
        if totals[sid] > MAX_SCALED_24_SUM:
            raise EconomicsError("ledger: cumulative observation cost exceeds finite bound")
        known = format_scaled_24(totals[sid]) if known_counts[sid] else None
        points.append(
            {
                "scheduled": len(points) + 1,
                "known_subtotal": known,
                "complete_total": known if not missing_counts[sid] else None,
                "incomplete_observations": missing_counts[sid],
            }
        )
    return dict(series)


def cps_str(complete_total_24: int, successful_count: int) -> str:
    """Compute canonical 34-significant-digit ROUND_HALF_EVEN CPS isolated from ambient Decimal."""
    if (
        type(complete_total_24) is not int
        or complete_total_24 < 0
        or complete_total_24 > MAX_SCALED_24_SUM
    ):
        raise EconomicsError("economics: invalid cost total for CPS")
    if type(successful_count) is not int or successful_count <= 0:
        raise EconomicsError("economics: CPS requires positive successful_count")
    if complete_total_24 == 0:
        return "0"
    dividend = _EXACT_CPS_CTX.scaleb(
        decimal.Decimal(complete_total_24, context=_EXACT_CPS_CTX),
        decimal.Decimal(-24, context=_EXACT_CPS_CTX),
    )
    quotient = _CPS_CTX.divide(dividend, decimal.Decimal(successful_count, context=_EXACT_CPS_CTX))
    with decimal.localcontext(_EXACT_CPS_CTX):
        raw = format(quotient, "f")
    if "e" in raw or "E" in raw:
        raise EconomicsError("economics: invalid CPS format")
    if "." in raw:
        raw = raw.rstrip("0").rstrip(".")
    return raw or "0"


@dataclass(frozen=True, slots=True)
class CpsSummary:
    """Cost per successful outcome summary decoupled from ledger generation."""

    state: str
    value: str | None
    numerator_cost: str | None
    denominator_successes: int
    zero_successes: bool
    reason: str | None
    missing_reasons: tuple[MissingReasonCount, ...]

    def to_dict(self) -> dict[str, Json]:
        return {
            "state": self.state,
            "value": self.value,
            "numerator_cost": self.numerator_cost,
            "denominator_successes": self.denominator_successes,
            "zero_successes": self.zero_successes,
            "reason": self.reason,
            "missing_reasons": [m.to_dict() for m in self.missing_reasons],
        }


def reduce_cps(cost: CostTotalSummary | Subtotal, successful_count: int) -> CpsSummary:
    """Apply strict conservative precedence over complete cost and success count."""
    if type(successful_count) is not int or successful_count < 0:
        raise EconomicsError("economics: invalid successful count")
    if cost.state not in {"known", "not_applicable"}:
        reason = (
            "unmodeled_workload_cost" if cost.state == "unmodeled" else "incomplete_workload_cost"
        )
        return CpsSummary(
            state="unavailable",
            value=None,
            numerator_cost=None,
            denominator_successes=successful_count,
            zero_successes=(successful_count == 0),
            reason=reason,
            missing_reasons=cost.missing_reasons,
        )
    assert cost.complete_total is not None
    if successful_count == 0:
        return CpsSummary(
            state="undefined",
            value=None,
            numerator_cost=cost.complete_total,
            denominator_successes=0,
            zero_successes=True,
            reason="zero_successful_outcomes",
            missing_reasons=(),
        )
    total_24 = _scaled_24_from_canonical(cost.complete_total)
    return CpsSummary(
        state="known",
        value=cps_str(total_24, successful_count),
        numerator_cost=cost.complete_total,
        denominator_successes=successful_count,
        zero_successes=False,
        reason=None,
        missing_reasons=(),
    )


@dataclass(frozen=True, slots=True)
class PopulationSummary:
    """Evaluator-aligned observation status and outcome population counts."""

    configured: int
    completed: int
    status_counts: Mapping[str, int]
    outcome_counts: Mapping[str, int]
    successful_count: int
    no_reached_route: int | None = None

    def to_dict(self) -> dict[str, Json]:
        out: dict[str, Json] = {
            "configured": self.configured,
            "completed": self.completed,
            "status_counts": dict[str, Json](self.status_counts),
            "outcome_counts": dict[str, Json](self.outcome_counts),
            "successful_count": self.successful_count,
        }
        if self.no_reached_route is not None:
            out["no_reached_route"] = self.no_reached_route
        return out


def reduce_population(
    status_outcome_pairs: Sequence[tuple[str, str]],
    evaluator: str,
    *,
    no_reached_route: int | None = None,
) -> PopulationSummary:
    """Compute zero-inclusive status and evaluator-specific outcome populations."""
    if evaluator == "eval-v1":
        allowed_outcomes = EVAL_V1_OUTCOMES
        success_set = EVAL_V1_SUCCESS_OUTCOMES
    elif evaluator == "eval-v2":
        allowed_outcomes = EVAL_V2_OUTCOMES
        success_set = EVAL_V2_SUCCESS_OUTCOMES
    else:
        raise EconomicsError("evaluation: unsupported evaluator")

    if no_reached_route is not None and (type(no_reached_route) is not int or no_reached_route < 0):
        raise EconomicsError("source: invalid route count")

    statuses = {st: 0 for st in STATUS_ORDER}
    outcomes = {oc: 0 for oc in allowed_outcomes}
    successful = 0
    for status, outcome in status_outcome_pairs:
        if status not in statuses:
            raise EconomicsError("source: invalid observation status")
        if outcome not in outcomes:
            raise EconomicsError("evaluation: invalid observation outcome")
        if status != "completed" and outcome != "not_evaluated":
            raise EconomicsError("evaluation: noncompleted observation claims outcome")
        statuses[status] += 1
        outcomes[outcome] += 1
        if status == "completed" and outcome in success_set:
            successful += 1

    return PopulationSummary(
        configured=len(status_outcome_pairs),
        completed=statuses["completed"],
        status_counts=MappingProxyType(statuses),
        outcome_counts=MappingProxyType(outcomes),
        successful_count=successful,
        no_reached_route=no_reached_route,
    )


def _success_outcomes_for_evaluator(evaluator: str) -> frozenset[str]:
    if evaluator == "eval-v1":
        return EVAL_V1_SUCCESS_OUTCOMES
    if evaluator == "eval-v2":
        return EVAL_V2_SUCCESS_OUTCOMES
    raise EconomicsError("evaluation: unsupported evaluator")


def derive_preparation_truth(
    *,
    strategy_id: str,
    schema: str,
    prep_duration_present: bool,
    prep_duration_origin: str,
    has_query_loop_entry: bool,
    has_later_prep_entry: bool,
    has_earlier_prep_stop: bool,
    dense_prep_status: str | None = None,
    dense_attempted: bool = False,
    hybrid_prep_status: str | None = None,
) -> str:
    """Derive tri-state ``preparation_started`` lifecycle truth with strict contradiction checks."""
    if schema not in {
        "contextra.result/1",
        "contextra.result/2",
        "contextra.result/3",
        CACHE_SCHEMA,
    }:
        raise EconomicsError("source: unsupported result schema")
    if prep_duration_origin not in {"measured", "unavailable", "not_applicable"}:
        raise EconomicsError("source: invalid preparation timing origin")
    if prep_duration_present and prep_duration_origin != "measured":
        raise EconomicsError("source: contradictory preparation timing")
    if not prep_duration_present and prep_duration_origin == "measured":
        raise EconomicsError("source: missing measured preparation timing")

    if strategy_id in ("full_context", "cag"):
        if prep_duration_present or prep_duration_origin == "measured":
            raise EconomicsError("source: full_context cannot record preparation timing")
        if has_earlier_prep_stop and (has_query_loop_entry or has_later_prep_entry):
            raise EconomicsError("source: contradictory strategy progress after earlier stop")
        return "false"

    if strategy_id == "lexical_rag":
        if has_earlier_prep_stop and (
            prep_duration_present or has_query_loop_entry or has_later_prep_entry
        ):
            raise EconomicsError("source: contradictory lexical preparation after earlier stop")
        if has_earlier_prep_stop:
            return "false"
        if has_query_loop_entry or has_later_prep_entry:
            return "true"
        return "unknown"

    if strategy_id == "dense_rag":
        if schema == "contextra.result/1":
            raise EconomicsError("source: dense_rag unsupported in result/1")
        if dense_prep_status not in {"completed", "failed", "interrupted", "skipped"}:
            raise EconomicsError("source: invalid dense preparation status")
        if dense_prep_status == "skipped" and dense_attempted:
            raise EconomicsError("source: skipped dense preparation claims attempt")
        if dense_prep_status == "completed" and not dense_attempted:
            raise EconomicsError("source: completed dense preparation without attempt")
        if dense_prep_status in {"skipped", "interrupted"} and (
            has_query_loop_entry or has_later_prep_entry
        ):
            raise EconomicsError(
                "source: contradictory dense preparation stop with subsequent execution"
            )
        if has_earlier_prep_stop and (
            prep_duration_present
            or has_query_loop_entry
            or has_later_prep_entry
            or dense_attempted
            or dense_prep_status != "skipped"
        ):
            raise EconomicsError("source: contradictory dense preparation after earlier stop")
        if has_earlier_prep_stop:
            return "false"
        if (
            dense_attempted
            or dense_prep_status in {"completed", "failed"}
            or has_query_loop_entry
            or has_later_prep_entry
        ):
            return "true"
        return "unknown"

    if strategy_id == "hybrid":
        if schema not in ("contextra.result/3", CACHE_SCHEMA):
            raise EconomicsError("source: hybrid unsupported outside result/3")
        if hybrid_prep_status not in {"completed", "interrupted", "skipped"}:
            raise EconomicsError("source: invalid hybrid preparation status")
        if hybrid_prep_status in {"skipped", "interrupted"} and (
            has_query_loop_entry or has_later_prep_entry
        ):
            raise EconomicsError(
                "source: contradictory hybrid preparation stop with subsequent execution"
            )
        if hybrid_prep_status == "skipped" and prep_duration_present:
            raise EconomicsError("source: skipped hybrid preparation cannot record measured timing")
        if has_earlier_prep_stop and (
            prep_duration_present
            or has_query_loop_entry
            or has_later_prep_entry
            or hybrid_prep_status != "skipped"
        ):
            raise EconomicsError("source: contradictory hybrid preparation after earlier stop")
        if has_earlier_prep_stop:
            return "false"
        if hybrid_prep_status in {"completed", "interrupted"}:
            return "true"
        return "false"

    raise EconomicsError("source: unsupported strategy id")


def derive_query_started_truth(
    *,
    schema: str,
    strategy_id: str,
    status: str,
    request_attempted: bool,
    failure_stage: str | None = None,
    has_finalized_budget: bool,
    has_built_context_or_trace: bool,
    dense_query_attempted: bool = False,
    hybrid_routing_state: str | None = None,
    prep_loop_stopped: bool = False,
    strictly_after_first_v3_interrupt: bool = False,
    end_to_end_measured: bool = False,
) -> str:
    """Derive conservative ``query_started`` lifecycle truth from schema-specific evidence."""
    if schema not in {
        "contextra.result/1",
        "contextra.result/2",
        "contextra.result/3",
        CACHE_SCHEMA,
    }:
        raise EconomicsError("source: unsupported result schema")
    if status not in STATUS_ORDER:
        raise EconomicsError("source: invalid observation status")
    if status == "completed" and not request_attempted:
        raise EconomicsError("source: completed observation without request attempt")
    if status == "incompatible" and request_attempted:
        raise EconomicsError("source: incompatible observation claims request attempt")
    if hybrid_routing_state is not None and hybrid_routing_state not in {
        "selected",
        "interrupted",
        "not_reached",
    }:
        raise EconomicsError("source: invalid hybrid routing state")

    has_positive_proof = (
        status in {"completed", "incompatible"}
        or request_attempted
        or has_finalized_budget
        or has_built_context_or_trace
        or dense_query_attempted
        or (strategy_id == "hybrid" and hybrid_routing_state in {"selected", "interrupted"})
    )
    has_negative_proof = (
        status == "skipped"
        or prep_loop_stopped
        or failure_stage == "corpus_embedding"
        or (strategy_id == "hybrid" and hybrid_routing_state == "not_reached")
        or (schema in ("contextra.result/3", CACHE_SCHEMA) and strictly_after_first_v3_interrupt)
    )
    if has_positive_proof and has_negative_proof:
        raise EconomicsError("source: contradictory query_started evidence")
    if status == "skipped" and end_to_end_measured:
        raise EconomicsError("source: skipped observation claims end_to_end timing")
    if has_positive_proof:
        return "true"
    if has_negative_proof:
        return "false"
    return "unknown"


def derive_generation_attempted_truth(request_attempted: bool | None) -> str:
    """Convert optional boolean ``request_attempted`` evidence to tri-state truth."""
    if request_attempted is True:
        return "true"
    if request_attempted is False:
        return "false"
    if request_attempted is None:
        return "unknown"
    raise EconomicsError("source: invalid request_attempted value")


@dataclass(frozen=True, slots=True)
class EvaluationBinding:
    """Validated evaluator identity metadata plus strictly private pair outcomes."""

    evaluator: str
    profile_identity: Mapping[str, Json] | None
    evaluation_artifact_identity: Mapping[str, Json] | None
    outcomes_by_pair: Mapping[tuple[str, str], str]

    @property
    def evaluation_source(self) -> str:
        return (
            "recomputed_original_eval_v1"
            if self.evaluator == "eval-v1"
            else "validated_derived_eval_v2"
        )

    def to_dict(self) -> dict[str, Json]:
        return {
            "evaluator": self.evaluator,
            "profile": (
                dict[str, Json](self.profile_identity)
                if self.profile_identity is not None
                else None
            ),
            "evaluation_artifact": (
                dict[str, Json](self.evaluation_artifact_identity)
                if self.evaluation_artifact_identity is not None
                else None
            ),
        }


@dataclass(frozen=True, slots=True)
class HybridReconciliation:
    """Exact disjoint ledger partition tying whole Hybrid cost to route slices."""

    unallocated_strategy: CostTotalSummary
    reached_routes: Mapping[str, CostTotalSummary]
    unreached_observations: CostTotalSummary

    def to_dict(self) -> dict[str, Json]:
        return {
            "unallocated_strategy": self.unallocated_strategy.to_dict(),
            "reached_routes": {k: v.to_dict() for k, v in self.reached_routes.items()},
            "unreached_observations": self.unreached_observations.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class RouteEconomicSummary:
    """Hybrid per-route variable expenditure summary without strategy CPS division."""

    strategy_id: str
    effective_route: str
    population: PopulationSummary
    variable_cost: CostTotalSummary

    def to_dict(self) -> dict[str, Json]:
        return {
            "strategy_id": self.strategy_id,
            "effective_route": self.effective_route,
            "population": self.population.to_dict(),
            "variable_cost": self.variable_cost.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class StrategyEconomicSummary:
    """Whole-strategy economic summary (standalone or whole Hybrid view)."""

    strategy_id: str
    effective_route: str | None
    population: PopulationSummary
    cost: CostTotalSummary
    cps: CpsSummary
    hybrid_reconciliation: HybridReconciliation | None = None

    def to_dict(self) -> dict[str, Json]:
        out: dict[str, Json] = {
            "strategy_id": self.strategy_id,
            "effective_route": self.effective_route,
            "population": self.population.to_dict(),
            "cost": self.cost.to_dict(),
            "cps": self.cps.to_dict(),
        }
        if self.hybrid_reconciliation is not None:
            out["hybrid_reconciliation"] = self.hybrid_reconciliation.to_dict()
        return out


@dataclass(frozen=True, slots=True)
class ObservationEconomicSummary:
    """Per-observation economic and bound evaluator outcome row."""

    question_id: str
    strategy_id: str
    effective_route: str | None
    status: str
    outcome: str
    successful: bool
    cost: CostTotalSummary

    def to_dict(self) -> dict[str, Json]:
        return {
            "question_id": self.question_id,
            "strategy_id": self.strategy_id,
            "effective_route": self.effective_route,
            "status": self.status,
            "outcome": self.outcome,
            "successful": self.successful,
            "cost": self.cost.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class AdmittedEconomicsSource:
    """Validated, source-bound inputs to pure economics derivation."""

    source_identity: Mapping[str, Json]
    dataset_identity: Mapping[str, Json]
    strategies: tuple[str, ...]
    question_order: tuple[str, ...]
    provider_provenance: ProviderProvenance
    embedding_provenance: EmbeddingProvenance | None
    original_pricing_provenance: OriginalPricingProvenance
    generation_execution_source: str
    embedding_execution_source: str | None
    strategy_preparations: Mapping[str, PreparationFact]
    observations: tuple[AdmittedObservation, ...]
    evaluation_binding: EvaluationBinding


def _reduce_hybrid_built(
    prep_entries: Sequence[CostLedgerEntry],
    built_observations: Sequence[tuple[AdmittedObservation, str, list[CostLedgerEntry]]],
    pricing: PricingModel,
    evaluator: str,
) -> tuple[StrategyEconomicSummary, list[RouteEconomicSummary]]:
    for entry in prep_entries:
        if entry.strategy_id != "hybrid" or entry.question_id is not None:
            raise EconomicsError("ledger: invalid hybrid strategy preparation entry")

    by_route: dict[str, list[tuple[AdmittedObservation, str, list[CostLedgerEntry]]]] = {
        "full_context": [],
        "lexical_rag": [],
    }
    unreached: list[tuple[AdmittedObservation, str, list[CostLedgerEntry]]] = []
    for item in built_observations:
        obs, _outcome, _entries = item
        if obs.key[1] != "hybrid":
            raise EconomicsError("ledger: invalid hybrid observation owner")
        if obs.effective_route is None:
            unreached.append(item)
        elif obs.effective_route in by_route:
            by_route[obs.effective_route].append(item)
        else:
            raise EconomicsError("source: invalid hybrid effective route")

    unallocated = reduce_cost_summary(prep_entries, pricing)
    reached_costs: dict[str, CostTotalSummary] = {}
    route_views: list[RouteEconomicSummary] = []
    for route_name in ("full_context", "lexical_rag"):
        subset = by_route[route_name]
        if not subset:
            continue
        route_entries = [entry for _, _, es in subset for entry in es]
        route_cost = reduce_cost_summary(route_entries, pricing)
        route_pop = reduce_population([(obs.status, oc) for obs, oc, _ in subset], evaluator)
        reached_costs[route_name] = route_cost
        route_views.append(
            RouteEconomicSummary(
                strategy_id="hybrid",
                effective_route=route_name,
                population=route_pop,
                variable_cost=route_cost,
            )
        )

    unreached_entries = [entry for _, _, es in unreached for entry in es]
    unreached_summary = reduce_cost_summary(unreached_entries, pricing)
    all_entries = list(prep_entries) + [entry for _, _, es in built_observations for entry in es]
    whole_cost = reduce_cost_summary(all_entries, pricing)
    whole_pop = reduce_population(
        [(obs.status, oc) for obs, oc, _ in built_observations],
        evaluator,
        no_reached_route=len(unreached),
    )
    whole_cps = reduce_cps(whole_cost, whole_pop.successful_count)
    reconciliation = HybridReconciliation(
        unallocated_strategy=unallocated,
        reached_routes=MappingProxyType(reached_costs),
        unreached_observations=unreached_summary,
    )
    return (
        StrategyEconomicSummary(
            strategy_id="hybrid",
            effective_route=None,
            population=whole_pop,
            cost=whole_cost,
            cps=whole_cps,
            hybrid_reconciliation=reconciliation,
        ),
        route_views,
    )


def reduce_hybrid_strategy(
    prep_entries: Sequence[CostLedgerEntry],
    observations_with_outcomes: Sequence[tuple[AdmittedObservation, str]],
    pricing: PricingModel,
    evaluator: str,
    generation_execution_source: str,
    embedding_execution_source: str | None,
) -> tuple[StrategyEconomicSummary, list[RouteEconomicSummary]]:
    """Produce whole Hybrid summary plus reached-route variable summaries without CPS."""
    built = [
        (
            obs,
            outcome,
            build_observation_entries(
                obs,
                pricing,
                generation_execution_source=generation_execution_source,
                embedding_execution_source=embedding_execution_source,
            ),
        )
        for obs, outcome in observations_with_outcomes
    ]
    return _reduce_hybrid_built(prep_entries, built, pricing, evaluator)


def _reduce_standalone_built(
    strategy_id: str,
    prep_entries: Sequence[CostLedgerEntry],
    built_observations: Sequence[tuple[AdmittedObservation, str, list[CostLedgerEntry]]],
    pricing: PricingModel,
    evaluator: str,
) -> StrategyEconomicSummary:
    if strategy_id == "hybrid":
        raise EconomicsError("ledger: standalone reducer rejects hybrid")
    for entry in prep_entries:
        if entry.strategy_id != strategy_id or entry.question_id is not None:
            raise EconomicsError("ledger: invalid strategy preparation owner")
    for obs, _oc, _es in built_observations:
        if obs.key[1] != strategy_id or obs.effective_route is not None:
            raise EconomicsError("ledger: invalid standalone observation owner")
    all_entries = list(prep_entries) + [entry for _, _, es in built_observations for entry in es]
    cost_summary = reduce_cost_summary(all_entries, pricing)
    pop_summary = reduce_population(
        [(obs.status, oc) for obs, oc, _ in built_observations],
        evaluator,
    )
    cps_summary = reduce_cps(cost_summary, pop_summary.successful_count)
    return StrategyEconomicSummary(
        strategy_id=strategy_id,
        effective_route=None,
        population=pop_summary,
        cost=cost_summary,
        cps=cps_summary,
        hybrid_reconciliation=None,
    )


def reduce_standalone_strategy(
    strategy_id: str,
    prep_entries: Sequence[CostLedgerEntry],
    observations_with_outcomes: Sequence[tuple[AdmittedObservation, str]],
    pricing: PricingModel,
    evaluator: str,
    generation_execution_source: str,
    embedding_execution_source: str | None,
) -> StrategyEconomicSummary:
    """Produce a standalone strategy economic summary from admitted preparation and rows."""
    built = [
        (
            obs,
            outcome,
            build_observation_entries(
                obs,
                pricing,
                generation_execution_source=generation_execution_source,
                embedding_execution_source=embedding_execution_source,
            ),
        )
        for obs, outcome in observations_with_outcomes
    ]
    return _reduce_standalone_built(strategy_id, prep_entries, built, pricing, evaluator)


def build_economics_payload(
    admitted: AdmittedEconomicsSource,
    pricing: PricingModel,
) -> dict[str, Json]:
    """Assemble and fingerprint a complete ``contextra.economics/1`` wire document."""
    evaluator = admitted.evaluation_binding.evaluator
    success_set = _success_outcomes_for_evaluator(evaluator)
    if admitted.generation_execution_source not in {
        "offline_fixture",
        "endpoint",
        "simulated_transport",
    }:
        raise EconomicsError("source: invalid generation execution source")
    if admitted.embedding_execution_source not in {
        None,
        "offline_fixture",
        "simulated_transport",
        "endpoint",
    }:
        raise EconomicsError("source: invalid embedding execution source")

    prep_by_strategy: dict[str, list[CostLedgerEntry]] = {}
    all_entries: list[CostLedgerEntry] = []
    for sid in admitted.strategies:
        if sid not in admitted.strategy_preparations:
            raise EconomicsError("source: missing strategy preparation state")
        prep = admitted.strategy_preparations[sid]
        if prep.strategy_id != sid:
            raise EconomicsError("source: mismatched strategy preparation id")
        entries = build_strategy_prep_entries(
            prep,
            pricing,
            embedding_execution_source=admitted.embedding_execution_source,
        ) + [build_configured_workload_entry(sid, "true", pricing)]
        prep_by_strategy[sid] = entries
        all_entries.extend(entries)

    obs_by_strategy: dict[str, list[tuple[AdmittedObservation, str, list[CostLedgerEntry]]]] = {
        sid: [] for sid in admitted.strategies
    }
    row_objs: list[ObservationEconomicSummary] = []
    outcomes_map = admitted.evaluation_binding.outcomes_by_pair
    seen_obs_keys: set[tuple[str, str]] = set()
    q_rank = {qid: idx for idx, qid in enumerate(admitted.question_order)}
    s_rank = {sid: idx for idx, sid in enumerate(admitted.strategies)}

    for obs in admitted.observations:
        qid, sid = obs.key
        if sid not in obs_by_strategy or qid not in q_rank or obs.key in seen_obs_keys:
            raise EconomicsError("source: invalid or duplicate observation key")
        seen_obs_keys.add(obs.key)
        if obs.key not in outcomes_map:
            raise EconomicsError("evaluation: missing observation outcome")
        outcome = outcomes_map[obs.key]
        if obs.status != "completed" and outcome != "not_evaluated":
            raise EconomicsError("evaluation: noncompleted observation claims outcome")
        obs_entries = build_observation_entries(
            obs,
            pricing,
            generation_execution_source=admitted.generation_execution_source,
            embedding_execution_source=admitted.embedding_execution_source,
        )
        all_entries.extend(obs_entries)
        obs_by_strategy[sid].append((obs, outcome, obs_entries))
        row_objs.append(
            ObservationEconomicSummary(
                question_id=qid,
                strategy_id=sid,
                effective_route=obs.effective_route,
                status=obs.status,
                outcome=outcome,
                successful=(obs.status == "completed" and outcome in success_set),
                cost=reduce_cost_summary(obs_entries, pricing),
            )
        )

    expected_count = len(admitted.strategies) * len(admitted.question_order)
    if len(seen_obs_keys) != expected_count or len(outcomes_map) != expected_count:
        raise EconomicsError("source: observation matrix incomplete")

    sorted_ledger = canonical_sort_ledger(all_entries, admitted.strategies, admitted.question_order)
    row_objs.sort(key=lambda r: (q_rank[r.question_id], s_rank[r.strategy_id]))

    summaries_json: list[Json] = []
    for sid in admitted.strategies:
        if sid == "hybrid":
            whole, routes = _reduce_hybrid_built(
                prep_by_strategy[sid], obs_by_strategy[sid], pricing, evaluator
            )
            summaries_json.append(whole.to_dict())
            for rv in routes:
                summaries_json.append(rv.to_dict())
        else:
            summaries_json.append(
                _reduce_standalone_built(
                    sid, prep_by_strategy[sid], obs_by_strategy[sid], pricing, evaluator
                ).to_dict()
            )

    pricing_payload: dict[str, Json] = pricing.to_dict()
    pricing_payload["fingerprint"] = pricing.fingerprint

    cache_aware = admitted.source_identity["schema"] == CACHE_SCHEMA
    unsigned: dict[str, Json] = {
        "schema": CACHE_ECONOMICS_SCHEMA if cache_aware else ECONOMICS_SCHEMA,
        "methods": {
            "economics_method": CACHE_ECONOMICS_METHOD if cache_aware else ECONOMICS_METHOD,
            "arithmetic": "exact-scaled-decimal-1e-24-cps-34-half-even",
            "ledger_model": CACHE_LEDGER_MODEL if cache_aware else "six-category-nonoverlapping-v1",
            "completeness": "conservative-applicability-v1",
            "evaluator": evaluator,
            "normalization": "norm-v1",
            "abstention": "sentinel-exact-v1",
            "evaluation_source": admitted.evaluation_binding.evaluation_source,
        },
        "source": dict[str, Json](admitted.source_identity),
        "dataset": dict[str, Json](admitted.dataset_identity),
        "execution_provenance": {
            "provider": admitted.provider_provenance.to_dict(),
            "embedding": (
                admitted.embedding_provenance.to_dict()
                if admitted.embedding_provenance is not None
                else None
            ),
            "original_pricing_provenance": admitted.original_pricing_provenance.to_dict(),
        },
        "pricing": pricing_payload,
        "evaluation_binding": admitted.evaluation_binding.to_dict(),
        "ledger": [entry.to_dict() for entry in sorted_ledger],
        "rows": [row.to_dict() for row in row_objs],
        "summaries": summaries_json,
        "limitations": list[Json](LIMITATIONS),
    }
    if cache_aware:
        unsigned["observed_cost_prefix"] = observed_cost_prefix([row.to_dict() for row in row_objs])
    return unsigned | {"content_sha256": fingerprint(unsigned)}
