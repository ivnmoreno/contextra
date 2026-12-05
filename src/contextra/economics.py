"""Private single-read source admission and evaluator binding seams for economics."""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from .accounting import ESTIMATOR, estimate
from .anthropic import native_settings
from .cache import CACHE_SCHEMA, CacheUsage
from .config import ConfigError, ExperimentConfig, validate_embedding_config
from .dataset import BUILTIN_DATASETS, Dataset, _validate_economics_dataset
from .economics_model import (
    ALL_COST_CATEGORIES,
    CACHE_ECONOMICS_METHOD,
    CACHE_ECONOMICS_SCHEMA,
    CACHE_LEDGER_MODEL,
    ECONOMICS_METHOD,
    ECONOMICS_SCHEMA,
    EVAL_V1_OUTCOMES,
    EVAL_V2_OUTCOMES,
    LIMITATIONS,
    MAX_TOKEN_QUANTITY,
    STATUS_ORDER,
    AdmittedEconomicsSource,
    AdmittedObservation,
    EmbeddingProvenance,
    EmbeddingUsageFact,
    EvaluationBinding,
    OriginalPricingProvenance,
    PreparationFact,
    ProviderProvenance,
    TokenUsageFact,
    build_economics_payload,
    derive_generation_attempted_truth,
    derive_preparation_truth,
    derive_query_started_truth,
    observed_cost_prefix,
)
from .embeddings import EMBEDDING_MODES, capability_for
from .jsonio import (
    MAX_ECONOMIC_ID_CHARS,
    MAX_ECONOMICS_BYTES,
    MAX_EVALUATION_BYTES,
    MAX_JSON_DEPTH,
    MAX_LEDGER_ENTRIES,
    MAX_PROFILE_BYTES,
    MAX_REPORT_BYTES,
    MAX_SOURCE_BYTES,
    EconomicsError,
    EvaluationError,
    Json,
    _check_canonical_budget,
    _check_economic_id,
    _check_nonbool_int,
    _check_utf8_bytes_budget,
    _loads_bounded_economics_json,
    _read_bounded_bytes,
    as_array,
    as_number,
    as_object,
    as_string,
    canonical,
    fields,
    fingerprint,
    loads,
    nonempty,
)
from .pricing import (
    CACHE_PRICING_SCHEMA,
    CACHE_TOKEN_CATEGORIES,
    PricingModel,
    _parse_pricing,
    validate_pricing,
)
from .providers import CATEGORIES, AuthorizationError, validate_endpoint
from .reference_profile import ReferenceProfile, _validate_economics_profile
from .replay import (
    EvaluationArtifact,
    _validate_bounded_evaluation_artifact,
    _validate_evaluation_payload,
)
from .replay_source import ReplayObservation, ReplaySource, _read_replay_with_data


@dataclass(frozen=True, slots=True, init=False)
class EconomicsArtifact:
    """Validated immutable snapshot of a ``contextra.economics/1`` document."""

    _snapshot: str

    def __init__(self) -> None:
        raise TypeError("EconomicsArtifact must be created with derive_economics or load_economics")

    def to_dict(self) -> dict[str, Json]:
        """Return a freshly parsed mutable JSON object detached from internal state."""
        return as_object(loads(self._snapshot))


def _wrap_economics_artifact(snapshot: str) -> EconomicsArtifact:
    artifact = object.__new__(EconomicsArtifact)
    object.__setattr__(artifact, "_snapshot", snapshot)
    return artifact


def _snapshot(artifact: EconomicsArtifact) -> str:
    return artifact._snapshot


@dataclass(frozen=True, slots=True)
class _AdmittedSourceSeam:
    """Private US1/US2 single-read admission and evaluator binding result."""

    replay: ReplaySource
    raw_data: Mapping[str, Json]
    provider_meta: Mapping[str, Json]
    embedding_meta: Mapping[str, Json] | None
    binding: EvaluationBinding
    provider_provenance: ProviderProvenance
    embedding_provenance: EmbeddingProvenance | None
    generation_execution_source: str
    embedding_execution_source: str | None
    original_pricing_provenance: OriginalPricingProvenance

    @property
    def outcomes_by_pair(self) -> Mapping[tuple[str, str], str]:
        return self.binding.outcomes_by_pair


def _validate_pricing_bindings(
    pricing: PricingModel,
    strategies: tuple[str, ...],
    provider_meta: Mapping[str, Json],
    embedding_meta: Mapping[str, Json] | None,
) -> None:
    validate_pricing(pricing)
    if pricing.basis_kind == "uniform_hypothetical":
        return
    bindings = pricing.bindings
    if bindings is None:
        raise EconomicsError("pricing: missing bindings")

    try:
        prov_kind = as_string(provider_meta["kind"])
        prov_model = as_string(provider_meta["model"])
    except (ValueError, KeyError):
        raise EconomicsError("source: invalid provider provenance") from None

    excluded = frozenset(pricing.excluded_categories)
    if bindings.generation is not None:
        if (
            bindings.generation.provider_kind != prov_kind
            or bindings.generation.model != prov_model
        ):
            raise EconomicsError("pricing: generation binding mismatch")
    elif not {"generation_input", "generation_output"}.issubset(excluded):
        raise EconomicsError("pricing: missing generation binding")

    if "dense_rag" in strategies:
        if embedding_meta is None:
            raise EconomicsError("source: missing dense embedding provenance")
        try:
            emb_kind = as_string(embedding_meta["kind"])
            emb_req = as_string(embedding_meta["requested_model"])
        except (ValueError, KeyError):
            raise EconomicsError("source: invalid embedding provenance") from None
        if bindings.embedding is not None:
            if bindings.embedding.provider_kind != emb_kind or bindings.embedding.model != emb_req:
                raise EconomicsError("pricing: embedding binding mismatch")
        elif not {"corpus_embeddings", "query_embeddings"}.issubset(excluded):
            raise EconomicsError("pricing: missing embedding binding")


def _bind_eval_v1_outcomes(replay: ReplaySource) -> dict[tuple[str, str], str]:
    outcomes: dict[tuple[str, str], str] = {}
    for obs in replay.observations:
        if obs.status != "completed" and obs.legacy_outcome != "not_evaluated":
            raise EconomicsError("evaluation: noncompleted observation claims outcome")
        outcomes[obs.key] = obs.legacy_outcome
    return outcomes


def _bind_eval_v2_outcomes(
    replay: ReplaySource,
    dataset: Dataset,
    profile: ReferenceProfile,
    evaluation: EvaluationArtifact | str | Path,
    *,
    max_eval_bytes: int,
    max_depth: int,
    max_entries: int,
    max_id_chars: int,
) -> EvaluationBinding:
    if isinstance(evaluation, EvaluationArtifact):
        candidate: Json = _validate_bounded_evaluation_artifact(
            evaluation,
            max_bytes=max_eval_bytes,
            max_depth=max_depth,
            max_rows=max_entries,
            max_id_chars=max_id_chars,
        )
    elif isinstance(evaluation, (str, Path)):
        raw_eval = _read_bounded_bytes(
            evaluation, "evaluation", max_eval_bytes, error_cls=EconomicsError
        )
        candidate = _loads_bounded_economics_json(
            raw_eval, "evaluation", max_depth=max_depth, max_array_len=max_entries
        )
    else:
        raise EconomicsError("evaluation: invalid input")

    try:
        verified = _validate_evaluation_payload(candidate, replay, dataset, profile, "eval-v2")
    except (EvaluationError, ValueError, KeyError, TypeError):
        raise EconomicsError("evaluation: invalid input") from None

    verified_dict = verified.to_dict()
    outcomes: dict[tuple[str, str], str] = {}
    obs_status = {obs.key: obs.status for obs in replay.observations}
    for row_raw in as_array(verified_dict["rows"]):
        row = as_object(row_raw)
        key = (as_string(row["question_id"]), as_string(row["strategy_id"]))
        status = as_string(row["status"])
        outcome = as_string(row["outcome"])
        if key in outcomes or obs_status.get(key) != status:
            raise EconomicsError("evaluation: invalid input")
        if status != "completed" and outcome != "not_evaluated":
            raise EconomicsError("evaluation: noncompleted observation claims outcome")
        outcomes[key] = outcome
    if set(outcomes) != set(obs_status):
        raise EconomicsError("evaluation: invalid input")

    return EvaluationBinding(
        evaluator="eval-v2",
        profile_identity=MappingProxyType(
            {
                "schema": profile.schema,
                "profile_id": profile.profile_id,
                "revision": profile.revision,
                "fingerprint": profile.fingerprint,
            }
        ),
        evaluation_artifact_identity=MappingProxyType(
            {
                "schema": as_string(verified_dict["schema"]),
                "content_sha256": as_string(verified_dict["content_sha256"]),
            }
        ),
        outcomes_by_pair=MappingProxyType(outcomes),
    )


def _admit_source_and_binding(
    source: str | Path,
    *,
    dataset: Dataset,
    pricing: PricingModel,
    evaluator: str,
    profile: ReferenceProfile | None = None,
    evaluation: EvaluationArtifact | str | Path | None = None,
    max_source_bytes: int = MAX_SOURCE_BYTES,
    max_eval_bytes: int = MAX_EVALUATION_BYTES,
    max_profile_bytes: int = MAX_PROFILE_BYTES,
    max_depth: int = MAX_JSON_DEPTH,
    max_entries: int = MAX_LEDGER_ENTRIES,
    max_id_chars: int = MAX_ECONOMIC_ID_CHARS,
) -> _AdmittedSourceSeam:
    if evaluator not in {"eval-v1", "eval-v2"}:
        raise EconomicsError("evaluation: unsupported evaluator")
    if evaluator == "eval-v1":
        if profile is not None or evaluation is not None:
            raise EconomicsError("evaluation: profile and evaluation must be omitted for eval-v1")
    else:
        if profile is None or evaluation is None:
            raise EconomicsError("evaluation: eval-v2 requires validated profile and evaluation")

    validate_pricing(pricing)
    _validate_economics_dataset(dataset, max_depth=max_depth, max_id_chars=max_id_chars)
    if evaluator == "eval-v2":
        assert profile is not None
        _validate_economics_profile(
            profile,
            dataset,
            max_bytes=max_profile_bytes,
            max_depth=max_depth,
            max_questions=max_entries,
            max_components=max_entries,
            max_id_chars=max_id_chars,
        )

    raw = _read_bounded_bytes(source, "source", max_source_bytes, error_cls=EconomicsError)
    replay, raw_data = _read_replay_with_data(
        raw,
        dataset,
        economics_mode=True,
        max_depth=max_depth,
        max_entries=max_entries,
        max_id_chars=max_id_chars,
    )
    (
        provider_prov,
        embedding_prov,
        gen_exec_source,
        emb_exec_source,
        orig_pricing_prov,
    ) = _validate_effective_configs_and_provenance(
        raw_data, replay.strategies, max_id_chars=max_id_chars
    )
    try:
        provider_meta = dict(as_object(raw_data["provider"]))
        emb_raw = raw_data.get("embedding")
        embedding_meta: dict[str, Json] | None = (
            dict(as_object(emb_raw)) if emb_raw is not None else None
        )
    except (ValueError, KeyError, TypeError):
        raise EconomicsError("source: invalid provenance metadata") from None

    if (replay.identity.schema == CACHE_SCHEMA) != (pricing.schema == CACHE_PRICING_SCHEMA):
        raise EconomicsError("pricing: cache-aware results require a pricing/2 schedule")
    _validate_pricing_bindings(pricing, replay.strategies, provider_meta, embedding_meta)

    if evaluator == "eval-v1":
        binding = EvaluationBinding(
            evaluator="eval-v1",
            profile_identity=None,
            evaluation_artifact_identity=None,
            outcomes_by_pair=MappingProxyType(_bind_eval_v1_outcomes(replay)),
        )
    else:
        assert profile is not None and evaluation is not None
        binding = _bind_eval_v2_outcomes(
            replay,
            dataset,
            profile,
            evaluation,
            max_eval_bytes=max_eval_bytes,
            max_depth=max_depth,
            max_entries=max_entries,
            max_id_chars=max_id_chars,
        )

    return _AdmittedSourceSeam(
        replay=replay,
        raw_data=MappingProxyType(raw_data),
        provider_meta=MappingProxyType(provider_meta),
        embedding_meta=MappingProxyType(embedding_meta) if embedding_meta is not None else None,
        binding=binding,
        provider_provenance=provider_prov,
        embedding_provenance=embedding_prov,
        generation_execution_source=gen_exec_source,
        embedding_execution_source=emb_exec_source,
        original_pricing_provenance=orig_pricing_prov,
    )


def _admit_source_and_eval_v1(
    source: str | Path,
    *,
    dataset: Dataset,
    pricing: PricingModel,
    profile: ReferenceProfile | None = None,
    evaluation: EvaluationArtifact | str | Path | None = None,
    max_source_bytes: int = MAX_SOURCE_BYTES,
    max_depth: int = MAX_JSON_DEPTH,
    max_entries: int = MAX_LEDGER_ENTRIES,
    max_id_chars: int = MAX_ECONOMIC_ID_CHARS,
) -> _AdmittedSourceSeam:
    return _admit_source_and_binding(
        source,
        dataset=dataset,
        pricing=pricing,
        evaluator="eval-v1",
        profile=profile,
        evaluation=evaluation,
        max_source_bytes=max_source_bytes,
        max_depth=max_depth,
        max_entries=max_entries,
        max_id_chars=max_id_chars,
    )


def _validate_provider_effective_config(effective_cfg: dict[str, Json]) -> None:
    """Validate ``effective_config['provider']`` independently of dataset config per AN-005-03."""
    try:
        prov_cfg = as_object(effective_cfg["provider"])
        kind = as_string(prov_cfg["kind"])
        if kind not in {"offline", "openai_compatible", "anthropic"}:
            raise ValueError("unknown provider.kind")
        fields(prov_cfg, {"kind", "authorize_injected_provider", kind})
        if type(prov_cfg["authorize_injected_provider"]) is not bool:
            raise ValueError("invalid authorize_injected_provider")
        settings = as_object(prov_cfg[kind])
        if kind == "offline":
            fields(settings, {"simulate_missing_usage", "simulate_failure"})
            if type(settings["simulate_missing_usage"]) is not bool:
                raise ValueError("invalid simulate_missing_usage")
            for raw_rule in as_array(settings["simulate_failure"]):
                rule = as_object(raw_rule)
                fields(rule, {"when_question_contains", "category"})
                nonempty(rule["when_question_contains"])
                if rule["category"] not in CATEGORIES:
                    raise ValueError("invalid simulated failure category")
        elif kind == "anthropic":
            if native_settings(settings) != settings:
                raise ValueError("invalid effective native provider settings")
        else:
            fields(
                settings,
                {
                    "base_url",
                    "model",
                    "api_key_env",
                    "timeout_seconds",
                    "authorize_external_requests",
                    "authorize_loopback_http",
                },
            )
            nonempty(settings["model"])
            validate_endpoint(nonempty(settings["base_url"]))
            if settings["api_key_env"] is not None:
                nonempty(settings["api_key_env"])
            if as_number(settings["timeout_seconds"]) <= 0:
                raise ValueError("provider.timeout_seconds must be positive")
            for key in ("authorize_external_requests", "authorize_loopback_http"):
                if type(settings[key]) is not bool:
                    raise ValueError("invalid provider authorization flag")
    except (AuthorizationError, ValueError, KeyError, TypeError):
        raise EconomicsError("source: invalid effective provider configuration") from None


def _validate_embedding_effective_config(effective_cfg: dict[str, Json]) -> None:
    """Validate ``effective_config['embedding']`` against config rules."""
    try:
        emb_cfg = as_object(effective_cfg["embedding"])
        normalized = validate_embedding_config(emb_cfg)
        if canonical(normalized) != canonical(emb_cfg):
            raise ValueError("non-canonical effective embedding configuration")
    except EconomicsError:
        raise EconomicsError("source: invalid effective embedding configuration") from None
    except (AuthorizationError, ConfigError, ValueError, KeyError, TypeError):
        raise EconomicsError("source: invalid effective embedding configuration") from None


def _validate_effective_configs_and_provenance(
    raw_data: Mapping[str, Json],
    strategies: tuple[str, ...],
    *,
    max_id_chars: int = MAX_ECONOMIC_ID_CHARS,
) -> tuple[
    ProviderProvenance, EmbeddingProvenance | None, str, str | None, OriginalPricingProvenance
]:
    try:
        experiment = as_object(raw_data["experiment"])
        effective_cfg = as_object(experiment["effective_config"])
        ds_cfg = as_object(effective_cfg["dataset"])
        saved_prov = as_object(raw_data["provider"])
    except (ValueError, KeyError, TypeError):
        raise EconomicsError("source: invalid experiment provenance") from None

    _validate_provider_effective_config(effective_cfg)

    if set(ds_cfg.keys()) == {"builtin"}:
        try:
            builtin_name = nonempty(ds_cfg["builtin"])
        except ValueError:
            raise EconomicsError("source: invalid effective dataset configuration") from None
        if builtin_name not in BUILTIN_DATASETS:
            raise EconomicsError("source: invalid effective dataset configuration")
    elif dict(ds_cfg) != {"source": "external_directory"}:
        raise EconomicsError("source: invalid effective dataset configuration")

    try:
        parsed_cfg = ExperimentConfig(canonical(effective_cfg))
        expected_prov = parsed_cfg.provider_identity.to_dict()
    except (ConfigError, ValueError, TypeError, KeyError):
        raise EconomicsError("source: invalid effective provider configuration") from None

    if canonical(expected_prov) != canonical(saved_prov):
        raise EconomicsError("source: inconsistent provider provenance")

    prov_kind = as_string(saved_prov["kind"])
    prov_name = as_string(saved_prov["name"])
    prov_model = as_string(saved_prov["model"])
    prov_label = as_string(saved_prov["label"])
    expected_label = (
        "deterministic_offline_test_provider" if prov_kind == "offline" else "real_endpoint"
    )
    if (
        prov_kind not in {"offline", "openai_compatible", "anthropic"}
        or prov_label != expected_label
    ):
        raise EconomicsError("source: invalid provider provenance")
    for ident in (prov_kind, prov_name, prov_model, prov_label):
        _check_economic_id(ident, "source", max_chars=max_id_chars)
    if "://" in prov_model or "://" in prov_name or "://" in prov_label:
        raise EconomicsError("source: invalid provider metadata")
    simulated_transport = raw_data.get("generation_execution_source") == "simulated_transport"
    gen_exec_source = (
        "offline_fixture"
        if prov_kind == "offline"
        else "simulated_transport"
        if simulated_transport
        else "endpoint"
    )
    provider_prov = ProviderProvenance(
        kind=prov_kind,
        name=prov_name,
        model=prov_model,
        label=prov_label,
        simulated=(prov_kind == "offline" or simulated_transport),
    )

    embedding_prov: EmbeddingProvenance | None = None
    emb_exec_source: str | None = None
    if "dense_rag" in strategies:
        _validate_embedding_effective_config(effective_cfg)
        try:
            saved_emb = as_object(raw_data["embedding"])
            emb_id = parsed_cfg.embedding_identity.to_dict()
        except (ValueError, KeyError, TypeError):
            raise EconomicsError("source: missing dense embedding provenance") from None
        for key in ("kind", "name", "requested_model", "endpoint"):
            if saved_emb.get(key) != emb_id.get(key):
                raise EconomicsError("source: inconsistent embedding provenance")
        if saved_emb.get("fixture") is not emb_id["fixture"]:
            raise EconomicsError("source: inconsistent embedding fixture flag")
        if canonical(saved_emb.get("settings")) != canonical(emb_id["settings"]):
            raise EconomicsError("source: inconsistent embedding settings")
        emb_kind = as_string(saved_emb["kind"])
        emb_fixture = saved_emb["fixture"]
        if (
            emb_kind not in {"offline", "ollama", "openrouter", "perplexity"}
            or type(emb_fixture) is not bool
        ):
            raise EconomicsError("source: invalid embedding provenance")
        if emb_kind == "offline" and not emb_fixture:
            raise EconomicsError("source: offline embedding must mark fixture")
        if emb_kind != "offline" and emb_fixture:
            raise EconomicsError("source: non-offline embedding must not mark fixture")
        req_model = as_string(saved_emb["requested_model"])
        resolved_raw = saved_emb.get("resolved_model")
        resolved_model = as_string(resolved_raw) if isinstance(resolved_raw, str) else None
        _check_economic_id(emb_kind, "source", max_chars=max_id_chars)
        _check_economic_id(req_model, "source", max_chars=max_id_chars)
        if "://" in req_model:
            raise EconomicsError("source: invalid embedding metadata")
        if resolved_model is not None:
            _check_economic_id(resolved_model, "source", max_chars=max_id_chars)
            if "://" in resolved_model:
                raise EconomicsError("source: invalid embedding metadata")
        emb_mode: str | None = None
        if emb_kind in {"openrouter", "perplexity"}:
            raw_sim = saved_emb.get("simulated")
            raw_mode = saved_emb.get("mode")
            emb_cfg_obj = as_object(effective_cfg["embedding"])
            try:
                cap = capability_for(emb_kind, req_model)
            except ValueError:
                raise EconomicsError("source: invalid remote embedding capability") from None
            if (
                type(raw_sim) is not bool
                or not isinstance(raw_mode, str)
                or raw_mode not in EMBEDDING_MODES
                or raw_mode not in cap.modes
                or raw_mode != emb_cfg_obj.get("mode")
            ):
                raise EconomicsError("source: invalid remote embedding provenance")
            emb_simulated = raw_sim
            emb_mode = raw_mode
            emb_exec_source = "simulated_transport" if emb_simulated else "endpoint"
            if saved_emb.get("execution_source") != emb_exec_source:
                raise EconomicsError("source: inconsistent remote embedding execution source")
        else:
            emb_simulated = emb_kind == "offline"
            emb_exec_source = "offline_fixture" if emb_kind == "offline" else "endpoint"
        embedding_prov = EmbeddingProvenance(
            kind=emb_kind,
            requested_model=req_model,
            resolved_model=resolved_model,
            fixture=emb_fixture,
            simulated=emb_simulated,
            mode=emb_mode,
            execution_source=emb_exec_source if emb_kind in {"openrouter", "perplexity"} else None,
        )

    orig_gen_id: str | None = None
    raw_gen_p = effective_cfg.get("pricing")
    if isinstance(raw_gen_p, dict):
        pid = raw_gen_p.get("pricing_id")
        if isinstance(pid, str):
            _check_economic_id(pid, "source", max_chars=max_id_chars)
            orig_gen_id = pid
    orig_emb_id: str | None = None
    raw_emb_p = effective_cfg.get("embedding_pricing")
    if isinstance(raw_emb_p, dict):
        epid = raw_emb_p.get("pricing_id")
        if isinstance(epid, str):
            _check_economic_id(epid, "source", max_chars=max_id_chars)
            orig_emb_id = epid
    any_saved = orig_gen_id is not None or orig_emb_id is not None
    if not any_saved:
        emb_prep_raw = raw_data.get("embedding_preparation")
        if isinstance(emb_prep_raw, dict) and "cost" in emb_prep_raw:
            emb_cost = emb_prep_raw["cost"]
            if isinstance(emb_cost, dict) and "value" in emb_cost:
                any_saved = True
        if not any_saved:
            for obs_raw in as_array(raw_data["observations"]):
                obs_obj = as_object(obs_raw)
                cost_obj = as_object(obs_obj["cost"])
                if "value" in as_object(cost_obj["total"]):
                    any_saved = True
                    break
    orig_pricing_prov = OriginalPricingProvenance(
        generation_pricing_id=orig_gen_id,
        embedding_pricing_id=orig_emb_id,
        any_saved_cost_present=any_saved,
    )
    return provider_prov, embedding_prov, gen_exec_source, emb_exec_source, orig_pricing_prov


def _validate_context_token_record(
    rec: dict[str, Json],
    *,
    built_established: bool,
    not_built_established: bool,
    expected_context_text: str | None,
) -> None:
    """Validate strict grammar, bounds, and delivery consistency for ``tokens.context``."""
    try:
        origin = as_string(rec["origin"])
    except (ValueError, KeyError, TypeError):
        raise EconomicsError("source: invalid context token origin") from None

    if "value" in rec:
        try:
            fields(rec, {"value", "origin", "scope", "method"})
        except ValueError:
            raise EconomicsError("source: invalid context token record") from None
        if origin != "estimated" or rec["scope"] != "context_size" or rec["method"] != ESTIMATOR:
            raise EconomicsError("source: invalid context token provenance")
        val = _check_nonbool_int(
            rec["value"], "source: context tokens", minimum=0, maximum=MAX_TOKEN_QUANTITY
        )
        if not_built_established:
            raise EconomicsError("source: context estimate without built context")
        if expected_context_text is not None and val != estimate(expected_context_text):
            raise EconomicsError("source: context estimate disagrees with delivered context")
        return

    try:
        fields(rec, {"origin", "reason"})
        nonempty(rec["reason"])
    except ValueError:
        raise EconomicsError("source: invalid missing context token record") from None
    if origin != "unavailable":
        raise EconomicsError("source: missing context must mark unavailable")
    if built_established:
        raise EconomicsError("source: built context lacks token estimate")


def _parse_generation_token_fact(
    rec: dict[str, Json],
    *,
    role: str,
    schema: str,
    status: str,
    request_attempted: bool,
    has_finalized_budget: bool,
    budget_prompt_tokens: int | None,
    has_built_context_or_trace: bool,
    answer: str | None,
    gen_exec_source: str,
) -> TokenUsageFact:
    try:
        origin = as_string(rec["origin"])
    except (ValueError, KeyError, TypeError):
        raise EconomicsError("source: invalid generation token origin") from None

    if "value" in rec:
        val = _check_nonbool_int(
            rec["value"], f"source: {role} tokens", minimum=0, maximum=MAX_TOKEN_QUANTITY
        )
        scope = rec.get("scope")
        if scope == "attempted_request":
            if not request_attempted:
                raise EconomicsError("source: attempted token usage without request attempt")
            if role == "prompt" and not has_finalized_budget:
                raise EconomicsError("source: attempted generation requires finalized budget")
            if origin == "provider_reported":
                try:
                    fields(rec, {"value", "origin", "scope", "source"})
                except ValueError:
                    raise EconomicsError("source: invalid provider token record") from None
                if rec["source"] != gen_exec_source:
                    raise EconomicsError("source: token execution source mismatch")
            elif origin == "estimated":
                try:
                    fields(rec, {"value", "origin", "scope", "method"})
                except ValueError:
                    raise EconomicsError("source: invalid estimated token record") from None
                if rec["method"] != ESTIMATOR:
                    raise EconomicsError("source: invalid token estimator method")
                if role == "prompt" and budget_prompt_tokens is not None:
                    if val != budget_prompt_tokens:
                        raise EconomicsError("source: estimated prompt disagrees with budget")
                if role == "completion":
                    if answer is None or val != estimate(answer):
                        raise EconomicsError("source: estimated completion disagrees with answer")
            else:
                raise EconomicsError("source: invalid attempted token origin")
            return TokenUsageFact(
                state="known",
                quantity=val,
                origin=origin,
                execution_source=gen_exec_source,
            )

        if scope == "not_submitted" and role == "prompt":
            try:
                fields(rec, {"value", "origin", "scope", "method"})
            except ValueError:
                raise EconomicsError("source: invalid non-submitted prompt token record") from None
            if request_attempted or origin != "estimated" or rec["method"] != ESTIMATOR:
                raise EconomicsError("source: invalid non-submitted prompt token provenance")
            if status == "completed":
                raise EconomicsError("source: completed observation cannot have unsubmitted prompt")
            if has_finalized_budget:
                assert budget_prompt_tokens is not None
                if val != budget_prompt_tokens:
                    raise EconomicsError("source: estimated prompt disagrees with budget")
            else:
                allow_unfinalized_render_interrupt = (
                    schema in {"contextra.result/1", "contextra.result/2"}
                    and status not in {"completed", "incompatible", "skipped"}
                    and has_built_context_or_trace
                )
                if not allow_unfinalized_render_interrupt:
                    raise EconomicsError(
                        "source: prompt estimate present without built/budget proof"
                    )
            return TokenUsageFact(
                state="not_applicable",
                quantity=None,
                origin=None,
                execution_source=gen_exec_source,
            )
        raise EconomicsError("source: invalid token scope")

    try:
        fields(rec, {"origin", "reason"})
        nonempty(rec["reason"])
    except ValueError:
        raise EconomicsError("source: invalid missing token record") from None
    if role == "prompt" and has_finalized_budget:
        raise EconomicsError("source: finalized budget requires numeric prompt tokens")
    if role == "completion" and answer is not None:
        raise EconomicsError("source: retained answer requires numeric completion tokens")
    if origin == "not_applicable":
        if request_attempted:
            raise EconomicsError("source: attempted observation cannot mark token not_applicable")
        return TokenUsageFact(
            state="not_applicable",
            quantity=None,
            origin=None,
            execution_source=gen_exec_source,
        )
    if origin == "unavailable":
        if not request_attempted:
            raise EconomicsError("source: unattempted observation cannot mark usage unavailable")
        return TokenUsageFact(
            state="unavailable",
            quantity=None,
            origin=None,
            execution_source=gen_exec_source,
        )
    raise EconomicsError("source: invalid missing token origin")


def _parse_embedding_usage_fact(
    raw_tokens: Json,
    *,
    attempted: bool,
    items_attempted: int | None,
    items_completed: int | None,
    emb_exec_source: str,
) -> EmbeddingUsageFact:
    try:
        tok = as_object(raw_tokens)
        origin = as_string(tok["origin"])
    except (ValueError, KeyError, TypeError):
        raise EconomicsError("source: invalid embedding token record") from None

    if "value" in tok:
        try:
            fields(
                tok,
                {"by_origin", "completeness", "origin", "unavailable_components", "unit", "value"},
                {"method", "source"},
            )
        except ValueError:
            raise EconomicsError("source: invalid measured embedding token record") from None
        if not attempted or tok["unit"] != "tokens":
            raise EconomicsError("source: invalid measured embedding token state")
        completeness = as_string(tok["completeness"])
        if completeness == "complete":
            state = "known"
        elif completeness == "partial":
            state = "partial"
        else:
            raise EconomicsError("source: invalid embedding token completeness")
        val = _check_nonbool_int(
            tok["value"],
            "source: embedding token quantity",
            minimum=0,
            maximum=MAX_TOKEN_QUANTITY,
        )
        unavail = _check_nonbool_int(
            tok["unavailable_components"],
            "source: unavailable embedding components",
            minimum=0,
            maximum=MAX_TOKEN_QUANTITY,
        )
        raw_by_origin = as_object(tok["by_origin"])
        by_origin: dict[str, int] = {}
        for k, v in raw_by_origin.items():
            if k not in {"estimated", "provider_reported"}:
                raise EconomicsError("source: invalid embedding origin key")
            iv = _check_nonbool_int(
                v,
                "source: embedding origin count",
                minimum=0,
                maximum=MAX_TOKEN_QUANTITY,
            )
            by_origin[k] = iv
        if "estimated" in by_origin:
            if tok.get("method") != ESTIMATOR:
                raise EconomicsError("source: invalid embedding token estimator method")
        elif "method" in tok:
            raise EconomicsError("source: unexpected method on provider_reported embedding tokens")
        if "provider_reported" in by_origin:
            if (
                emb_exec_source not in {"endpoint", "simulated_transport"}
                or tok.get("source") != emb_exec_source
            ):
                raise EconomicsError("source: invalid provider_reported embedding source")
        elif "source" in tok:
            raise EconomicsError("source: unexpected source on estimated embedding tokens")
        return EmbeddingUsageFact(
            state=state,
            quantity=val,
            origin=origin,
            quantity_by_origin=by_origin,
            unavailable_components=unavail,
            execution_source=emb_exec_source,
        )

    if origin == "not_applicable":
        try:
            fields(tok, {"origin", "reason"})
            nonempty(tok["reason"])
        except ValueError:
            raise EconomicsError("source: invalid missing embedding token record") from None
        if attempted:
            raise EconomicsError("source: attempted embedding marked not_applicable")
        return EmbeddingUsageFact(
            state="not_applicable",
            quantity=None,
            origin=None,
            quantity_by_origin=None,
            unavailable_components=0,
            execution_source=emb_exec_source,
        )
    if origin == "unavailable":
        try:
            fields(tok, {"origin", "reason", "unavailable_components"})
            nonempty(tok["reason"])
        except ValueError:
            raise EconomicsError("source: invalid missing embedding token record") from None
        if not attempted:
            raise EconomicsError("source: unattempted embedding marked unavailable")
        unavail = _check_nonbool_int(
            tok["unavailable_components"],
            "source: unavailable embedding components",
            minimum=1,
            maximum=MAX_TOKEN_QUANTITY,
        )
        return EmbeddingUsageFact(
            state="unavailable",
            quantity=None,
            origin=None,
            quantity_by_origin=None,
            unavailable_components=unavail,
            execution_source=emb_exec_source,
        )
    raise EconomicsError("source: invalid missing embedding token origin")


def _row_has_query_proof(schema: str, sid: str, row: Mapping[str, Json]) -> tuple[bool, bool, bool]:
    status = as_string(row["status"])
    attempted = row["request_attempted"] is True
    budget = as_object(row.get("budget_check", {}))
    has_finalized_budget = "compatible" in budget
    delivery = as_object(row.get("delivered_context", {}))
    trace = as_object(row.get("trace", {}))
    has_trace = bool(trace) and trace.get("origin") not in {"not_applicable", "unavailable"}
    has_segments = bool(as_array(delivery["segments"])) if "segments" in delivery else False
    has_context_or_trace = has_segments or ("text" in delivery) or has_trace
    emb = as_object(row["embedding"]) if "embedding" in row else None
    dense_attempted = sid == "dense_rag" and emb is not None and emb.get("attempted") is True
    routing = (
        as_object(row["routing"])
        if (schema in ("contextra.result/3", CACHE_SCHEMA) and sid == "hybrid")
        else None
    )
    routing_started = routing is not None and routing.get("state") in {"selected", "interrupted"}
    proved = (
        status in {"completed", "failed", "incompatible"}
        or attempted
        or has_finalized_budget
        or has_context_or_trace
        or dense_attempted
        or routing_started
    )
    return proved, has_finalized_budget, has_context_or_trace


def _expected_context_text(
    *,
    sid: str,
    row: Mapping[str, Json],
    replay: ReplaySource,
    replay_obs: ReplayObservation,
    documents: Mapping[str, str],
) -> str | None:
    """Return retained or exact reconstructible delivered context text when available."""
    delivery = as_object(row.get("delivered_context", {}))
    if "text" in delivery:
        return as_string(delivery["text"])
    segments = replay_obs.delivered_segments
    if segments is None:
        return None
    if replay_obs.ranking is not None and all(s.passage_id is not None for s in segments):
        return "\n\n".join(
            f"[PASSAGE document={s.document_id} "
            f"position={replay.passages[s.passage_id].position}]\n"
            f"{documents[s.document_id][s.char_start : s.char_end]}\n[/PASSAGE]"
            for s in segments
            if s.passage_id is not None
        )
    trace = as_object(row.get("trace", {}))
    is_full = sid in ("full_context", "cag") or (
        sid == "hybrid" and replay_obs.effective_route == "full_context"
    )
    if (
        is_full
        and {"strategy", "document_order", "documents_delivered", "documents_in_corpus"}
        <= trace.keys()
        and trace.get("strategy") == ("cag" if sid == "cag" else "full_context")
        and all(s.passage_id is None for s in segments)
    ):
        return "\n\n".join(
            f"[DOCUMENT id={s.document_id}]\n"
            f"{documents[s.document_id][s.char_start : s.char_end]}\n[/DOCUMENT]"
            for s in segments
        )
    return None


_BASE_TIMING_KEYS = frozenset({"end_to_end_ms", "retrieval_ms", "generation_ms"})
_DENSE_TIMING_KEYS = _BASE_TIMING_KEYS | frozenset({"query_embedding_ms", "similarity_search_ms"})
_HYBRID_TIMING_KEYS = _BASE_TIMING_KEYS | frozenset({"routing_ms"})


def _validate_timing_entry(raw: Json, *, context: str) -> str:
    """Validate one timing object and return its origin (measured/unavailable/not_applicable)."""
    try:
        entry = as_object(raw)
        if "value" in entry:
            fields(entry, {"value", "origin"})
            if entry["origin"] != "measured" or as_number(entry["value"]) < 0:
                raise ValueError("invalid measured timing")
            return "measured"
        fields(entry, {"origin", "reason"})
        nonempty(entry["reason"])
        origin = as_string(entry["origin"])
        if origin not in {"unavailable", "not_applicable"}:
            raise ValueError("invalid missing timing origin")
        return origin
    except (ValueError, KeyError, TypeError):
        raise EconomicsError(context) from None


def _validate_observation_timings(raw: Json, *, schema: str, strategy_id: str, status: str) -> bool:
    """Validate observation timing schema and entries before inspecting measured values."""
    expected_keys = _BASE_TIMING_KEYS
    if strategy_id == "dense_rag" and schema != "contextra.result/1":
        expected_keys = _DENSE_TIMING_KEYS
    elif strategy_id == "hybrid" and schema in ("contextra.result/3", CACHE_SCHEMA):
        expected_keys = _HYBRID_TIMING_KEYS
    try:
        timings = as_object(raw)
        fields(timings, expected_keys, {"inter_request_ns"} if schema == CACHE_SCHEMA else set())
    except (ValueError, KeyError, TypeError):
        raise EconomicsError("source: invalid observation timings") from None

    end_to_end_measured = False
    for key in sorted(expected_keys):
        origin = _validate_timing_entry(
            timings[key], context="source: invalid observation timing entry"
        )
        measured = origin == "measured"
        if status == "skipped" and measured:
            raise EconomicsError("source: skipped observation claims measured timing")
        if key == "end_to_end_ms":
            end_to_end_measured = measured
    return end_to_end_measured


def _build_admitted_source(
    source: str | Path,
    *,
    dataset: Dataset,
    pricing: PricingModel,
    evaluator: str,
    profile: ReferenceProfile | None = None,
    evaluation: EvaluationArtifact | str | Path | None = None,
    max_source_bytes: int = MAX_SOURCE_BYTES,
    max_eval_bytes: int = MAX_EVALUATION_BYTES,
    max_profile_bytes: int = MAX_PROFILE_BYTES,
    max_depth: int = MAX_JSON_DEPTH,
    max_entries: int = MAX_LEDGER_ENTRIES,
    max_id_chars: int = MAX_ECONOMIC_ID_CHARS,
) -> AdmittedEconomicsSource:
    seam = _admit_source_and_binding(
        source,
        dataset=dataset,
        pricing=pricing,
        evaluator=evaluator,
        profile=profile,
        evaluation=evaluation,
        max_source_bytes=max_source_bytes,
        max_eval_bytes=max_eval_bytes,
        max_profile_bytes=max_profile_bytes,
        max_depth=max_depth,
        max_entries=max_entries,
        max_id_chars=max_id_chars,
    )
    raw_data = seam.raw_data
    replay = seam.replay
    schema = replay.identity.schema
    strategies = replay.strategies
    provider_prov = seam.provider_provenance
    embedding_prov = seam.embedding_provenance
    gen_exec_source = seam.generation_execution_source
    emb_exec_source = seam.embedding_execution_source
    orig_pricing_prov = seam.original_pricing_provenance

    question_order = tuple(q.id for q in dataset.questions)
    documents = {doc.id: doc.text for doc in dataset.corpus}
    try:
        strat_prep_ms = as_object(raw_data["strategy_preparation_ms"])
        raw_observations = [as_object(r) for r in as_array(raw_data["observations"])]
    except (ValueError, KeyError, TypeError):
        raise EconomicsError("source: invalid source metadata structure") from None

    rows_by_pair: dict[tuple[str, str], dict[str, Json]] = {}
    rows_by_strategy: dict[str, list[dict[str, Json]]] = {sid: [] for sid in strategies}
    for row in raw_observations:
        qid = as_string(row["question_id"])
        sid = as_string(row["strategy_id"])
        rows_by_pair[(qid, sid)] = row
        rows_by_strategy[sid].append(row)

    dense_prep_status: str | None = None
    dense_attempted = False
    dense_corpus_fact: EmbeddingUsageFact | None = None
    if "dense_rag" in strategies:
        try:
            emb_prep = as_object(raw_data["embedding_preparation"])
            emb_prep_timings = as_object(raw_data["embedding_preparation_timings"])
            fields(emb_prep_timings, {"segmentation_ms", "corpus_embedding_ms"})
            dense_prep_status = as_string(emb_prep["status"])
        except (ValueError, KeyError, TypeError):
            raise EconomicsError("source: invalid embedding preparation timings") from None
        seg_origin = _validate_timing_entry(
            emb_prep_timings["segmentation_ms"],
            context="source: invalid embedding preparation timings",
        )
        corp_origin = _validate_timing_entry(
            emb_prep_timings["corpus_embedding_ms"],
            context="source: invalid embedding preparation timings",
        )
        if type(emb_prep.get("attempted")) is not bool:
            raise EconomicsError("source: invalid dense preparation attempted flag")
        dense_attempted = emb_prep["attempted"] is True
        try:
            batches_att_raw = emb_prep["batches_attempted"]
            batches_comp_raw = emb_prep["batches_completed"]
            items_att_raw = emb_prep["items_attempted"]
            items_comp_raw = emb_prep["items_completed"]
            emb_prep_tokens_raw = emb_prep["tokens"]
        except KeyError:
            raise EconomicsError("source: invalid embedding preparation metadata") from None
        batches_att = _check_nonbool_int(
            batches_att_raw,
            "source: batches_attempted",
            minimum=0,
            maximum=MAX_TOKEN_QUANTITY,
        )
        batches_comp = _check_nonbool_int(
            batches_comp_raw,
            "source: batches_completed",
            minimum=0,
            maximum=MAX_TOKEN_QUANTITY,
        )
        items_att = _check_nonbool_int(
            items_att_raw,
            "source: items_attempted",
            minimum=0,
            maximum=MAX_TOKEN_QUANTITY,
        )
        items_comp = _check_nonbool_int(
            items_comp_raw,
            "source: items_completed",
            minimum=0,
            maximum=MAX_TOKEN_QUANTITY,
        )
        if dense_prep_status == "skipped" and (
            dense_attempted
            or batches_att > 0
            or batches_comp > 0
            or items_att > 0
            or items_comp > 0
            or seg_origin == "measured"
            or corp_origin == "measured"
        ):
            raise EconomicsError("source: skipped dense preparation claims work or timing")
        if items_att > 0 and not dense_attempted:
            raise EconomicsError("source: items_attempted without attempt")
        if seam.embedding_provenance is not None and seam.embedding_provenance.mode == "contextual":
            try:
                grp_att_raw = emb_prep["groups_attempted"]
                grp_comp_raw = emb_prep["groups_completed"]
            except KeyError:
                raise EconomicsError("source: missing contextual group counts") from None
            grp_att = _check_nonbool_int(
                grp_att_raw, "source: groups_attempted", minimum=0, maximum=MAX_TOKEN_QUANTITY
            )
            grp_comp = _check_nonbool_int(
                grp_comp_raw, "source: groups_completed", minimum=0, maximum=MAX_TOKEN_QUANTITY
            )
            if (
                grp_comp > grp_att
                or grp_att > items_att
                or grp_comp > items_comp
                or (grp_att == 0) != (batches_att == 0)
                or (grp_comp == 0) != (batches_comp == 0)
                or (dense_prep_status == "skipped" and grp_att > 0)
            ):
                raise EconomicsError("source: invalid contextual group counts")
        assert emb_exec_source is not None
        dense_corpus_fact = _parse_embedding_usage_fact(
            emb_prep_tokens_raw,
            attempted=dense_attempted,
            items_attempted=items_att,
            items_completed=items_comp,
            emb_exec_source=emb_exec_source,
        )

    hybrid_prep_status: str | None = None
    if "hybrid" in strategies:
        try:
            hyb_prep = as_object(raw_data["hybrid_preparation"])
            hybrid_prep_status = as_string(hyb_prep["status"])
        except (ValueError, KeyError, TypeError):
            raise EconomicsError("source: invalid hybrid preparation metadata") from None

    try:
        fields(strat_prep_ms, set(strategies))
    except ValueError:
        raise EconomicsError("source: invalid strategy_preparation_ms keys") from None

    prep_ms_info: dict[str, tuple[bool, str]] = {}
    entered_query_loop: dict[str, bool] = {}
    for sid in strategies:
        ms_origin = _validate_timing_entry(
            strat_prep_ms[sid], context="source: invalid preparation timing"
        )
        prep_ms_info[sid] = (ms_origin == "measured", ms_origin)
        entered_query_loop[sid] = any(
            _row_has_query_proof(schema, sid, row)[0] for row in rows_by_strategy[sid]
        )

    any_query_loop_entered = any(entered_query_loop.values())
    stop_idx: int | None = None
    for idx, sid in enumerate(strategies):
        if (sid == "dense_rag" and dense_prep_status in {"interrupted", "skipped"}) or (
            sid == "hybrid" and hybrid_prep_status in {"interrupted", "skipped"}
        ):
            stop_idx = idx
            break
    prep_loop_stopped = stop_idx is not None
    if prep_loop_stopped and any_query_loop_entered:
        raise EconomicsError("source: query loop entered after preparation stop")

    prep_facts: dict[str, PreparationFact] = {}
    for idx, sid in enumerate(strategies):
        ms_present, ms_origin = prep_ms_info[sid]
        has_later_prep_entry = any(
            (
                strategies[j] == "dense_rag"
                and (dense_attempted or dense_prep_status in {"completed", "failed", "interrupted"})
            )
            or (strategies[j] == "hybrid" and hybrid_prep_status in {"completed", "interrupted"})
            for j in range(idx + 1, len(strategies))
        )
        has_earlier_prep_stop = stop_idx is not None and idx > stop_idx
        prep_truth = derive_preparation_truth(
            strategy_id=sid,
            schema=schema,
            prep_duration_present=ms_present,
            prep_duration_origin=ms_origin,
            has_query_loop_entry=any_query_loop_entered,
            has_later_prep_entry=has_later_prep_entry,
            has_earlier_prep_stop=has_earlier_prep_stop,
            dense_prep_status=dense_prep_status if sid == "dense_rag" else None,
            dense_attempted=dense_attempted if sid == "dense_rag" else False,
            hybrid_prep_status=hybrid_prep_status if sid == "hybrid" else None,
        )
        if sid == "dense_rag":
            corpus_truth = "true" if dense_attempted else "false"
            prep_facts[sid] = PreparationFact(
                strategy_id=sid,
                event_truth=prep_truth,
                corpus_tokens=dense_corpus_fact,
                uses_dense_embeddings=True,
                corpus_event_truth=corpus_truth,
            )
        else:
            prep_facts[sid] = PreparationFact(
                strategy_id=sid,
                event_truth=prep_truth,
                corpus_tokens=None,
                uses_dense_embeddings=False,
                corpus_event_truth=None,
            )

    # Canonical execution order for v3 interrupt inference: question_order x strategy_order
    first_v3_interrupt_rank: int | None = None
    exec_rank: dict[tuple[str, str], int] = {}
    rank_counter = 0
    for qid in question_order:
        for sid in strategies:
            exec_rank[(qid, sid)] = rank_counter
            row = rows_by_pair[(qid, sid)]
            if schema in ("contextra.result/3", CACHE_SCHEMA) and first_v3_interrupt_rank is None:
                if as_string(row["status"]) == "interrupted":
                    first_v3_interrupt_rank = rank_counter
            rank_counter += 1

    obs_by_key = {obs.key: obs for obs in replay.observations}
    admitted_obs: list[AdmittedObservation] = []
    for qid, sid in [(obs.key[0], obs.key[1]) for obs in replay.observations]:
        replay_obs = obs_by_key[(qid, sid)]
        row = rows_by_pair[(qid, sid)]
        _proved, has_finalized_budget, has_built_context_or_trace = _row_has_query_proof(
            schema, sid, row
        )
        req_attempted = row["request_attempted"]
        if type(req_attempted) is not bool:
            raise EconomicsError("source: invalid request_attempted flag")
        try:
            failure_stage = as_string(row["failure_stage"]) if "failure_stage" in row else None
            timings_raw = row["timings"]
        except (ValueError, KeyError, TypeError):
            raise EconomicsError("source: invalid observation timings") from None
        end_to_end_measured = _validate_observation_timings(
            timings_raw, schema=schema, strategy_id=sid, status=replay_obs.status
        )

        dense_query_attempted = False
        query_emb_fact: EmbeddingUsageFact | None = None
        query_emb_truth: str | None = None
        if sid == "dense_rag":
            assert emb_exec_source is not None
            try:
                emb_row = as_object(row["embedding"])
                emb_tokens_raw = emb_row["tokens"]
            except (ValueError, KeyError, TypeError):
                raise EconomicsError("source: invalid dense query embedding record") from None
            if type(emb_row.get("attempted")) is not bool:
                raise EconomicsError("source: invalid dense query embedding flag")
            dense_query_attempted = emb_row["attempted"] is True
            query_emb_fact = _parse_embedding_usage_fact(
                emb_tokens_raw,
                attempted=dense_query_attempted,
                items_attempted=1 if dense_query_attempted else 0,
                items_completed=1 if emb_row.get("completed") is True else 0,
                emb_exec_source=emb_exec_source,
            )
            query_emb_truth = "true" if dense_query_attempted else "false"

        hybrid_routing_state: str | None = None
        if schema in ("contextra.result/3", CACHE_SCHEMA) and sid == "hybrid":
            try:
                hybrid_routing_state = as_string(as_object(row["routing"])["state"])
            except (ValueError, KeyError, TypeError):
                raise EconomicsError("source: invalid hybrid routing record") from None

        after_interrupt = (
            schema in ("contextra.result/3", CACHE_SCHEMA)
            and first_v3_interrupt_rank is not None
            and exec_rank[(qid, sid)] > first_v3_interrupt_rank
        )
        query_started = derive_query_started_truth(
            schema=schema,
            strategy_id=sid,
            status=replay_obs.status,
            request_attempted=req_attempted,
            failure_stage=failure_stage,
            has_finalized_budget=has_finalized_budget,
            has_built_context_or_trace=has_built_context_or_trace,
            dense_query_attempted=dense_query_attempted,
            hybrid_routing_state=hybrid_routing_state,
            prep_loop_stopped=prep_loop_stopped,
            strictly_after_first_v3_interrupt=after_interrupt,
            end_to_end_measured=end_to_end_measured,
        )
        gen_attempted = derive_generation_attempted_truth(req_attempted)

        budget_prompt_tokens: int | None = None
        if has_finalized_budget:
            budget_obj = as_object(row["budget_check"])
            budget_prompt_tokens = _check_nonbool_int(
                budget_obj["estimated_prompt_tokens"],
                "source: budget prompt tokens",
                minimum=0,
                maximum=MAX_TOKEN_QUANTITY,
            )

        trace_obj = as_object(row.get("trace", {}))
        trace_missing_origin = (
            trace_obj.get("origin") if set(trace_obj) == {"origin", "reason"} else None
        )
        built_established = (
            replay_obs.status in {"completed", "incompatible"}
            or req_attempted
            or has_finalized_budget
            or has_built_context_or_trace
        )
        not_built_established = (
            replay_obs.status == "skipped"
            or failure_stage in {"corpus_embedding", "query_embedding"}
            or (not built_established and trace_missing_origin == "not_applicable")
            or (
                not built_established
                and trace_missing_origin == "unavailable"
                and trace_obj.get("reason") in {"context not built", "ranking did not complete"}
            )
            or (schema in ("contextra.result/3", CACHE_SCHEMA) and not built_established)
        )
        expected_context_text = _expected_context_text(
            sid=sid,
            row=row,
            replay=replay,
            replay_obs=replay_obs,
            documents=documents,
        )

        tokens_obj = as_object(row["tokens"])
        try:
            fields(tokens_obj, {"prompt", "completion", "context"})
        except ValueError:
            raise EconomicsError("source: invalid tokens object structure") from None
        _validate_context_token_record(
            as_object(tokens_obj["context"]),
            built_established=built_established,
            not_built_established=not_built_established,
            expected_context_text=expected_context_text,
        )
        prompt_fact = _parse_generation_token_fact(
            as_object(tokens_obj["prompt"]),
            role="prompt",
            schema=schema,
            status=replay_obs.status,
            request_attempted=req_attempted,
            has_finalized_budget=has_finalized_budget,
            budget_prompt_tokens=budget_prompt_tokens,
            has_built_context_or_trace=has_built_context_or_trace,
            answer=replay_obs.answer,
            gen_exec_source=gen_exec_source,
        )
        completion_fact = _parse_generation_token_fact(
            as_object(tokens_obj["completion"]),
            role="completion",
            schema=schema,
            status=replay_obs.status,
            request_attempted=req_attempted,
            has_finalized_budget=has_finalized_budget,
            budget_prompt_tokens=budget_prompt_tokens,
            has_built_context_or_trace=has_built_context_or_trace,
            answer=replay_obs.answer,
            gen_exec_source=gen_exec_source,
        )

        admitted_obs.append(
            AdmittedObservation(
                key=(qid, sid),
                status=replay_obs.status,
                effective_route=replay_obs.effective_route,
                query_started=query_started,
                generation_attempted=gen_attempted,
                prompt_tokens=prompt_fact,
                completion_tokens=completion_fact,
                query_embedding_tokens=query_emb_fact,
                legacy_outcome=replay_obs.legacy_outcome,
                uses_dense_embeddings=(sid == "dense_rag"),
                query_embedding_event_truth=query_emb_truth,
                cache_usage=(
                    CacheUsage.from_dict(as_object(row["cache"])["usage"])
                    if schema == CACHE_SCHEMA
                    else None
                ),
            )
        )

    manifest_dict = dataset.manifest.to_dict()
    dataset_identity: dict[str, Json] = {
        "dataset_id": manifest_dict["dataset_id"],
        "version": manifest_dict["version"],
        "fingerprint": dataset.fingerprint,
    }

    return AdmittedEconomicsSource(
        source_identity=MappingProxyType(replay.identity.to_dict()),
        dataset_identity=MappingProxyType(dataset_identity),
        strategies=strategies,
        question_order=question_order,
        provider_provenance=provider_prov,
        embedding_provenance=embedding_prov,
        original_pricing_provenance=orig_pricing_prov,
        generation_execution_source=gen_exec_source,
        embedding_execution_source=emb_exec_source,
        strategy_preparations=MappingProxyType(prep_facts),
        observations=tuple(admitted_obs),
        evaluation_binding=seam.binding,
    )


def derive_economics(
    source: str | Path,
    *,
    dataset: Dataset,
    pricing: PricingModel,
    evaluator: str,
    profile: ReferenceProfile | None = None,
    evaluation: EvaluationArtifact | str | Path | None = None,
) -> EconomicsArtifact:
    """Derive a deterministic ``contextra.economics/1`` artifact from verified source data."""
    if not isinstance(pricing, PricingModel):
        raise EconomicsError("pricing: invalid pricing input")
    admitted = _build_admitted_source(
        source,
        dataset=dataset,
        pricing=pricing,
        evaluator=evaluator,
        profile=profile,
        evaluation=evaluation,
    )
    payload = build_economics_payload(admitted, pricing)
    encoded = _check_canonical_budget(
        payload,
        "economics",
        max_bytes=MAX_ECONOMICS_BYTES,
        max_depth=MAX_JSON_DEPTH,
        max_array_len=MAX_LEDGER_ENTRIES,
        include_lf=True,
    )
    return _wrap_economics_artifact(encoded.decode("utf-8").removesuffix("\n"))


@dataclass(slots=True)
class _Publication:
    """Mutable publication status carrier separating pre-commit and committed failure."""

    committed_path: Path | None = None


class _PublicationCancelled(KeyboardInterrupt):
    """Raised when publication is interrupted after destination reservation before commit."""


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_COMPUTED_DECIMAL_RE = re.compile(r"^(?:0|[1-9][0-9]{0,35})(?:\.[0-9]{0,23}[1-9])?$")
_CPS_DECIMAL_RE = re.compile(r"^(?:0|[1-9][0-9]{0,35})(?:\.[0-9]{0,79}[1-9])?$")
_CURRENCY_RE = re.compile(r"^[A-Z]{3}$")


def _require_sha256_str(value: Json) -> str:
    s = as_string(value)
    if _SHA256_RE.fullmatch(s) is None:
        raise ValueError("invalid sha256")
    return s


def _require_bool_exact(value: Json) -> bool:
    if type(value) is not bool:
        raise ValueError("expected strict bool")
    return value


def _require_nonneg_int(value: Json, *, upper: int | None = None) -> int:
    _check_nonbool_int(value, "economics")
    assert type(value) is int
    if value < 0 or (upper is not None and value > upper):
        raise ValueError("integer out of range")
    return value


def _require_optional_canonical(value: Json, pattern: re.Pattern[str]) -> None:
    if value is None:
        return
    s = as_string(value)
    if pattern.fullmatch(s) is None:
        raise ValueError("invalid canonical decimal")


def _validate_subtotal_shape(raw: Json) -> None:
    sub = as_object(raw)
    fields(
        sub,
        {
            "state",
            "known_subtotal",
            "complete_total",
            "currency",
            "entry_count",
            "known_count",
            "partial_count",
            "unavailable_count",
            "not_applicable_count",
            "unmodeled_count",
            "missing_reasons",
            "zero_origin",
            "reason",
        },
    )
    if sub["state"] not in {"known", "partial", "unavailable", "not_applicable", "unmodeled"}:
        raise ValueError("invalid subtotal state")
    _require_optional_canonical(sub["known_subtotal"], _COMPUTED_DECIMAL_RE)
    _require_optional_canonical(sub["complete_total"], _COMPUTED_DECIMAL_RE)
    cur = as_string(sub["currency"])
    if _CURRENCY_RE.fullmatch(cur) is None:
        raise ValueError("invalid currency")
    for k in (
        "entry_count",
        "known_count",
        "partial_count",
        "unavailable_count",
        "not_applicable_count",
        "unmodeled_count",
    ):
        _require_nonneg_int(sub[k])
    for item in as_array(sub["missing_reasons"]):
        mr = as_object(item)
        fields(mr, {"reason", "count"})
        nonempty(mr["reason"])
        if _require_nonneg_int(mr["count"]) <= 0:
            raise ValueError("nonpositive missing reason count")
    if sub["zero_origin"] is not None:
        nonempty(sub["zero_origin"])
    if sub["reason"] is not None:
        nonempty(sub["reason"])


def _validate_cost_total_shape(raw: Json, *, cache_aware: bool = False) -> None:
    cost = as_object(raw)
    fields(
        cost,
        {
            "state",
            "known_subtotal",
            "complete_total",
            "currency",
            "entry_count",
            "known_count",
            "partial_count",
            "unavailable_count",
            "not_applicable_count",
            "unmodeled_count",
            "missing_reasons",
            "zero_origin",
            "reason",
            "by_category",
            "excluded_categories",
            "excluded_triggers",
        },
    )
    _validate_subtotal_shape(
        {
            k: v
            for k, v in cost.items()
            if k not in {"by_category", "excluded_categories", "excluded_triggers"}
        }
    )
    by_cat = as_object(cost["by_category"])
    categories = set(ALL_COST_CATEGORIES)
    if cache_aware:
        categories.update(CACHE_TOKEN_CATEGORIES)
    if set(by_cat) != categories:
        raise ValueError("incomplete by_category")
    for sub_raw in by_cat.values():
        _validate_subtotal_shape(sub_raw)
    for c in as_array(cost["excluded_categories"]):
        if as_string(c) not in ALL_COST_CATEGORIES:
            raise ValueError("invalid excluded category")
    for t in as_array(cost["excluded_triggers"]):
        if as_string(t) not in {
            "preparation_started",
            "query_started",
            "generation_attempted",
            "configured_strategy_workload",
        }:
            raise ValueError("invalid excluded trigger")


def _validate_population_shape(raw: Json, *, allowed_outcomes: tuple[str, ...]) -> None:
    pop = as_object(raw)
    fields(
        pop,
        {"configured", "completed", "status_counts", "outcome_counts", "successful_count"},
        {"no_reached_route"},
    )
    _require_nonneg_int(pop["configured"])
    _require_nonneg_int(pop["completed"])
    _require_nonneg_int(pop["successful_count"])
    if "no_reached_route" in pop:
        _require_nonneg_int(pop["no_reached_route"])
    sc = as_object(pop["status_counts"])
    if set(sc) != set(STATUS_ORDER):
        raise ValueError("invalid status_counts keys")
    for v in sc.values():
        _require_nonneg_int(v)
    oc = as_object(pop["outcome_counts"])
    if set(oc) != set(allowed_outcomes):
        raise ValueError("invalid outcome_counts keys")
    for v in oc.values():
        _require_nonneg_int(v)


def _validate_cps_shape(raw: Json) -> None:
    cps = as_object(raw)
    fields(
        cps,
        {
            "state",
            "value",
            "numerator_cost",
            "denominator_successes",
            "zero_successes",
            "reason",
            "missing_reasons",
        },
    )
    if cps["state"] not in {"known", "unavailable", "undefined"}:
        raise ValueError("invalid cps state")
    _require_optional_canonical(cps["value"], _CPS_DECIMAL_RE)
    _require_optional_canonical(cps["numerator_cost"], _COMPUTED_DECIMAL_RE)
    _require_nonneg_int(cps["denominator_successes"])
    _require_bool_exact(cps["zero_successes"])
    if cps["reason"] is not None:
        nonempty(cps["reason"])
    for item in as_array(cps["missing_reasons"]):
        mr = as_object(item)
        fields(mr, {"reason", "count"})
        nonempty(mr["reason"])
        if _require_nonneg_int(mr["count"]) <= 0:
            raise ValueError("nonpositive missing reason count")


def _validate_economics_artifact_shape(obj: dict[str, Json], *, max_entries: int) -> None:
    expected_top = {
        "schema",
        "methods",
        "source",
        "dataset",
        "execution_provenance",
        "pricing",
        "evaluation_binding",
        "ledger",
        "rows",
        "summaries",
        "limitations",
        "content_sha256",
    }
    try:
        cache_aware = obj["schema"] == CACHE_ECONOMICS_SCHEMA
        fields(obj, expected_top | ({"observed_cost_prefix"} if cache_aware else set()))
        if obj["schema"] not in (ECONOMICS_SCHEMA, CACHE_ECONOMICS_SCHEMA):
            raise ValueError("wrong schema")

        methods = as_object(obj["methods"])
        fields(
            methods,
            {
                "economics_method",
                "arithmetic",
                "ledger_model",
                "completeness",
                "evaluator",
                "normalization",
                "abstention",
                "evaluation_source",
            },
        )
        evaluator = as_string(methods["evaluator"])
        if evaluator not in {"eval-v1", "eval-v2"}:
            raise ValueError("invalid evaluator")
        expected_eval_source = (
            "recomputed_original_eval_v1" if evaluator == "eval-v1" else "validated_derived_eval_v2"
        )
        if (
            methods["economics_method"]
            != (CACHE_ECONOMICS_METHOD if cache_aware else ECONOMICS_METHOD)
            or methods["arithmetic"] != "exact-scaled-decimal-1e-24-cps-34-half-even"
            or methods["ledger_model"]
            != (CACHE_LEDGER_MODEL if cache_aware else "six-category-nonoverlapping-v1")
            or methods["completeness"] != "conservative-applicability-v1"
            or methods["normalization"] != "norm-v1"
            or methods["abstention"] != "sentinel-exact-v1"
            or methods["evaluation_source"] != expected_eval_source
        ):
            raise ValueError("wrong methods")

        source_obj = as_object(obj["source"])
        fields(source_obj, {"schema", "run_id", "sha256", "deterministic_content_sha256"})
        if (
            source_obj["schema"]
            not in {
                "contextra.result/1",
                "contextra.result/2",
                "contextra.result/3",
                CACHE_SCHEMA,
            }
            or (source_obj["schema"] == CACHE_SCHEMA) != cache_aware
        ):
            raise ValueError("wrong source schema")
        nonempty(source_obj["run_id"])
        _require_sha256_str(source_obj["sha256"])
        _require_sha256_str(source_obj["deterministic_content_sha256"])

        dataset_obj = as_object(obj["dataset"])
        fields(dataset_obj, {"dataset_id", "version", "fingerprint"})
        nonempty(dataset_obj["dataset_id"])
        nonempty(dataset_obj["version"])
        _require_sha256_str(dataset_obj["fingerprint"])

        prov = as_object(obj["execution_provenance"])
        fields(prov, {"provider", "embedding", "original_pricing_provenance"})
        provider = as_object(prov["provider"])
        fields(provider, {"kind", "name", "model", "label", "simulated"})
        for k in ("kind", "name", "model", "label"):
            nonempty(provider[k])
        _require_bool_exact(provider["simulated"])

        if prov["embedding"] is not None:
            emb = as_object(prov["embedding"])
            fields(
                emb,
                {"kind", "requested_model", "resolved_model", "fixture", "simulated"},
                {"mode", "execution_source"},
            )
            nonempty(emb["kind"])
            nonempty(emb["requested_model"])
            if emb["resolved_model"] is not None:
                nonempty(emb["resolved_model"])
            _require_bool_exact(emb["fixture"])
            _require_bool_exact(emb["simulated"])
            if emb["kind"] in {"openrouter", "perplexity"}:
                if emb.get("mode") not in EMBEDDING_MODES:
                    raise ValueError("invalid remote embedding mode")
                expected_exec = "simulated_transport" if emb["simulated"] else "endpoint"
                if emb.get("execution_source") != expected_exec:
                    raise ValueError("invalid remote embedding execution_source")
            elif "mode" in emb or "execution_source" in emb:
                raise ValueError("unexpected remote embedding provenance fields")

        orig_p = as_object(prov["original_pricing_provenance"])
        fields(orig_p, {"generation_pricing_id", "embedding_pricing_id", "any_saved_cost_present"})
        if orig_p["generation_pricing_id"] is not None:
            nonempty(orig_p["generation_pricing_id"])
        if orig_p["embedding_pricing_id"] is not None:
            nonempty(orig_p["embedding_pricing_id"])
        _require_bool_exact(orig_p["any_saved_cost_present"])

        pricing_obj = as_object(obj["pricing"])
        pricing_fp = _require_sha256_str(pricing_obj.get("fingerprint"))
        parsed_pricing = _parse_pricing(
            {k: v for k, v in pricing_obj.items() if k != "fingerprint"}
        )
        if (parsed_pricing.schema == CACHE_PRICING_SCHEMA) != cache_aware:
            raise ValueError("pricing schema mismatch")
        if parsed_pricing.fingerprint != pricing_fp:
            raise ValueError("pricing fingerprint mismatch")

        eval_bind = as_object(obj["evaluation_binding"])
        fields(eval_bind, {"evaluator", "profile", "evaluation_artifact"})
        if eval_bind["evaluator"] != evaluator:
            raise ValueError("evaluator binding mismatch")
        if evaluator == "eval-v1":
            if eval_bind["profile"] is not None or eval_bind["evaluation_artifact"] is not None:
                raise ValueError("eval-v1 must omit profile and evaluation_artifact")
            allowed_outcomes = EVAL_V1_OUTCOMES
        else:
            prof = as_object(eval_bind["profile"])
            fields(prof, {"schema", "profile_id", "revision", "fingerprint"})
            nonempty(prof["schema"])
            nonempty(prof["profile_id"])
            _check_nonbool_int(prof["revision"], "economics")
            _require_sha256_str(prof["fingerprint"])
            ev_art = as_object(eval_bind["evaluation_artifact"])
            fields(ev_art, {"schema", "content_sha256"})
            nonempty(ev_art["schema"])
            _require_sha256_str(ev_art["content_sha256"])
            allowed_outcomes = EVAL_V2_OUTCOMES

        if obj["limitations"] != list(LIMITATIONS):
            raise ValueError("invalid limitations")
        unsigned = {k: v for k, v in obj.items() if k != "content_sha256"}
        if fingerprint(unsigned) != _require_sha256_str(obj["content_sha256"]):
            raise ValueError("content_sha256 mismatch")

        ledger = as_array(obj["ledger"])
        if not 1 <= len(ledger) <= max_entries:
            raise ValueError("ledger size out of bounds")
        ledger_keys = {
            "component_id",
            "category",
            "trigger",
            "scope",
            "strategy_id",
            "question_id",
            "effective_route",
            "unit",
            "event_state",
            "quantity_state",
            "quantity",
            "quantity_origin",
            "quantity_by_origin",
            "unavailable_components",
            "execution_source",
            "provenance_kind",
            "rate_or_charge_state",
            "rate_or_charge",
            "state",
            "amount",
            "known_amount",
            "reason",
        }
        for item_raw in ledger:
            item = as_object(item_raw)
            fields(item, ledger_keys)
            nonempty(item["component_id"])
            if item["category"] not in ALL_COST_CATEGORIES and not (
                cache_aware and as_string(item["category"]) in CACHE_TOKEN_CATEGORIES
            ):
                raise ValueError("invalid category")
            if item["scope"] not in {"strategy_preparation", "configured_strategy", "observation"}:
                raise ValueError("invalid scope")
            nonempty(item["strategy_id"])
            if item["question_id"] is not None:
                nonempty(item["question_id"])
            if item["effective_route"] not in {None, "full_context", "lexical_rag"}:
                raise ValueError("invalid effective_route")
            nonempty(item["unit"])
            if item["event_state"] not in {None, "true", "false", "unknown"}:
                raise ValueError("invalid event_state")
            if item["quantity_state"] not in {
                None,
                "known",
                "partial",
                "unavailable",
                "not_applicable",
            }:
                raise ValueError("invalid quantity_state")
            if item["quantity"] is not None:
                _require_nonneg_int(item["quantity"], upper=MAX_TOKEN_QUANTITY)
            if item["quantity_origin"] not in {
                None,
                "provider_reported",
                "estimated",
                "mixed",
                "not_applicable",
            }:
                raise ValueError("invalid quantity_origin")
            if item["quantity_by_origin"] is not None:
                qbo = as_object(item["quantity_by_origin"])
                if not set(qbo) <= {"provider_reported", "estimated"}:
                    raise ValueError("invalid quantity_by_origin key")
                for v in qbo.values():
                    _require_nonneg_int(v, upper=MAX_TOKEN_QUANTITY)
            _require_nonneg_int(item["unavailable_components"])
            if item["execution_source"] not in {
                None,
                "offline_fixture",
                "simulated_transport",
                "endpoint",
            }:
                raise ValueError("invalid execution_source")
            if item["provenance_kind"] not in {"observed_or_estimated_usage", "modeled_assumption"}:
                raise ValueError("invalid provenance_kind")
            if item["rate_or_charge_state"] not in {"known", "unavailable", "excluded"}:
                raise ValueError("invalid rate_or_charge_state")
            _require_optional_canonical(item["rate_or_charge"], _COMPUTED_DECIMAL_RE)
            if item["state"] not in {
                "known",
                "partial",
                "unavailable",
                "not_applicable",
                "unmodeled",
            }:
                raise ValueError("invalid entry state")
            _require_optional_canonical(item["amount"], _COMPUTED_DECIMAL_RE)
            _require_optional_canonical(item["known_amount"], _COMPUTED_DECIMAL_RE)
            if item["reason"] is not None:
                nonempty(item["reason"])
            if item["trigger"] is not None:
                if item["trigger"] not in {
                    "preparation_started",
                    "query_started",
                    "generation_attempted",
                    "configured_strategy_workload",
                }:
                    raise ValueError("invalid trigger")
                if (
                    item["quantity"] is not None
                    or item["quantity_by_origin"] is not None
                    or item["quantity_state"] is not None
                ):
                    raise ValueError("fixed entry must omit quantity")

        for row_raw in as_array(obj["rows"]):
            row = as_object(row_raw)
            fields(
                row,
                {
                    "question_id",
                    "strategy_id",
                    "effective_route",
                    "status",
                    "outcome",
                    "successful",
                    "cost",
                },
            )
            nonempty(row["question_id"])
            nonempty(row["strategy_id"])
            if row["effective_route"] not in {None, "full_context", "lexical_rag"}:
                raise ValueError("invalid row effective_route")
            if row["status"] not in STATUS_ORDER:
                raise ValueError("invalid row status")
            if row["outcome"] not in allowed_outcomes:
                raise ValueError("invalid row outcome")
            _require_bool_exact(row["successful"])
            _validate_cost_total_shape(row["cost"], cache_aware=cache_aware)

        if cache_aware and obj["observed_cost_prefix"] != observed_cost_prefix(
            as_array(obj["rows"])
        ):
            raise ValueError("cumulative observation cost mismatch")
        summaries = as_array(obj["summaries"])
        if not summaries:
            raise ValueError("empty summaries")
        for s_raw in summaries:
            sum_obj = as_object(s_raw)
            sid = nonempty(sum_obj["strategy_id"])
            route = sum_obj["effective_route"]
            if route is None:
                optional_rec = {"hybrid_reconciliation"} if sid == "hybrid" else frozenset()
                fields(
                    sum_obj,
                    {"strategy_id", "effective_route", "population", "cost", "cps"},
                    optional_rec,
                )
                _validate_population_shape(sum_obj["population"], allowed_outcomes=allowed_outcomes)
                _validate_cost_total_shape(sum_obj["cost"], cache_aware=cache_aware)
                _validate_cps_shape(sum_obj["cps"])
                if "hybrid_reconciliation" in sum_obj:
                    rec = as_object(sum_obj["hybrid_reconciliation"])
                    fields(
                        rec, {"unallocated_strategy", "reached_routes", "unreached_observations"}
                    )
                    _validate_cost_total_shape(rec["unallocated_strategy"], cache_aware=cache_aware)
                    _validate_cost_total_shape(
                        rec["unreached_observations"], cache_aware=cache_aware
                    )
                    routes_map = as_object(rec["reached_routes"])
                    if not set(routes_map) <= {"full_context", "lexical_rag"}:
                        raise ValueError("invalid reached_routes")
                    for rv in routes_map.values():
                        _validate_cost_total_shape(rv, cache_aware=cache_aware)
            else:
                if route not in {"full_context", "lexical_rag"}:
                    raise ValueError("invalid route name")
                fields(sum_obj, {"strategy_id", "effective_route", "population", "variable_cost"})
                _validate_population_shape(sum_obj["population"], allowed_outcomes=allowed_outcomes)
                _validate_cost_total_shape(sum_obj["variable_cost"], cache_aware=cache_aware)
    except (ValueError, KeyError, TypeError):
        raise EconomicsError("economics: invalid or tampered economics artifact") from None


def _load_economics_with_limits(
    path: str | Path,
    *,
    source: str | Path,
    dataset: Dataset,
    pricing: PricingModel,
    evaluator: str,
    profile: ReferenceProfile | None = None,
    evaluation: EvaluationArtifact | str | Path | None = None,
    max_economics_bytes: int = MAX_ECONOMICS_BYTES,
    max_depth: int = MAX_JSON_DEPTH,
    max_entries: int = MAX_LEDGER_ENTRIES,
) -> EconomicsArtifact:
    raw = _read_bounded_bytes(path, "economics", max_economics_bytes, error_cls=EconomicsError)
    candidate = _loads_bounded_economics_json(
        raw, "economics", max_depth=max_depth, max_array_len=max_entries
    )
    try:
        obj = as_object(candidate)
    except ValueError:
        raise EconomicsError("economics: artifact root must be a JSON object") from None

    _validate_economics_artifact_shape(obj, max_entries=max_entries)
    _check_canonical_budget(
        obj,
        "economics",
        max_bytes=max_economics_bytes,
        max_depth=max_depth,
        max_array_len=max_entries,
        include_lf=True,
    )
    expected = derive_economics(
        source,
        dataset=dataset,
        pricing=pricing,
        evaluator=evaluator,
        profile=profile,
        evaluation=evaluation,
    )
    if canonical(obj) != _snapshot(expected):
        raise EconomicsError("economics: artifact does not match derived source")
    return _wrap_economics_artifact(_snapshot(expected))


def load_economics(
    path: str | Path,
    *,
    source: str | Path,
    dataset: Dataset,
    pricing: PricingModel,
    evaluator: str,
    profile: ReferenceProfile | None = None,
    evaluation: EvaluationArtifact | str | Path | None = None,
) -> EconomicsArtifact:
    """Independently parse, bound-check, and source-recompute a ``contextra.economics/1`` file."""
    return _load_economics_with_limits(
        path,
        source=source,
        dataset=dataset,
        pricing=pricing,
        evaluator=evaluator,
        profile=profile,
        evaluation=evaluation,
    )


_ECON_REPORT = "economics.md"
_ECON_OUTPUT = "economics.json"
_ECON_TEMP = ".economics.json.tmp"


def _write_new(directory: int, name: str, data: bytes) -> tuple[int, int]:
    fd = os.open(name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=directory)
    with os.fdopen(fd, "wb") as stream:
        view = memoryview(data)
        sent = 0
        while sent < len(view):
            written = stream.write(view[sent:])
            if written <= 0:
                raise OSError("short write")
            sent += written
        stream.flush()
        info = os.fstat(stream.fileno())
    return info.st_dev, info.st_ino


def _is_ours(directory: int, name: str, identity: tuple[int, int]) -> bool:
    try:
        info = os.stat(name, dir_fd=directory, follow_symlinks=False)
        return (info.st_dev, info.st_ino) == identity
    except (OSError, NotImplementedError):
        return False


def _finish_publication(
    directory: int,
    staged: tuple[int, int] | None,
    committed: bool,
) -> None:
    try:
        try:
            if staged is not None and _is_ours(directory, _ECON_TEMP, staged):
                os.unlink(_ECON_TEMP, dir_fd=directory)
        finally:
            os.close(directory)
    except OSError:
        pass
    except KeyboardInterrupt:
        if not committed:
            raise


def _publish_economics(
    artifact: EconomicsArtifact,
    output_dir: str | Path,
    publication: _Publication | None = None,
    *,
    max_economics_bytes: int = MAX_ECONOMICS_BYTES,
    max_report_bytes: int = MAX_REPORT_BYTES,
    _stage_hook: Callable[[str], None] | None = None,
) -> Path:
    from .report import render_economics_report

    if type(artifact) is not EconomicsArtifact:
        raise EconomicsError("economics: invalid artifact object")
    try:
        snap = _snapshot(artifact)
    except AttributeError:
        raise EconomicsError("economics: invalid artifact object") from None
    if not isinstance(output_dir, (str, Path)):
        raise EconomicsError("economics: invalid output directory")

    report_text = render_economics_report(artifact)
    report_bytes = _check_utf8_bytes_budget(report_text, "report", max_bytes=max_report_bytes)
    json_bytes = _check_utf8_bytes_budget(snap + "\n", "economics", max_bytes=max_economics_bytes)

    dest = Path(output_dir)
    if os.path.lexists(dest):
        raise EconomicsError("economics: output destination already exists")

    try:
        if _stage_hook is not None:
            _stage_hook("before-reservation")
    except (OSError, NotImplementedError):
        raise EconomicsError("economics: failed before destination reservation") from None

    target = dest / _ECON_OUTPUT
    try:
        dest.mkdir(parents=True, exist_ok=False)
    except KeyboardInterrupt:
        raise _PublicationCancelled() from None
    except (OSError, ValueError):
        raise EconomicsError("economics: cannot reserve output destination") from None

    directory: int | None = None
    staged: tuple[int, int] | None = None
    try:
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        directory = os.open(dest, flags)
        if _stage_hook is not None:
            _stage_hook("after-reservation")
        if _stage_hook is not None:
            _stage_hook("report-write")
        _write_new(directory, _ECON_REPORT, report_bytes)
        if _stage_hook is not None:
            _stage_hook("json-write")
        staged = _write_new(directory, _ECON_TEMP, json_bytes)
        if _stage_hook is not None:
            _stage_hook("before-link")
        if _stage_hook is not None:
            _stage_hook("link-write")
        os.link(
            _ECON_TEMP,
            _ECON_OUTPUT,
            src_dir_fd=directory,
            dst_dir_fd=directory,
            follow_symlinks=False,
        )
        if publication is not None:
            publication.committed_path = target
        try:
            if _stage_hook is not None:
                _stage_hook("after-link")
        except (OSError, NotImplementedError, KeyboardInterrupt):
            pass
    except KeyboardInterrupt:
        if directory is None or staged is None or not _is_ours(directory, _ECON_OUTPUT, staged):
            raise _PublicationCancelled() from None
        if publication is not None:
            publication.committed_path = target
    except (OSError, NotImplementedError):
        if (
            directory is not None
            and staged is not None
            and _is_ours(directory, _ECON_OUTPUT, staged)
        ):
            if publication is not None:
                publication.committed_path = target
        else:
            raise EconomicsError("economics: failed to publish economics artifacts") from None
    finally:
        if directory is not None:
            _finish_publication(
                directory,
                staged,
                publication.committed_path is not None if publication is not None else False,
            )

    if _stage_hook is not None:
        try:
            _stage_hook("cleanup")
        except (OSError, NotImplementedError, KeyboardInterrupt):
            pass
    return target


def write_economics(artifact: EconomicsArtifact, output_dir: str | Path) -> Path:
    """Publish ``economics.json`` and ``economics.md`` into an exclusive output directory."""
    publication = _Publication()
    try:
        return _publish_economics(artifact, output_dir, publication)
    except KeyboardInterrupt:
        if publication.committed_path is None:
            raise
        return publication.committed_path
