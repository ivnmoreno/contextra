"""One question-major runner coordinating execution-only contracts and evaluation."""

import platform
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import TextIO
from uuid import uuid4

from .accounting import (
    ESTIMATOR,
    cost,
    embedding_cost,
    measured,
    missing,
    prompt_estimate,
    token_measurements,
)
from .anthropic import AnthropicProvider
from .cache import (
    CACHE_METHOD,
    CachePolicy,
    CacheSource,
    CacheUsage,
    PrefixSimulator,
    prefix_sha256,
)
from .cache import evidence as cache_evidence
from .catalogue_workload import CatalogueBoundTracker, CatalogueCeilingError
from .config import (
    ConfigError,
    ExperimentConfig,
    make_strategies,
    resolve_embedding,
    resolve_provider,
)
from .dataset import Dataset, load_builtin_dataset, load_dataset
from .embeddings import EmbeddingError, EmbeddingProvider, capability_for, collect_canaries
from .evaluation import evaluate
from .jsonio import (
    Json,
    OperationsError,
    as_array,
    as_number,
    as_object,
    as_string,
    canonical,
    fingerprint,
)
from .openai_compat import OpenAICompatibleProvider, authorize
from .operational_transport import OperationalAttemptHook, OperationalStopSignal
from .passages import segment
from .providers import (
    GenerationRequest,
    GenerationResponse,
    OfflineProvider,
    Provider,
    ProviderError,
    Usage,
)
from .results import (
    LIMITATIONS,
    METHODS,
    ExperimentResult,
    add_cache_aggregates,
    aggregate_v2,
    aggregate_v3,
    deterministic_fingerprint,
    reserve_output,
    result_schema,
    save_reserved,
)
from .retrieval_treatments import (
    DENSE_SCORING_METHOD,
    RESULT_V5_SCHEMA,
    TREATMENT_ASSEMBLY_METHOD,
    ChunkRecord,
    build_chunk_manifest,
    check_v5_corpus_bounds,
    manifest_index_sha256,
    summarize_manifest_redundancy,
)
from .strategies import (
    HYBRID_POLICY,
    CacheAugmentedGeneration,
    ConfiguredRetrievalStrategy,
    ContextResult,
    DenseRAG,
    FullContext,
    HybridRAG,
    Strategy,
    render_user,
    render_user_prefix,
)


def _utc() -> str:
    return datetime.now(UTC).isoformat()


def run_experiment(
    config: ExperimentConfig,
    *,
    dataset: Dataset | None = None,
    provider: Provider | None = None,
    strategies: Sequence[Strategy] | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    output_dir: Path | None = None,
    clock: Callable[[], int] = time.perf_counter_ns,
    _operational_hook: OperationalAttemptHook | None = None,
    _catalogue_tracker: CatalogueBoundTracker | None = None,
) -> ExperimentResult:
    config = config.validated()
    dataset = (
        dataset
        if dataset is not None
        else (
            load_dataset(config.dataset_path)
            if config.dataset_path
            else load_builtin_dataset(as_string(config.table("dataset")["builtin"]))
        )
    )
    dataset.validate()
    if config.schema_version == 2:
        if _operational_hook is not None:
            raise OperationsError(
                "operational benchmarks do not support schema_version 2 / result/5"
            )
        return _run_v5(
            config,
            dataset,
            provider=provider,
            strategies=strategies,
            embedding_provider=embedding_provider,
            output_dir=output_dir,
            clock=clock,
        )
    provider = resolve_provider(config, provider)
    provided = tuple(strategies) if strategies is not None else None
    supplied_dense = next((s for s in provided or () if isinstance(s, DenseRAG)), None)
    if supplied_dense is not None:
        if embedding_provider is not None and supplied_dense.provider is not embedding_provider:
            raise ConfigError("Dense strategy and embedding_provider must use the same provider")
        embedding_provider = supplied_dense.provider
    generation_secret = (
        authorize(config.provider_identity)
        if "dense_rag" in config.strategies and config.provider_identity.kind != "offline"
        else None
    )
    embedding_provider, embedding_secret = resolve_embedding(
        config, embedding_provider, generation_secret
    )
    strategies = (
        provided if provided is not None else make_strategies(config, clock, embedding_provider)
    )
    dense = next((s for s in strategies if isinstance(s, DenseRAG)), None)
    if "dense_rag" in config.strategies and dense is None:
        raise ConfigError("dense_rag requires a DenseRAG strategy")
    if tuple(s.strategy_id for s in strategies) != config.strategies:
        raise ConfigError("actual strategy order/identities differ from effective configuration")
    if ("cag" in config.strategies or config.provider_identity.kind == "anthropic") and any(
        (s.strategy_id == "cag" and type(s) is not CacheAugmentedGeneration)
        or (s.strategy_id == "full_context" and type(s) is not FullContext)
        for s in strategies
    ):
        raise ConfigError("paired CAG requires the standard Full Context renderer")
    hybrid = next((s for s in strategies if isinstance(s, HybridRAG)), None)
    if "hybrid" in config.strategies and (
        type(hybrid) is not HybridRAG
        or hybrid.lexical.top_k != config.table("rag")["top_k"]
        or hybrid.cap != config.full_context_max_tokens
        or hybrid.window != config.context_window_tokens
        or hybrid.output_tokens != config.max_output_tokens
        or hybrid.system != config.table("prompt")["instructions"]
    ):
        raise ConfigError("actual Hybrid strategy/settings differ from effective configuration")
    descriptions = [s.describe() for s in strategies]
    for description in descriptions:
        canonical(description)
        if (
            description.get("strategy") in ("lexical_rag", "dense_rag")
            and description.get("top_k") != config.table("rag")["top_k"]
        ):
            raise ConfigError("actual retrieval settings differ from effective configuration")
    run_id = str(uuid4())
    reserved = reserve_output(Path(output_dir), run_id) if output_dir is not None else None
    try:
        if dense is not None:
            run_canaries = collect_canaries(
                [
                    *(item for doc in dataset.corpus for item in (doc.text, doc.title)),
                    *(q.text for q in dataset.questions),
                ]
            )
            dense.configure_run(
                config.embedding_identity,
                tuple(value for value in (embedding_secret, generation_secret) if value),
                canaries=run_canaries,
            )
            if _catalogue_tracker is not None:
                tracker = _catalogue_tracker

                def _emb_guard(inputs: tuple[str, ...]) -> None:
                    tracker.check_and_add_embedding(
                        sum(len(item.encode("utf-8")) for item in inputs)
                    )

                dense._catalogue_embed_guard = _emb_guard
        return _execute(
            config,
            dataset,
            provider,
            strategies,
            descriptions,
            run_id,
            reserved,
            clock,
            dense,
            hybrid,
            _operational_hook=_operational_hook,
            _catalogue_tracker=_catalogue_tracker,
        )
    finally:
        if dense is not None:
            dense.release()
        if hybrid is not None:
            hybrid.release()
        if reserved is not None:
            for stream in reserved[1:]:
                if not stream.closed:
                    stream.close()


def _execute(
    config: ExperimentConfig,
    dataset: Dataset,
    provider: Provider,
    strategies: Sequence[Strategy],
    descriptions: list[dict[str, Json]],
    run_id: str,
    reserved: tuple[Path, "TextIO", "TextIO"] | None,
    clock: Callable[[], int],
    dense: DenseRAG | None,
    hybrid: HybridRAG | None,
    *,
    _operational_hook: OperationalAttemptHook | None = None,
    _catalogue_tracker: CatalogueBoundTracker | None = None,
) -> ExperimentResult:
    started_at = _utc()
    question_ids = [q.id for q in dataset.questions]
    offline = provider.identity.kind == "offline"
    native = provider.identity.kind == "anthropic"
    cache_aware = native or "cag" in config.strategies
    simulated_transport = isinstance(provider, AnthropicProvider) and provider.is_simulated
    cache_source: CacheSource = (
        "simulated_transport"
        if simulated_transport
        else "endpoint"
        if native
        else "simulated_prefix"
    )
    token_source = (
        "offline_fixture"
        if offline
        else "simulated_transport"
        if simulated_transport
        else "endpoint"
    )
    simulator = (
        (_operational_hook.persistent_simulator or PrefixSimulator())
        if offline and cache_aware and _operational_hook is not None
        else PrefixSimulator()
        if offline and cache_aware
        else None
    )
    prefix_attempts: dict[str, int] = (
        _operational_hook.persistent_prefix_attempts
        if _operational_hook is not None
        and _operational_hook.persistent_prefix_attempts is not None
        else {}
    )
    previous_generation_start: int | None = None
    document_ids = [d.id for d in dataset.corpus] if hybrid is not None or cache_aware else []
    manifest = dataset.manifest.to_dict()
    passage_evidence = manifest["schema_version"] in (2, 3)
    passages = {p.passage_id: p for p in segment(dataset.corpus)} if passage_evidence else {}
    preparation: dict[str, Json] = {}
    hybrid_preparation: dict[str, Json] = {
        "status": "skipped",
        "reason": "run interrupted before Hybrid preparation",
    }
    stop: str | None = None
    fatal_category = "authentication"
    dense_fatal: str | None = None
    prep_error: EmbeddingError | None = None
    ceiling_reason: str | None = None
    rebuild_first_slot_failed = False
    for strategy in strategies:
        if _operational_hook is not None:
            try:
                _operational_hook.check_before_prepare()
            except OperationalStopSignal:
                # Child result/1..4 cannot begin with "skipped" without a preceding in-lane
                # fatal failure, so interrupted cleanly preserves child artifact schema validity
                # while _operational_hook tracks exact logical_status in slot_ledger.
                stop = "interrupted"
                if strategy is hybrid:
                    hybrid_preparation = {
                        "status": "interrupted",
                        "reason": "aborted before preparation",
                    }
                break
        start = clock()
        try:
            strategy.prepare(dataset.corpus)
            if strategy is hybrid:
                hybrid_preparation = {"status": "completed"}
        except EmbeddingError as error:
            if _operational_hook is not None:
                _operational_hook.record_prepare_failure(error.category)
            if strategy is not dense:
                raise
            prep_error = error
        except CatalogueCeilingError as error:
            stop, ceiling_reason = "interrupted", str(error)
            if strategy is hybrid:
                hybrid_preparation = {"status": "interrupted", "reason": "catalogue ceiling"}
        except KeyboardInterrupt:
            stop = "interrupted"
            if _operational_hook is not None:
                _operational_hook.budgets.trigger_stop("cooperative_interrupt")
            if strategy is hybrid:
                hybrid_preparation = {"status": "interrupted", "reason": "preparation interrupted"}
        finally:
            duration = (clock() - start) / 1_000_000
            preparation[strategy.strategy_id] = (
                measured(duration)
                if strategy.strategy_id not in ("full_context", "cag")
                else missing("not_applicable", "no preparation step")
            )
        if stop:
            break
    for strategy in strategies:
        preparation.setdefault(
            strategy.strategy_id,
            missing("unavailable", "preparation interrupted before this strategy"),
        )
    system = as_string(config.table("prompt")["instructions"])
    generation = config.table("generation")
    settings = config.provider_settings
    timeout = as_number(settings.get("timeout_seconds", 60.0))
    seed_value = generation["seed"]
    seed = seed_value if type(seed_value) is int else None
    window = config.context_window_tokens
    price_value = config.effective_config()["pricing"]
    prices = as_object(price_value) if price_value is not None else None
    annotations = {a.question_id: a for a in dataset.annotations}
    source_documents = {d.id: d.text for d in dataset.corpus}
    raw_embedding_prices = config.effective_config().get("embedding_pricing")
    embedding_prices = as_object(raw_embedding_prices) if raw_embedding_prices is not None else None
    embedding_offline = dense is not None and dense.identity.kind == "offline"
    embedding_illustrative = dense is not None and (embedding_offline or dense.is_simulated)
    observations: list[dict[str, Json]] = []
    evaluations: list[dict[str, Json]] = []
    for q_index, question in enumerate(dataset.questions):
        for strategy in strategies:
            policy: CachePolicy = (
                "explicit_prefix" if strategy.strategy_id == "cag" else "not_requested"
            )
            status = stop or "completed"
            reason: str | None = (
                f"aborted after {fatal_category.replace('_', ' ')} failure"
                if stop == "skipped"
                else (ceiling_reason or "run interrupted")
                if stop
                else None
            )
            category: str | None = None
            failure_stage: str | None = None
            dense_row = dense if strategy is dense else None
            if dense_row is not None:
                dense_row.reset_query()
                if stop is None and dense_fatal is not None:
                    status = "skipped"
                    reason = f"aborted after embedding {dense_fatal.replace('_', ' ')} failure"
                elif stop is None and prep_error is not None:
                    status, category, reason = "failed", prep_error.category, str(prep_error)
                    failure_stage = "corpus_embedding"
                    if category in ("authentication", "access_denied"):
                        dense_fatal = category
            if _operational_hook is not None:
                if status != "completed":
                    if prep_error is not None or dense_fatal is not None:
                        op_status = "skipped" if rebuild_first_slot_failed else "failed"
                        rebuild_first_slot_failed = True
                        op_reason = "rebuild_failed"
                    elif stop == "skipped":
                        op_status, op_reason = "skipped", "fatal_abort"
                    else:
                        budget_stop = (
                            _operational_hook.budgets.stop_reason or "cooperative_interrupt"
                        )
                        op_status = "skipped" if budget_stop == "fatal_abort" else "interrupted"
                        op_reason = budget_stop
                    _operational_hook.record_non_executed_slot(
                        q_index,
                        question.id,
                        logical_status=op_status,
                        logical_reason=op_reason,
                    )
                else:
                    try:
                        _operational_hook.before_slot(q_index, question.id)
                    except OperationalStopSignal as sig:
                        if sig.logical_reason == "budget_refused":
                            status, category, reason = (
                                "failed",
                                "provider_error",
                                "operational budget refused",
                            )
                        else:
                            status = "interrupted"
                            stop = "interrupted"
                            reason = "execution interrupted"
            context: ContextResult | None = None
            answer: str | None = None
            usage: Usage | None = None
            prefix: str | None = None
            prefix_words: int | None = None
            attempt: int | None = None
            resolved_model: str | None = None
            attempted = False
            user = ""
            delivered: tuple[tuple[str, str], ...] = ()
            timings: dict[str, Json] = {
                name: missing(
                    "not_applicable"
                    if name == "generation_ms"
                    or (name == "retrieval_ms" and strategy.strategy_id in ("full_context", "cag"))
                    else "unavailable",
                    "execution stage not started",
                )
                for name in ("end_to_end_ms", "retrieval_ms", "generation_ms")
            }
            budget: dict[str, Json] = missing("not_applicable", "prompt not built")
            hybrid_row = hybrid if strategy is hybrid else None
            routing: dict[str, Json] = {}
            if hybrid_row is not None:
                timings["routing_ms"] = missing("unavailable", "routing did not start")
                routing = {
                    "policy": HYBRID_POLICY,
                    "state": "not_reached",
                    "reason": "skipped_after_generation_failure"
                    if stop == "skipped"
                    else "interrupted_before_routing",
                    "full_context_max_tokens": hybrid_row.cap,
                    "context_window_tokens": window,
                    "max_output_tokens": hybrid_row.output_tokens,
                    "estimator": ESTIMATOR,
                    "lexical_retrieval_started": False,
                }
            if status == "completed":
                start = clock()
                try:
                    if hybrid_row is None:
                        context = strategy.build_context(question)
                    else:
                        routing_start = clock()
                        timings["routing_ms"] = missing("unavailable", "routing time unavailable")
                        try:
                            routing.update(state="interrupted", reason="interrupted_during_routing")
                            decision = hybrid_row.decide(question)
                            full = decision.full_context is not None
                            routing.update(
                                state="selected",
                                reason="within_full_context_cap"
                                if full
                                else "above_full_context_cap",
                                route=decision.route,
                                full_context_prompt_tokens=decision.prompt_tokens,
                                full_context_total_tokens=decision.total_tokens,
                                full_context_eligible=full,
                            )
                            if full:
                                timings["retrieval_ms"] = missing(
                                    "not_applicable", "Full Context route"
                                )
                        finally:
                            timings["routing_ms"] = measured((clock() - routing_start) / 1_000_000)
                        if decision.full_context is not None:
                            context = decision.full_context
                            user = decision.full_user_message
                        else:
                            routing["lexical_retrieval_started"] = True
                            timings["retrieval_ms"] = missing(
                                "unavailable", "lexical ranking did not return a duration"
                            )
                            context = hybrid_row.lexical.build_context(question)
                    if context.retrieval_ms is not None:
                        timings["retrieval_ms"] = measured(context.retrieval_ms)
                    if not user:
                        user = render_user(context.rendered_text, question.text)
                    user_prefix = render_user_prefix(context.rendered_text) if cache_aware else None
                    if policy == "explicit_prefix":
                        prefix = prefix_sha256(
                            dataset=manifest,
                            ordered_segments=[s.to_dict() for s in context.segments],
                            system=system,
                            native=native,
                            model=provider.identity.model,
                            generation=generation,
                        )
                        if simulator is not None:
                            prefix_words = len(system.split()) + len((user_prefix or "").split())
                    delivered = tuple(
                        (s.document_id, source_documents[s.document_id][s.char_start : s.char_end])
                        for s in context.segments
                    )
                    estimated = prompt_estimate(system, user)
                    compatible = estimated + config.max_output_tokens <= window
                    budget = {
                        "estimated_prompt_tokens": estimated,
                        "max_output_tokens": config.max_output_tokens,
                        "context_window_tokens": window,
                        "compatible": compatible,
                        "origin": "estimated",
                        "method": ESTIMATOR,
                    }
                    if not compatible:
                        status = "incompatible"
                        reason = (
                            f"estimated prompt {estimated} + reserved output "
                            f"{config.max_output_tokens} exceeds configured context window {window}"
                        )
                        if _operational_hook is not None:
                            _operational_hook.record_incompatible_slot(q_index)
                    else:
                        request = GenerationRequest(
                            provider.identity.model,
                            system,
                            user,
                            question.text,
                            as_number(generation["temperature"]),
                            config.max_output_tokens,
                            seed,
                            timeout,
                            user_prefix,
                            policy,
                        )
                        if _operational_hook is None:
                            if _catalogue_tracker is not None:
                                _catalogue_tracker.check_and_add_generation(
                                    len(request.system.encode("utf-8"))
                                    + len(request.user.encode("utf-8"))
                                )
                            generation_start = clock()
                            attempted = True
                            if prefix is not None:
                                attempt = prefix_attempts.get(prefix, 0) + 1
                                prefix_attempts[prefix] = attempt
                            if cache_aware:
                                if previous_generation_start is not None:
                                    timings["inter_request_ns"] = {
                                        "origin": "measured",
                                        "value": generation_start - previous_generation_start,
                                    }
                                previous_generation_start = generation_start
                            if hybrid is not None:
                                timings["generation_ms"] = missing(
                                    "unavailable", "generation duration not recorded"
                                )
                            try:
                                response = provider.generate(request)
                                if (
                                    not isinstance(response, GenerationResponse)
                                    or not isinstance(response.text, str)
                                    or (
                                        response.usage is not None
                                        and not isinstance(response.usage, Usage)
                                    )
                                ):
                                    raise ProviderError("malformed_response")
                                if _catalogue_tracker is not None:
                                    _catalogue_tracker.check_and_add_response(
                                        len(response.text.encode("utf-8"))
                                    )
                                answer, usage = response.text, response.usage
                                resolved_model = response.resolved_model
                                if simulator is not None:
                                    partition = simulator.observe(
                                        generation_start,
                                        prefix,
                                        prefix_words or 0,
                                        usage.input_tokens if usage else None,
                                        usage.output_tokens if usage else None,
                                    )
                                    usage = Usage(
                                        partition.logical_input, partition.output, partition
                                    )
                            finally:
                                timings["generation_ms"] = measured(
                                    (clock() - generation_start) / 1_000_000
                                )
                        else:
                            op_gen_ns: int | None = None
                            try:
                                response, op_gen_ns, generation_start = (
                                    _operational_hook.execute_generation(
                                        q_index, request, provider.generate
                                    )
                                )
                                attempted = True
                                if prefix is not None:
                                    attempt = prefix_attempts.get(prefix, 0) + 1
                                    prefix_attempts[prefix] = attempt
                                cache_now = (
                                    _operational_hook.cache_clock()
                                    if _operational_hook.cache_clock is not None
                                    else generation_start
                                )
                                if cache_aware:
                                    if previous_generation_start is not None:
                                        timings["inter_request_ns"] = {
                                            "origin": "measured",
                                            "value": cache_now - previous_generation_start,
                                        }
                                    previous_generation_start = cache_now
                                    _operational_hook.previous_generation_start_ns = (
                                        generation_start
                                    )
                                    _operational_hook.previous_cache_start_ns = cache_now
                                if hybrid is not None:
                                    timings["generation_ms"] = missing(
                                        "unavailable", "generation duration not recorded"
                                    )
                                answer, usage = response.text, response.usage
                                resolved_model = response.resolved_model
                                if simulator is not None:
                                    partition = simulator.observe(
                                        cache_now,
                                        prefix,
                                        prefix_words or 0,
                                        usage.input_tokens if usage else None,
                                        usage.output_tokens if usage else None,
                                    )
                                    usage = Usage(
                                        partition.logical_input, partition.output, partition
                                    )
                                _operational_hook.record_terminal_usage(q_index, usage)
                            finally:
                                term_ns = (
                                    op_gen_ns
                                    if op_gen_ns is not None
                                    else _operational_hook.last_attempt_duration_ns(q_index)
                                )
                                if term_ns is not None:
                                    attempted = True
                                    timings["generation_ms"] = measured(term_ns / 1_000_000)
                except OperationalStopSignal as sig:
                    assert _operational_hook is not None
                    if sig.logical_reason == "budget_refused":
                        status = "failed"
                        if _operational_hook.last_attempt_start_ns(q_index) is None:
                            category = "provider_error"
                            reason = "operational budget refused"
                        else:
                            attempted = True
                            category = (
                                _operational_hook.last_attempt_failure_category(q_index)
                                or "provider_error"
                            )
                            failure_stage = "generation"
                            reason = "operational retry budget refused"
                    elif _operational_hook.last_attempt_start_ns(q_index) is None:
                        context = None
                        attempted = False
                        budget = missing("not_applicable", "interrupted before generation")
                        timings = {
                            name: missing("unavailable", "interrupted before completion")
                            for name in ("end_to_end_ms", "retrieval_ms", "generation_ms")
                        }
                        if hybrid_row is not None:
                            timings["routing_ms"] = missing(
                                "unavailable", "interrupted before completion"
                            )
                            routing["state"] = "not_reached"
                            routing["reason"] = "interrupted_before_routing"
                        status, reason, stop = "interrupted", "execution interrupted", "interrupted"
                    else:
                        attempted = True
                        status = "failed"
                        category = (
                            _operational_hook.last_attempt_failure_category(q_index)
                            or "provider_error"
                        )
                        failure_stage = "generation"
                        reason = f"provider {category} (retry interrupted)"
                        stop = "interrupted"
                except CatalogueCeilingError as error:
                    if dense_row is not None and dense_row.query.attempted:
                        failure_stage = "query_embedding"
                    status, reason = "interrupted", str(error)
                    stop, ceiling_reason = "interrupted", str(error)
                except EmbeddingError as error:
                    if dense_row is None:
                        raise
                    status, category, reason = "failed", error.category, str(error)
                    failure_stage = "query_embedding"
                    if category in ("authentication", "access_denied"):
                        dense_fatal = category
                except ProviderError as error:
                    status, category = "failed", error.category
                    if attempted:
                        failure_stage = "generation"
                    reason = f"provider {category}" + (
                        f" ({error.diagnostic})" if error.diagnostic else ""
                    )
                    answer, usage = error.response_text, error.usage
                    resolved_model = error.resolved_model
                    if category in ("authentication", "access_denied"):
                        stop, fatal_category = "skipped", category
                except KeyboardInterrupt:
                    status, reason, stop = "interrupted", "execution interrupted", "interrupted"
                    if _operational_hook is not None:
                        _operational_hook.budgets.trigger_stop("cooperative_interrupt")
                        _operational_hook.mark_interrupted(
                            q_index, question.id, "cooperative_interrupt"
                        )
                finally:
                    timings["end_to_end_ms"] = measured((clock() - start) / 1_000_000)
            tokens = token_measurements(
                system,
                user,
                context.rendered_text if context else "",
                answer,
                usage,
                attempted,
                token_source,
            )
            if context is None:
                tokens["context"] = missing("unavailable", "context not built")
                tokens["prompt"] = missing("not_applicable", "prompt not built")
            elif hybrid is not None and "estimated_prompt_tokens" not in budget:
                tokens["prompt"] = missing("not_applicable", "prompt estimate not completed")
            retained: dict[str, Json] = {
                "segments": [s.to_dict() for s in context.segments] if context else []
            }
            if context is not None and config.retain_delivered_context:
                retained["text"] = context.rendered_text
            cache_usage = (usage.cache if usage else None) or CacheUsage() if cache_aware else None
            row: dict[str, Json] = {
                "question_id": question.id,
                "strategy_id": strategy.strategy_id,
                "status": status,
                "request_attempted": attempted,
                "delivered_context": retained,
                "trace": context.trace
                if context
                else missing("not_applicable", "context not built"),
                "timings": timings,
                "budget_check": budget,
                "tokens": tokens,
                "cost": cost(
                    tokens,
                    prices,
                    attempted,
                    offline or simulated_transport,
                    cache_usage=cache_usage,
                    cache_source=cache_source,
                ),
            }
            if cache_usage is not None:
                row["cache"] = cache_evidence(
                    policy,
                    cache_source,
                    prefix,
                    attempt,
                    attempted,
                    cache_usage,
                    resolved_model,
                    prefix_words,
                )
            if hybrid_row is not None:
                row["routing"] = routing
            if dense_row is not None:
                query = dense_row.query
                query_tokens = query.tokens
                query_cost = embedding_cost(query_tokens, embedding_prices, embedding_illustrative)
                timings["query_embedding_ms"] = (
                    measured(context.query_embedding_ms)
                    if context is not None and context.query_embedding_ms is not None
                    else query.timing
                )
                timings["similarity_search_ms"] = (
                    measured(dense_row.search_ms)
                    if dense_row.search_ms is not None
                    else missing("unavailable", "similarity search did not start")
                )
                emb_row: dict[str, Json] = {
                    "attempted": query.attempted,
                    "completed": dense_row.query_vector_sha256 is not None,
                    "tokens": query_tokens,
                    "cost": query_cost,
                    "identity_ref": "embedding",
                    "query_vector_sha256": dense_row.query_vector_sha256
                    or missing("unavailable", "query vector not available"),
                }
                if dense_row.is_remote:
                    emb_row["provider_reported_cost"] = query.provider_reported_cost(
                        dense_row.identity.kind
                    )
                row["embedding"] = emb_row
                as_object(as_object(row["cost"])["excluded"])["embeddings"] = (
                    "reported separately from generation"
                )
                if context is None:
                    row["trace"] = missing("unavailable", reason or "ranking did not complete")
            else:
                row["embedding"] = missing("not_applicable", "strategy does not use embeddings")
            if failure_stage is not None:
                row["failure_stage"] = failure_stage
            if answer is not None:
                row["answer"] = answer
            if reason is not None:
                row["reason"] = reason
            if category is not None:
                row["failure_category"] = category
            observations.append(row)
            evaluation = evaluate(
                status,
                answer,
                annotations[question.id],
                delivered,
                attempted,
                delivered_segments=context.segments if context else (),
                passages=passages if passage_evidence else None,
            )
            evaluation["question_id"] = question.id
            evaluation["strategy_id"] = strategy.strategy_id
            evaluations.append(evaluation)
    statuses = {o["status"] for o in observations}
    run_status = (
        "interrupted"
        if "interrupted" in statuses
        else "complete"
        if statuses == {"completed"}
        else "partial"
    )
    provider_data = provider.identity.to_dict()
    experiment: dict[str, Json] = {
        "config_fingerprint": config.fingerprint(),
        "effective_config": config.effective_config(),
        "methods": dict(METHODS),
        "strategy_descriptions": list[Json](descriptions),
        "strategy_differences": [
            "delivered context: all documents versus top-k qualifying passages",
            "rendering: document blocks versus passage blocks",
            "RAG-only ranking latency",
            "RAG-only paragraph preparation",
        ],
    }
    if passage_evidence:
        as_object(experiment["methods"])["evidence_coverage"] = "doc-passage-v1"
    if hybrid is not None:
        as_object(experiment["methods"])["hybrid_routing"] = HYBRID_POLICY
    if cache_aware:
        as_object(experiment["methods"])["generation_cache"] = CACHE_METHOD
    embedding: dict[str, Json] = missing("not_applicable", "Dense RAG not configured")
    embedding_preparation: dict[str, Json] = embedding
    embedding_timings: dict[str, Json] = embedding
    identity_payload: dict[str, Json] = {
        "dataset_fingerprint": dataset.fingerprint,
        "config_fingerprint": config.fingerprint(),
        "contextra_version": version("contextra"),
        "methods": experiment["methods"],
        "provider": provider_data,
    }
    if dense is not None:
        unavailable = missing("unavailable", "not reported by embedding provider")
        resolved = dense.resolved_identity if dense.preparation.items_completed else None
        embedding = (
            dense.provider.identity.to_dict()
            | dense.describe()
            | {
                "resolved_model": resolved.model if resolved else unavailable,
                "digest": resolved.digest if resolved and resolved.digest else unavailable,
                "version": resolved.version if resolved and resolved.version else unavailable,
                "tokenizer": resolved.tokenizer if resolved and resolved.tokenizer else unavailable,
                "dimension": dense.dimension if resolved is not None else unavailable,
            }
        )
        if dense.is_remote:
            cap = capability_for(dense.identity.kind, dense.identity.model)
            mode = dense.embedding_mode
            exec_source = "simulated_transport" if dense.is_simulated else "endpoint"
            embedding |= {
                "mode": mode,
                "role_contract": cap.role_contract,
                "encoding_format": cap.encoding_format,
                "batch_unit": "document_groups" if mode == "contextual" else "passages",
                "simulated": dense.is_simulated,
                "execution_source": exec_source,
                "upstream_provider": (
                    resolved.upstream_provider
                    if resolved and resolved.upstream_provider
                    else unavailable
                ),
                "requested_routing": (
                    dense.identity.settings.get("provider")
                    if dense.identity.kind == "openrouter"
                    else None
                ),
            }
        work = dense.preparation
        prep_tokens = work.tokens
        embedding_preparation = {
            "status": "failed"
            if prep_error
            else (
                "completed"
                if dense.corpus_vector_sha256 is not None
                else ("interrupted" if dense.segmentation_ms is not None else "skipped")
            ),
            "attempted": work.attempted,
            "batches_attempted": len(work.batches),
            "batches_completed": work.batches_completed,
            "items_attempted": work.items_attempted,
            "items_completed": work.items_completed,
            "tokens": prep_tokens,
            "cost": embedding_cost(prep_tokens, embedding_prices, embedding_illustrative),
            "corpus_vector_sha256": dense.corpus_vector_sha256
            or missing("unavailable", "corpus index preparation did not complete"),
        }
        if dense.is_remote:
            if dense.embedding_mode == "contextual":
                embedding_preparation["groups_attempted"] = work.groups_attempted
                embedding_preparation["groups_completed"] = work.groups_completed
            embedding_preparation["provider_reported_cost"] = work.provider_reported_cost(
                dense.identity.kind
            )
        if prep_error is not None:
            embedding_preparation["failure_category"] = prep_error.category
            embedding_preparation["reason"] = str(prep_error)
        elif dense.corpus_vector_sha256 is None:
            embedding_preparation["reason"] = "run interrupted during or before Dense preparation"
        embedding_timings = {
            "segmentation_ms": measured(dense.segmentation_ms)
            if dense.segmentation_ms is not None
            else missing("unavailable", "segmentation did not start"),
            "corpus_embedding_ms": work.timing,
        }
        identity_payload["embedding"] = embedding
        experiment["strategy_differences"] = [
            "Full Context delivers all documents; BM25 selects positive-scoring passages "
            "and Dense RAG ranks all passages, including zero and negative similarities.",
            "Both RAG strategies use paragraph-v1, shared top-k and the same passage blocks.",
            "Dense RAG prepares corpus embeddings once and embeds each query separately.",
            "Generation settings, instructions, budget and evaluation rules are shared.",
        ]
    experiment["experiment_fingerprint"] = fingerprint(identity_payload)
    data: dict[str, Json] = {
        "schema": result_schema(config.strategies, provider.identity.kind),
        "run": {
            "run_id": run_id,
            "status": run_status,
            "started_at": started_at,
            "finished_at": _utc(),
            "contextra_version": version("contextra"),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        },
        "experiment": experiment,
        "dataset": {
            "dataset_id": manifest["dataset_id"],
            "version": manifest["version"],
            "fingerprint": dataset.fingerprint,
            "license": manifest["license"],
            "language": manifest["language"],
            "question_ids": list[Json](question_ids),
        },
        "provider": provider_data,
        "retention": {
            "generated_answers": True,
            "delivered_context": "full_text"
            if config.retain_delivered_context
            else "references_only",
            "evaluator_reference_data": True,
            "credentials": False,
            "embedding_vectors": False,
        },
        "strategy_preparation_ms": preparation,
        "embedding": embedding,
        "embedding_preparation": embedding_preparation,
        "embedding_preparation_timings": embedding_timings,
        "observations": list[Json](observations),
        "evaluation": list[Json](evaluations),
        "aggregates": (aggregate_v3 if hybrid is not None else aggregate_v2)(
            observations,
            evaluations,
            embedding_preparation,
            embedding_prices,
            embedding_illustrative,
        ),
        "limitations": list(LIMITATIONS),
    }
    if document_ids:
        as_object(data["dataset"]).update(
            document_count=len(document_ids),
            document_order_sha256=fingerprint(document_ids),
        )
    if hybrid is not None:
        data["hybrid_preparation"] = hybrid_preparation
        as_array(experiment["strategy_differences"]).append(
            "Hybrid estimates the full request before generation and uses the lexical "
            "delegate when it exceeds the routing cap."
        )
    if cache_aware:
        data["generation_execution_source"] = cache_source
        as_array(experiment["strategy_differences"]).append(
            "CAG delivers Full Context with an explicit generation prefix cache policy."
            if "cag" in config.strategies
            else "Native generation uses an unmarked request for every treatment."
        )
        as_array(data["limitations"]).extend(
            (
                "Cache reads can be partial. First attempts do not establish a cold cache.",
                "Simulated cache evidence does not establish endpoint hits, timing or billing.",
            )
        )
        add_cache_aggregates(as_object(data["aggregates"]), observations)
    data["deterministic_content_sha256"] = deterministic_fingerprint(data)
    result = ExperimentResult(canonical(data))
    if reserved is not None:
        save_reserved(result, reserved)
    return result


def _run_v5(
    config: ExperimentConfig,
    dataset: Dataset,
    *,
    provider: Provider | None,
    strategies: Sequence[Strategy] | None,
    embedding_provider: EmbeddingProvider | None,
    output_dir: Path | None,
    clock: Callable[[], int],
) -> ExperimentResult:
    treatment = config.retrieval_treatment
    assert treatment is not None
    try:
        check_v5_corpus_bounds(dataset.corpus, dataset.questions)
        seg_start = clock()
        prebuilt_manifest = build_chunk_manifest(dataset.corpus, treatment)
        prebuilt_segmentation_ms = (clock() - seg_start) / 1_000_000
    except ValueError as error:
        raise ConfigError(f"v5 workload exceeds bounds: {error}") from None

    provider = resolve_provider(config, provider)
    provided = tuple(strategies) if strategies is not None else None
    if provided is not None:
        if (
            len(provided) != 1
            or type(provided[0]) is not ConfiguredRetrievalStrategy
            or provided[0].treatment != treatment
        ):
            raise ConfigError(
                "schema_version 2 requires ConfiguredRetrievalStrategy matching effective treatment"
            )
        if provided[0].dense is not None:
            if (
                embedding_provider is not None
                and provided[0].dense.provider is not embedding_provider
            ):
                raise ConfigError(
                    "Dense strategy and embedding_provider must use the same provider"
                )
            embedding_provider = provided[0].dense.provider
    generation_secret = (
        authorize(config.provider_identity)
        if config.uses_dense and config.provider_identity.kind != "offline"
        else None
    )
    embedding_provider, embedding_secret = resolve_embedding(
        config, embedding_provider, generation_secret
    )
    active_strategies = (
        provided if provided is not None else make_strategies(config, clock, embedding_provider)
    )
    strategy = active_strategies[0]
    assert isinstance(strategy, ConfiguredRetrievalStrategy)
    dense = strategy.dense
    descriptions = [strategy.describe()]
    canonical(descriptions[0])

    run_id = str(uuid4())
    reserved = (
        reserve_output(Path(output_dir), run_id, reject_symlinks=True)
        if output_dir is not None
        else None
    )
    try:
        if dense is not None:
            run_canaries = collect_canaries(
                [
                    *(item for doc in dataset.corpus for item in (doc.text, doc.title)),
                    *(q.text for q in dataset.questions),
                ]
            )
            dense.configure_run(
                config.embedding_identity,
                tuple(value for value in (embedding_secret, generation_secret) if value),
                canaries=run_canaries,
            )
        return _execute_v5(
            config,
            dataset,
            provider,
            strategy,
            descriptions,
            run_id,
            reserved,
            clock,
            prebuilt_manifest=prebuilt_manifest,
            prebuilt_segmentation_ms=prebuilt_segmentation_ms,
        )
    finally:
        strategy.release()
        if reserved is not None:
            for stream in reserved[1:]:
                if not stream.closed:
                    stream.close()


def _execute_v5(
    config: ExperimentConfig,
    dataset: Dataset,
    provider: Provider,
    strategy: ConfiguredRetrievalStrategy,
    descriptions: list[dict[str, Json]],
    run_id: str,
    reserved: tuple[Path, "TextIO", "TextIO"] | None,
    clock: Callable[[], int],
    *,
    prebuilt_manifest: tuple[ChunkRecord, ...],
    prebuilt_segmentation_ms: float,
) -> ExperimentResult:
    started_at = _utc()
    treatment = strategy.treatment
    dense = strategy.dense
    question_ids = [q.id for q in dataset.questions]
    if type(provider) is OfflineProvider:
        gen_exec_source = "offline_fixture"
    elif isinstance(provider, AnthropicProvider):
        gen_exec_source = "simulated_transport" if provider.is_simulated else "endpoint"
    elif type(provider) is OpenAICompatibleProvider:
        gen_exec_source = "endpoint"
    elif getattr(provider, "is_simulated", False) is True:
        gen_exec_source = "simulated_transport"
    else:
        gen_exec_source = "injected_provider"
    illustrative_generation = gen_exec_source != "endpoint"
    token_source = gen_exec_source
    manifest_info = dataset.manifest.to_dict()
    passage_evidence = manifest_info["schema_version"] in (2, 3)
    passages = {p.passage_id: p for p in segment(dataset.corpus)} if passage_evidence else {}

    stop: str | None = None
    fatal_category = "authentication"
    dense_fatal: str | None = None
    prep_error: EmbeddingError | None = None
    prep_start = clock()
    try:
        strategy.prepare(
            dataset.corpus,
            prebuilt_manifest=prebuilt_manifest,
            prebuilt_segmentation_ms=prebuilt_segmentation_ms,
        )
    except EmbeddingError as error:
        if dense is None:
            raise
        prep_error = error
    except KeyboardInterrupt:
        stop = "interrupted"
    prep_duration = prebuilt_segmentation_ms + (clock() - prep_start) / 1_000_000
    preparation: dict[str, Json] = {treatment.strategy_id: measured(prep_duration)}

    manifest_list = strategy.manifest
    manifest_dicts = [c.to_manifest_dict() for c in manifest_list]
    index_sha256 = manifest_index_sha256(dataset.fingerprint, manifest_list, treatment)
    redundancy = summarize_manifest_redundancy(dataset.corpus, manifest_list)

    prep_status = (
        "failed"
        if prep_error is not None
        else ("interrupted" if stop == "interrupted" else "completed")
    )
    retrieval_preparation: dict[str, Json] = {
        "status": prep_status,
        "chunk_count": len(manifest_list),
        "total_chunk_chars": redundancy["total_chars"],
        "unique_chunk_chars": redundancy["unique_chars"],
        "redundant_chunk_chars": redundancy["redundant_chars"],
        "total_chunk_utf8_bytes": redundancy["total_utf8_bytes"],
        "unique_chunk_utf8_bytes": redundancy["unique_utf8_bytes"],
        "redundant_chunk_utf8_bytes": redundancy["redundant_utf8_bytes"],
        "segmentation_ms": (
            measured(strategy.segmentation_ms)
            if strategy.segmentation_ms is not None
            else missing("unavailable", "segmentation did not complete")
        ),
        "lexical_setup_ms": (
            measured(strategy.lexical_setup_ms)
            if treatment.uses_lexical and strategy.lexical_setup_ms is not None
            else (
                missing("unavailable", "lexical setup did not complete")
                if treatment.uses_lexical
                else missing("not_applicable", "strategy does not use lexical index")
            )
        ),
        "corpus_embedding_ms": (
            dense.preparation.timing
            if dense is not None
            else missing("not_applicable", "strategy does not use embeddings")
        ),
    }
    if prep_error is not None:
        retrieval_preparation["failure_category"] = prep_error.category
        retrieval_preparation["reason"] = str(prep_error)
    elif stop == "interrupted":
        retrieval_preparation["reason"] = "preparation interrupted"

    system = as_string(config.table("prompt")["instructions"])
    generation = config.table("generation")
    settings = config.provider_settings
    timeout = as_number(settings.get("timeout_seconds", 60.0))
    seed_value = generation["seed"]
    seed = seed_value if type(seed_value) is int else None
    window = config.context_window_tokens
    price_value = config.effective_config()["pricing"]
    prices = as_object(price_value) if price_value is not None else None
    annotations = {a.question_id: a for a in dataset.annotations}
    source_documents = {d.id: d.text for d in dataset.corpus}
    raw_embedding_prices = config.effective_config().get("embedding_pricing")
    embedding_prices = as_object(raw_embedding_prices) if raw_embedding_prices is not None else None
    emb_exec_source = dense.execution_source_v5() if dense is not None else None
    embedding_fixture = emb_exec_source == "offline_fixture"
    embedding_illustrative = dense is not None and emb_exec_source != "endpoint"

    observations: list[dict[str, Json]] = []
    evaluations: list[dict[str, Json]] = []
    for question in dataset.questions:
        status = stop or "completed"
        reason: str | None = (
            f"aborted after {fatal_category.replace('_', ' ')} failure"
            if stop == "skipped"
            else "run interrupted"
            if stop
            else None
        )
        category: str | None = None
        failure_stage: str | None = None
        strategy.last_stage_trace = None
        if dense is not None:
            dense.reset_query()
            if stop is None and dense_fatal is not None:
                status = "skipped"
                reason = f"aborted after embedding {dense_fatal.replace('_', ' ')} failure"
            elif stop is None and prep_error is not None:
                status, category, reason = "failed", prep_error.category, str(prep_error)
                failure_stage = "corpus_embedding"
                if category in ("authentication", "access_denied"):
                    dense_fatal = category

        context: ContextResult | None = None
        answer: str | None = None
        usage: Usage | None = None
        resolved_model: str | None = None
        attempted = False
        user = ""
        delivered: tuple[tuple[str, str], ...] = ()
        timings: dict[str, Json] = {
            name: missing(
                "not_applicable" if name == "generation_ms" else "unavailable",
                "execution stage not started",
            )
            for name in ("end_to_end_ms", "retrieval_ms", "generation_ms")
        }
        budget: dict[str, Json] = missing("not_applicable", "prompt not built")
        if status == "completed":
            start = clock()
            try:
                context = strategy.build_context(question)
                if context.retrieval_ms is not None:
                    timings["retrieval_ms"] = measured(context.retrieval_ms)
                user = render_user(context.rendered_text, question.text)
                delivered = tuple(
                    (s.document_id, source_documents[s.document_id][s.char_start : s.char_end])
                    for s in context.segments
                )
                estimated = prompt_estimate(system, user)
                compatible = estimated + config.max_output_tokens <= window
                budget = {
                    "estimated_prompt_tokens": estimated,
                    "max_output_tokens": config.max_output_tokens,
                    "context_window_tokens": window,
                    "compatible": compatible,
                    "origin": "estimated",
                    "method": ESTIMATOR,
                }
                if not compatible:
                    status = "incompatible"
                    reason = (
                        f"estimated prompt {estimated} + reserved output "
                        f"{config.max_output_tokens} exceeds configured context window {window}"
                    )
                else:
                    request = GenerationRequest(
                        provider.identity.model,
                        system,
                        user,
                        question.text,
                        as_number(generation["temperature"]),
                        config.max_output_tokens,
                        seed,
                        timeout,
                        None,
                        "not_requested",
                    )
                    generation_start = clock()
                    attempted = True
                    try:
                        response = provider.generate(request)
                        if (
                            not isinstance(response, GenerationResponse)
                            or not isinstance(response.text, str)
                            or (
                                response.usage is not None and not isinstance(response.usage, Usage)
                            )
                        ):
                            raise ProviderError("malformed_response")
                        answer, usage, resolved_model = (
                            response.text,
                            response.usage,
                            response.resolved_model,
                        )
                    finally:
                        timings["generation_ms"] = measured(
                            (clock() - generation_start) / 1_000_000
                        )
            except EmbeddingError as error:
                if dense is None:
                    raise
                status, category, reason = "failed", error.category, str(error)
                failure_stage = "query_embedding"
                if category in ("authentication", "access_denied"):
                    dense_fatal = category
            except ProviderError as error:
                status, category = "failed", error.category
                if attempted:
                    failure_stage = "generation"
                reason = f"provider {category}" + (
                    f" ({error.diagnostic})" if error.diagnostic else ""
                )
                answer, usage, resolved_model = (
                    error.response_text,
                    error.usage,
                    error.resolved_model,
                )
                if category in ("authentication", "access_denied"):
                    stop, fatal_category = "skipped", category
            except KeyboardInterrupt:
                status, reason, stop = "interrupted", "execution interrupted", "interrupted"
            finally:
                timings["end_to_end_ms"] = measured((clock() - start) / 1_000_000)

        tokens = token_measurements(
            system,
            user,
            context.rendered_text if context else "",
            answer,
            usage,
            attempted,
            token_source,
        )
        if context is None:
            tokens["context"] = missing("unavailable", "context not built")
            tokens["prompt"] = missing("not_applicable", "prompt not built")
        retained: dict[str, Json] = {
            "segments": [s.to_dict() for s in context.segments] if context else []
        }
        if context is not None and config.retain_delivered_context:
            retained["text"] = context.rendered_text
        trace_payload: Json
        if context is not None:
            trace_payload = context.trace
        elif strategy.last_stage_trace is not None:
            trace_payload = strategy.last_stage_trace
        else:
            trace_payload = missing("unavailable", reason or "ranking did not complete")

        row: dict[str, Json] = {
            "question_id": question.id,
            "strategy_id": treatment.strategy_id,
            "status": status,
            "request_attempted": attempted,
            "delivered_context": retained,
            "trace": trace_payload,
            "timings": timings,
            "budget_check": budget,
            "tokens": tokens,
            "cost": cost(tokens, prices, attempted, illustrative_generation),
        }
        if dense is not None:
            query = dense.query
            query_tokens = query.tokens
            query_cost = embedding_cost(query_tokens, embedding_prices, embedding_illustrative)
            timings["query_embedding_ms"] = (
                measured(context.query_embedding_ms)
                if context is not None and context.query_embedding_ms is not None
                else query.timing
            )
            timings["similarity_search_ms"] = (
                measured(dense.search_ms)
                if dense.search_ms is not None
                else missing("unavailable", "similarity search did not start")
            )
            emb_row: dict[str, Json] = {
                "attempted": query.attempted,
                "completed": dense.query_vector_sha256 is not None,
                "tokens": query_tokens,
                "cost": query_cost,
                "identity_ref": "embedding",
                "query_vector_sha256": dense.query_vector_sha256
                or missing("unavailable", "query vector not available"),
            }
            if dense.is_remote:
                emb_row["provider_reported_cost"] = query.provider_reported_cost(
                    dense.identity.kind
                )
            row["embedding"] = emb_row
            as_object(as_object(row["cost"])["excluded"])["embeddings"] = (
                "reported separately from generation"
            )
        else:
            row["embedding"] = missing("not_applicable", "strategy does not use embeddings")
        if failure_stage is not None:
            row["failure_stage"] = failure_stage
        if attempted and isinstance(resolved_model, str) and resolved_model.strip():
            row["resolved_model"] = resolved_model.strip()
        if answer is not None:
            row["answer"] = answer
        if reason is not None:
            row["reason"] = reason
        if category is not None:
            row["failure_category"] = category
        observations.append(row)
        evaluation = evaluate(
            status,
            answer,
            annotations[question.id],
            delivered,
            attempted,
            delivered_segments=context.segments if context else (),
            passages=passages if passage_evidence else None,
        )
        evaluation["question_id"] = question.id
        evaluation["strategy_id"] = treatment.strategy_id
        evaluations.append(evaluation)

    statuses = {o["status"] for o in observations}
    run_status = (
        "interrupted"
        if "interrupted" in statuses
        else "complete"
        if statuses == {"completed"}
        else "partial"
    )
    provider_data = provider.identity.to_dict()
    methods: dict[str, Json] = {
        "segmentation": treatment.segmentation,
        "retrieval": treatment.scoring,
        "reranker": treatment.reranker,
        "assembly": TREATMENT_ASSEMBLY_METHOD,
        "token_estimator": ESTIMATOR,
        "normalization": "norm-v1",
        "abstention": "sentinel-exact-v1",
        "evaluation": "eval-v1",
    }
    if treatment.lexical_analyzer is not None:
        methods["tokenizer"] = treatment.lexical_analyzer
    if passage_evidence:
        methods["evidence_coverage"] = "doc-passage-v1"

    emb_id_dict = config.embedding_identity.to_dict() if dense is not None else None
    retrieval_treatment = treatment.to_payload(emb_id_dict) | {
        "treatment_fingerprint": treatment.treatment_fingerprint(emb_id_dict),
        "retrieval_index_sha256": index_sha256,
    }
    embedding: dict[str, Json] = missing("not_applicable", "strategy does not use embeddings")
    embedding_preparation: dict[str, Json] = embedding
    embedding_timings: dict[str, Json] = embedding
    if dense is not None:
        unavailable = missing("unavailable", "not reported by embedding provider")
        resolved = dense.resolved_identity if dense.preparation.items_completed else None
        emb_settings = dense.identity.settings
        emb_meta: dict[str, Json] = {
            "strategy": treatment.strategy_id,
            "top_k": treatment.top_k,
            "segmentation": treatment.segmentation,
            "scoring": DENSE_SCORING_METHOD,
            "document_prefix": emb_settings["document_prefix"],
            "query_prefix": emb_settings["query_prefix"],
        }
        if treatment.chunk_size is not None and treatment.chunk_overlap is not None:
            emb_meta["chunk_size"] = treatment.chunk_size
            emb_meta["chunk_overlap"] = treatment.chunk_overlap
        embedding = (
            dense.provider.identity.to_dict()
            | emb_meta
            | {
                "fixture": embedding_fixture,
                "execution_source": emb_exec_source,
                "resolved_model": resolved.model if resolved else unavailable,
                "digest": resolved.digest if resolved and resolved.digest else unavailable,
                "version": resolved.version if resolved and resolved.version else unavailable,
                "tokenizer": resolved.tokenizer if resolved and resolved.tokenizer else unavailable,
                "dimension": dense.dimension if dense.dimension is not None else unavailable,
            }
        )
        if dense.is_remote:
            cap = capability_for(dense.identity.kind, dense.identity.model)
            embedding |= {
                "embedding_mode": "independent",
                "mode": "independent",
                "role_contract": cap.role_contract,
                "encoding_format": cap.encoding_format,
                "batch_unit": "passages",
                "simulated": emb_exec_source == "simulated_transport",
                "execution_source": emb_exec_source,
                "upstream_provider": (
                    resolved.upstream_provider
                    if resolved and resolved.upstream_provider
                    else unavailable
                ),
                "requested_routing": (
                    dense.identity.settings.get("provider")
                    if dense.identity.kind == "openrouter"
                    else None
                ),
            }
        work = dense.preparation
        prep_tokens = work.tokens
        embedding_preparation = {
            "status": "failed"
            if prep_error
            else (
                "completed"
                if dense.corpus_vector_sha256 is not None
                else ("interrupted" if dense.segmentation_ms is not None else "skipped")
            ),
            "attempted": work.attempted,
            "batches_attempted": len(work.batches),
            "batches_completed": work.batches_completed,
            "items_attempted": work.items_attempted,
            "items_completed": work.items_completed,
            "tokens": prep_tokens,
            "cost": embedding_cost(prep_tokens, embedding_prices, embedding_illustrative),
            "corpus_vector_sha256": dense.corpus_vector_sha256
            or missing("unavailable", "corpus index preparation did not complete"),
        }
        if dense.is_remote:
            embedding_preparation["provider_reported_cost"] = work.provider_reported_cost(
                dense.identity.kind
            )
        if prep_error is not None:
            embedding_preparation["failure_category"] = prep_error.category
            embedding_preparation["reason"] = str(prep_error)
        elif dense.corpus_vector_sha256 is None:
            embedding_preparation["reason"] = "run interrupted during or before Dense preparation"
        embedding_timings = {
            "segmentation_ms": measured(dense.segmentation_ms)
            if dense.segmentation_ms is not None
            else missing("unavailable", "segmentation did not start"),
            "corpus_embedding_ms": work.timing,
        }

    experiment: dict[str, Json] = {
        "config_fingerprint": config.fingerprint(),
        "effective_config": config.effective_config(),
        "methods": methods,
        "strategy_descriptions": list[Json](descriptions),
        "strategy_differences": [
            f"single retrieval treatment: {treatment.strategy_id} ({treatment.segmentation}, "
            f"scoring={treatment.scoring}, reranker={treatment.reranker}, "
            f"C={treatment.candidate_depth}, k={treatment.top_k})",
            "rank-order exact-slice context assembly without overlap deduplication or compression",
        ],
    }
    identity_payload: dict[str, Json] = {
        "dataset_fingerprint": dataset.fingerprint,
        "config_fingerprint": config.fingerprint(),
        "contextra_version": version("contextra"),
        "methods": methods,
        "provider": provider_data,
        "retrieval_treatment": retrieval_treatment,
    }
    if dense is not None:
        identity_payload["embedding"] = embedding
    experiment["experiment_fingerprint"] = fingerprint(identity_payload)

    data: dict[str, Json] = {
        "schema": RESULT_V5_SCHEMA,
        "run": {
            "run_id": run_id,
            "status": run_status,
            "started_at": started_at,
            "finished_at": _utc(),
            "contextra_version": version("contextra"),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        },
        "experiment": experiment,
        "dataset": {
            "dataset_id": manifest_info["dataset_id"],
            "version": manifest_info["version"],
            "fingerprint": dataset.fingerprint,
            "license": manifest_info["license"],
            "language": manifest_info["language"],
            "document_count": len(dataset.corpus),
            "document_order_sha256": fingerprint([d.id for d in dataset.corpus]),
            "question_ids": list[Json](question_ids),
        },
        "provider": provider_data,
        "generation_execution_source": gen_exec_source,
        "retention": {
            "generated_answers": True,
            "delivered_context": "full_text"
            if config.retain_delivered_context
            else "references_only",
            "evaluator_reference_data": True,
            "credentials": False,
            "embedding_vectors": False,
        },
        "retrieval_treatment": retrieval_treatment,
        "retrieval_manifest": list[Json](manifest_dicts),
        "retrieval_preparation": retrieval_preparation,
        "strategy_preparation_ms": preparation,
        "embedding": embedding,
        "embedding_preparation": embedding_preparation,
        "embedding_preparation_timings": embedding_timings,
        "observations": list[Json](observations),
        "evaluation": list[Json](evaluations),
        "aggregates": aggregate_v2(
            observations,
            evaluations,
            embedding_preparation,
            embedding_prices,
            embedding_fixture,
            illustrative_cost=embedding_illustrative,
            dense_strategies=("dense_rag", "fusion_rag"),
        ),
        "limitations": [
            *LIMITATIONS,
            "Retrieval configuration results are bounded to the configured segmentation, "
            "analyzer, candidate depth, and offline fixtures where applicable.",
        ],
    }
    data["deterministic_content_sha256"] = deterministic_fingerprint(data)
    result = ExperimentResult(canonical(data))
    if reserved is not None:
        save_reserved(result, reserved)
    return result
