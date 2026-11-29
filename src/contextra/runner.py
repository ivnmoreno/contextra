"""One question-major runner coordinating execution-only contracts and evaluation."""

import platform
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import TextIO
from uuid import uuid4

from .accounting import ESTIMATOR, cost, measured, missing, prompt_estimate, token_measurements
from .config import ConfigError, ExperimentConfig, make_strategies, resolve_provider
from .dataset import Dataset, load_builtin_dataset, load_dataset
from .evaluation import evaluate
from .jsonio import Json, as_number, as_object, as_string, canonical, fingerprint
from .providers import GenerationRequest, GenerationResponse, Provider, ProviderError, Usage
from .results import (
    LIMITATIONS,
    METHODS,
    ExperimentResult,
    aggregate,
    deterministic_fingerprint,
    reserve_output,
    save_reserved,
)
from .strategies import ContextResult, Strategy, render_user


def _utc() -> str:
    return datetime.now(UTC).isoformat()


def run_experiment(
    config: ExperimentConfig,
    *,
    dataset: Dataset | None = None,
    provider: Provider | None = None,
    strategies: Sequence[Strategy] | None = None,
    output_dir: Path | None = None,
    clock: Callable[[], int] = time.perf_counter_ns,
) -> ExperimentResult:
    config = config.validated()
    dataset = (
        dataset
        if dataset is not None
        else (load_dataset(config.dataset_path) if config.dataset_path else load_builtin_dataset())
    )
    dataset.validate()
    provider = resolve_provider(config, provider)
    strategies = tuple(strategies) if strategies is not None else make_strategies(config, clock)
    if tuple(s.strategy_id for s in strategies) != config.strategies:
        raise ConfigError("actual strategy order/identities differ from effective configuration")
    descriptions = [s.describe() for s in strategies]
    for description in descriptions:
        canonical(description)
        if (
            description.get("strategy") == "lexical_rag"
            and description.get("top_k") != config.table("rag")["top_k"]
        ):
            raise ConfigError("actual retrieval settings differ from effective configuration")
    run_id = str(uuid4())
    reserved = reserve_output(Path(output_dir), run_id) if output_dir is not None else None
    try:
        return _execute(
            config, dataset, provider, strategies, descriptions, run_id, reserved, clock
        )
    finally:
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
) -> ExperimentResult:
    started_at = _utc()
    preparation: dict[str, Json] = {}
    stop: str | None = None
    fatal_category = "authentication"
    for strategy in strategies:
        start = clock()
        try:
            strategy.prepare(dataset.corpus)
        except KeyboardInterrupt:
            stop = "interrupted"
        finally:
            duration = (clock() - start) / 1_000_000
            preparation[strategy.strategy_id] = (
                measured(duration)
                if strategy.strategy_id != "full_context"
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
    observations: list[dict[str, Json]] = []
    evaluations: list[dict[str, Json]] = []
    offline = provider.identity.kind == "offline"
    for question in dataset.questions:
        for strategy in strategies:
            status = stop or "completed"
            reason: str | None = (
                f"aborted after {fatal_category.replace('_', ' ')} failure"
                if stop == "skipped"
                else "run interrupted"
                if stop
                else None
            )
            category: str | None = None
            context: ContextResult | None = None
            answer: str | None = None
            usage: Usage | None = None
            attempted = False
            user = ""
            delivered: tuple[tuple[str, str], ...] = ()
            timings: dict[str, Json] = {
                name: missing(
                    "not_applicable"
                    if name == "generation_ms"
                    or (name == "retrieval_ms" and strategy.strategy_id == "full_context")
                    else "unavailable",
                    "execution stage not started",
                )
                for name in ("end_to_end_ms", "retrieval_ms", "generation_ms")
            }
            budget: dict[str, Json] = missing("not_applicable", "prompt not built")
            if stop is None:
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
                        )
                        attempted = True
                        generation_start = clock()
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
                            answer, usage = response.text, response.usage
                        finally:
                            timings["generation_ms"] = measured(
                                (clock() - generation_start) / 1_000_000
                            )
                except ProviderError as error:
                    status, category = "failed", error.category
                    reason = f"provider {category}" + (
                        f" ({error.diagnostic})" if error.diagnostic else ""
                    )
                    answer, usage = error.response_text, error.usage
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
                "offline_fixture" if offline else "endpoint",
            )
            if context is None:
                tokens["context"] = missing("unavailable", "context not built")
                tokens["prompt"] = missing("not_applicable", "prompt not built")
            retained: dict[str, Json] = {
                "segments": [s.to_dict() for s in context.segments] if context else []
            }
            if context is not None and config.retain_delivered_context:
                retained["text"] = context.rendered_text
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
                "cost": cost(tokens, prices, attempted, offline),
            }
            if answer is not None:
                row["answer"] = answer
            if reason is not None:
                row["reason"] = reason
            if category is not None:
                row["failure_category"] = category
            observations.append(row)
            evaluation = evaluate(status, answer, annotations[question.id], delivered, attempted)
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
    manifest = dataset.manifest.to_dict()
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
    experiment["experiment_fingerprint"] = fingerprint(
        {
            "dataset_fingerprint": dataset.fingerprint,
            "config_fingerprint": config.fingerprint(),
            "contextra_version": version("contextra"),
            "methods": dict(METHODS),
            "provider": provider_data,
        }
    )
    data: dict[str, Json] = {
        "schema": "contextra.result/1",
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
        },
        "provider": provider_data,
        "retention": {
            "generated_answers": True,
            "delivered_context": "full_text"
            if config.retain_delivered_context
            else "references_only",
            "evaluator_reference_data": True,
            "credentials": False,
        },
        "strategy_preparation_ms": preparation,
        "observations": list[Json](observations),
        "evaluation": list[Json](evaluations),
        "aggregates": aggregate(observations, evaluations),
        "limitations": list(LIMITATIONS),
    }
    data["deterministic_content_sha256"] = deterministic_fingerprint(data)
    result = ExperimentResult(canonical(data))
    if reserved is not None:
        save_reserved(result, reserved)
    return result
