"""Context construction; neither strategies nor their contract expose annotations."""

import hashlib
import math
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from itertools import groupby
from typing import Protocol, cast

from .accounting import (
    embedding_tokens,
    measured,
    missing,
    prompt_estimate,
    sum_embedding_measurements,
)
from .dataset import Corpus, ExecutionQuestion
from .embeddings import (
    EmbeddingCapability,
    EmbeddingError,
    EmbeddingIdentity,
    EmbeddingProvider,
    EmbeddingRequest,
    EmbeddingResponse,
    GroupedEmbeddingProvider,
    GroupedEmbeddingRequest,
    GroupedEmbeddingResponse,
    ProviderCostObservation,
    ResolvedIdentity,
    Vector,
    capability_for,
    collect_canaries,
    validate_grouped_response,
    validate_response,
)
from .jsonio import Json, as_number, as_object, as_string, canonical, fingerprint, loads
from .remote_embeddings import (
    OpenRouterEmbeddingProvider,
    PerplexityEmbeddingProvider,
    check_grouped_request_bounds,
)
from .retrieval import Passage, normalize_vector, rank, rank_dense, segment, tokenize


@dataclass(frozen=True)
class Segment:
    document_id: str
    char_start: int
    char_end: int
    sha256: str
    passage_id: str | None = None

    def to_dict(self) -> dict[str, Json]:
        result: dict[str, Json] = {
            "document_id": self.document_id,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "sha256": self.sha256,
        }
        if self.passage_id is not None:
            result["passage_id"] = self.passage_id
        return result


@dataclass(frozen=True)
class ContextResult:
    rendered_text: str
    segments: tuple[Segment, ...]
    trace_json: str
    retrieval_ms: float | None = None
    query_embedding_ms: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "segments", tuple(self.segments))
        as_object(loads(self.trace_json))

    @property
    def trace(self) -> dict[str, Json]:
        return as_object(loads(self.trace_json))


class Strategy(Protocol):
    @property
    def strategy_id(self) -> str: ...
    def describe(self) -> dict[str, Json]: ...
    def prepare(self, corpus: Corpus) -> None: ...
    def build_context(self, question: ExecutionQuestion) -> ContextResult: ...


class FullContext:
    strategy_id = "full_context"

    def __init__(self) -> None:
        self.corpus: Corpus = ()

    def describe(self) -> dict[str, Json]:
        return {"strategy": self.strategy_id, "policy": "complete_authorized_corpus"}

    def prepare(self, corpus: Corpus) -> None:
        self.corpus = tuple(corpus)

    def build_context(self, question: ExecutionQuestion) -> ContextResult:
        context = "\n\n".join(f"[DOCUMENT id={d.id}]\n{d.text}\n[/DOCUMENT]" for d in self.corpus)
        segments = tuple(
            Segment(d.id, 0, len(d.text), hashlib.sha256(d.text.encode()).hexdigest())
            for d in self.corpus
        )
        return ContextResult(
            context,
            segments,
            canonical(
                {
                    "strategy": self.strategy_id,
                    "document_order": [d.id for d in self.corpus],
                    "documents_delivered": len(self.corpus),
                    "documents_in_corpus": len(self.corpus),
                }
            ),
        )


class CacheAugmentedGeneration(FullContext):
    strategy_id = "cag"

    def describe(self) -> dict[str, Json]:
        return super().describe() | {
            "architecture": "full_context",
            "generation_cache_policy": "explicit_prefix",
        }


class LexicalRAG:
    strategy_id = "lexical_rag"

    def __init__(self, top_k: int = 3, clock: Callable[[], int] = time.perf_counter_ns) -> None:
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        self.top_k = top_k
        self.clock = clock
        self.passages = segment(())

    def describe(self) -> dict[str, Json]:
        return {
            "strategy": self.strategy_id,
            "top_k": self.top_k,
            "segmentation": "paragraph-v1",
            "tokenizer": "lexical-v1",
            "scoring": "bm25(k1=1.5,b=0.75)",
        }

    def prepare(self, corpus: Corpus) -> None:
        self.passages = segment(tuple(corpus))

    def build_context(self, question: ExecutionQuestion) -> ContextResult:
        start = self.clock()
        ranked = rank(self.passages, question.text)
        elapsed = (self.clock() - start) / 1_000_000
        selected = ranked[: self.top_k]
        context, segments = _render_passages(tuple(p for p, _ in selected))
        return ContextResult(
            context,
            segments,
            canonical(
                self.describe()
                | {
                    "query_tokens": list(tokenize(question.text)),
                    "ranked": [
                        {"passage_id": p.passage_id, "score": score, "rank": i}
                        for i, (p, score) in enumerate(ranked, 1)
                    ],
                    "selected": [p.passage_id for p, _ in selected],
                    "qualifying_count": len(ranked),
                }
            ),
            elapsed,
        )


def _render_passages(passages: tuple[Passage, ...]) -> tuple[str, tuple[Segment, ...]]:
    return (
        "\n\n".join(
            f"[PASSAGE document={p.document_id} position={p.position}]\n{p.text}\n[/PASSAGE]"
            for p in passages
        ),
        tuple(
            Segment(p.document_id, p.char_start, p.char_end, p.sha256, p.passage_id)
            for p in passages
        ),
    )


HYBRID_POLICY = "context_capacity_router_v1"


@dataclass(frozen=True)
class HybridDecision:
    prompt_tokens: int
    total_tokens: int
    full_context: ContextResult | None
    full_user_message: str = field(repr=False)

    @property
    def route(self) -> str:
        return "full_context" if self.full_context is not None else "lexical_rag"


class HybridRAG:
    strategy_id = "hybrid"

    def __init__(
        self,
        top_k: int,
        system: str,
        output_tokens: int,
        cap: int,
        window: int,
        clock: Callable[[], int] = time.perf_counter_ns,
    ) -> None:
        self.full = FullContext()
        self.lexical = LexicalRAG(top_k, clock)
        self.system = system
        self.output_tokens = output_tokens
        self.cap = cap
        self.window = window

    def describe(self) -> dict[str, Json]:
        return {
            "strategy": self.strategy_id,
            "policy": HYBRID_POLICY,
            "fallback": "lexical_rag",
            "top_k": self.lexical.top_k,
            "full_context_max_tokens": self.cap,
            "partitions": missing("not_applicable", "single authorized corpus"),
        }

    def prepare(self, corpus: Corpus) -> None:
        self.full.prepare(corpus)
        self.lexical.prepare(corpus)

    def release(self) -> None:
        self.full.corpus = ()
        self.lexical.passages = ()

    def decide(self, question: ExecutionQuestion) -> HybridDecision:
        context = self.full.build_context(question)
        user = render_user(context.rendered_text, question.text)
        prompt_tokens = prompt_estimate(self.system, user)
        total = prompt_tokens + self.output_tokens
        if total <= self.cap:
            return HybridDecision(prompt_tokens, total, context, user)
        return HybridDecision(prompt_tokens, total, None, "")

    def build_context(self, question: ExecutionQuestion) -> ContextResult:
        decision = self.decide(question)
        return decision.full_context or self.lexical.build_context(question)


DENSE_METHOD = "cosine-f64-v1"


@dataclass
class EmbeddingWork:
    batches: list[dict[str, Json]] = field(default_factory=list)
    items_attempted: int = 0
    items_completed: int = 0
    batches_completed: int = 0
    groups_attempted: int = 0
    groups_completed: int = 0
    embedding_ms: float | None = None
    provider_costs: list[ProviderCostObservation] = field(default_factory=list)

    @property
    def attempted(self) -> bool:
        return bool(self.batches)

    @property
    def tokens(self) -> dict[str, Json]:
        return sum_embedding_measurements(self.batches)

    @property
    def timing(self) -> dict[str, Json]:
        if self.embedding_ms is None:
            return missing("unavailable", "embedding stage did not start")
        return measured(self.embedding_ms)

    def provider_reported_cost(self, kind: str) -> dict[str, Json]:
        if kind != "perplexity":
            return missing("not_applicable", "provider cost not retained for this embedding kind")
        if not self.batches:
            return missing("not_applicable", "no embedding request attempted")
        if not self.provider_costs:
            return missing("unavailable", "provider cost not reported")
        currencies = {item.currency for item in self.provider_costs}
        if len(currencies) != 1:
            return missing("unavailable", "inconsistent provider cost currencies")
        try:
            total = as_number(math.fsum(item.total_cost for item in self.provider_costs))
        except (OverflowError, ValueError):
            return missing("unavailable", "provider cost exceeds finite numeric range")
        return {
            "origin": "provider_reported",
            "non_invoice": True,
            "currency": next(iter(currencies)),
            "total_cost": total,
            "completeness": (
                "complete" if len(self.provider_costs) == len(self.batches) else "partial"
            ),
            "observed_requests": len(self.provider_costs),
            "attempted_requests": len(self.batches),
        }


@dataclass(frozen=True)
class _DenseIndex:
    passages: tuple[Passage, ...]
    normalized_vectors: tuple[Vector, ...] = field(repr=False)
    vector_sha256: str


class DenseRAG:
    strategy_id = "dense_rag"

    def __init__(
        self,
        provider: EmbeddingProvider,
        top_k: int = 3,
        clock: Callable[[], int] = time.perf_counter_ns,
    ) -> None:
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        self.provider = provider
        self.top_k = top_k
        self.clock = clock
        self._secrets: tuple[str, ...] = ()
        self._run_canary_set: set[str] = set()
        self._run_canaries: tuple[str, ...] = ()
        self._identity: EmbeddingIdentity | None = None
        self.preparation = EmbeddingWork()
        self.query = EmbeddingWork()
        self.segmentation_ms: float | None = None
        self.search_ms: float | None = None
        self.query_vector_sha256: str | None = None
        self._index: _DenseIndex | None = None
        self.resolved_identity: ResolvedIdentity | None = None
        self.dimension: int | None = None

    @property
    def identity(self) -> EmbeddingIdentity:
        return self._identity if self._identity is not None else self.provider.identity

    def _add_raw_canaries(self, texts: Iterable[str]) -> None:
        added = [text for text in texts if len(text) >= 6 and text not in self._run_canary_set]
        if added:
            self._run_canary_set.update(added)
            self._run_canaries = self._run_canaries + tuple(added)

    def _add_canaries(self, texts: Iterable[str | None]) -> None:
        self._add_raw_canaries(collect_canaries(texts))

    def configure_run(
        self,
        identity: EmbeddingIdentity,
        credentials: tuple[str, ...],
        canaries: tuple[str, ...] = (),
    ) -> None:
        self.release()
        self._identity = identity
        self._secrets = credentials
        self._add_canaries(canaries)
        self.preparation = EmbeddingWork()
        self.segmentation_ms = None
        self.resolved_identity = None
        self.dimension = None
        self.reset_query()

    def reset_query(self) -> None:
        self.query = EmbeddingWork()
        self.query_vector_sha256 = None
        self.search_ms = None

    @property
    def corpus_vector_sha256(self) -> str | None:
        return self._index.vector_sha256 if self._index else None

    def release(self) -> None:
        self._index = None
        self._secrets = ()
        self._run_canary_set = set()
        self._run_canaries = ()
        self._identity = None

    @property
    def is_remote(self) -> bool:
        return self.identity.kind in ("openrouter", "perplexity")

    @property
    def embedding_mode(self) -> str:
        return str(self.identity.settings.get("mode", "independent"))

    @property
    def is_simulated(self) -> bool:
        if self.identity.kind == "offline":
            return True
        if isinstance(self.provider, (OpenRouterEmbeddingProvider, PerplexityEmbeddingProvider)):
            return self.provider.is_simulated
        if getattr(self.provider, "is_simulated", None) is True:
            return True
        return self.is_remote

    def describe(self) -> dict[str, Json]:
        settings = self.identity.settings
        base: dict[str, Json] = {
            "strategy": self.strategy_id,
            "top_k": self.top_k,
            "segmentation": "paragraph-v1",
            "scoring": DENSE_METHOD,
            "document_prefix": settings["document_prefix"],
            "query_prefix": settings["query_prefix"],
        }
        if self.is_remote:
            base["embedding_mode"] = self.embedding_mode
        return base

    def _token_source(self) -> str:
        return "simulated_transport" if self.is_simulated else "endpoint"

    def _record_identity_and_dim(self, resolved: ResolvedIdentity, dimension: int) -> None:
        if self.dimension is not None and dimension != self.dimension:
            raise EmbeddingError("malformed_response")
        merged = (
            resolved if self.resolved_identity is None else self.resolved_identity.merged(resolved)
        )
        self.resolved_identity = merged
        self.dimension = dimension

    def _capability(self) -> EmbeddingCapability | None:
        kind = self.identity.kind
        if kind in ("offline", "ollama", "openrouter", "perplexity"):
            return capability_for(kind, self.identity.model)
        return None

    def _commit_response_identity(
        self,
        resolved: ResolvedIdentity,
        dimension: int,
        expected_dim: int | None,
        cap: EmbeddingCapability | None,
        tokens: int | None,
    ) -> None:
        bad_expected = expected_dim is not None and dimension != expected_dim
        bad_cap = cap is not None and cap.dimensions is not None and dimension not in cap.dimensions
        if bad_expected or bad_cap:
            raise EmbeddingError("malformed_response", usage=tokens, attempted=True)
        try:
            self._record_identity_and_dim(resolved, dimension)
        except EmbeddingError:
            if tokens is not None:
                raise EmbeddingError("malformed_response", usage=tokens, attempted=True) from None
            raise

    def _embed(self, inputs: tuple[str, ...], work: EmbeddingWork) -> EmbeddingResponse:
        identity = self.identity
        settings = identity.settings
        cap = self._capability()
        dim_raw = settings.get("dimensions")
        dim = int(as_number(dim_raw)) if dim_raw is not None else None
        limit = as_number(settings["max_input_bytes"])
        if any(len(text.encode("utf-8")) > limit for text in inputs):
            raise EmbeddingError("input_too_long")
        self._add_canaries(inputs)
        request = EmbeddingRequest(
            identity.model, inputs, as_number(settings.get("timeout_seconds", 60.0))
        )
        offline = identity.kind == "offline"
        source = self._token_source()
        work.batches.append(embedding_tokens(inputs, None, offline, source=source))
        work.items_attempted += len(inputs)
        try:
            received = self.provider.embed(request)
        except EmbeddingError as error:
            if error.attempted is False:
                work.batches.pop()
                work.items_attempted -= len(inputs)
            elif error.usage is not None:
                work.batches[-1] = embedding_tokens(inputs, error.usage, offline, source=source)
            raise
        if isinstance(received, EmbeddingResponse) and received.tokens is not None:
            work.batches[-1] = embedding_tokens(inputs, received.tokens, offline, source=source)
        response = validate_response(
            received, len(inputs), self._secrets, canaries=self._run_canaries
        )
        work.batches[-1] = embedding_tokens(inputs, response.tokens, offline, source=source)
        self._commit_response_identity(
            response.resolved_identity, response.dimension, dim, cap, response.tokens
        )
        work.batches_completed += 1
        work.items_completed += len(inputs)
        return response

    def _embed_grouped(
        self,
        groups: tuple[tuple[str, ...], ...],
        *,
        role: str,
        grouped: bool,
        work: EmbeddingWork,
    ) -> tuple[Vector, ...]:
        identity = self.identity
        settings = identity.settings
        cap = self._capability()
        if self.is_remote and cap is not None:
            check_grouped_request_bounds(
                groups,
                settings,
                max_groups_cap=cap.max_groups_per_request,
                max_chunks_cap=cap.max_chunks_per_request,
                grouped=grouped,
            )
        else:
            limit = as_number(settings["max_input_bytes"])
            if any(len(text.encode("utf-8")) > limit for grp in groups for text in grp):
                raise EmbeddingError("input_too_long", attempted=False)
        dim_raw = settings.get("dimensions")
        dim = int(as_number(dim_raw)) if dim_raw is not None else None
        enc_raw = settings.get("encoding_format")
        enc = as_string(enc_raw) if isinstance(enc_raw, str) else None
        routing_raw = settings.get("provider")
        routing_json = canonical(routing_raw) if routing_raw is not None else None
        request = GroupedEmbeddingRequest(
            model=identity.model,
            role=role,
            groups=groups,
            grouped=grouped,
            timeout=as_number(settings.get("timeout_seconds", 60.0)),
            dimensions=dim,
            encoding_format=enc,
            routing_json=routing_json,
        )
        flat_inputs = tuple(text for grp in groups for text in grp)
        self._add_canaries(flat_inputs)
        offline = identity.kind == "offline"
        source = self._token_source()
        work.batches.append(embedding_tokens(flat_inputs, None, offline, source=source))
        work.items_attempted += len(flat_inputs)
        work.groups_attempted += len(groups)
        grouped_provider = cast(GroupedEmbeddingProvider, self.provider)
        try:
            received = grouped_provider.embed_grouped(request)
        except EmbeddingError as error:
            if error.attempted is False:
                work.batches.pop()
                work.items_attempted -= len(flat_inputs)
                work.groups_attempted -= len(groups)
            else:
                if error.usage is not None:
                    work.batches[-1] = embedding_tokens(
                        flat_inputs, error.usage, offline, source=source
                    )
                if (
                    error.provider_cost is not None
                    and (identity.kind != "perplexity" or error.provider_cost.currency == "USD")
                    and (
                        not work.provider_costs
                        or work.provider_costs[0].currency == error.provider_cost.currency
                    )
                ):
                    work.provider_costs.append(error.provider_cost)
            raise
        received_cost = (
            received.provider_cost if isinstance(received, GroupedEmbeddingResponse) else None
        )
        received_tokens = (
            received.tokens if isinstance(received, GroupedEmbeddingResponse) else None
        )
        if received_tokens is not None:
            work.batches[-1] = embedding_tokens(
                flat_inputs, received_tokens, offline, source=source
            )
        cost_currency_mismatch = received_cost is not None and (
            (identity.kind == "perplexity" and received_cost.currency != "USD")
            or (
                bool(work.provider_costs)
                and work.provider_costs[0].currency != received_cost.currency
            )
        )
        if received_cost is not None and not cost_currency_mismatch:
            work.provider_costs.append(received_cost)
        response = validate_grouped_response(
            received,
            tuple(len(grp) for grp in groups),
            self._secrets,
            canaries=self._run_canaries,
            expected_dimension=dim,
        )
        if cost_currency_mismatch:
            raise EmbeddingError("malformed_response", usage=response.tokens, attempted=True)
        work.batches[-1] = embedding_tokens(flat_inputs, response.tokens, offline, source=source)
        self._commit_response_identity(
            response.resolved_identity, response.dimension, dim, cap, response.tokens
        )
        work.batches_completed += 1
        work.items_completed += len(flat_inputs)
        work.groups_completed += len(groups)
        return response.flat_vectors

    def _supports_grouped(self) -> bool:
        return callable(getattr(self.provider, "embed_grouped", None))

    def _contextual_request_size(
        self,
        groups: tuple[tuple[str, ...], ...],
        role: str,
        settings: dict[str, Json],
        *,
        grouped: bool = True,
    ) -> int:
        payload: Json = (
            [list[Json](grp) for grp in groups] if grouped else [grp[0] for grp in groups]
        )
        body: dict[str, Json] = {"model": self.identity.model, "input": payload}
        if self.identity.kind == "perplexity":
            body.update(
                input_type=role,
                dimensions=int(as_number(settings["dimensions"])),
                encoding_format="base64_int8",
            )
        else:
            body["encoding_format"] = "float"
            cap = capability_for("openrouter", self.identity.model)
            if cap.role_required:
                body["input_type"] = role
            if settings.get("dimensions") is not None:
                body["dimensions"] = int(as_number(settings["dimensions"]))
            if settings.get("provider") is not None:
                body["provider"] = settings["provider"]
        return len(canonical(body).encode("utf-8"))

    def prepare(self, corpus: Corpus) -> None:
        self._index = None
        self.resolved_identity = None
        self.dimension = None
        self.preparation = EmbeddingWork()
        start = self.clock()
        try:
            passages = segment(corpus)
        finally:
            self.segmentation_ms = (self.clock() - start) / 1_000_000
        if not passages:
            raise EmbeddingError("provider_error")
        settings = self.identity.settings
        prefix = as_string(settings["document_prefix"])
        self._add_canaries(item for doc in corpus for item in (doc.text, doc.title))
        self._add_canaries(p.text for p in passages)
        if prefix:
            self._add_raw_canaries(prefix + p.text for p in passages)
        batch_size = int(as_number(settings["batch_size"]))
        mode = self.embedding_mode
        if mode == "contextual" and not self._supports_grouped():
            raise EmbeddingError("provider_error", attempted=False)
        vectors: list[Vector] = []
        if mode == "contextual":
            doc_groups = [tuple(grp) for _, grp in groupby(passages, key=lambda p: p.document_id)]
            cap = capability_for(self.identity.kind, self.identity.model)
            max_groups = min(batch_size, cap.max_groups_per_request)
            max_chunks = min(
                cap.max_chunks_per_request, int(as_number(settings["max_chunks_per_request"]))
            )
            max_request_bytes = int(as_number(settings["max_request_bytes"]))
            # Bound every single document group before any I/O; never split a single document.
            group_texts = [tuple(prefix + p.text for p in grp) for grp in doc_groups]
            for grp_txt in group_texts:
                check_grouped_request_bounds(
                    (grp_txt,),
                    settings,
                    max_groups_cap=1,
                    max_chunks_cap=max_chunks,
                    grouped=True,
                )
                if (
                    self._contextual_request_size((grp_txt,), "document", settings)
                    > max_request_bytes
                ):
                    raise EmbeddingError("input_too_long", attempted=False)
            batches: list[list[tuple[str, ...]]] = []
            current: list[tuple[str, ...]] = []
            current_chunks = 0
            for grp_txt in group_texts:
                grp_chunks = len(grp_txt)
                would_exceed_bytes = bool(current) and (
                    self._contextual_request_size((*current, grp_txt), "document", settings)
                    > max_request_bytes
                )
                if current and (
                    len(current) >= max_groups
                    or current_chunks + grp_chunks > max_chunks
                    or would_exceed_bytes
                ):
                    batches.append(current)
                    current = []
                    current_chunks = 0
                current.append(grp_txt)
                current_chunks += grp_chunks
            if current:
                batches.append(current)
            clock_start = self.clock()
            try:
                for batch in batches:
                    vectors.extend(
                        self._embed_grouped(
                            tuple(batch),
                            role="document",
                            grouped=True,
                            work=self.preparation,
                        )
                    )
            finally:
                self.preparation.embedding_ms = (self.clock() - clock_start) / 1_000_000
        elif self.is_remote and self._supports_grouped():
            cap = capability_for(self.identity.kind, self.identity.model)
            max_chunks = min(
                batch_size,
                cap.max_chunks_per_request,
                int(as_number(settings["max_chunks_per_request"])),
            )
            max_request_bytes = int(as_number(settings["max_request_bytes"]))
            flat_texts = [prefix + p.text for p in passages]
            for text in flat_texts:
                check_grouped_request_bounds(
                    ((text,),),
                    settings,
                    max_groups_cap=1,
                    max_chunks_cap=1,
                    grouped=False,
                )
                if (
                    self._contextual_request_size(((text,),), "document", settings, grouped=False)
                    > max_request_bytes
                ):
                    raise EmbeddingError("input_too_long", attempted=False)
            flat_batches: list[list[str]] = []
            flat_cur: list[str] = []
            for text in flat_texts:
                if flat_cur and (
                    len(flat_cur) >= max_chunks
                    or self._contextual_request_size(
                        tuple((item,) for item in (*flat_cur, text)),
                        "document",
                        settings,
                        grouped=False,
                    )
                    > max_request_bytes
                ):
                    flat_batches.append(flat_cur)
                    flat_cur = []
                flat_cur.append(text)
            if flat_cur:
                flat_batches.append(flat_cur)
            clock_start = self.clock()
            try:
                for flat_batch in flat_batches:
                    vectors.extend(
                        self._embed_grouped(
                            tuple((text,) for text in flat_batch),
                            role="document",
                            grouped=False,
                            work=self.preparation,
                        )
                    )
            finally:
                self.preparation.embedding_ms = (self.clock() - clock_start) / 1_000_000
        else:
            clock_start = self.clock()
            try:
                for start_idx in range(0, len(passages), batch_size):
                    inputs = tuple(
                        prefix + p.text for p in passages[start_idx : start_idx + batch_size]
                    )
                    if self._supports_grouped():
                        vectors.extend(
                            self._embed_grouped(
                                tuple((text,) for text in inputs),
                                role="document",
                                grouped=False,
                                work=self.preparation,
                            )
                        )
                    else:
                        vectors.extend(self._embed(inputs, self.preparation).vectors)
            finally:
                self.preparation.embedding_ms = (self.clock() - clock_start) / 1_000_000
        vector_sha256 = fingerprint(
            {
                "method": "embedding-vectors-v1",
                "dimension": self.dimension,
                "passages": [(p.passage_id, v) for p, v in zip(passages, vectors, strict=True)],
            }
        )
        self._index = _DenseIndex(
            passages, tuple(normalize_vector(vector) for vector in vectors), vector_sha256
        )

    def build_context(self, question: ExecutionQuestion) -> ContextResult:
        index = self._index
        if index is None:
            raise EmbeddingError("provider_error")
        if not question.text.strip():
            raise EmbeddingError("input_too_long")
        self.reset_query()
        prefix = as_string(self.identity.settings["query_prefix"])
        self._add_canaries((question.text,))
        if prefix:
            self._add_raw_canaries((prefix + question.text,))
        start = self.clock()
        try:
            if self._supports_grouped():
                vector = self._embed_grouped(
                    ((prefix + question.text,),),
                    role="query",
                    grouped=False,
                    work=self.query,
                )[0]
            else:
                vector = self._embed((prefix + question.text,), self.query).vectors[0]
        finally:
            self.query.embedding_ms = (self.clock() - start) / 1_000_000
        self.query_vector_sha256 = fingerprint(
            {
                "method": "embedding-vectors-v1",
                "dimension": self.dimension,
                "vector": vector,
            }
        )
        start = self.clock()
        try:
            ranked = rank_dense(index.passages, index.normalized_vectors, vector)
        finally:
            self.search_ms = (self.clock() - start) / 1_000_000
        selected = tuple(p for p, _ in ranked[: self.top_k])
        context, segments = _render_passages(selected)
        return ContextResult(
            context,
            segments,
            canonical(
                self.describe()
                | {
                    "ranked": [
                        {"passage_id": p.passage_id, "score": score, "rank": i}
                        for i, (p, score) in enumerate(ranked, 1)
                    ],
                    "selected": [p.passage_id for p in selected],
                    "candidate_count": len(ranked),
                    "query_vector_sha256": self.query_vector_sha256,
                }
            ),
            self.search_ms,
            self.query.embedding_ms,
        )


def render_user(context: str, question: str) -> str:
    return render_user_prefix(context) + "\n\nQuestion: " + question


def render_user_prefix(context: str) -> str:
    return "Context:\n" + context
