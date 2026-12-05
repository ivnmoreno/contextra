"""Independent text embedding values and provider contract."""

import hashlib
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Protocol

from .jsonio import ContextraError, Json, as_number, as_object, canonical, loads
from .retrieval import tokenize

EMBEDDING_CATEGORIES = frozenset(
    {
        "timeout",
        "authentication",
        "access_denied",
        "rate_limit",
        "input_too_long",
        "model_unavailable",
        "provider_error",
        "malformed_response",
    }
)
EMBEDDING_MODES = ("independent", "contextual")
EMBEDDING_ROLES = ("document", "query")
Vector = tuple[float, ...]


@dataclass(frozen=True, slots=True)
class ProviderCostObservation:
    """Validated provider-reported monetary cost observation (distinct from modeled costs)."""

    total_cost: float
    currency: str
    input_cost: float | None = None
    origin: str = "provider_reported"

    def __post_init__(self) -> None:
        if (
            self.origin != "provider_reported"
            or not isinstance(self.currency, str)
            or len(self.currency) != 3
            or not self.currency.isascii()
            or not self.currency.isupper()
            or not self.currency.isalpha()
        ):
            raise ValueError("invalid provider cost observation")
        try:
            total = as_number(self.total_cost)
            input_val = as_number(self.input_cost) if self.input_cost is not None else None
        except ValueError:
            raise ValueError("invalid provider cost observation") from None
        if total < 0 or (input_val is not None and input_val < 0):
            raise ValueError("invalid provider cost observation")
        object.__setattr__(self, "total_cost", total)
        if input_val is not None:
            object.__setattr__(self, "input_cost", input_val)

    def to_dict(self) -> dict[str, Json]:
        out: dict[str, Json] = {
            "origin": self.origin,
            "non_invoice": True,
            "currency": self.currency,
            "total_cost": self.total_cost,
        }
        if self.input_cost is not None:
            out["input_cost"] = self.input_cost
        return out


@dataclass(frozen=True, slots=True)
class EmbeddingCapability:
    """Explicit provider/model capability descriptor; never inferred from substrings."""

    modes: frozenset[str]
    dimensions: tuple[int, ...] | None = None
    default_dimensions: int | None = None
    role_required: bool = False
    allow_nonempty_prefixes: bool = True
    encoding_format: str = "float"
    max_groups_per_request: int = 64
    max_chunks_per_request: int = 64
    role_contract: str = "none"


_PERPLEXITY_MODELS: dict[str, EmbeddingCapability] = {
    "pplx-embed-v2-context-0.6b": EmbeddingCapability(
        modes=frozenset({"independent", "contextual"}),
        dimensions=(1024,),
        default_dimensions=1024,
        role_required=True,
        allow_nonempty_prefixes=False,
        encoding_format="base64_int8",
        max_groups_per_request=512,
        max_chunks_per_request=16000,
        role_contract="document_query_v1",
    ),
    "pplx-embed-v2-context-9b": EmbeddingCapability(
        modes=frozenset({"independent", "contextual"}),
        dimensions=(1024, 2048),
        default_dimensions=2048,
        role_required=True,
        allow_nonempty_prefixes=False,
        encoding_format="base64_int8",
        max_groups_per_request=512,
        max_chunks_per_request=16000,
        role_contract="document_query_v1",
    ),
}

_OPENROUTER_ROLE_MODELS: dict[str, EmbeddingCapability] = {
    "perplexity/pplx-embed-v2-context-0.6b": EmbeddingCapability(
        modes=frozenset({"independent", "contextual"}),
        dimensions=(1024,),
        default_dimensions=1024,
        role_required=True,
        allow_nonempty_prefixes=False,
        encoding_format="float",
        max_groups_per_request=512,
        max_chunks_per_request=16000,
        role_contract="document_query_v1",
    ),
    "perplexity/pplx-embed-v2-context-9b": EmbeddingCapability(
        modes=frozenset({"independent", "contextual"}),
        dimensions=(1024, 2048),
        default_dimensions=2048,
        role_required=True,
        allow_nonempty_prefixes=False,
        encoding_format="float",
        max_groups_per_request=512,
        max_chunks_per_request=16000,
        role_contract="document_query_v1",
    ),
}


def capability_for(kind: str, model: str) -> EmbeddingCapability:
    """Return explicit capability descriptor for a configured provider kind and model ID."""
    if not isinstance(model, str) or not model.strip() or model != model.strip():
        raise ValueError("embedding model must be a non-empty trimmed string")
    if kind == "offline":
        if model != "hash-bow-v1":
            raise ValueError("offline embedding model must be hash-bow-v1")
        return EmbeddingCapability(
            modes=frozenset({"independent"}),
            dimensions=(64,),
            default_dimensions=64,
        )
    if kind == "ollama":
        return EmbeddingCapability(modes=frozenset({"independent"}))
    if kind == "perplexity":
        if model not in _PERPLEXITY_MODELS:
            raise ValueError(
                "unsupported perplexity embedding model; expected pplx-embed-v2-context-0.6b or 9b"
            )
        return _PERPLEXITY_MODELS[model]
    if kind == "openrouter":
        if "/" not in model or any(
            not part or any(c.isspace() for c in part) for part in model.split("/", 1)
        ):
            raise ValueError("openrouter model must use explicit <provider>/<model> format")
        if model in _OPENROUTER_ROLE_MODELS:
            return _OPENROUTER_ROLE_MODELS[model]
        if model.startswith("perplexity/"):
            raise ValueError(
                "unsupported openrouter perplexity model; "
                "expected perplexity/pplx-embed-v2-context-0.6b or 9b"
            )
        return EmbeddingCapability(
            modes=frozenset({"independent"}),
            dimensions=None,
            default_dimensions=None,
            role_required=False,
            allow_nonempty_prefixes=True,
            encoding_format="float",
            max_groups_per_request=512,
            max_chunks_per_request=16000,
            role_contract="none",
        )
    raise ValueError("unknown embedding.kind")


class EmbeddingError(ContextraError):
    """An embedding failure with a safe, bounded reason."""

    def __init__(
        self,
        category: str,
        *,
        status: int | None = None,
        usage: int | None = None,
        attempted: bool | None = None,
        provider_cost: ProviderCostObservation | None = None,
    ) -> None:
        if category not in EMBEDDING_CATEGORIES:
            raise ValueError("unknown embedding error category")
        if attempted is not None and type(attempted) is not bool:
            raise ValueError("invalid embedding attempt state")
        if usage is not None and (type(usage) is not int or usage < 0 or attempted is False):
            raise ValueError("invalid embedding error usage")
        if provider_cost is not None and (
            not isinstance(provider_cost, ProviderCostObservation) or attempted is False
        ):
            raise ValueError("invalid embedding error provider cost")
        self.category = category
        self.usage = usage
        self.attempted = attempted
        self.provider_cost = provider_cost
        message = f"embedding {category}"
        if type(status) is int and 100 <= status <= 599:
            message += f" (HTTP {status})"
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class EmbeddingIdentity:
    kind: str
    name: str
    model: str
    settings_json: str
    endpoint: str | None = None

    def __post_init__(self) -> None:
        if any(not isinstance(v, str) or not v.strip() for v in (self.kind, self.name, self.model)):
            raise ValueError("invalid embedding provider identity")
        as_object(loads(self.settings_json))

    @property
    def settings(self) -> dict[str, Json]:
        return as_object(loads(self.settings_json))

    def to_dict(self) -> dict[str, Json]:
        return {
            "kind": self.kind,
            "name": self.name,
            "requested_model": self.model,
            "settings": self.settings,
            "endpoint": self.endpoint,
            "fixture": self.kind == "offline",
        }


_CANARY_PUNCTUATION = ".,;:!?\"'()[]{}"


def collect_canaries(texts: Iterable[str | None]) -> tuple[str, ...]:
    """Derive safe-length full, line, and structured-token canaries cleanly."""
    seen: dict[str, None] = {}
    for text in texts:
        if not isinstance(text, str) or len(text) < 6:
            continue
        seen.setdefault(text, None)
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if len(line) < 6:
                continue
            seen.setdefault(line, None)
            for raw_tok in line.split():
                tok = raw_tok.strip(_CANARY_PUNCTUATION)
                if len(tok) >= 16 or (len(tok) >= 8 and not tok.isalpha()):
                    seen.setdefault(tok, None)
    return tuple(seen)


def _safe_identity_value(
    value: object,
    secrets: tuple[str, ...],
    *,
    canaries: tuple[str, ...] = (),
) -> bool:
    return (
        isinstance(value, str)
        and 1 <= len(value) <= 256
        and all(33 <= ord(char) <= 126 for char in value)
        and not any(key and key in value for key in secrets)
        and not any(c and len(c) >= 6 and c in value for c in canaries)
    )


@dataclass(frozen=True, slots=True)
class ResolvedIdentity:
    model: str = field(repr=False)
    digest: str | None = field(default=None, repr=False)
    version: str | None = field(default=None, repr=False)
    tokenizer: str | None = field(default=None, repr=False)
    upstream_provider: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self, secrets: tuple[str, ...] = (), *, canaries: tuple[str, ...] = ()) -> None:
        if not _safe_identity_value(self.model, secrets) or any(
            value is not None and not _safe_identity_value(value, secrets, canaries=canaries)
            for value in (self.digest, self.version, self.tokenizer, self.upstream_provider)
        ):
            raise EmbeddingError("malformed_response")

    def merged(self, other: "ResolvedIdentity") -> "ResolvedIdentity":
        if self.model != other.model or any(
            before is not None and after is not None and before != after
            for before, after in zip(
                (self.digest, self.version, self.tokenizer, self.upstream_provider),
                (other.digest, other.version, other.tokenizer, other.upstream_provider),
                strict=True,
            )
        ):
            raise EmbeddingError("malformed_response")
        return ResolvedIdentity(
            self.model,
            self.digest or other.digest,
            self.version or other.version,
            self.tokenizer or other.tokenizer,
            self.upstream_provider or other.upstream_provider,
        )


@dataclass(frozen=True, slots=True)
class EmbeddingRequest:
    model: str
    inputs: tuple[str, ...] = field(repr=False)
    timeout: float

    def __post_init__(self) -> None:
        if isinstance(self.inputs, str):
            raise ValueError("embedding inputs must be a sequence of texts")
        try:
            inputs = tuple(self.inputs)
        except TypeError:
            raise ValueError("embedding inputs must be a sequence of texts") from None
        if (
            not isinstance(self.model, str)
            or not self.model.strip()
            or not inputs
            or any(not isinstance(v, str) or not v.strip() for v in inputs)
            or type(self.timeout) not in (float, int)
            or not math.isfinite(self.timeout)
            or self.timeout <= 0
        ):
            raise ValueError("invalid embedding request")
        object.__setattr__(self, "inputs", inputs)


@dataclass(frozen=True, slots=True)
class GroupedEmbeddingRequest:
    """Role-aware and optionally document-grouped embedding request."""

    model: str
    role: str
    groups: tuple[tuple[str, ...], ...] = field(repr=False)
    grouped: bool
    timeout: float
    dimensions: int | None = None
    encoding_format: str | None = None
    routing_json: str | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.model, str)
            or not self.model.strip()
            or self.role not in EMBEDDING_ROLES
            or type(self.grouped) is not bool
            or type(self.timeout) not in (float, int)
            or not math.isfinite(self.timeout)
            or self.timeout <= 0
            or (
                self.dimensions is not None
                and (type(self.dimensions) is not int or self.dimensions < 1)
            )
            or self.encoding_format not in (None, "float", "base64_int8")
            or isinstance(self.groups, str)
        ):
            raise ValueError("invalid grouped embedding request")
        try:
            outer: list[tuple[str, ...]] = []
            for group in self.groups:
                if isinstance(group, str):
                    raise TypeError
                inner = tuple(group)
                if not inner or any(not isinstance(v, str) or not v.strip() for v in inner):
                    raise ValueError
                outer.append(inner)
        except (TypeError, ValueError):
            raise ValueError("invalid grouped embedding groups") from None
        if not outer:
            raise ValueError("grouped embedding groups must be non-empty")
        if self.grouped and self.role != "document":
            raise ValueError("grouped contextual input requires role='document'")
        if not self.grouped and any(len(g) != 1 for g in outer):
            raise ValueError("non-grouped request requires singleton inner groups")
        if self.role == "query" and (self.grouped or len(outer) != 1 or len(outer[0]) != 1):
            raise ValueError("query embedding request requires a single non-grouped text")
        if self.routing_json is not None:
            as_object(loads(self.routing_json))
            object.__setattr__(self, "routing_json", canonical(as_object(loads(self.routing_json))))
        object.__setattr__(self, "groups", tuple(outer))

    @property
    def routing(self) -> dict[str, Json] | None:
        return as_object(loads(self.routing_json)) if self.routing_json is not None else None


def _validate_vectors(raw: tuple[Vector, ...]) -> tuple[Vector, ...]:
    try:
        vectors = tuple(tuple(vector) for vector in raw)
        if not vectors or not vectors[0]:
            raise ValueError
        dimension = len(vectors[0])
        for vector in vectors:
            if (
                len(vector) != dimension
                or any(type(v) not in (float, int) or not math.isfinite(v) for v in vector)
                or not any(vector)
            ):
                raise ValueError
        return tuple(tuple(float(v) if v else 0.0 for v in vector) for vector in vectors)
    except (TypeError, ValueError, OverflowError):
        raise EmbeddingError("malformed_response") from None


@dataclass(frozen=True, slots=True)
class EmbeddingResponse:
    vectors: tuple[Vector, ...] = field(repr=False)
    resolved_identity: ResolvedIdentity
    tokens: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.resolved_identity, ResolvedIdentity) or (
            self.tokens is not None and (type(self.tokens) is not int or self.tokens < 0)
        ):
            raise EmbeddingError("malformed_response")
        object.__setattr__(self, "vectors", _validate_vectors(self.vectors))

    @property
    def dimension(self) -> int:
        return len(self.vectors[0])


@dataclass(frozen=True, slots=True)
class GroupedEmbeddingResponse:
    """Validated grouped embedding response preserving exact document/chunk alignment."""

    group_vectors: tuple[tuple[Vector, ...], ...] = field(repr=False)
    resolved_identity: ResolvedIdentity
    tokens: int | None = None
    provider_cost: ProviderCostObservation | None = None
    request_id: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.resolved_identity, ResolvedIdentity)
            or (self.tokens is not None and (type(self.tokens) is not int or self.tokens < 0))
            or (
                self.provider_cost is not None
                and not isinstance(self.provider_cost, ProviderCostObservation)
            )
            or (self.request_id is not None and not _safe_identity_value(self.request_id, ()))
        ):
            raise EmbeddingError("malformed_response")
        try:
            raw_groups = tuple(tuple(tuple(vec) for vec in grp) for grp in self.group_vectors)
            if not raw_groups or any(not grp for grp in raw_groups):
                raise ValueError
        except (TypeError, ValueError):
            raise EmbeddingError("malformed_response") from None
        flat = tuple(vec for grp in raw_groups for vec in grp)
        validated = _validate_vectors(flat)
        offset = 0
        rebuilt: list[tuple[Vector, ...]] = []
        for grp in raw_groups:
            size = len(grp)
            rebuilt.append(validated[offset : offset + size])
            offset += size
        object.__setattr__(self, "group_vectors", tuple(rebuilt))

    @property
    def dimension(self) -> int:
        return len(self.group_vectors[0][0])

    @property
    def flat_vectors(self) -> tuple[Vector, ...]:
        return tuple(vec for grp in self.group_vectors for vec in grp)


class EmbeddingProvider(Protocol):
    @property
    def identity(self) -> EmbeddingIdentity: ...
    def embed(self, request: EmbeddingRequest) -> EmbeddingResponse: ...


class GroupedEmbeddingProvider(EmbeddingProvider, Protocol):
    def embed_grouped(self, request: GroupedEmbeddingRequest) -> GroupedEmbeddingResponse: ...


def validate_response(
    response: EmbeddingResponse,
    count: int,
    secrets: tuple[str, ...] = (),
    *,
    canaries: tuple[str, ...] = (),
) -> EmbeddingResponse:
    if not isinstance(response, EmbeddingResponse):
        raise EmbeddingError("malformed_response")
    response.resolved_identity.validate(secrets, canaries=canaries)
    if len(response.vectors) != count:
        raise EmbeddingError("malformed_response")
    return response


def validate_grouped_response(
    response: GroupedEmbeddingResponse,
    group_sizes: tuple[int, ...],
    secrets: tuple[str, ...] = (),
    *,
    canaries: tuple[str, ...] = (),
    expected_dimension: int | None = None,
) -> GroupedEmbeddingResponse:
    if not isinstance(response, GroupedEmbeddingResponse):
        raise EmbeddingError("malformed_response")
    response.resolved_identity.validate(secrets, canaries=canaries)
    if response.request_id is not None and not _safe_identity_value(
        response.request_id, secrets, canaries=canaries
    ):
        raise EmbeddingError("malformed_response")
    if tuple(len(grp) for grp in response.group_vectors) != group_sizes:
        raise EmbeddingError("malformed_response")
    if expected_dimension is not None and response.dimension != expected_dimension:
        raise EmbeddingError("malformed_response")
    return response


def _fixture_vector(text: str) -> Vector:
    tokens = tokenize(text) or (text,)
    buckets = [0.0] * 64
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        buckets[int.from_bytes(digest[:8], "big") % 64] += 1.0
    return tuple(buckets)


@dataclass(frozen=True, slots=True)
class OfflineEmbeddingProvider:
    identity: EmbeddingIdentity

    def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
        if request.model != "hash-bow-v1":
            raise EmbeddingError("model_unavailable")
        return EmbeddingResponse(
            tuple(_fixture_vector(text) for text in request.inputs),
            ResolvedIdentity(request.model, tokenizer="lexical-v1"),
        )
