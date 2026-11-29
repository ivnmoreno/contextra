"""Independent text embedding values and provider contract."""

import hashlib
import math
from dataclasses import dataclass, field
from typing import Protocol

from .jsonio import ContextraError, Json, as_object, loads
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
Vector = tuple[float, ...]


class EmbeddingError(ContextraError):
    """An embedding failure with a safe, bounded reason."""

    def __init__(
        self,
        category: str,
        *,
        status: int | None = None,
        usage: int | None = None,
        attempted: bool | None = None,
    ) -> None:
        if category not in EMBEDDING_CATEGORIES:
            raise ValueError("unknown embedding error category")
        if attempted is not None and type(attempted) is not bool:
            raise ValueError("invalid embedding attempt state")
        if usage is not None and (type(usage) is not int or usage < 0 or attempted is False):
            raise ValueError("invalid embedding error usage")
        self.category = category
        self.usage = usage
        self.attempted = attempted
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


def _safe_identity_value(value: object, secrets: tuple[str, ...]) -> bool:
    return (
        isinstance(value, str)
        and 1 <= len(value) <= 256
        and all(33 <= ord(char) <= 126 for char in value)
        and not any(key and key in value for key in secrets)
    )


@dataclass(frozen=True, slots=True)
class ResolvedIdentity:
    model: str = field(repr=False)
    digest: str | None = field(default=None, repr=False)
    version: str | None = field(default=None, repr=False)
    tokenizer: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self, secrets: tuple[str, ...] = ()) -> None:
        if not _safe_identity_value(self.model, secrets) or any(
            value is not None and not _safe_identity_value(value, secrets)
            for value in (self.digest, self.version, self.tokenizer)
        ):
            raise EmbeddingError("malformed_response")

    def merged(self, other: "ResolvedIdentity") -> "ResolvedIdentity":
        if self.model != other.model or any(
            before is not None and after is not None and before != after
            for before, after in zip(
                (self.digest, self.version, self.tokenizer),
                (other.digest, other.version, other.tokenizer),
                strict=True,
            )
        ):
            raise EmbeddingError("malformed_response")
        return ResolvedIdentity(
            self.model,
            self.digest or other.digest,
            self.version or other.version,
            self.tokenizer or other.tokenizer,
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


class EmbeddingProvider(Protocol):
    @property
    def identity(self) -> EmbeddingIdentity: ...
    def embed(self, request: EmbeddingRequest) -> EmbeddingResponse: ...


def validate_response(
    response: EmbeddingResponse, count: int, secrets: tuple[str, ...] = ()
) -> EmbeddingResponse:
    if not isinstance(response, EmbeddingResponse):
        raise EmbeddingError("malformed_response")
    response.resolved_identity.validate(secrets)
    if len(response.vectors) != count:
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
