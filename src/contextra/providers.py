"""Execution-only generation contracts and endpoint validation."""

import ipaddress
import math
import re
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlsplit

from .cache import CachePolicy, CacheUsage
from .jsonio import ContextraError, Json, as_array, as_object, as_string, loads
from .retrieval import tokenize

CATEGORIES = (
    "timeout",
    "authentication",
    "access_denied",
    "rate_limit",
    "context_limit",
    "provider_error",
    "malformed_response",
)


class AuthorizationError(ContextraError):
    """Required authorization or credentials are absent."""


def validate_endpoint(url: str, allow_http: bool | None = None) -> None:
    try:
        parsed = urlsplit(url)
        host = parsed.hostname
        if (
            not host
            or parsed.scheme not in {"http", "https"}
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
            or any(c.isspace() or ord(c) < 32 for c in url)
            or "\\" in url
        ):
            raise ValueError("invalid endpoint URL")
        if parsed.port is not None and not 1 <= parsed.port <= 65535:
            raise ValueError("invalid endpoint port")
        if parsed.scheme == "http":
            try:
                loopback = ipaddress.ip_address(host).is_loopback
            except ValueError:
                loopback = host.lower() == "localhost"
            if not loopback:
                raise ValueError("remote endpoints require HTTPS")
            if allow_http is False:
                raise AuthorizationError("authorize_loopback_http must be true for loopback HTTP")
    except ValueError as error:
        if isinstance(error, AuthorizationError):
            raise
        raise ValueError(
            "invalid endpoint: remote HTTPS or explicit loopback URL required"
        ) from None


@dataclass(frozen=True)
class Usage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache: CacheUsage | None = None

    def __post_init__(self) -> None:
        for value in (self.input_tokens, self.output_tokens):
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("usage must contain nonnegative integers or missing values")
        if self.cache is not None and (
            self.input_tokens != self.cache.logical_input or self.output_tokens != self.cache.output
        ):
            raise ValueError("usage totals disagree with cache partition")


@dataclass(frozen=True)
class GenerationRequest:
    model: str
    system: str
    user: str
    question_text: str
    temperature: float
    max_output_tokens: int
    seed: int | None
    timeout_seconds: float
    user_prefix: str | None = None
    cache_policy: CachePolicy = "not_requested"

    def __post_init__(self) -> None:
        if (
            not self.model
            or type(self.max_output_tokens) is not int
            or self.max_output_tokens < 1
            or not math.isfinite(self.temperature)
            or not 0 <= self.temperature <= 2
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
            or (self.seed is not None and type(self.seed) is not int)
        ):
            raise ValueError("invalid generation request")
        if (
            self.cache_policy not in ("not_requested", "explicit_prefix")
            or (self.cache_policy == "explicit_prefix" and not self.user_prefix)
            or (
                self.user_prefix is not None
                and (not self.user_prefix or self.user_prefix + self.question_suffix != self.user)
            )
        ):
            raise ValueError("invalid generation prefix boundary")

    @property
    def question_suffix(self) -> str:
        return "\n\nQuestion: " + self.question_text


@dataclass(frozen=True)
class GenerationResponse:
    text: str
    usage: Usage | None = None
    resolved_model: str | None = None


RETRY_AFTER_STATUSES = frozenset({"valid_delta", "valid_http_date", "invalid", "absent"})


class ProviderError(ContextraError):
    def __init__(
        self,
        category: str,
        *,
        usage: Usage | None = None,
        response_text: str | None = None,
        diagnostic: str | None = None,
        resolved_model: str | None = None,
        retry_after_ns: int | None = None,
        retry_after_status: str | None = None,
        transport_entered: bool = False,
    ) -> None:
        if category not in CATEGORIES:
            raise ValueError("unknown provider error category")
        if retry_after_ns is not None and (
            isinstance(retry_after_ns, bool)
            or not isinstance(retry_after_ns, int)
            or retry_after_ns < 0
        ):
            raise ValueError("invalid retry_after_ns")
        if retry_after_status is not None and retry_after_status not in RETRY_AFTER_STATUSES:
            raise ValueError("unknown retry_after_status")
        if not isinstance(transport_entered, bool):
            raise ValueError("invalid transport_entered flag")
        self.category = category
        self.usage = usage
        self.response_text = response_text
        self.diagnostic = diagnostic[:120] if diagnostic else None
        self.resolved_model = resolved_model
        self.retry_after_ns = retry_after_ns
        self.retry_after_status = retry_after_status
        self.transport_entered = transport_entered
        super().__init__(f"provider {category}")


@dataclass(frozen=True)
class ProviderIdentity:
    kind: str
    name: str
    model: str
    settings_json: str
    endpoint: str | None = None

    def __post_init__(self) -> None:
        as_object(loads(self.settings_json))

    @property
    def settings(self) -> dict[str, Json]:
        return as_object(loads(self.settings_json))

    def to_dict(self) -> dict[str, Json]:
        result: dict[str, Json] = {
            "kind": self.kind,
            "name": self.name,
            "model": self.model,
            "settings": self.settings,
            "label": "deterministic_offline_test_provider"
            if self.kind == "offline"
            else "real_endpoint",
        }
        if self.endpoint is not None:
            result["endpoint"] = self.endpoint
        return result


class Provider(Protocol):
    @property
    def identity(self) -> ProviderIdentity: ...

    def generate(self, request: GenerationRequest) -> GenerationResponse: ...


@dataclass(frozen=True)
class OfflineProvider:
    """Extractive fixture: overlap >= 2, first sentence wins ties; not a real model."""

    identity: ProviderIdentity

    def __post_init__(self) -> None:
        if (
            self.identity.kind,
            self.identity.name,
            self.identity.model,
            self.identity.endpoint,
        ) != ("offline", "offline", "extractive-v1", None):
            raise ValueError("offline provider identity mismatch")

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        settings = self.identity.settings
        for raw in as_array(settings.get("simulate_failure", [])):
            rule = as_object(raw)
            if as_string(rule["when_question_contains"]) in request.question_text:
                raise ProviderError(as_string(rule["category"]))
        suffix = "\n\nQuestion: " + request.question_text
        context = request.user[: -len(suffix)] if request.user.endswith(suffix) else request.user
        blocks = re.findall(
            r"\[(?:DOCUMENT|PASSAGE)[^\n]*\]\n(.*?)\n\[/(?:DOCUMENT|PASSAGE)\]", context, re.S
        )
        sentences = [
            s.strip()
            for block in blocks
            for s in re.split(r"(?<=[.!?])\s+|\n+", block)
            if s.strip()
        ]
        query = set(tokenize(request.question_text))
        candidate = max(sentences, key=lambda s: len(set(tokenize(s)) & query), default="")
        answer = (
            candidate if len(set(tokenize(candidate)) & query) >= 2 else "INSUFFICIENT_INFORMATION"
        )
        # Fixture limit uses UTF-8 bytes/4, not a claim about any model's tokenizer.
        answer = answer.encode()[: 4 * request.max_output_tokens].decode("utf-8", errors="ignore")
        usage = (
            None
            if settings.get("simulate_missing_usage", False)
            else Usage(len(request.system.split()) + len(request.user.split()), len(answer.split()))
        )
        return GenerationResponse(answer, usage)
