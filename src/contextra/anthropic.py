"""Fixed, nonstreaming Anthropic Messages generation contract."""

import http.client
import re
import ssl
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field

from .cache import MAX_COUNT, CacheUsage
from .jsonio import Json, as_array, as_number, as_object, as_string, canonical, fields, loads
from .openai_compat import _NoRedirect, authorize, user_agent
from .providers import (
    AuthorizationError,
    GenerationRequest,
    GenerationResponse,
    ProviderError,
    ProviderIdentity,
    Usage,
)

ENDPOINT = "https://api.anthropic.com/v1/messages"
API_VERSION = "2026-10-21"
MODEL = "claude-sonnet-5-5"
MAX_CONTEXT_TOKENS = 1_000_000
MAX_OUTPUT_TOKENS = 128_000
REQUEST_LIMIT = 32 * 1024 * 1024
RESPONSE_LIMIT = 4 * 1024 * 1024

Transport = Callable[[urllib.request.Request, float], bytes | tuple[int, bytes]]


def native_settings(raw: dict[str, Json]) -> dict[str, Json]:
    fields(
        raw,
        {"model", "api_key_env"},
        {"timeout_seconds", "authorize_external_requests", "authorize_prompt_caching"},
    )
    settings: dict[str, Json] = {
        "timeout_seconds": 60.0,
        "authorize_external_requests": False,
        "authorize_prompt_caching": False,
    }
    settings.update(raw)
    if settings["model"] != MODEL:
        raise ValueError(f"Anthropic generation requires model {MODEL}")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]{0,127}", as_string(settings["api_key_env"])):
        raise ValueError("Anthropic api_key_env must name an environment variable")
    if not 0 < as_number(settings["timeout_seconds"]) <= 600:
        raise ValueError("Anthropic timeout_seconds must be in (0, 600]")
    for name in ("authorize_external_requests", "authorize_prompt_caching"):
        if type(settings[name]) is not bool:
            raise ValueError(f"Anthropic {name} must be boolean")
    return settings


def native_identity(settings: dict[str, Json]) -> ProviderIdentity:
    effective = native_settings(settings) | {
        "api_version": API_VERSION,
        "thinking": {"type": "between_tools"},
        "output_config": {"effort": "high"},
        "sampling": "provider_default",
    }
    return ProviderIdentity("anthropic", "anthropic", MODEL, canonical(effective), ENDPOINT)


def authorize_native(identity: ProviderIdentity, *, caching: bool) -> str:
    if caching and identity.settings.get("authorize_prompt_caching") is not True:
        raise AuthorizationError("authorize_prompt_caching must be true for native CAG")
    key = authorize(identity)
    if key is None or len(key) > 1024 or any(not 33 <= ord(char) <= 126 for char in key):
        raise AuthorizationError("named Anthropic credential is unset or invalid")
    return key


def _count(value: Json) -> int | None:
    return value if type(value) is int and 0 <= value <= MAX_COUNT else None


def _usage(raw: Json, max_output: int) -> tuple[Usage, bool]:
    if not isinstance(raw, dict):
        return Usage(cache=CacheUsage()), raw is not None
    ordinary = _count(raw.get("input_tokens"))
    write = _count(raw.get("cache_creation_input_tokens"))
    read = _count(raw.get("cache_read_input_tokens"))
    output = _count(raw.get("output_tokens"))
    invalid = any(
        raw.get(name) is not None and value is None
        for name, value in (
            ("input_tokens", ordinary),
            ("cache_creation_input_tokens", write),
            ("cache_read_input_tokens", read),
            ("output_tokens", output),
        )
    )
    if raw.get("cache_creation") is not None:
        creation = raw["cache_creation"]
        five = (
            _count(creation.get("ephemeral_5m_input_tokens"))
            if isinstance(creation, dict)
            else None
        )
        hour = (
            _count(creation.get("ephemeral_1h_input_tokens"))
            if isinstance(creation, dict)
            else None
        )
        if five is None or hour != 0 or (write is not None and write != five):
            write, invalid = None, True
    if sum(value for value in (ordinary, write, read) if value is not None) > MAX_COUNT:
        ordinary, write, read, invalid = None, None, None, True
    if output is not None and output > max_output:
        output, invalid = None, True
    partition = CacheUsage(ordinary, write, read, output)
    return Usage(partition.logical_input, output, partition), invalid


def _decode(raw: bytes) -> dict[str, Json]:
    if not isinstance(raw, bytes) or len(raw) > RESPONSE_LIMIT:
        raise ProviderError("malformed_response")
    try:
        return as_object(loads(raw.decode("utf-8")))
    except (ValueError, RecursionError):
        raise ProviderError("malformed_response") from None


def _http_error(status: int, raw: bytes, max_output: int) -> ProviderError:
    category = {
        401: "authentication",
        402: "access_denied",
        403: "access_denied",
        413: "context_limit",
        429: "rate_limit",
    }.get(status, "provider_error")
    if not 400 <= status <= 599:
        return ProviderError(category)
    try:
        data = _decode(raw)
    except ProviderError:
        data = {}
    detail = data.get("error")
    if status == 400 and isinstance(detail, dict):
        message = detail.get("message")
        if isinstance(message, str) and any(
            item in message[:512].lower()
            for item in ("prompt is too long", "context length", "context window")
        ):
            category = "context_limit"
    model = data.get("model")
    usage = _usage(data.get("usage"), max_output)[0] if model in (None, MODEL) else None
    return ProviderError(category, usage=usage, resolved_model=MODEL if model == MODEL else None)


def _open(req: urllib.request.Request, timeout: float) -> tuple[int, bytes]:
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _NoRedirect(),
        urllib.request.HTTPSHandler(context=ssl.create_default_context()),
    )
    try:
        with opener.open(req, timeout=timeout) as response:
            return response.status, response.read(RESPONSE_LIMIT + 1)
    except urllib.error.HTTPError as error:
        with error:
            body = error.read(RESPONSE_LIMIT + 1) if 400 <= error.code <= 599 else b""
        return error.code, body


@dataclass(frozen=True)
class AnthropicProvider:
    identity: ProviderIdentity
    transport: Transport | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        settings = self.identity.settings
        configurable = {
            key: value
            for key, value in settings.items()
            if key not in {"api_version", "thinking", "output_config", "sampling"}
        }
        if self.identity != native_identity(configurable):
            raise ValueError("native Anthropic identity/settings mismatch")

    @property
    def is_simulated(self) -> bool:
        return self.transport is not None

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        caching = request.cache_policy == "explicit_prefix"
        key = authorize_native(self.identity, caching=caching)
        if (
            request.model != MODEL
            or request.temperature != 1
            or request.seed is not None
            or request.max_output_tokens > MAX_OUTPUT_TOKENS
            or request.user_prefix is None
            or request.timeout_seconds != as_number(self.identity.settings["timeout_seconds"])
        ):
            raise ProviderError("provider_error")
        prefix: dict[str, Json] = {"type": "text", "text": request.user_prefix}
        if caching:
            prefix["cache_control"] = {"type": "ephemeral"}
        payload: dict[str, Json] = {
            "model": MODEL,
            "max_tokens": request.max_output_tokens,
            "system": request.system,
            "stream": False,
            "thinking": self.identity.settings["thinking"],
            "output_config": self.identity.settings["output_config"],
            "messages": [
                {
                    "role": "user",
                    "content": [prefix, {"type": "text", "text": request.question_suffix}],
                }
            ],
        }
        body = canonical(payload).encode("utf-8")
        if len(body) > REQUEST_LIMIT:
            raise ProviderError("context_limit")
        req = urllib.request.Request(
            ENDPOINT,
            body,
            {
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": user_agent(),
                "anthropic-version": API_VERSION,
                "x-api-key": key,
            },
            method="POST",
        )
        try:
            result = (self.transport or _open)(req, request.timeout_seconds)
        except TimeoutError:
            raise ProviderError("timeout") from None
        except urllib.error.URLError as error:
            category = "timeout" if isinstance(error.reason, TimeoutError) else "provider_error"
            raise ProviderError(category) from None
        except (OSError, http.client.HTTPException):
            raise ProviderError("provider_error") from None
        status, raw = result if isinstance(result, tuple) else (200, result)
        if status != 200:
            raise _http_error(status, raw, request.max_output_tokens)
        data = _decode(raw)
        model = data.get("model")
        resolved = MODEL if model == MODEL else None
        usage, invalid = _usage(data.get("usage"), request.max_output_tokens)
        if model is not None and resolved is None:
            raise ProviderError("malformed_response")
        try:
            if (
                invalid
                or resolved is None
                or data.get("type") != "message"
                or data.get("role") != "assistant"
                or data.get("stop_sequence") is not None
            ):
                raise ValueError("invalid native response envelope")
            stop = data.get("stop_reason")
            if stop in ("refusal", "model_context_window_exceeded"):
                raise ProviderError(
                    "context_limit"
                    if stop == "model_context_window_exceeded"
                    else "provider_error",
                    usage=usage,
                    resolved_model=resolved,
                    diagnostic=str(stop),
                )
            if stop not in ("end_turn", "max_tokens"):
                raise ValueError("unsupported stop reason")
            parts = []
            for item in as_array(data["content"]):
                block = as_object(item)
                if block.get("type") != "text" or block.get("citations") not in (None, []):
                    raise ValueError("unsupported native content block")
                parts.append(as_string(block["text"]))
            text = "".join(parts)
            if stop == "end_turn" and not text.strip():
                raise ValueError("empty native answer")
            text.encode("utf-8")
        except ProviderError:
            raise
        except (KeyError, ValueError):
            raise ProviderError(
                "malformed_response", usage=usage, resolved_model=resolved
            ) from None
        redacted = text.replace(key, "[REDACTED]")
        if stop == "max_tokens":
            raise ProviderError(
                "provider_error",
                usage=usage,
                response_text=redacted or None,
                diagnostic="max_tokens",
                resolved_model=resolved,
            )
        return GenerationResponse(redacted, usage, resolved)
