"""Opt-in OpenAI-compatible chat transport with verified TLS and no redirects."""

import http.client
import os
import re
import ssl
import urllib.error
import urllib.request
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import IO

from .jsonio import Json, as_array, as_object, as_string, canonical, loads
from .providers import (
    AuthorizationError,
    GenerationRequest,
    GenerationResponse,
    ProviderError,
    ProviderIdentity,
    Usage,
    validate_endpoint,
)

RESPONSE_LIMIT = 1_048_576
_CODE = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_CLOUDFLARE = re.compile(rb"error code:\s*(\d{3,6})", re.IGNORECASE)


def user_agent() -> str:
    try:
        return f"Contextra/{version('contextra')}"
    except PackageNotFoundError:
        return "Contextra/unknown"


def _error_code(raw: bytes, data: dict[str, Json], key: str | None = None) -> str | None:
    """Return a short provider error code; never message text or request content."""
    detail = data.get("error")
    code = detail.get("code") if isinstance(detail, dict) else None
    if type(code) is int:
        code = str(code)
    if isinstance(code, str) and _CODE.fullmatch(code) and not (key and key in code):
        return code
    found = _CLOUDFLARE.search(raw[:1024])
    return found.group(1).decode() if found else None


def authorize(identity: ProviderIdentity) -> str | None:
    settings = identity.settings
    if settings.get("authorize_external_requests") is not True:
        raise AuthorizationError(
            "authorize_external_requests must be true before endpoint execution"
        )
    if identity.endpoint is None:
        raise AuthorizationError("endpoint missing")
    validate_endpoint(identity.endpoint, settings.get("authorize_loopback_http") is True)
    name = settings.get("api_key_env")
    if name is None:
        return None
    key = os.environ.get(as_string(name))
    if not key or not key.strip() or any(ord(c) < 32 or ord(c) == 127 for c in key):
        raise AuthorizationError("named credential environment variable is unset or invalid")
    return key


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
        newurl: str,
    ) -> None:
        return None


def _usage(data: dict[str, Json]) -> Usage | None:
    raw = data.get("usage")
    if not isinstance(raw, dict):
        return None
    values = []
    for name in ("prompt_tokens", "completion_tokens"):
        value = raw.get(name)
        values.append(value if type(value) is int and value >= 0 else None)
    return Usage(values[0], values[1])


def _payload(body: bytes) -> dict[str, Json]:
    if len(body) > RESPONSE_LIMIT:
        raise ValueError("response exceeds size limit")
    return as_object(loads(body.decode("utf-8")))


@dataclass(frozen=True)
class OpenAICompatibleProvider:
    identity: ProviderIdentity

    def __post_init__(self) -> None:
        settings = self.identity.settings
        if (
            self.identity.kind != "openai_compatible"
            or self.identity.name != "openai_compatible"
            or self.identity.endpoint != settings.get("base_url")
            or self.identity.model != settings.get("model")
        ):
            raise ValueError("real adapter identity/settings mismatch")

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        key = authorize(self.identity)
        if request.model != self.identity.model:
            raise ProviderError("provider_error")
        body: dict[str, Json] = {
            "model": request.model,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.user},
            ],
            "temperature": request.temperature,
            "max_tokens": request.max_output_tokens,
        }
        if request.seed is not None:
            body["seed"] = request.seed
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": user_agent(),
        }
        if key is not None:
            headers["Authorization"] = "Bearer " + key
        assert self.identity.endpoint is not None
        req = urllib.request.Request(
            self.identity.endpoint.rstrip("/") + "/chat/completions",
            canonical(body).encode("utf-8"),
            headers,
            method="POST",
        )
        transport_entered = False
        try:
            opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({}),
                _NoRedirect(),
                urllib.request.HTTPSHandler(context=ssl.create_default_context()),
            )
            try:
                transport_entered = True
                with opener.open(req, timeout=request.timeout_seconds) as response:
                    data = _payload(response.read(RESPONSE_LIMIT + 1))
            except urllib.error.HTTPError as error:
                retry_after_ns: int | None = None
                retry_after_status: str | None = None
                if error.code == 429:
                    from .operational_transport import parse_retry_after

                    raw_header = (
                        error.headers.get("Retry-After") if error.headers is not None else None
                    )
                    retry_after_ns, retry_after_status = parse_retry_after(
                        raw_header if isinstance(raw_header, str) else None
                    )
                with error:
                    try:
                        raw = error.read(RESPONSE_LIMIT + 1)
                    except (TimeoutError, OSError):
                        raw = b""
                    try:
                        data = _payload(raw)
                    except ValueError:
                        data = {}
                category = (
                    "authentication"
                    if error.code == 401
                    else "access_denied"
                    if error.code == 403
                    else "rate_limit"
                    if error.code == 429
                    else "provider_error"
                )
                detail = data.get("error")
                if error.code in (400, 413) and isinstance(detail, dict):
                    text = (
                        str(detail.get("code", "")) + " " + str(detail.get("message", ""))
                    ).lower()
                    if any(
                        t in text
                        for t in (
                            "context_length",
                            "context window",
                            "context length",
                            "context_limit",
                        )
                    ):
                        category = "context_limit"
                code = _error_code(raw, data, key)
                diagnostic = f"HTTP {error.code}" + (f", code {code}" if code else "")
                raise ProviderError(
                    category,
                    usage=_usage(data),
                    diagnostic=diagnostic,
                    retry_after_ns=retry_after_ns,
                    retry_after_status=retry_after_status,
                    transport_entered=transport_entered,
                ) from None
            choice = as_object(as_array(data["choices"])[0])
            text = as_string(as_object(choice["message"])["content"])
            raw_model = data.get("model")
            resolved_model = (
                raw_model.strip() if isinstance(raw_model, str) and raw_model.strip() else None
            )
            if key:
                text = text.replace(key, "[REDACTED]")
                if resolved_model is not None:
                    resolved_model = resolved_model.replace(key, "[REDACTED]")
            return GenerationResponse(text, _usage(data), resolved_model)
        except ProviderError:
            raise
        except TimeoutError:
            raise ProviderError("timeout", transport_entered=transport_entered) from None
        except urllib.error.URLError as error:
            raise ProviderError(
                "timeout" if isinstance(error.reason, TimeoutError) else "provider_error",
                transport_entered=transport_entered,
            ) from None
        except OSError:
            raise ProviderError("provider_error", transport_entered=transport_entered) from None
        except (ValueError, KeyError, IndexError, TypeError, http.client.HTTPException):
            raise ProviderError("malformed_response", transport_entered=transport_entered) from None
