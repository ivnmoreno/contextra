"""Authorized native Ollama embeddings over a bounded loopback transport."""

import http.client
import ipaddress
import os
import ssl
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import IO
from urllib.parse import urlsplit

from .embeddings import (
    EmbeddingError,
    EmbeddingIdentity,
    EmbeddingRequest,
    EmbeddingResponse,
    ResolvedIdentity,
    _safe_identity_value,
    validate_response,
)
from .jsonio import Json, as_array, as_number, as_object, as_string, canonical, loads, nonempty
from .providers import AuthorizationError, validate_endpoint


def validate_ollama_endpoint(url: str, *, allow_http: bool | None = None) -> None:
    validate_endpoint(url, allow_http)
    host = urlsplit(url).hostname
    try:
        local = host is not None and "%" not in host and ipaddress.ip_address(host).is_loopback
    except ValueError:
        local = False
    if not local:
        raise ValueError("embedding.ollama.base_url requires a loopback IP literal")


def authorize_embedding(identity: EmbeddingIdentity) -> str | None:
    settings = identity.settings
    if settings["authorize_external_requests"] is not True:
        raise AuthorizationError("embedding.ollama.authorize_external_requests must be true")
    validate_ollama_endpoint(
        nonempty(identity.endpoint), allow_http=settings["authorize_loopback_http"] is True
    )
    name = settings.get("api_key_env")
    if name is None:
        return None
    key = os.environ.get(as_string(name))
    if not key or not key.strip() or any(ord(c) < 32 or ord(c) >= 127 for c in key):
        raise AuthorizationError("named embedding credential is unset or invalid")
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


def _http_category(error: urllib.error.HTTPError) -> str:
    by_status = {
        401: "authentication",
        403: "access_denied",
        429: "rate_limit",
        408: "timeout",
        504: "timeout",
        413: "input_too_long",
    }
    if error.code in by_status:
        return by_status[error.code]
    if error.code not in (400, 404, 422, 500):
        return "provider_error"
    try:
        payload = as_object(loads(error.read(4096).decode("utf-8")))
        message = as_string(payload["error"]).casefold()
    except (KeyError, ValueError, OSError, http.client.HTTPException):
        return "provider_error"
    if ("input" in message or "prompt" in message) and (
        "context length" in message or "context window" in message or "too long" in message
    ):
        return "input_too_long"
    if "model" in message and ("not found" in message or "does not exist" in message):
        return "model_unavailable"
    return "provider_error"


def _response(raw: bytes, count: int, credentials: tuple[str, ...]) -> EmbeddingResponse:
    try:
        data = as_object(loads(raw.decode("utf-8")))
        model = as_string(data["model"])
        metadata = {"model": model}
        for key in ("digest", "version", "tokenizer"):
            if key in data:
                metadata[key] = as_string(data[key])
        if not all(_safe_identity_value(value, credentials) for value in metadata.values()):
            raise ValueError
        vectors = tuple(
            tuple(as_number(value) for value in as_array(vector))
            for vector in as_array(data["embeddings"])
        )
        tokens = data.get("prompt_eval_count")
        if "prompt_eval_count" in data and (type(tokens) is not int or tokens < 0):
            raise ValueError
        return validate_response(
            EmbeddingResponse(
                vectors,
                ResolvedIdentity(
                    model,
                    metadata.get("digest"),
                    metadata.get("version"),
                    metadata.get("tokenizer"),
                ),
                tokens if type(tokens) is int else None,
            ),
            count,
            credentials,
        )
    except (ValueError, KeyError, TypeError, OverflowError):
        raise EmbeddingError("malformed_response") from None


@dataclass(frozen=True, slots=True)
class OllamaEmbeddingProvider:
    identity: EmbeddingIdentity
    _generation_credential: str | None = field(default=None, repr=False, compare=False)

    def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
        key = authorize_embedding(self.identity)
        settings = self.identity.settings
        endpoint = nonempty(self.identity.endpoint)
        if request.model != self.identity.model:
            raise EmbeddingError("model_unavailable", attempted=False)
        if len(request.inputs) > 64 or any(
            len(text.encode("utf-8")) > as_number(settings["max_input_bytes"])
            for text in request.inputs
        ):
            raise EmbeddingError("input_too_long", attempted=False)
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if key is not None:
            headers["Authorization"] = f"Bearer {key}"
        body: dict[str, Json] = {
            "model": request.model,
            "input": list[Json](request.inputs),
            "truncate": False,
        }
        message = urllib.request.Request(
            endpoint.rstrip("/") + "/api/embed",
            canonical(body).encode("utf-8"),
            headers,
            method="POST",
        )
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            _NoRedirect(),
            urllib.request.HTTPSHandler(context=ssl.create_default_context()),
        )
        limit = int(as_number(settings["max_response_bytes"]))
        timeout = min(request.timeout, as_number(settings["timeout_seconds"]))
        try:
            with opener.open(message, timeout=timeout) as connection:
                raw = connection.read(limit + 1)
        except urllib.error.HTTPError as error:
            with error:
                category = _http_category(error)
            raise EmbeddingError(category, status=error.code) from None
        except TimeoutError:
            raise EmbeddingError("timeout") from None
        except urllib.error.URLError as error:
            category = "timeout" if isinstance(error.reason, TimeoutError) else "provider_error"
            raise EmbeddingError(category) from None
        except (OSError, http.client.HTTPException):
            raise EmbeddingError("provider_error") from None
        if len(raw) > limit:
            raise EmbeddingError("malformed_response")
        credentials = tuple(value for value in (key, self._generation_credential) if value)
        return _response(raw, len(request.inputs), credentials)
