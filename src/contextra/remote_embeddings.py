"""Opt-in remote Perplexity v2 and OpenRouter text embedding adapters."""

from __future__ import annotations

import base64
import binascii
import http.client
import os
import re
import ssl
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import IO

from .embeddings import (
    EmbeddingError,
    EmbeddingIdentity,
    EmbeddingRequest,
    EmbeddingResponse,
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
from .jsonio import Json, as_array, as_number, as_object, as_string, canonical, loads, nonempty
from .openai_compat import user_agent
from .providers import AuthorizationError, validate_endpoint

PERPLEXITY_EMBEDDINGS_URL = "https://api.perplexity.ai/v1/embeddings"
OPENROUTER_EMBEDDINGS_URL = "https://openrouter.ai/api/v1/embeddings"

OPENROUTER_ROUTING_KEYS = frozenset(
    {"only", "order", "allow_fallbacks", "require_parameters", "data_collection", "zdr"}
)
_PROVIDER_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,63}$")
_ERROR_READ_LIMIT = 4096

RemoteTransport = Callable[[urllib.request.Request, float], bytes | tuple[int, bytes]]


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


def validate_openrouter_routing(raw: Json) -> dict[str, Json]:
    """Validate OpenRouter provider routing allowlist strictly."""
    routing = as_object(raw)
    unknown = set(routing) - OPENROUTER_ROUTING_KEYS
    if unknown:
        raise ValueError("unsupported openrouter provider routing option")
    cleaned: dict[str, Json] = {}
    for list_key in ("only", "order"):
        if list_key in routing:
            items = [nonempty(v) for v in as_array(routing[list_key])]
            if not items or len(set(items)) != len(items):
                raise ValueError(f"openrouter.provider.{list_key} must be unique non-empty slugs")
            if any(
                not _PROVIDER_SLUG_RE.fullmatch(slug) or ".." in slug or "//" in slug
                for slug in items
            ):
                raise ValueError(f"invalid slug in openrouter.provider.{list_key}")
            cleaned[list_key] = list[Json](items)
    for bool_key in ("allow_fallbacks", "require_parameters", "zdr"):
        if bool_key in routing:
            val = routing[bool_key]
            if type(val) is not bool:
                raise ValueError(f"openrouter.provider.{bool_key} must be boolean")
            cleaned[bool_key] = val
    if "data_collection" in routing:
        dc = as_string(routing["data_collection"])
        if dc not in ("allow", "deny"):
            raise ValueError("openrouter.provider.data_collection must be 'allow' or 'deny'")
        cleaned["data_collection"] = dc
    return cleaned


def authorize_remote_embedding(identity: EmbeddingIdentity) -> str:
    """Validate explicit opt-in and return named env credential at execution time."""
    expected_url = (
        PERPLEXITY_EMBEDDINGS_URL if identity.kind == "perplexity" else OPENROUTER_EMBEDDINGS_URL
    )
    if identity.kind not in ("perplexity", "openrouter") or identity.endpoint != expected_url:
        raise AuthorizationError("invalid remote embedding endpoint")
    validate_endpoint(expected_url, allow_http=False)
    settings = identity.settings
    if settings.get("authorize_external_requests") is not True:
        raise AuthorizationError(
            f"embedding.{identity.kind}.authorize_external_requests must be true"
        )
    env_name = settings.get("api_key_env")
    if not isinstance(env_name, str) or not env_name.strip():
        raise AuthorizationError("named embedding credential environment variable is required")
    key = os.environ.get(env_name)
    if not key or not key.strip() or any(ord(c) <= 32 or ord(c) >= 127 for c in key):
        raise AuthorizationError("named embedding credential is unset or invalid")
    return key


def decode_base64_int8(encoded: object, expected_dimension: int) -> Vector:
    """Strictly decode base64 signed int8 bytes into finite floats."""
    if (
        not isinstance(encoded, str)
        or not encoded
        or not encoded.isascii()
        or any(ch.isspace() for ch in encoded)
    ):
        raise ValueError("invalid base64_int8 string")
    try:
        raw = base64.b64decode(encoded.encode("ascii"), validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("invalid base64_int8 payload") from None
    if len(raw) != expected_dimension:
        raise ValueError("decoded base64_int8 length disagrees with configured dimensions")
    vector = tuple(float(b if b < 128 else b - 256) for b in raw)
    if not any(vector):
        raise ValueError("zero-norm embedding vector")
    return vector


def _parse_usage_tokens(data: dict[str, Json]) -> tuple[dict[str, Json] | None, int | None]:
    raw_usage = data.get("usage")
    if raw_usage is None:
        return None, None
    usage_obj = as_object(raw_usage)
    prompt_tokens = usage_obj.get("prompt_tokens")
    total_tokens = usage_obj.get("total_tokens")
    if "prompt_tokens" in usage_obj and prompt_tokens is not None:
        if type(prompt_tokens) is not int or prompt_tokens < 0:
            raise ValueError("invalid usage.prompt_tokens")
    if "total_tokens" in usage_obj and total_tokens is not None:
        if type(total_tokens) is not int or total_tokens < 0:
            raise ValueError("invalid usage.total_tokens")
    if type(prompt_tokens) is int and type(total_tokens) is int and total_tokens < prompt_tokens:
        raise ValueError("usage.total_tokens below usage.prompt_tokens")
    tokens: int | None = (
        prompt_tokens
        if type(prompt_tokens) is int
        else (total_tokens if type(total_tokens) is int else None)
    )
    return usage_obj, tokens


def _parse_provider_cost(
    usage_obj: dict[str, Json], *, allow_cost: bool
) -> ProviderCostObservation | None:
    if not allow_cost or "cost" not in usage_obj or usage_obj["cost"] is None:
        return None
    cost_obj = as_object(usage_obj["cost"])
    total_raw = cost_obj["total_cost"]
    currency_raw = cost_obj["currency"]
    input_raw = cost_obj.get("input_cost")
    if currency_raw != "USD":
        raise ValueError("invalid usage.cost")
    total_cost = as_number(total_raw)
    input_cost = as_number(input_raw) if input_raw is not None else None
    return ProviderCostObservation(
        total_cost=total_cost,
        currency=currency_raw,
        input_cost=input_cost,
    )


def _classify_http_error(
    status: int, raw_body: bytes, *, allow_cost: bool
) -> tuple[str, int | None, ProviderCostObservation | None]:
    tokens: int | None = None
    provider_cost: ProviderCostObservation | None = None
    payload: dict[str, Json] | None = None
    if raw_body:
        try:
            payload = as_object(loads(raw_body[:_ERROR_READ_LIMIT].decode("utf-8")))
        except (UnicodeDecodeError, ValueError, TypeError, OverflowError):
            payload = None
    if payload is not None:
        usage_obj: dict[str, Json] | None = None
        try:
            usage_obj, tokens = _parse_usage_tokens(payload)
        except (ValueError, KeyError, TypeError, OverflowError):
            usage_obj, tokens = None, None
        if usage_obj is not None:
            try:
                provider_cost = _parse_provider_cost(usage_obj, allow_cost=allow_cost)
            except (ValueError, KeyError, TypeError, OverflowError):
                provider_cost = None
    by_status = {
        401: "authentication",
        402: "access_denied",
        403: "access_denied",
        429: "rate_limit",
        408: "timeout",
        504: "timeout",
        413: "input_too_long",
    }
    if status in by_status:
        return by_status[status], tokens, provider_cost
    if status not in (400, 404, 422, 500) or payload is None:
        return "provider_error", tokens, provider_cost
    text = _extract_error_text(payload).casefold()
    if any(
        hint in text
        for hint in (
            "context length",
            "context window",
            "too long",
            "token limit",
            "maximum tokens",
            "max_tokens",
            "too many chunks",
            "too many inputs",
        )
    ):
        return "input_too_long", tokens, provider_cost
    if any(
        hint in text for hint in ("insufficient credit", "insufficient balance", "out of credits")
    ):
        return "access_denied", tokens, provider_cost
    if ("model" in text or "endpoint" in text) and any(
        hint in text
        for hint in ("not found", "does not exist", "unknown model", "no endpoints found")
    ):
        return "model_unavailable", tokens, provider_cost
    return "provider_error", tokens, provider_cost


def _extract_error_text(payload: dict[str, Json]) -> str:
    err = payload.get("error")
    if isinstance(err, str):
        return err[:512]
    if isinstance(err, dict):
        parts = [str(err.get("code", "")), str(err.get("message", ""))]
        return " ".join(parts)[:512]
    detail = payload.get("detail")
    return detail[:512] if isinstance(detail, str) else ""


def check_grouped_request_bounds(
    groups: tuple[tuple[str, ...], ...],
    settings: dict[str, Json],
    *,
    max_groups_cap: int,
    max_chunks_cap: int,
    grouped: bool,
) -> None:
    """Validate pre-I/O group, chunk, text-byte, and group-byte limits."""
    max_input_bytes = int(as_number(settings["max_input_bytes"]))
    max_group_bytes = int(as_number(settings["max_group_bytes"]))
    max_chunks = min(max_chunks_cap, int(as_number(settings["max_chunks_per_request"])))
    if len(groups) > max_groups_cap:
        raise EmbeddingError("input_too_long", attempted=False)
    total_chunks = sum(len(grp) for grp in groups)
    if total_chunks > max_chunks:
        raise EmbeddingError("input_too_long", attempted=False)
    for grp in groups:
        group_bytes = 0
        for text in grp:
            encoded_len = len(text.encode("utf-8"))
            if encoded_len > max_input_bytes:
                raise EmbeddingError("input_too_long", attempted=False)
            group_bytes += encoded_len
        if grouped and group_bytes > max_group_bytes:
            raise EmbeddingError("input_too_long", attempted=False)


def _post_json(
    url: str,
    key: str,
    body: dict[str, Json],
    *,
    timeout: float,
    max_request_bytes: int,
    max_response_bytes: int,
    allow_cost: bool,
    transport: RemoteTransport | None,
) -> bytes:
    payload_bytes = canonical(body).encode("utf-8")
    if len(payload_bytes) > max_request_bytes:
        raise EmbeddingError("input_too_long", attempted=False)
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": user_agent(),
        "Authorization": f"Bearer {key}",
    }
    req = urllib.request.Request(url, payload_bytes, headers, method="POST")
    try:
        if transport is not None:
            result = transport(req, timeout)
            if isinstance(result, tuple):
                status, raw = result
                if status != 200:
                    cat, tok, pcost = _classify_http_error(
                        status, raw[:_ERROR_READ_LIMIT], allow_cost=allow_cost
                    )
                    raise EmbeddingError(
                        cat, status=status, usage=tok, attempted=True, provider_cost=pcost
                    )
            else:
                raw = result
        else:
            opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({}),
                _NoRedirect(),
                urllib.request.HTTPSHandler(context=ssl.create_default_context()),
            )
            with opener.open(req, timeout=timeout) as connection:
                raw = connection.read(max_response_bytes + 1)
    except EmbeddingError:
        raise
    except urllib.error.HTTPError as error:
        with error:
            try:
                err_raw = error.read(_ERROR_READ_LIMIT)
            except (TimeoutError, OSError):
                err_raw = b""
            cat, tok, pcost = _classify_http_error(error.code, err_raw, allow_cost=allow_cost)
        raise EmbeddingError(
            cat, status=error.code, usage=tok, attempted=True, provider_cost=pcost
        ) from None
    except TimeoutError:
        raise EmbeddingError("timeout", attempted=True) from None
    except urllib.error.URLError as error:
        cat = "timeout" if isinstance(error.reason, TimeoutError) else "provider_error"
        raise EmbeddingError(cat, attempted=True) from None
    except (OSError, http.client.HTTPException):
        raise EmbeddingError("provider_error", attempted=True) from None
    if not isinstance(raw, bytes) or len(raw) > max_response_bytes:
        raise EmbeddingError("malformed_response", attempted=True)
    return raw


def _parse_perplexity_response(
    raw: bytes,
    request: GroupedEmbeddingRequest,
    expected_dimension: int,
    secrets: tuple[str, ...],
    canaries: tuple[str, ...],
) -> GroupedEmbeddingResponse:
    tokens: int | None = None
    provider_cost: ProviderCostObservation | None = None
    try:
        data = as_object(loads(raw.decode("utf-8")))
        usage_obj, tokens = _parse_usage_tokens(data)
        if usage_obj is not None:
            provider_cost = _parse_provider_cost(usage_obj, allow_cost=True)
        if data.get("object") != "list":
            raise ValueError("expected object='list'")
        model = as_string(data["model"])
        if model != request.model:
            raise ValueError("resolved model mismatch")
        items = as_array(data["data"])
        group_vectors: tuple[tuple[Vector, ...], ...]
        if not request.grouped:
            expected_count = len(request.groups)
            if len(items) != expected_count:
                raise ValueError("item count mismatch")
            slots: list[Vector | None] = [None] * expected_count
            for entry in items:
                obj = as_object(entry)
                if "data" in obj:
                    raise ValueError("unexpected grouped data in flat response")
                if "object" in obj and obj["object"] != "embedding":
                    raise ValueError("invalid embedding item object")
                idx = obj["index"]
                if (
                    type(idx) is not int
                    or not (0 <= idx < expected_count)
                    or slots[idx] is not None
                ):
                    raise ValueError("invalid embedding item index")
                slots[idx] = decode_base64_int8(obj["embedding"], expected_dimension)
            group_vectors = tuple((vec,) for vec in slots if vec is not None)
        else:
            expected_groups = len(request.groups)
            if len(items) != expected_groups:
                raise ValueError("outer group count mismatch")
            outer_slots: list[tuple[Vector, ...] | None] = [None] * expected_groups
            for outer_entry in items:
                outer_obj = as_object(outer_entry)
                if "object" in outer_obj and outer_obj["object"] != "list":
                    raise ValueError("expected grouped outer object='list'")
                outer_idx = outer_obj["index"]
                if (
                    type(outer_idx) is not int
                    or not (0 <= outer_idx < expected_groups)
                    or outer_slots[outer_idx] is not None
                ):
                    raise ValueError("invalid outer group index")
                inner_items = as_array(outer_obj["data"])
                expected_inner = len(request.groups[outer_idx])
                if len(inner_items) != expected_inner:
                    raise ValueError("inner chunk count mismatch")
                inner_slots: list[Vector | None] = [None] * expected_inner
                for inner_entry in inner_items:
                    inner_obj = as_object(inner_entry)
                    if "object" in inner_obj and inner_obj["object"] != "embedding":
                        raise ValueError("invalid inner embedding object")
                    inner_idx = inner_obj["index"]
                    if (
                        type(inner_idx) is not int
                        or not (0 <= inner_idx < expected_inner)
                        or inner_slots[inner_idx] is not None
                    ):
                        raise ValueError("invalid inner chunk index")
                    inner_slots[inner_idx] = decode_base64_int8(
                        inner_obj["embedding"], expected_dimension
                    )
                outer_slots[outer_idx] = tuple(v for v in inner_slots if v is not None)
            group_vectors = tuple(grp for grp in outer_slots if grp is not None)
        response = GroupedEmbeddingResponse(
            group_vectors,
            ResolvedIdentity(model),
            tokens=tokens,
            provider_cost=provider_cost,
        )
        return validate_grouped_response(
            response,
            tuple(len(grp) for grp in request.groups),
            secrets,
            canaries=canaries,
            expected_dimension=expected_dimension,
        )
    except EmbeddingError as err:
        if tokens is not None or provider_cost is not None:
            raise EmbeddingError(
                err.category, usage=tokens, attempted=True, provider_cost=provider_cost
            ) from None
        raise
    except (UnicodeDecodeError, ValueError, KeyError, TypeError, OverflowError):
        raise EmbeddingError(
            "malformed_response", usage=tokens, attempted=True, provider_cost=provider_cost
        ) from None


def _parse_openrouter_response(
    raw: bytes,
    request: GroupedEmbeddingRequest,
    expected_dimension: int | None,
    secrets: tuple[str, ...],
    canaries: tuple[str, ...],
) -> GroupedEmbeddingResponse:
    tokens: int | None = None
    try:
        data = as_object(loads(raw.decode("utf-8")))
        _, tokens = _parse_usage_tokens(data)
        if data.get("object") != "list":
            raise ValueError("expected object='list'")
        model = as_string(data["model"])
        if model != request.model:
            raise ValueError("resolved model mismatch")
        req_id_raw = data.get("id")
        if req_id_raw is not None and not isinstance(req_id_raw, str):
            raise ValueError("invalid id")
        upstream_raw = data.get("provider")
        if upstream_raw is not None and not isinstance(upstream_raw, str):
            raise ValueError("invalid provider field")
        items = as_array(data["data"])
        group_vectors: tuple[tuple[Vector, ...], ...]
        if not request.grouped:
            expected_count = len(request.groups)
            if len(items) != expected_count:
                raise ValueError("item count mismatch")
            slots: list[Vector | None] = [None] * expected_count
            for entry in items:
                obj = as_object(entry)
                if "data" in obj:
                    raise ValueError("unexpected grouped data in flat response")
                if "object" in obj and obj["object"] != "embedding":
                    raise ValueError("invalid embedding item object")
                idx = obj["index"]
                if (
                    type(idx) is not int
                    or not (0 <= idx < expected_count)
                    or slots[idx] is not None
                ):
                    raise ValueError("invalid embedding item index")
                raw_vec = obj["embedding"]
                if not isinstance(raw_vec, list):
                    raise ValueError("expected float embedding list")
                vec = tuple(as_number(val) for val in raw_vec)
                if expected_dimension is not None and len(vec) != expected_dimension:
                    raise ValueError("dimension mismatch")
                slots[idx] = vec
            group_vectors = tuple((vec,) for vec in slots if vec is not None)
        else:
            total_chunks = sum(len(grp) for grp in request.groups)
            if len(items) != total_chunks:
                raise ValueError("flattened contextual item count mismatch")
            flat_slots: list[tuple[int, Vector] | None] = [None] * total_chunks
            for entry in items:
                obj = as_object(entry)
                if "data" in obj:
                    raise ValueError("unexpected nested data in OpenRouter flattened response")
                if "object" in obj and obj["object"] != "embedding":
                    raise ValueError("invalid embedding item object")
                idx = obj["index"]
                doc_idx = obj["document_index"]
                if (
                    type(idx) is not int
                    or not (0 <= idx < total_chunks)
                    or flat_slots[idx] is not None
                    or type(doc_idx) is not int
                    or not (0 <= doc_idx < len(request.groups))
                ):
                    raise ValueError("invalid OpenRouter global or document index")
                raw_vec = obj["embedding"]
                if not isinstance(raw_vec, list):
                    raise ValueError("expected float embedding list")
                vec = tuple(as_number(val) for val in raw_vec)
                if expected_dimension is not None and len(vec) != expected_dimension:
                    raise ValueError("dimension mismatch")
                flat_slots[idx] = (doc_idx, vec)
            rebuilt: list[tuple[Vector, ...]] = []
            offset = 0
            for expected_doc_idx, grp in enumerate(request.groups):
                group_vecs: list[Vector] = []
                for pos in range(offset, offset + len(grp)):
                    slot = flat_slots[pos]
                    if slot is None or slot[0] != expected_doc_idx:
                        raise ValueError("non-contiguous or mismatched document_index")
                    group_vecs.append(slot[1])
                rebuilt.append(tuple(group_vecs))
                offset += len(grp)
            group_vectors = tuple(rebuilt)
        resolved = ResolvedIdentity(model, upstream_provider=upstream_raw)
        response = GroupedEmbeddingResponse(
            group_vectors,
            resolved,
            tokens=tokens,
            request_id=req_id_raw,
        )
        return validate_grouped_response(
            response,
            tuple(len(grp) for grp in request.groups),
            secrets,
            canaries=canaries,
            expected_dimension=expected_dimension,
        )
    except EmbeddingError as err:
        if tokens is not None:
            raise EmbeddingError(err.category, usage=tokens, attempted=True) from None
        raise
    except (UnicodeDecodeError, ValueError, KeyError, TypeError, OverflowError):
        raise EmbeddingError("malformed_response", usage=tokens, attempted=True) from None


def _all_submitted_texts(
    groups: tuple[tuple[str, ...], ...], extra: tuple[str, ...]
) -> tuple[str, ...]:
    return collect_canaries(tuple(text for grp in groups for text in grp) + extra)


@dataclass(frozen=True, slots=True)
class PerplexityEmbeddingProvider:
    """Authorized native Perplexity v2 embeddings adapter (/v1/embeddings)."""

    identity: EmbeddingIdentity
    _generation_credential: str | None = field(default=None, repr=False, compare=False)
    transport: RemoteTransport | None = field(default=None, repr=False, compare=False)
    _canaries: tuple[str, ...] = field(default=(), repr=False, compare=False)

    @property
    def is_simulated(self) -> bool:
        return self.transport is not None

    def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
        grouped = self.embed_grouped(
            GroupedEmbeddingRequest(
                model=request.model,
                role="document",
                groups=tuple((text,) for text in request.inputs),
                grouped=False,
                timeout=request.timeout,
                dimensions=int(as_number(self.identity.settings["dimensions"])),
                encoding_format="base64_int8",
            )
        )
        return validate_response(
            EmbeddingResponse(grouped.flat_vectors, grouped.resolved_identity, grouped.tokens),
            len(request.inputs),
            tuple(v for v in (self._generation_credential,) if v),
            canaries=_all_submitted_texts(
                tuple((text,) for text in request.inputs), self._canaries
            ),
        )

    def embed_grouped(self, request: GroupedEmbeddingRequest) -> GroupedEmbeddingResponse:
        key = authorize_remote_embedding(self.identity)
        settings = self.identity.settings
        cap = capability_for("perplexity", self.identity.model)
        if request.model != self.identity.model:
            raise EmbeddingError("model_unavailable", attempted=False)
        expected_dim = int(as_number(settings["dimensions"]))
        if request.dimensions is not None and request.dimensions != expected_dim:
            raise EmbeddingError("input_too_long", attempted=False)
        if request.encoding_format not in (None, "base64_int8"):
            raise EmbeddingError("input_too_long", attempted=False)
        if request.grouped and settings.get("mode") != "contextual":
            raise EmbeddingError("input_too_long", attempted=False)
        check_grouped_request_bounds(
            request.groups,
            settings,
            max_groups_cap=cap.max_groups_per_request,
            max_chunks_cap=cap.max_chunks_per_request,
            grouped=request.grouped,
        )
        input_payload: Json = (
            [list[Json](grp) for grp in request.groups]
            if request.grouped
            else [grp[0] for grp in request.groups]
        )
        body: dict[str, Json] = {
            "model": request.model,
            "input_type": request.role,
            "input": input_payload,
            "dimensions": expected_dim,
            "encoding_format": "base64_int8",
        }
        timeout = min(request.timeout, as_number(settings["timeout_seconds"]))
        raw = _post_json(
            PERPLEXITY_EMBEDDINGS_URL,
            key,
            body,
            timeout=timeout,
            max_request_bytes=int(as_number(settings["max_request_bytes"])),
            max_response_bytes=int(as_number(settings["max_response_bytes"])),
            allow_cost=True,
            transport=self.transport,
        )
        secrets = tuple(v for v in (key, self._generation_credential) if v)
        canaries = _all_submitted_texts(request.groups, self._canaries)
        return _parse_perplexity_response(raw, request, expected_dim, secrets, canaries)


@dataclass(frozen=True, slots=True)
class OpenRouterEmbeddingProvider:
    """Authorized OpenRouter text embeddings adapter (/api/v1/embeddings)."""

    identity: EmbeddingIdentity
    _generation_credential: str | None = field(default=None, repr=False, compare=False)
    transport: RemoteTransport | None = field(default=None, repr=False, compare=False)
    _canaries: tuple[str, ...] = field(default=(), repr=False, compare=False)

    @property
    def is_simulated(self) -> bool:
        return self.transport is not None

    def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
        settings = self.identity.settings
        capability_for("openrouter", self.identity.model)
        dim_raw = settings.get("dimensions")
        dim = int(as_number(dim_raw)) if dim_raw is not None else None
        routing_raw = settings.get("provider")
        routing_json = canonical(routing_raw) if routing_raw is not None else None
        grouped = self.embed_grouped(
            GroupedEmbeddingRequest(
                model=request.model,
                role="document",
                groups=tuple((text,) for text in request.inputs),
                grouped=False,
                timeout=request.timeout,
                dimensions=dim,
                encoding_format="float",
                routing_json=routing_json,
            )
        )
        return validate_response(
            EmbeddingResponse(grouped.flat_vectors, grouped.resolved_identity, grouped.tokens),
            len(request.inputs),
            tuple(v for v in (self._generation_credential,) if v),
            canaries=_all_submitted_texts(
                tuple((text,) for text in request.inputs), self._canaries
            ),
        )

    def embed_grouped(self, request: GroupedEmbeddingRequest) -> GroupedEmbeddingResponse:
        key = authorize_remote_embedding(self.identity)
        settings = self.identity.settings
        cap = capability_for("openrouter", self.identity.model)
        if request.model != self.identity.model:
            raise EmbeddingError("model_unavailable", attempted=False)
        if request.grouped and (
            settings.get("mode") != "contextual" or "contextual" not in cap.modes
        ):
            raise EmbeddingError("input_too_long", attempted=False)
        dim_raw = settings.get("dimensions")
        expected_dim = int(as_number(dim_raw)) if dim_raw is not None else None
        if (
            request.dimensions is not None
            and expected_dim is not None
            and request.dimensions != expected_dim
        ):
            raise EmbeddingError("input_too_long", attempted=False)
        if request.encoding_format not in (None, "float"):
            raise EmbeddingError("input_too_long", attempted=False)
        check_grouped_request_bounds(
            request.groups,
            settings,
            max_groups_cap=cap.max_groups_per_request,
            max_chunks_cap=cap.max_chunks_per_request,
            grouped=request.grouped,
        )
        input_payload: Json = (
            [list[Json](grp) for grp in request.groups]
            if request.grouped
            else [grp[0] for grp in request.groups]
        )
        body: dict[str, Json] = {
            "model": request.model,
            "input": input_payload,
            "encoding_format": "float",
        }
        if cap.role_required:
            body["input_type"] = request.role
        if expected_dim is not None:
            body["dimensions"] = expected_dim
        routing_cfg = settings.get("provider")
        if routing_cfg is not None:
            body["provider"] = routing_cfg
        elif request.routing is not None:
            body["provider"] = validate_openrouter_routing(request.routing)
        timeout = min(request.timeout, as_number(settings["timeout_seconds"]))
        raw = _post_json(
            OPENROUTER_EMBEDDINGS_URL,
            key,
            body,
            timeout=timeout,
            max_request_bytes=int(as_number(settings["max_request_bytes"])),
            max_response_bytes=int(as_number(settings["max_response_bytes"])),
            allow_cost=False,
            transport=self.transport,
        )
        secrets = tuple(v for v in (key, self._generation_credential) if v)
        canaries = _all_submitted_texts(request.groups, self._canaries)
        return _parse_openrouter_response(raw, request, expected_dim, secrets, canaries)
