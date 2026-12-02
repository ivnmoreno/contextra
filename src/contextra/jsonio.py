"""Strict JSON boundaries and the shared canonical encoding."""

import hashlib
import json
import math
from collections.abc import Mapping, Set
from pathlib import Path
from typing import TypeAlias, cast

Json: TypeAlias = None | bool | int | float | str | list["Json"] | dict[str, "Json"]


class ContextraError(ValueError):
    """An actionable input or execution error."""


def _pairs(pairs: list[tuple[str, Json]]) -> dict[str, Json]:
    result: dict[str, Json] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _constant(value: str) -> None:
    raise ValueError("non-finite JSON constant")


def _float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("non-finite JSON number")
    return parsed


def loads(text: str) -> Json:
    return cast(
        Json,
        json.loads(text, object_pairs_hook=_pairs, parse_constant=_constant, parse_float=_float),
    )


def canonical(value: object) -> str:
    text = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    text.encode("utf-8")
    return text


def fingerprint(value: object) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def as_object(value: object) -> dict[str, Json]:
    if not isinstance(value, dict) or any(not isinstance(k, str) for k in value):
        raise ValueError("expected an object")
    return cast(dict[str, Json], value)


def as_array(value: Json) -> list[Json]:
    if not isinstance(value, list):
        raise ValueError("expected an array")
    return value


def as_string(value: Json) -> str:
    if not isinstance(value, str):
        raise ValueError("expected a string")
    value.encode("utf-8")
    return value


def as_number(value: Json) -> float:
    if type(value) not in (int, float):
        raise ValueError("expected a finite number")
    result = float(cast(int | float, value))
    if not math.isfinite(result):
        raise ValueError("expected a finite number")
    return result


def fields(
    record: Mapping[str, object], required: Set[str], optional: Set[str] = frozenset()
) -> None:
    absent = sorted(required - record.keys())
    unknown = sorted(record.keys() - required - optional)
    if absent or unknown:
        raise ValueError(
            f"missing fields: {', '.join(absent)}; unknown fields: {', '.join(unknown)}"
        )


def nonempty(value: Json) -> str:
    result = as_string(value)
    if not result.strip():
        raise ValueError("expected non-empty text")
    return result


class EvaluationError(ContextraError):
    """An expected input or publication failure at the evaluation boundary."""


class EconomicsError(ContextraError):
    """An expected input, binding, numeric, or publication failure in economics."""


MAX_SOURCE_BYTES = 536_870_912
MAX_EVALUATION_BYTES = 536_870_912
MAX_PRICING_BYTES = 1_048_576
MAX_PROFILE_BYTES = 67_108_864
MAX_DATASET_MANIFEST_BYTES = 1_048_576
MAX_DATASET_JSONL_BYTES = 536_870_912
MAX_ECONOMICS_BYTES = 805_306_368
MAX_REPORT_BYTES = 805_306_368
MAX_LEDGER_ENTRIES = 1_000_000
MAX_ECONOMIC_ID_CHARS = 4096
MAX_JSON_DEPTH = 24


def _validate_json_tree(
    value: Json, *, max_depth: int = MAX_JSON_DEPTH, max_array_len: int | None = None
) -> None:
    pending: list[tuple[Json, int]] = [(value, 0)]
    while pending:
        child, depth = pending.pop()
        if depth > max_depth:
            raise ValueError("unexpected nested shape")
        if isinstance(child, list):
            if max_array_len is not None and len(child) > max_array_len:
                raise ValueError("unexpected array length")
            pending.extend((item, depth + 1) for item in child)
        elif isinstance(child, dict):
            pending.extend((item, depth + 1) for item in child.values())
    canonical(value)


def evaluation_bytes(path: str | Path, stage: str) -> bytes:
    try:
        return Path(path).read_bytes()
    except (OSError, ValueError):
        raise EvaluationError(f"{stage}: cannot read input") from None


def bounded_json(text: str) -> Json:
    """Decode and bound structures used at the evaluation input boundary."""
    value = loads(text)
    _validate_json_tree(value, max_depth=MAX_JSON_DEPTH)
    return value


def evaluation_json(path: str | Path, stage: str) -> Json:
    raw = evaluation_bytes(path, stage)
    try:
        return bounded_json(raw.decode("utf-8"))
    except (ValueError, RecursionError, OverflowError):
        raise EvaluationError(f"{stage}: invalid input") from None


def _read_bounded_bytes(
    path: str | Path,
    stage: str,
    max_bytes: int,
    error_cls: type[ContextraError] = EconomicsError,
) -> bytes:
    if type(max_bytes) is not int or max_bytes < 0:
        raise ValueError("invalid max_bytes limit")
    resolved = Path(path)
    try:
        with open(resolved, "rb") as stream:
            raw = stream.read(max_bytes + 1)
    except (OSError, ValueError):
        raise error_cls(f"{stage}: cannot read input") from None
    if len(raw) > max_bytes:
        raise error_cls(f"{stage}: input exceeds byte limit")
    return raw


def _loads_bounded_economics_json(
    raw: bytes,
    stage: str,
    *,
    max_depth: int = MAX_JSON_DEPTH,
    max_array_len: int | None = None,
) -> Json:
    if not isinstance(raw, bytes):
        raise TypeError("expected bytes payload")
    if type(max_depth) is not int or max_depth < 0:
        raise ValueError("invalid max_depth limit")
    if max_array_len is not None and (type(max_array_len) is not int or max_array_len < 0):
        raise ValueError("invalid max_array_len limit")
    try:
        value = loads(raw.decode("utf-8"))
        _validate_json_tree(value, max_depth=max_depth, max_array_len=max_array_len)
        return value
    except (ValueError, RecursionError, OverflowError):
        raise EconomicsError(f"{stage}: invalid input") from None


def _check_nonbool_int(
    value: object, stage: str = "economics", *, minimum: int = 0, maximum: int | None = None
) -> int:
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise EconomicsError(f"{stage}: invalid input")
    return value


def _check_economic_id(
    value: object,
    stage: str,
    *,
    allow_empty: bool = False,
    max_chars: int = MAX_ECONOMIC_ID_CHARS,
) -> str:
    if not isinstance(value, str):
        raise EconomicsError(f"{stage}: invalid identifier")
    if len(value) > max_chars:
        raise EconomicsError(f"{stage}: invalid identifier")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise EconomicsError(f"{stage}: invalid identifier") from None
    if not allow_empty and not value.strip():
        raise EconomicsError(f"{stage}: invalid identifier")
    return value


def _check_projected_ledger_count(
    strategies_count: int,
    questions_count: int,
    *,
    max_entries: int = MAX_LEDGER_ENTRIES,
    stage: str = "source",
) -> int:
    s_count = _check_nonbool_int(strategies_count, stage, minimum=1)
    q_count = _check_nonbool_int(questions_count, stage, minimum=1)
    projected = s_count * (3 + 5 * q_count)
    if projected > max_entries:
        raise EconomicsError(f"{stage}: workload exceeds entry limit")
    return projected


def _check_canonical_budget(
    value: object,
    stage: str,
    *,
    max_bytes: int = MAX_ECONOMICS_BYTES,
    max_depth: int = MAX_JSON_DEPTH,
    max_array_len: int | None = None,
    include_lf: bool = False,
) -> bytes:
    try:
        _validate_json_tree(cast(Json, value), max_depth=max_depth, max_array_len=max_array_len)
        encoded = (canonical(value) + ("\n" if include_lf else "")).encode("utf-8")
    except (ValueError, TypeError, RecursionError, OverflowError):
        raise EconomicsError(f"{stage}: invalid input") from None
    if len(encoded) > max_bytes:
        raise EconomicsError(f"{stage}: payload exceeds byte limit")
    return encoded


def _check_utf8_bytes_budget(text: str, stage: str, *, max_bytes: int = MAX_REPORT_BYTES) -> bytes:
    try:
        encoded = text.encode("utf-8")
    except UnicodeEncodeError:
        raise EconomicsError(f"{stage}: invalid output") from None
    if len(encoded) > max_bytes:
        raise EconomicsError(f"{stage}: output exceeds byte limit")
    return encoded
