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


def evaluation_bytes(path: str | Path, stage: str) -> bytes:
    try:
        return Path(path).read_bytes()
    except (OSError, ValueError):
        raise EvaluationError(f"{stage}: cannot read input") from None


def bounded_json(text: str) -> Json:
    """Decode and bound structures used at the evaluation input boundary."""
    value = loads(text)
    pending: list[tuple[Json, int]] = [(value, 0)]
    while pending:
        child, depth = pending.pop()
        if depth > 24:
            raise ValueError("unexpected nested shape")
        if isinstance(child, list):
            pending.extend((item, depth + 1) for item in child)
        elif isinstance(child, dict):
            pending.extend((item, depth + 1) for item in child.values())
    canonical(value)
    return value


def evaluation_json(path: str | Path, stage: str) -> Json:
    raw = evaluation_bytes(path, stage)
    try:
        return bounded_json(raw.decode("utf-8"))
    except (ValueError, RecursionError, OverflowError):
        raise EvaluationError(f"{stage}: invalid input") from None
