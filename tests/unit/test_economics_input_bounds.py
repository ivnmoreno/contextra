import builtins
from pathlib import Path
from typing import IO, Any

import pytest

from contextra import jsonio
from contextra.jsonio import (
    MAX_DATASET_JSONL_BYTES,
    MAX_DATASET_MANIFEST_BYTES,
    MAX_ECONOMIC_ID_CHARS,
    MAX_ECONOMICS_BYTES,
    MAX_EVALUATION_BYTES,
    MAX_JSON_DEPTH,
    MAX_LEDGER_ENTRIES,
    MAX_PRICING_BYTES,
    MAX_PROFILE_BYTES,
    MAX_REPORT_BYTES,
    MAX_SOURCE_BYTES,
    ContextraError,
    EconomicsError,
    _check_canonical_budget,
    _check_economic_id,
    _check_nonbool_int,
    _check_projected_ledger_count,
    _check_utf8_bytes_budget,
    _loads_bounded_economics_json,
    _read_bounded_bytes,
    bounded_json,
)


def test_error_hierarchy_and_bound_constants() -> None:
    assert issubclass(EconomicsError, ContextraError)
    assert issubclass(ContextraError, ValueError)
    assert MAX_SOURCE_BYTES == 536_870_912
    assert MAX_EVALUATION_BYTES == 536_870_912
    assert MAX_PRICING_BYTES == 1_048_576
    assert MAX_PROFILE_BYTES == 67_108_864
    assert MAX_DATASET_MANIFEST_BYTES == 1_048_576
    assert MAX_DATASET_JSONL_BYTES == 536_870_912
    assert MAX_ECONOMICS_BYTES == 805_306_368
    assert MAX_REPORT_BYTES == 805_306_368
    assert MAX_LEDGER_ENTRIES == 1_000_000
    assert MAX_ECONOMIC_ID_CHARS == 4096
    assert MAX_JSON_DEPTH == 24


def test_read_bounded_bytes_exact_and_one_over_without_unbounded_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exact_file = tmp_path / "exact.json"
    # Multibyte UTF-8 + escaped JSON text + trailing LF
    payload = '{"label":"€\\u00e9"}\n'.encode()
    exact_file.write_bytes(payload)
    limit = len(payload)

    read_sizes: list[int | None] = []
    real_open = builtins.open

    class SpyBinaryReader:
        def __init__(self, inner: IO[bytes]) -> None:
            self._inner = inner

        def read(self, size: int = -1) -> bytes:
            read_sizes.append(size)
            return self._inner.read(size)

        def __enter__(self) -> "SpyBinaryReader":
            self._inner.__enter__()
            return self

        def __exit__(self, *args: Any) -> None:
            self._inner.__exit__(*args)

    def spied_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        handle = real_open(file, mode, *args, **kwargs)
        if Path(file) == exact_file and "b" in mode:
            return SpyBinaryReader(handle)
        return handle

    monkeypatch.setattr(builtins, "open", spied_open)
    assert _read_bounded_bytes(exact_file, "pricing", limit, EconomicsError) == payload
    assert read_sizes == [limit + 1]

    over_file = tmp_path / "over.json"
    # Invalid UTF-8 bytes after limit prove rejection happens before decode.
    over_file.write_bytes(b"a" * limit + b"\xff")
    with pytest.raises(EconomicsError, match="^pricing: input exceeds byte limit$"):
        _read_bounded_bytes(over_file, "pricing", limit, EconomicsError)


def test_read_bounded_bytes_missing_and_programming_defects(tmp_path: Path) -> None:
    secret_path = tmp_path / "secret_dir_token_name" / "file.json"
    with pytest.raises(EconomicsError, match="^source: cannot read input$") as exc_info:
        _read_bounded_bytes(secret_path, "source", 100, EconomicsError)
    assert "secret_dir_token_name" not in str(exc_info.value)

    subdir = tmp_path / "a_dir"
    subdir.mkdir()
    with pytest.raises(EconomicsError, match="^source: cannot read input$"):
        _read_bounded_bytes(subdir, "source", 100, EconomicsError)

    with pytest.raises(ValueError):
        _read_bounded_bytes(exact_path := (tmp_path / "ok.txt"), "source", -1, EconomicsError)
    assert not exact_path.exists()
    with pytest.raises(TypeError):
        _read_bounded_bytes(123, "source", 10, EconomicsError)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "raw",
    [
        b"\xff\xfe",
        b'{"bad":"\\ud800"}',
        b'{"\\ud800":"bad"}',
        b'{"nested":{"dup":1,"dup":2}}',
        b'{"x":NaN}',
        b'{"x":Infinity}',
        b'{"x":-Infinity}',
        b'{"x":1e999}',
        b"{invalid_secret_marker",
    ],
)
def test_loads_bounded_economics_json_rejects_malformed_and_non_echoing(raw: bytes) -> None:
    with pytest.raises(EconomicsError, match="^pricing: invalid input$") as exc_info:
        _loads_bounded_economics_json(raw, "pricing")
    assert "secret" not in str(exc_info.value)


def test_loads_bounded_economics_json_depth_and_array_bounds() -> None:
    # Root container sits at depth 0; 24 nested wrappers reach depth 24.
    at_24 = ('{"a":' * 24 + "1" + "}" * 24).encode()
    at_25 = ('{"a":' * 25 + "1" + "}" * 25).encode()
    assert isinstance(_loads_bounded_economics_json(at_24, "source"), dict)
    with pytest.raises(EconomicsError, match="^source: invalid input$"):
        _loads_bounded_economics_json(at_25, "source")

    small_ok = b"[[[1]]]"  # depths: 0 -> 1 -> 2 -> 3
    assert _loads_bounded_economics_json(small_ok, "source", max_depth=3) == [[[1]]]
    with pytest.raises(EconomicsError, match="^source: invalid input$"):
        _loads_bounded_economics_json(small_ok, "source", max_depth=2)

    with pytest.raises(EconomicsError, match="^source: invalid input$"):
        _loads_bounded_economics_json(b"[1,2,3]", "source", max_array_len=2)
    assert _loads_bounded_economics_json(b"[1,2]", "source", max_array_len=2) == [1, 2]

    # Existing public jsonio.bounded_json remains unchanged.
    assert bounded_json('{"a":1}') == {"a": 1}
    assert jsonio.loads('{"a":1}') == {"a": 1}


def test_nonbool_int_economic_id_and_budget_helpers() -> None:
    assert _check_nonbool_int(0) == 0
    assert _check_nonbool_int(42) == 42
    for bad in (True, False, 1.0, "1", None):
        with pytest.raises(EconomicsError, match="^economics: invalid input$"):
            _check_nonbool_int(bad)

    id_4096 = "a" * 4096
    id_4096_utf8 = "é" * 4096  # 4096 code points even when > 4096 UTF-8 bytes
    assert _check_economic_id(id_4096, "source") == id_4096
    assert _check_economic_id(id_4096_utf8, "source") == id_4096_utf8
    for bad_id in ("a" * 4097, "é" * 4097, "", "   ", "secret\ud800"):
        with pytest.raises(EconomicsError, match="^source: invalid identifier$"):
            _check_economic_id(bad_id, "source")

    # Projected S * (3 + 5 * Q) bound check
    assert _check_projected_ledger_count(2, 10, max_entries=106) == 106
    with pytest.raises(EconomicsError, match="^source: workload exceeds entry limit$"):
        _check_projected_ledger_count(2, 10, max_entries=105)

    # Canonical output + LF budget & UTF-8 report byte budget checks
    small = {"k": "€é"}
    encoded = _check_canonical_budget(
        small, "artifact", max_bytes=len('{"k":"€é"}\n'.encode()), include_lf=True
    )
    assert encoded == '{"k":"€é"}\n'.encode()
    with pytest.raises(EconomicsError, match="^artifact: payload exceeds byte limit$"):
        _check_canonical_budget(
            small, "artifact", max_bytes=len('{"k":"€é"}\n'.encode()) - 1, include_lf=True
        )
    assert _check_utf8_bytes_budget("€", "output", max_bytes=3) == "€".encode()
    with pytest.raises(EconomicsError, match="^output: output exceeds byte limit$"):
        _check_utf8_bytes_budget("€", "output", max_bytes=2)
