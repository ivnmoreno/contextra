from pathlib import Path

import pytest

from contextra import jsonio


@pytest.mark.parametrize(
    "data",
    [
        b'{"a":1,"a":2}',
        b"NaN",
        b"1e999",
        b"\xff",
        b'"\\ud800"',
        b"[" * 2000 + b"0" + b"]" * 2000,
        b"[" * 40 + b"0" + b"]" * 40,
    ],
)
def test_controlled_invalid_input(tmp_path: Path, data: bytes) -> None:
    source = tmp_path / "private-path"
    source.write_bytes(data)
    with pytest.raises(ValueError, match="^profile: invalid input$"):
        jsonio.evaluation_json(source, "profile")


def test_read_failure(tmp_path: Path) -> None:
    for source in (tmp_path, tmp_path / "private-missing"):
        with pytest.raises(ValueError, match="^profile: cannot read input$"):
            jsonio.evaluation_json(source, "profile")


def test_unexpected_error_is_visible(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(_: str) -> None:
        raise AssertionError("unexpected defect")

    source = tmp_path / "profile"
    source.write_text("{}")
    monkeypatch.setattr(jsonio, "loads", unexpected)
    with pytest.raises(AssertionError, match="unexpected defect"):
        jsonio.evaluation_json(source, "profile")
