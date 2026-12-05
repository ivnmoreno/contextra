import hashlib

import pytest

from contextra.jsonio import as_number, canonical, fingerprint, loads


@pytest.mark.parametrize(
    "text",
    ['{"a":1,"a":2}', '{"a":{"x":1,"x":2}}', "NaN", "Infinity", "-Infinity", "1e999", "-1e999"],
)
def test_ambiguous_or_nonfinite_json_rejected(text: str) -> None:
    with pytest.raises(ValueError):
        loads(text)


def test_canonical_bytes_and_hash() -> None:
    value = {"z": [2, 1], "a": "é"}
    expected = '{"a":"é","z":[2,1]}'.encode()
    assert canonical(value).encode() == expected
    assert fingerprint(value) == hashlib.sha256(expected).hexdigest()
    assert fingerprint([1, 2]) != fingerprint([2, 1])


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_dump_forbids_nonfinite(value: float) -> None:
    with pytest.raises(ValueError):
        canonical({"nested": [value]})


def test_as_number_rejects_unrepresentable_huge_ints() -> None:
    for huge in (10**400, -(10**400)):
        with pytest.raises(ValueError, match="expected a finite number"):
            as_number(huge)
