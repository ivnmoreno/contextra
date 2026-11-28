from hypothesis import given, settings
from hypothesis import strategies as st

from contextra.dataset import normalize


@settings(max_examples=80)
@given(st.text(max_size=80))
def test_normalization_is_idempotent(value: str) -> None:
    assert normalize(normalize(value)) == normalize(value)
