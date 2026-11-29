from typing import Any

import pytest

from contextra.embeddings import (
    EmbeddingError,
    EmbeddingRequest,
    EmbeddingResponse,
    ResolvedIdentity,
)


def test_request_and_response_defensive_copies() -> None:
    inputs: Any = ["alpha"]
    vectors: Any = [[1, 2]]
    request = EmbeddingRequest("model", inputs, 10)
    response = EmbeddingResponse(vectors, ResolvedIdentity("model"), 4)
    inputs.append("beta")
    vectors[0][0] = 0
    assert request.inputs == ("alpha",)
    assert response.vectors == ((1.0, 2.0),)
    assert response.tokens == 4


@pytest.mark.parametrize("values", [(), ("  ",), ("",), (False,), "alpha", None])
def test_invalid_request(values: Any) -> None:
    with pytest.raises(ValueError):
        EmbeddingRequest("model", values, 1)


@pytest.mark.parametrize(
    "vectors", [[], [[]], [[False]], [[0, -0.0]], [[1], [1, 2]], [[float("nan")]], [[float("inf")]]]
)
def test_invalid_vectors(vectors: Any) -> None:
    with pytest.raises(EmbeddingError, match="malformed_response"):
        EmbeddingResponse(vectors, ResolvedIdentity("model"))


@pytest.mark.parametrize(("usage", "attempted"), [(-1, True), (7, False), (True, True), (1, "yes")])
def test_error_attempt_metadata_is_validated(usage: Any, attempted: Any) -> None:
    with pytest.raises(ValueError):
        EmbeddingError("timeout", usage=usage, attempted=attempted)
