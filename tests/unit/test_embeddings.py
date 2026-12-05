from typing import Any

import pytest

from contextra.embeddings import (
    EmbeddingError,
    EmbeddingRequest,
    EmbeddingResponse,
    GroupedEmbeddingRequest,
    GroupedEmbeddingResponse,
    ProviderCostObservation,
    ResolvedIdentity,
    capability_for,
    collect_canaries,
    validate_grouped_response,
    validate_response,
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


def test_capability_mapping_explicit_and_fail_closed() -> None:
    assert capability_for("offline", "hash-bow-v1").modes == frozenset({"independent"})
    assert capability_for("ollama", "any-local").modes == frozenset({"independent"})

    p_small = capability_for("perplexity", "pplx-embed-v2-context-0.6b")
    assert p_small.modes == frozenset({"independent", "contextual"})
    assert p_small.dimensions == (1024,)
    assert p_small.encoding_format == "base64_int8"
    assert p_small.role_required is True
    assert p_small.allow_nonempty_prefixes is False

    p_large = capability_for("perplexity", "pplx-embed-v2-context-9b")
    assert p_large.dimensions == (1024, 2048)
    assert p_large.default_dimensions == 2048

    or_p = capability_for("openrouter", "perplexity/pplx-embed-v2-context-0.6b")
    assert or_p.modes == frozenset({"independent", "contextual"})
    assert or_p.encoding_format == "float"
    assert or_p.allow_nonempty_prefixes is False

    # Generic OpenRouter model never guesses contextual from substrings
    or_gen = capability_for("openrouter", "vendor/custom-context-embed")
    assert or_gen.modes == frozenset({"independent"})
    assert or_gen.role_required is False
    assert or_gen.allow_nonempty_prefixes is True

    for kind, bad_model in [
        ("offline", "other"),
        ("perplexity", "perplexity/pplx-embed-v2-context-0.6b"),
        ("perplexity", "pplx-embed-v1"),
        ("openrouter", "pplx-embed-v2-context-0.6b"),
        ("openrouter", "perplexity/pplx-embed-v2-context-unknown"),
        ("unknown", "m"),
    ]:
        with pytest.raises(ValueError):
            capability_for(kind, bad_model)


def test_grouped_request_response_and_cost_validation() -> None:
    raw_groups: Any = [["doc1 a", "doc1 b"], ["doc2 a"]]
    req = GroupedEmbeddingRequest(
        model="pplx-embed-v2-context-0.6b",
        role="document",
        groups=raw_groups,
        grouped=True,
        timeout=5.0,
        dimensions=1024,
        encoding_format="base64_int8",
    )
    raw_groups[0].append("mutated")
    assert req.groups == (("doc1 a", "doc1 b"), ("doc2 a",))

    cost = ProviderCostObservation(total_cost=0.0000024, currency="USD", input_cost=0.0000024)
    assert cost.to_dict() == {
        "origin": "provider_reported",
        "non_invoice": True,
        "currency": "USD",
        "total_cost": 0.0000024,
        "input_cost": 0.0000024,
    }

    resp = GroupedEmbeddingResponse(
        (((1, 0), (0, 1)), ((1, 1),)),
        ResolvedIdentity("pplx-embed-v2-context-0.6b", upstream_provider="perplexity"),
        tokens=120,
        provider_cost=cost,
        request_id="req-123",
    )
    assert resp.dimension == 2
    assert resp.flat_vectors == ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0))
    validate_grouped_response(resp, (2, 1), expected_dimension=2)

    with pytest.raises(EmbeddingError, match="malformed_response"):
        validate_grouped_response(resp, (1, 2))
    with pytest.raises(EmbeddingError, match="malformed_response"):
        validate_grouped_response(resp, (2, 1), expected_dimension=4)
    with pytest.raises(EmbeddingError, match="malformed_response"):
        validate_grouped_response(resp, (2, 1), canaries=("req-123",))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"role": "other", "groups": (("a",),), "grouped": False},
        {"role": "query", "groups": (("a",),), "grouped": True},
        {"role": "query", "groups": (("a", "b"),), "grouped": False},
        {"role": "query", "groups": (("a",), ("b",)), "grouped": False},
        {"role": "document", "groups": (("a", "b"),), "grouped": False},
        {"role": "document", "groups": (), "grouped": True},
        {"role": "document", "groups": (("",),), "grouped": True},
        {"role": "document", "groups": "abc", "grouped": True},
        {"role": "document", "groups": (("a",),), "grouped": False, "dimensions": True},
    ],
)
def test_invalid_grouped_request(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        GroupedEmbeddingRequest(model="m", timeout=1.0, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"total_cost": -0.1, "currency": "USD"},
        {"total_cost": float("nan"), "currency": "USD"},
        {"total_cost": True, "currency": "USD"},
        {"total_cost": 1.0, "currency": "usd"},
        {"total_cost": 1.0, "currency": "US"},
        {"total_cost": 1.0, "currency": "USD", "input_cost": -1.0},
        {"total_cost": 1.0, "currency": "USD", "origin": "estimated"},
        {"total_cost": 10**400, "currency": "USD"},
        {"total_cost": 1.0, "currency": "USD", "input_cost": 10**400},
    ],
)
def test_invalid_provider_cost_observation(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        ProviderCostObservation(**kwargs)


def test_collect_canaries_and_validate_response_canaries() -> None:
    canaries = collect_canaries(
        (
            "PRIVATE_CORPUS_CANARY_001",
            "Notes mention SECRET-TAG-99 with OpenAI and Together prose.",
            "short",
            None,
        )
    )
    assert "PRIVATE_CORPUS_CANARY_001" in canaries
    assert "SECRET-TAG-99" in canaries
    # Short prose words should not false-trigger legitimate upstream provider slugs.
    for safe_slug in ("OpenAI", "Together"):
        ok_resp = EmbeddingResponse(
            ((1.0, 0.0),),
            ResolvedIdentity("model", upstream_provider=safe_slug),
        )
        assert validate_response(ok_resp, 1, canaries=canaries).vectors == ((1.0, 0.0),)

    bad_resp = EmbeddingResponse(
        ((1.0, 0.0),),
        ResolvedIdentity("model", upstream_provider="pre-SECRET-TAG-99-post"),
    )
    with pytest.raises(EmbeddingError, match="malformed_response"):
        validate_response(bad_resp, 1, canaries=canaries)
