import hashlib

from contextra.embeddings import EmbeddingIdentity, EmbeddingRequest, OfflineEmbeddingProvider


def test_fixture_buckets_and_empty_token_fallback() -> None:
    provider = OfflineEmbeddingProvider(
        EmbeddingIdentity("offline", "offline", "hash-bow-v1", "{}")
    )
    inputs = ("alpha alpha", "beta", "the")
    response = provider.embed(EmbeddingRequest("hash-bow-v1", inputs, 5))
    assert response == provider.embed(EmbeddingRequest("hash-bow-v1", inputs, 5))
    assert response.dimension == 64 and response.tokens is None
    for (token, count), vector in zip(
        (("alpha", 2), ("beta", 1), ("the", 1)), response.vectors, strict=True
    ):
        bucket = int.from_bytes(hashlib.sha256(token.encode()).digest()[:8], "big") % 64
        assert vector[bucket] == count
        assert sum(vector) == count


def test_fixture_is_independent_of_python_hash_seed() -> None:
    import os
    import subprocess
    import sys

    program = """
from contextra.embeddings import EmbeddingIdentity, EmbeddingRequest, OfflineEmbeddingProvider
provider = OfflineEmbeddingProvider(EmbeddingIdentity("offline", "offline", "hash-bow-v1", "{}"))
print(provider.embed(EmbeddingRequest("hash-bow-v1", ("alpha beta beta",), 5)).vectors)
"""
    first, second = [
        subprocess.check_output(
            [sys.executable, "-c", program], env=os.environ | {"PYTHONHASHSEED": seed}
        )
        for seed in ("10", "42")
    ]
    assert first == second
