import pytest

from contextra.providers import (
    GenerationRequest,
    GenerationResponse,
    ProviderError,
    ProviderIdentity,
    Usage,
)


def test_usage_and_request() -> None:
    request = GenerationRequest("extractive-v1", "system", "user", "question", 0.0, 32, None, 1.0)
    assert request.question_text == "question"
    assert GenerationResponse("answer", Usage(0, None)).usage == Usage(0, None)
    with pytest.raises(ValueError):
        Usage(-1, 2)
    with pytest.raises(ValueError):
        Usage(True, 2)


def test_identity_defensive_copy_and_errors() -> None:
    identity = ProviderIdentity("offline", "offline", "extractive-v1", "{}")
    copy = identity.to_dict()
    copy["model"] = "changed"
    assert identity.model == "extractive-v1"
    error = ProviderError("timeout", usage=Usage(3, None))
    assert error.usage == Usage(3, None)
    assert str(error) == "provider timeout"
    with pytest.raises(ValueError):
        ProviderError("unknown")


def test_offline_uses_question_only_and_output_limit() -> None:
    from contextra.config import ExperimentConfig
    from contextra.providers import OfflineProvider

    config = ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "reference-v1"},
            "provider": {
                "offline": {
                    "simulate_missing_usage": True,
                    "simulate_failure": [
                        {"when_question_contains": "TRIGGER", "category": "timeout"}
                    ],
                }
            },
        }
    )
    provider = OfflineProvider(config.provider_identity)
    request = GenerationRequest(
        "extractive-v1",
        "system",
        "Context:\n[DOCUMENT id=x]\nCat dog TRIGGER.\n[/DOCUMENT]\n\nQuestion: cat dog",
        "cat dog",
        0,
        32,
        None,
        1,
    )
    assert provider.generate(request).text == "Cat dog TRIGGER."
    assert provider.generate(request).usage is None
    from dataclasses import replace

    with pytest.raises(ProviderError, match="timeout"):
        provider.generate(replace(request, question_text="TRIGGER"))
    assert len(provider.generate(replace(request, max_output_tokens=1)).text.encode()) <= 4
