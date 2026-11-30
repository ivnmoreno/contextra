from collections.abc import Callable

from contextra.config import ExperimentConfig
from contextra.embeddings import EmbeddingRequest, EmbeddingResponse, OfflineEmbeddingProvider
from contextra.jsonio import Json, as_array, as_object
from contextra.providers import GenerationRequest, GenerationResponse, OfflineProvider
from contextra.results import ExperimentResult


def config(extra: dict[str, Json] | None = None) -> ExperimentConfig:
    raw: dict[str, Json] = {
        "dataset": {"builtin": "reference-v1"},
        "provider": {"authorize_injected_provider": True},
    }
    if extra:
        raw.update(extra)
    return ExperimentConfig.from_dict(raw)


class RecordingProvider:
    def __init__(
        self,
        settings: ExperimentConfig,
        behavior: Callable[[GenerationRequest], GenerationResponse] | None = None,
    ) -> None:
        self.identity = settings.provider_identity
        self.calls: list[GenerationRequest] = []
        self.behavior = behavior or OfflineProvider(self.identity).generate

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.calls.append(request)
        return self.behavior(request)


def rows(result: ExperimentResult) -> list[dict[str, Json]]:
    return [as_object(o) for o in as_array(result.to_dict()["observations"])]


def dense_config(extra: dict[str, Json] | None = None) -> ExperimentConfig:
    settings: dict[str, Json] = {
        "strategies": {"enabled": ["full_context", "lexical_rag", "dense_rag"]},
        "embedding": {"kind": "offline", "authorize_injected_provider": True, "batch_size": 2},
    }
    return config(settings | (extra or {}))


class RecordingEmbedding:
    def __init__(
        self,
        settings: ExperimentConfig,
        behavior: Callable[[EmbeddingRequest], EmbeddingResponse] | None = None,
    ) -> None:
        self.identity = settings.embedding_identity
        self.calls: list[EmbeddingRequest] = []
        self.behavior = behavior or OfflineEmbeddingProvider(self.identity).embed

    def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
        self.calls.append(request)
        return self.behavior(request)


def hybrid_config(extra: dict[str, Json] | None = None) -> ExperimentConfig:
    defaults: dict[str, Json] = {
        "strategies": {"enabled": ["hybrid"]},
        "budget": {"context_window_tokens": 2048},
        "hybrid": {"full_context_max_tokens": 1630},
    }
    return config(defaults | (extra or {}))
