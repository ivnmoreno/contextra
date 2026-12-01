"""Provider-independent knowledge delivery comparisons."""

__version__ = "0.1.0"

from .config import ConfigError, ExperimentConfig, load_config
from .dataset import Dataset, DatasetError, load_builtin_dataset, load_dataset
from .embeddings import EmbeddingError, EmbeddingProvider
from .jsonio import ContextraError, EvaluationError
from .providers import AuthorizationError
from .reference_profile import ReferenceProfile, load_reference_profile
from .replay import EvaluationArtifact, evaluate_result, load_evaluation, write_evaluation
from .report import render_evaluation_report, render_report
from .results import ExperimentResult, OutputError, ResultError, load_result, write_result
from .runner import run_experiment

__all__ = [
    "AuthorizationError",
    "ConfigError",
    "ContextraError",
    "Dataset",
    "DatasetError",
    "EmbeddingError",
    "EmbeddingProvider",
    "ExperimentConfig",
    "ExperimentResult",
    "OutputError",
    "ResultError",
    "EvaluationArtifact",
    "EvaluationError",
    "ReferenceProfile",
    "evaluate_result",
    "load_evaluation",
    "load_reference_profile",
    "render_evaluation_report",
    "write_evaluation",
    "__version__",
    "load_builtin_dataset",
    "load_config",
    "load_dataset",
    "load_result",
    "render_report",
    "run_experiment",
    "write_result",
]
