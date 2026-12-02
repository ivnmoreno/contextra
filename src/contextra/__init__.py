"""Provider-independent knowledge delivery comparisons."""

__version__ = "0.1.0"

from .config import ConfigError, ExperimentConfig, load_config
from .dataset import Dataset, DatasetError, load_builtin_dataset, load_dataset
from .economics import (
    EconomicsArtifact,
    derive_economics,
    load_economics,
    write_economics,
)
from .embeddings import EmbeddingError, EmbeddingProvider
from .jsonio import ContextraError, EconomicsError, EvaluationError
from .pricing import PricingModel, load_pricing
from .providers import AuthorizationError
from .reference_profile import ReferenceProfile, load_reference_profile
from .replay import EvaluationArtifact, evaluate_result, load_evaluation, write_evaluation
from .report import render_economics_report, render_evaluation_report, render_report
from .results import ExperimentResult, OutputError, ResultError, load_result, write_result
from .runner import run_experiment

__all__ = [
    "AuthorizationError",
    "ConfigError",
    "ContextraError",
    "Dataset",
    "DatasetError",
    "EconomicsArtifact",
    "EconomicsError",
    "EmbeddingError",
    "EmbeddingProvider",
    "ExperimentConfig",
    "ExperimentResult",
    "OutputError",
    "PricingModel",
    "ResultError",
    "EvaluationArtifact",
    "EvaluationError",
    "ReferenceProfile",
    "derive_economics",
    "evaluate_result",
    "load_economics",
    "load_evaluation",
    "load_pricing",
    "load_reference_profile",
    "render_economics_report",
    "render_evaluation_report",
    "write_economics",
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
