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
from .jsonio import ContextraError, EconomicsError, EvaluationError, ReportingError
from .pricing import PricingModel, load_pricing
from .providers import AuthorizationError
from .reference_profile import ReferenceProfile, load_reference_profile
from .replay import EvaluationArtifact, evaluate_result, load_evaluation, write_evaluation
from .report import render_economics_report, render_evaluation_report, render_report
from .reporting import (
    BundleVerification,
    ComparisonArtifact,
    ReportingProjection,
    compare_runs,
    load_comparison,
    load_projection,
    project_run,
    render_comparison_csv,
    render_comparison_html,
    render_comparison_markdown,
    render_projection_csv,
    render_projection_html,
    render_projection_markdown,
    verify_bundle,
    write_export_bundle,
)
from .results import ExperimentResult, OutputError, ResultError, load_result, write_result
from .runner import run_experiment

__all__ = [
    "AuthorizationError",
    "BundleVerification",
    "ComparisonArtifact",
    "ConfigError",
    "ContextraError",
    "Dataset",
    "DatasetError",
    "EconomicsArtifact",
    "EconomicsError",
    "EmbeddingError",
    "EmbeddingProvider",
    "EvaluationArtifact",
    "EvaluationError",
    "ExperimentConfig",
    "ExperimentResult",
    "OutputError",
    "PricingModel",
    "ReferenceProfile",
    "ReportingError",
    "ReportingProjection",
    "ResultError",
    "__version__",
    "compare_runs",
    "derive_economics",
    "evaluate_result",
    "load_builtin_dataset",
    "load_comparison",
    "load_config",
    "load_dataset",
    "load_economics",
    "load_evaluation",
    "load_pricing",
    "load_projection",
    "load_reference_profile",
    "load_result",
    "project_run",
    "render_comparison_csv",
    "render_comparison_html",
    "render_comparison_markdown",
    "render_economics_report",
    "render_evaluation_report",
    "render_projection_csv",
    "render_projection_html",
    "render_projection_markdown",
    "render_report",
    "run_experiment",
    "verify_bundle",
    "write_economics",
    "write_evaluation",
    "write_export_bundle",
    "write_result",
]
