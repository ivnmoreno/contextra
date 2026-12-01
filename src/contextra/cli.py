"""Thin argparse entry point; execution and persistence belong to the Python API."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Never

from . import __version__
from .config import load_config
from .dataset import load_builtin_dataset, load_dataset
from .jsonio import ContextraError, EvaluationError, as_array, as_object, as_string
from .providers import AuthorizationError
from .reference_profile import load_reference_profile
from .replay import _Publication, _PublicationCancelled, _publish_evaluation, evaluate_result
from .report import render_report, terminal_label
from .results import OutputError, load_result
from .runner import run_experiment


class _EvaluationParser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        raise EvaluationError("evaluate: invalid arguments")


def _evaluation_parser() -> argparse.ArgumentParser:
    parser = _EvaluationParser(
        prog="contextra evaluate", description="Evaluate a saved run offline"
    )
    parser.add_argument("result", type=Path)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--evaluator", choices=["eval-v2"], required=True)
    parser.add_argument("--reference-profile", required=True, type=Path)
    dataset_source = parser.add_mutually_exclusive_group(required=True)
    dataset_source.add_argument("--builtin")
    dataset_source.add_argument("--dataset", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser


def _evaluate(argv: Sequence[str]) -> int:
    publication = _Publication()
    try:
        args = _evaluation_parser().parse_args(argv)
        try:
            dataset = (
                load_builtin_dataset(args.builtin)
                if args.builtin is not None
                else load_dataset(args.dataset)
            )
        except (ValueError, OSError, RecursionError, OverflowError):
            raise EvaluationError("dataset: invalid or unreadable input") from None
        profile = load_reference_profile(args.reference_profile, dataset=dataset)
        artifact = evaluate_result(
            args.result, dataset=dataset, profile=profile, evaluator=args.evaluator
        )
        _publish_evaluation(artifact, args.output_dir, publication)
        print(terminal_label(str(args.output_dir)))
        for view in map(as_object, as_array(artifact.to_dict()["summaries"])):
            if view["effective_route"] is None:
                population = as_object(view["population"])
                outcomes = as_object(population["outcome_counts"])
                successes = int(str(outcomes["strict_component_match"])) + int(
                    str(outcomes["justified_abstention"])
                )
                print(
                    f"{terminal_label(as_string(view['strategy_id']))}: "
                    f"{population['completed']}/{population['configured']} completed, "
                    f"{successes} evaluator-defined successes"
                )
    except _PublicationCancelled:
        print("contextra: cancelled; reserved directory may contain evaluation.md", file=sys.stderr)
        return 130
    except KeyboardInterrupt:
        return 0 if publication.committed_path is not None else 130
    except EvaluationError as error:
        print(f"contextra: error: {error}", file=sys.stderr)
        return 2
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    inputs = list(sys.argv[1:] if argv is None else argv)
    if inputs[:1] == ["evaluate"]:
        return _evaluate(inputs[1:])
    parser = argparse.ArgumentParser(prog="contextra", description="Measure. Compare. Understand.")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate-dataset", help="validate a local or shipped dataset")
    validate.add_argument("path", nargs="?", type=Path)
    validate.add_argument("--builtin")
    run = commands.add_parser("run", help="execute and persist a comparison")
    run.add_argument("config", type=Path)
    run.add_argument("--output-dir", required=True, type=Path)
    run.add_argument("--builtin", help="override the configured dataset by built-in name")
    report = commands.add_parser("report", help="inspect a saved result without execution")
    report.add_argument("result", type=Path)
    commands.add_parser("evaluate", help="evaluate an existing saved result offline")
    for command in (validate, run, report):
        command.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(inputs)
    try:
        if args.command == "validate-dataset":
            if (args.path is None) == (args.builtin is None):
                raise ContextraError("provide exactly one PATH or --builtin NAME")
            dataset = (
                load_builtin_dataset(args.builtin) if args.builtin else load_dataset(args.path)
            )
            manifest = dataset.manifest.to_dict()
            print(
                f"{manifest['dataset_id']} {manifest['version']} {dataset.fingerprint}; "
                f"documents={len(dataset.corpus)} questions={len(dataset.questions)} "
                f"answerable={sum(a.answerable for a in dataset.annotations)} "
                f"unanswerable={sum(not a.answerable for a in dataset.annotations)} "
                f"license={manifest['license']}"
            )
            return 0
        if args.command == "report":
            print(render_report(load_result(args.result)), end="")
            return 0
        config = load_config(args.config)
        if args.builtin is not None:
            config = config.with_builtin(args.builtin)
        result = run_experiment(config, output_dir=args.output_dir)
        print(args.output_dir / as_string(result.run["run_id"]) / "report.md")
        print(render_report(result), end="")
        return 130 if result.run["status"] == "interrupted" else 0
    except AuthorizationError as error:
        print(f"contextra: error: {error}", file=sys.stderr)
        return 3
    except ContextraError as error:
        print(f"contextra: error: {error}", file=sys.stderr)
        if isinstance(error, OutputError):
            for path in error.written_paths:
                print(f"reserved/partial artifact: {path}", file=sys.stderr)
        return 2
    except Exception:
        print("contextra: error: unexpected internal error", file=sys.stderr)
        return 1
