"""Thin argparse entry point; execution and persistence belong to the Python API."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Never

from . import __version__
from .config import load_config
from .dataset import (
    _read_bounded_builtin_dataset,
    _read_bounded_dataset,
    load_builtin_dataset,
    load_dataset,
)
from .economics import (
    _Publication as _EconPublication,
)
from .economics import (
    _PublicationCancelled as _EconPublicationCancelled,
)
from .economics import (
    _publish_economics,
    derive_economics,
)
from .jsonio import (
    ContextraError,
    EconomicsError,
    EvaluationError,
    as_array,
    as_object,
    as_string,
)
from .pricing import load_pricing
from .providers import AuthorizationError
from .reference_profile import _load_bounded_reference_profile, load_reference_profile
from .replay import (
    _Publication,
    _PublicationCancelled,
    _publish_evaluation,
    evaluate_result,
)
from .report import render_report, terminal_label
from .results import OutputError, load_result
from .runner import run_experiment


class _EvaluationParser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        raise EvaluationError("evaluate: invalid arguments")


class _EconomicsParser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        raise EconomicsError("economics: invalid arguments")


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


def _economics_parser() -> argparse.ArgumentParser:
    parser = _EconomicsParser(
        prog="contextra economics", description="Derive workload economics from a saved run"
    )
    parser.add_argument("result", type=Path)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--pricing", required=True, type=Path)
    dataset_source = parser.add_mutually_exclusive_group(required=True)
    dataset_source.add_argument("--builtin")
    dataset_source.add_argument("--dataset", type=Path)
    parser.add_argument("--evaluator", choices=["eval-v1", "eval-v2"], required=True)
    parser.add_argument("--reference-profile", type=Path)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser


def _economics(argv: Sequence[str]) -> int:
    publication = _EconPublication()
    try:
        args = _economics_parser().parse_args(argv)
        if args.evaluator == "eval-v1" and (
            args.reference_profile is not None or args.evaluation is not None
        ):
            raise EconomicsError("evaluation: profile and evaluation must be omitted for eval-v1")
        if args.evaluator == "eval-v2" and (
            args.reference_profile is None or args.evaluation is None
        ):
            raise EconomicsError(
                "evaluation: eval-v2 requires both --reference-profile and --evaluation"
            )

        try:
            dataset = (
                _read_bounded_builtin_dataset(args.builtin)
                if args.builtin is not None
                else _read_bounded_dataset(args.dataset)
            )
        except EconomicsError:
            raise
        except (ContextraError, ValueError, OSError, RecursionError, OverflowError):
            raise EconomicsError("dataset: invalid or unreadable input") from None

        pricing = load_pricing(args.pricing)
        profile = None
        eval_arg: Path | None = None
        if args.evaluator == "eval-v2":
            try:
                profile = _load_bounded_reference_profile(args.reference_profile, dataset=dataset)
            except EconomicsError:
                raise
            except (ContextraError, ValueError, OSError, RecursionError, OverflowError):
                raise EconomicsError("profile: invalid or unreadable input") from None
            eval_arg = args.evaluation

        artifact = derive_economics(
            args.result,
            dataset=dataset,
            pricing=pricing,
            evaluator=args.evaluator,
            profile=profile,
            evaluation=eval_arg,
        )
        _publish_economics(artifact, args.output_dir, publication)
        try:
            print(terminal_label(str(args.output_dir)))
            for view in map(as_object, as_array(artifact.to_dict()["summaries"])):
                if view["effective_route"] is None:
                    pop = as_object(view["population"])
                    cost_obj = as_object(view["cost"])
                    cps_obj = as_object(view["cps"])
                    total_lbl = (
                        cost_obj["complete_total"]
                        if cost_obj["complete_total"] is not None
                        else cost_obj["state"]
                    )
                    cps_lbl = cps_obj["value"] if cps_obj["value"] is not None else cps_obj["state"]
                    print(
                        f"{terminal_label(as_string(view['strategy_id']))}: "
                        f"{pop['completed']}/{pop['configured']} completed, "
                        f"{pop['successful_count']} successes, "
                        f"complete_total={total_lbl} "
                        f"{terminal_label(as_string(cost_obj['currency']))}, "
                        f"cps={cps_lbl}"
                    )
        except (OSError, NotImplementedError, KeyboardInterrupt):
            if publication.committed_path is not None:
                return 0
            raise
    except _EconPublicationCancelled:
        print("contextra: cancelled; reserved directory may contain economics.md", file=sys.stderr)
        return 130
    except KeyboardInterrupt:
        return 0 if publication.committed_path is not None else 130
    except EconomicsError as error:
        print(f"contextra: error: {error}", file=sys.stderr)
        return 2
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    inputs = list(sys.argv[1:] if argv is None else argv)
    if inputs[:1] == ["evaluate"]:
        return _evaluate(inputs[1:])
    if inputs[:1] == ["economics"]:
        return _economics(inputs[1:])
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
    commands.add_parser("economics", help="derive workload economics from a saved run")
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
