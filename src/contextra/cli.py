"""Thin argparse entry point; execution and persistence belong to the Python API."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .config import load_config
from .dataset import load_builtin_dataset, load_dataset
from .jsonio import ContextraError, as_string
from .providers import AuthorizationError
from .report import render_report
from .results import OutputError, load_result
from .runner import run_experiment


def main(argv: Sequence[str] | None = None) -> int:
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
    for command in (validate, run, report):
        command.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)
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
