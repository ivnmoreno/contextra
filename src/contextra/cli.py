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
    Json,
    ReportingError,
    as_array,
    as_object,
    as_string,
    canonical,
)
from .pricing import PricingModel, load_pricing
from .providers import AuthorizationError
from .reference_profile import (
    ReferenceProfile,
    _load_bounded_reference_profile,
    load_reference_profile,
)
from .replay import (
    _Publication,
    _PublicationCancelled,
    _publish_evaluation,
    evaluate_result,
)
from .report import render_report, terminal_label
from .reporting import (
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
from .reporting import _PublicationCancelled as _ReportPublicationCancelled
from .reporting_model import BUNDLE_FILE_NAMES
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


class _ReportingParser(argparse.ArgumentParser):
    def __init__(self, prog: str, description: str, cmd_name: str) -> None:
        self._cmd_name = cmd_name
        super().__init__(prog=prog, description=description)

    def error(self, message: str) -> Never:
        raise ReportingError(f"{self._cmd_name}: invalid arguments")


def _add_join_args(parser: argparse.ArgumentParser) -> None:
    ds_group = parser.add_mutually_exclusive_group(required=False)
    ds_group.add_argument("--builtin", help="verified built-in dataset name")
    ds_group.add_argument("--dataset", type=Path, help="verified local dataset directory")
    parser.add_argument("--evaluator", choices=["eval-v1", "eval-v2"])
    parser.add_argument("--reference-profile", type=Path)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--pricing", type=Path)
    parser.add_argument("--economics", type=Path)


def _resolve_cli_join_kwargs(
    args: argparse.Namespace,
) -> dict[str, object]:
    ds_obj = None
    if args.builtin is not None or args.dataset is not None:
        try:
            ds_obj = (
                _read_bounded_builtin_dataset(args.builtin)
                if args.builtin is not None
                else _read_bounded_dataset(args.dataset)
            )
        except AuthorizationError:
            raise
        except (ContextraError, ValueError, OSError, RecursionError, OverflowError, UnicodeError):
            raise ReportingError("dataset: invalid or unreadable input") from None

    profile_obj: ReferenceProfile | None = None
    if args.reference_profile is not None:
        if ds_obj is None:
            raise ReportingError("join: --reference-profile requires --dataset or --builtin")
        try:
            profile_obj = _load_bounded_reference_profile(args.reference_profile, dataset=ds_obj)
        except AuthorizationError:
            raise
        except (ContextraError, ValueError, OSError, RecursionError, OverflowError, UnicodeError):
            raise ReportingError("profile: invalid or unreadable input") from None

    pricing_obj: PricingModel | None = None
    if args.pricing is not None:
        try:
            pricing_obj = load_pricing(args.pricing)
        except AuthorizationError:
            raise
        except (ContextraError, ValueError, OSError, RecursionError, OverflowError, UnicodeError):
            raise ReportingError("pricing: invalid or unreadable input") from None

    return {
        "dataset": ds_obj,
        "evaluator": args.evaluator,
        "profile": profile_obj,
        "evaluation": args.evaluation,
        "pricing": pricing_obj,
        "economics": args.economics,
    }


def _has_any_join_flag(args: argparse.Namespace) -> bool:
    return any(
        getattr(args, field) is not None
        for field in (
            "builtin",
            "dataset",
            "evaluator",
            "reference_profile",
            "evaluation",
            "pricing",
            "economics",
        )
    )


def _format_projection_summary(proj: ReportingProjection) -> str:
    doc = proj.to_dict()
    aliases = as_object(doc["aliases"])
    wl = as_object(doc["workload"])
    lines = [
        f"schema={terminal_label(proj.schema)} evidence_tier={terminal_label(proj.evidence_tier)}",
        f"content_sha256={proj.content_sha256}",
        (
            f"run={terminal_label(as_string(aliases['run']))} "
            f"dataset={terminal_label(as_string(aliases['dataset']))} "
            f"status={terminal_label(as_string(wl['run_status']))} "
            f"questions={wl['configured_question_count']}"
        ),
    ]
    for raw_s in as_array(doc["strategies"]):
        so = as_object(raw_s)
        pop = as_object(so["population"])
        econ = as_object(so["economics"])
        tot = as_object(econ["complete_total"])
        cps = as_object(econ["cps"])
        route_sfx = (
            f"[{terminal_label(as_string(so['effective_route']))}]" if so["effective_route"] else ""
        )
        tot_s = str(tot["value"]) if tot["state"] == "known" else str(tot["state"])
        cps_s = str(cps["value"]) if cps["state"] == "known" else str(cps["state"])
        lines.append(
            f"{terminal_label(as_string(so['strategy_id']))}{route_sfx}: "
            f"{pop['completed']}/{pop['configured']} completed, "
            f"{pop['successful']} successful, complete_total={tot_s}, cps={cps_s}"
        )
    return "\n".join(lines) + "\n"


def _format_comparison_summary(comp: ComparisonArtifact) -> str:
    doc = comp.to_dict()
    pop = as_object(doc["population_alignment"])
    diffs = (
        ",".join(
            terminal_label(as_string(d)) for d in as_array(doc["declared_treatment_differences"])
        )
        or "none"
    )
    sch_s = terminal_label(comp.schema)
    cls_s = terminal_label(comp.classification)
    lines = [
        f"schema={sch_s} classification={cls_s}",
        f"content_sha256={comp.content_sha256}",
        f"treatments={diffs} paired_questions={pop['paired_question_count']}",
    ]
    for raw_c in as_array(doc["metric_compatibility"]):
        co = as_object(raw_c)
        delta = as_object(co["delta"])
        d_s = str(delta["value"]) if delta["state"] == "known" else str(delta["state"])
        supps = (
            ",".join(terminal_label(as_string(s)) for s in as_array(co["suppression_reasons"]))
            or "none"
        )
        pair_s = f"{co['baseline_strategy']} vs {co['candidate_strategy']}"
        perm_s = str(co["delta_permitted"]).lower()
        lines.append(
            f"{co['family']}.{co['metric']} ({pair_s}): "
            f"class={co['classification']} delta={d_s} permitted={perm_s} suppressions={supps}"
        )
    return "\n".join(lines) + "\n"


def _render_cli_projection(proj: ReportingProjection, fmt: str) -> str:
    if fmt == "json":
        return canonical(proj.to_dict()) + "\n"
    if fmt == "md":
        return render_projection_markdown(proj)
    if fmt == "csv":
        return render_projection_csv(proj)
    if fmt == "html":
        return render_projection_html(proj)
    return _format_projection_summary(proj)


def _render_cli_comparison(comp: ComparisonArtifact, fmt: str) -> str:
    if fmt == "json":
        return canonical(comp.to_dict()) + "\n"
    if fmt == "md":
        return render_comparison_markdown(comp)
    if fmt == "csv":
        return render_comparison_csv(comp)
    if fmt == "html":
        return render_comparison_html(comp)
    return _format_comparison_summary(comp)


def _inspect_cmd(argv: Sequence[str]) -> int:
    parser = _ReportingParser(
        prog="contextra inspect",
        description="Inspect a saved result or projection safely offline",
        cmd_name="inspect",
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--from-projection", action="store_true")
    _add_join_args(parser)
    parser.add_argument(
        "--format", choices=["summary", "json", "md", "csv", "html"], default="summary"
    )
    try:
        args = parser.parse_args(argv)
        if args.from_projection:
            if _has_any_join_flag(args):
                raise ReportingError("inspect: --from-projection cannot combine with join flags")
            proj = load_projection(args.input)
        else:
            join = _resolve_cli_join_kwargs(args)
            proj = project_run(args.input, **join)  # type: ignore[arg-type]
        print(_render_cli_projection(proj, args.format), end="")
        return 0
    except AuthorizationError as error:
        print(f"contextra: error: {terminal_label(str(error))}", file=sys.stderr)
        return 3
    except ReportingError as error:
        print(f"contextra: error: {terminal_label(str(error))}", file=sys.stderr)
        return 2


def _compare_cmd(argv: Sequence[str]) -> int:
    parser = _ReportingParser(
        prog="contextra compare",
        description="Compare 2 or more runs with metric-level compatibility checks",
        cmd_name="compare",
    )
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--from-projections", action="store_true")
    _add_join_args(parser)
    parser.add_argument("--strategy-pair", action="append", default=[])
    parser.add_argument(
        "--format", choices=["summary", "json", "md", "csv", "html"], default="summary"
    )
    parser.add_argument("--output-dir", type=Path)
    try:
        args = parser.parse_args(argv)
        pairs: list[tuple[str, str]] | None = None
        if args.strategy_pair:
            pairs = []
            for raw_pair in args.strategy_pair:
                if ":" not in raw_pair:
                    raise ReportingError(
                        "compare: invalid --strategy-pair format (expected BASE:CAND)"
                    )
                left, right = raw_pair.split(":", 1)
                if not left or not right:
                    raise ReportingError("compare: empty strategy name in --strategy-pair")
                pairs.append((left, right))
        if args.from_projections:
            if _has_any_join_flag(args):
                raise ReportingError("compare: --from-projections cannot combine with join flags")
            loaded = [load_projection(p) for p in args.inputs]
            comp = compare_runs(loaded, strategy_pairs=pairs)
        else:
            join = _resolve_cli_join_kwargs(args)
            comp = compare_runs(args.inputs, **join, strategy_pairs=pairs)  # type: ignore[arg-type]
        if args.output_dir is not None:
            dest = write_export_bundle(comp, args.output_dir)
            print(
                f"{terminal_label(str(dest))}\n"
                f"schema={comp.schema} classification={comp.classification} "
                f"content_sha256={comp.content_sha256}"
            )
        else:
            print(_render_cli_comparison(comp, args.format), end="")
        return 0
    except _ReportPublicationCancelled:
        print("contextra: cancelled; incomplete bundle not committed", file=sys.stderr)
        return 130
    except KeyboardInterrupt:
        return 130
    except AuthorizationError as error:
        print(f"contextra: error: {terminal_label(str(error))}", file=sys.stderr)
        return 3
    except ReportingError as error:
        print(f"contextra: error: {terminal_label(str(error))}", file=sys.stderr)
        return 2


def _export_cmd(argv: Sequence[str]) -> int:
    parser = _ReportingParser(
        prog="contextra export",
        description="Export a verified or recorded portable 5-file bundle",
        cmd_name="export",
    )
    parser.add_argument("result", nargs="?", type=Path)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--from-projection", type=Path)
    parser.add_argument("--from-comparison", type=Path)
    _add_join_args(parser)
    parser.add_argument("--output-dir", required=True, type=Path)
    try:
        args = parser.parse_args(argv)
        sources = [x is not None for x in (args.result, args.from_projection, args.from_comparison)]
        if sum(sources) != 1:
            raise ReportingError(
                "export: provide exactly one RESULT path, --from-projection, or --from-comparison"
            )
        art: ReportingProjection | ComparisonArtifact
        if args.from_projection is not None:
            if _has_any_join_flag(args):
                raise ReportingError("export: --from-projection cannot combine with join flags")
            art = load_projection(args.from_projection)
            tier_or_cls = art.evidence_tier
        elif args.from_comparison is not None:
            if _has_any_join_flag(args):
                raise ReportingError("export: --from-comparison cannot combine with join flags")
            art = load_comparison(args.from_comparison)
            tier_or_cls = art.classification
        else:
            join = _resolve_cli_join_kwargs(args)
            art = project_run(args.result, **join)  # type: ignore[arg-type]
            tier_or_cls = art.evidence_tier
        dest = write_export_bundle(art, args.output_dir)
        print(
            f"{terminal_label(str(dest))}\n"
            f"schema={art.schema} evidence_tier={tier_or_cls} content_sha256={art.content_sha256}"
        )
        return 0
    except _ReportPublicationCancelled:
        print("contextra: cancelled; incomplete bundle not committed", file=sys.stderr)
        return 130
    except KeyboardInterrupt:
        return 130
    except AuthorizationError as error:
        print(f"contextra: error: {terminal_label(str(error))}", file=sys.stderr)
        return 3
    except ReportingError as error:
        print(f"contextra: error: {terminal_label(str(error))}", file=sys.stderr)
        return 2


def _verify_cmd(argv: Sequence[str]) -> int:
    parser = _ReportingParser(
        prog="contextra verify",
        description="Verify integrity and schema consistency of a portable bundle offline",
        cmd_name="verify",
    )
    parser.add_argument("bundle_dir", type=Path)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--format", choices=["summary", "json"], default="summary")
    try:
        args = parser.parse_args(argv)
        ver = verify_bundle(args.bundle_dir)
        if args.format == "json":
            print(canonical(cast_dict(ver.manifest_to_dict())))
        else:
            print(
                f"verified: {terminal_label(str(ver.bundle_dir))}\n"
                f"artifact_schema={ver.artifact_schema}\n"
                f"artifact_content_sha256={ver.artifact_content_sha256}\n"
                f"evidence_tier={ver.evidence_tier}\n"
                f"integrity_scope={ver.integrity_scope}\n"
                f"files={','.join(sorted(BUNDLE_FILE_NAMES))}"
            )
        return 0
    except AuthorizationError as error:
        print(f"contextra: error: {terminal_label(str(error))}", file=sys.stderr)
        return 3
    except ReportingError as error:
        print(f"contextra: error: {terminal_label(str(error))}", file=sys.stderr)
        return 2


def cast_dict(val: dict[str, Json]) -> dict[str, Json]:
    return val


def main(argv: Sequence[str] | None = None) -> int:
    inputs = list(sys.argv[1:] if argv is None else argv)
    if inputs[:1] == ["evaluate"]:
        return _evaluate(inputs[1:])
    if inputs[:1] == ["economics"]:
        return _economics(inputs[1:])
    if inputs[:1] == ["inspect"]:
        return _inspect_cmd(inputs[1:])
    if inputs[:1] == ["compare"]:
        return _compare_cmd(inputs[1:])
    if inputs[:1] == ["export"]:
        return _export_cmd(inputs[1:])
    if inputs[:1] == ["verify"]:
        return _verify_cmd(inputs[1:])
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
    commands.add_parser("inspect", help="project and inspect a run safely offline")
    commands.add_parser("compare", help="compare 2+ runs with compatibility checks")
    commands.add_parser("export", help="export a 5-file portable bundle offline")
    commands.add_parser("verify", help="verify portable bundle integrity offline")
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
