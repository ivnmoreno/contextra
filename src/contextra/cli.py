"""Thin argparse entry point; execution and persistence belong to the Python API."""

import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Never

from . import __version__
from .catalogue_report import (
    derive_catalogue_report,
    load_builtin_catalogue_profile,
    load_catalogue_profile,
    load_catalogue_report,
    render_catalogue_report_markdown,
    verify_catalogue_report,
    write_catalogue_report,
)
from .catalogue_workload import CATALOGUE_DATASETS, MAX_CATALOGUE_PROFILE_BYTES
from .code_report import (
    derive_code_report,
    load_builtin_code_profile,
    load_code_profile,
    verify_code_report,
    write_code_report,
)
from .code_workload import CODE_DATASETS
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
from .generators import generate_scenario_dataset, write_generated_dataset
from .jsonio import (
    MAX_JSON_DEPTH,
    MAX_PROFILE_BYTES,
    ContextraError,
    EconomicsError,
    EvaluationError,
    Json,
    OperationsError,
    ReportingError,
    ScenarioError,
    StatisticsError,
    TrustError,
    _loads_bounded_strict_json,
    as_array,
    as_object,
    as_string,
    canonical,
)
from .language_report import (
    _read_language_file,
    derive_language_report,
    verify_language_report,
    write_language_report,
)
from .pricing import PricingModel, load_pricing
from .providers import AuthorizationError
from .reference_profile import (
    ReferenceProfile,
    _bounded_reference_profile_bytes,
    _load_bounded_reference_profile,
    load_builtin_reference_profile,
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
from .retrieval_study import (
    RetrievalStudySummary,
    derive_retrieval_study,
    render_retrieval_study_markdown,
    verify_retrieval_study,
    write_retrieval_study,
)
from .runner import run_experiment
from .scenarios import (
    ScenarioDefinition,
    get_scenario,
    instantiate_scenario,
    list_scenarios,
)
from .suites import get_suite, list_suites, run_suite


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
    if "generation_cache" in doc:
        cache = as_object(doc["generation_cache"])
        for sid, raw in as_object(cache["summaries"]).items():
            summary = as_object(raw)
            hit = as_object(summary["hit_rate"])
            lines.append(
                f"{terminal_label(sid)} cache ({terminal_label(as_string(cache['source']))}): "
                f"read_hits={hit['hits']}/{hit['known']} unknown={hit['unknown']}"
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
    for raw in as_array(doc.get("cache_pairs", [])):
        cache_pair = as_object(raw)
        lines.append(
            f"cache_control={terminal_label(as_string(cache_pair['control_cache_status']))} "
            f"cache_qualification={terminal_label(as_string(cache_pair['qualification']))}"
        )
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


class _ScenarioParser(argparse.ArgumentParser):
    def __init__(
        self,
        prog: str = "",
        description: str | None = None,
        cmd_name: str | None = None,
        **kwargs: Any,
    ) -> None:
        self._cmd_name = cmd_name or (prog.split()[1] if len(prog.split()) > 1 else "scenarios")
        super().__init__(prog=prog, description=description, **kwargs)

    def error(self, message: str) -> Never:
        raise ScenarioError(f"{self._cmd_name}: invalid arguments")


def _parse_dimension_args(items: Sequence[str], definition: ScenarioDefinition) -> dict[str, Json]:
    by_name = {d.name: d for d in definition.dimensions}
    parsed: dict[str, Json] = {}
    for item in items:
        if "=" not in item:
            raise ScenarioError(f"scenario: dimension {item!r} must use KEY=VALUE format")
        key, raw_val = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ScenarioError("scenario: empty dimension key")
        if key in parsed:
            raise ScenarioError(f"scenario: duplicate dimension {key!r}")
        spec = by_name.get(key)
        if spec is None:
            parsed[key] = raw_val
            continue
        if spec.value_type == "int":
            if raw_val.strip().lower() in {"true", "false"} or "." in raw_val:
                raise ScenarioError(f"scenario: dimension {key!r} must be integer")
            try:
                parsed[key] = int(raw_val)
            except ValueError:
                raise ScenarioError(f"scenario: dimension {key!r} must be integer") from None
        elif spec.value_type == "float":
            try:
                f_val = float(raw_val)
            except ValueError:
                raise ScenarioError(f"scenario: dimension {key!r} must be number") from None
            if not math.isfinite(f_val):
                raise ScenarioError(f"scenario: dimension {key!r} must be finite")
            parsed[key] = f_val
        elif spec.value_type == "bool":
            low = raw_val.strip().lower()
            if low == "true":
                parsed[key] = True
            elif low == "false":
                parsed[key] = False
            else:
                raise ScenarioError(f"scenario: dimension {key!r} must be true or false")
        else:
            parsed[key] = raw_val
    return parsed


def _scenarios_cmd(argv: Sequence[str]) -> int:
    parser = _ScenarioParser(
        prog="contextra scenarios",
        description="Discover, inspect, validate, and generate benchmark scenarios offline",
        cmd_name="scenarios",
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="subcommand", required=True)

    list_p = sub.add_parser("list", help="list registered scenarios and support statuses")
    list_p.add_argument("--family")
    list_p.add_argument("--status", choices=["supported", "partial", "planned", "unsupported"])
    list_p.add_argument("--format", choices=["summary", "json"], default="summary")

    insp_p = sub.add_parser("inspect", help="inspect a scenario definition and optional workload")
    insp_p.add_argument("scenario_id")
    ds_grp = insp_p.add_mutually_exclusive_group(required=False)
    ds_grp.add_argument("--dataset", type=Path)
    ds_grp.add_argument("--builtin")
    insp_p.add_argument("--dimension", action="append", default=[])
    insp_p.add_argument("--format", choices=["summary", "json"], default="summary")

    gen_p = sub.add_parser("generate", help="generate a deterministic offline scenario workload")
    gen_p.add_argument("scenario_id")
    gen_p.add_argument("--output-dir", required=True, type=Path)
    gen_p.add_argument("--seed", type=int, default=0)
    gen_p.add_argument(
        "--split", choices=["dev", "tuning", "validation", "evaluation"], default="evaluation"
    )
    gen_p.add_argument("--dimension", action="append", default=[])
    gen_p.add_argument("--format", choices=["summary", "json"], default="summary")

    try:
        args = parser.parse_args(argv)
        if args.subcommand == "list":
            items = list_scenarios(family=args.family, status=args.status)
            if args.format == "json":
                print(canonical({"scenarios": [s.to_dict() for s in items]}))
            else:
                for sc in items:
                    refs = ",".join(sc.catalogue_refs)
                    print(
                        f"{terminal_label(sc.scenario_id)} "
                        f"[{terminal_label(sc.support_status)}] "
                        f"family={terminal_label(sc.primary_family)} "
                        f"refs={terminal_label(refs)} "
                        f"fp={sc.fingerprint[:12]}"
                    )
            return 0

        definition = get_scenario(args.scenario_id)
        dims = _parse_dimension_args(args.dimension, definition)
        if args.subcommand == "inspect":
            instance = None
            if args.dataset is not None or args.builtin is not None:
                dataset = (
                    load_builtin_dataset(args.builtin)
                    if args.builtin is not None
                    else load_dataset(args.dataset)
                )
                instance = instantiate_scenario(definition, dataset, dimensions=dims or None)
            elif dims:
                definition.resolve_dimensions(dims)
            if args.format == "json":
                payload: dict[str, Json] = {"definition": definition.to_dict()}
                if instance is not None:
                    payload["instance"] = instance.to_dict()
                print(canonical(payload))
            else:
                print(
                    f"scenario={terminal_label(definition.scenario_id)} "
                    f"version={terminal_label(definition.version)} "
                    f"status={terminal_label(definition.support_status)} "
                    f"definition_fingerprint={definition.fingerprint}"
                )
                if instance is not None:
                    mw = instance.measured_workload
                    print(
                        f"instance_fingerprint={instance.fingerprint} "
                        f"dataset={terminal_label(instance.dataset.dataset_id)} "
                        f"docs={mw.document_count} questions={mw.question_count} "
                        f"est_tokens={mw.estimated_corpus_tokens}"
                    )
            return 0

        workload = generate_scenario_dataset(
            args.scenario_id,
            seed=args.seed,
            split=args.split,
            dimensions=dims or None,
        )
        out_path = write_generated_dataset(workload, args.output_dir)
        if args.format == "json":
            print(
                canonical(
                    {
                        "output_dir": str(out_path),
                        "dataset_id": as_string(workload.dataset.manifest.to_dict()["dataset_id"]),
                        "dataset_fingerprint": workload.dataset.fingerprint,
                        "reference_profile_fingerprint": workload.reference_profile.fingerprint,
                        "instance_fingerprint": workload.scenario_instance.fingerprint,
                        "seed": workload.seed,
                        "split": workload.split,
                    }
                )
            )
        else:
            print(
                f"generated: {terminal_label(str(out_path))}\n"
                f"scenario={terminal_label(workload.scenario_instance.scenario_id)} "
                f"split={terminal_label(workload.split)} seed={workload.seed}\n"
                f"dataset_fingerprint={workload.dataset.fingerprint}\n"
                f"profile_fingerprint={workload.reference_profile.fingerprint}\n"
                f"instance_fingerprint={workload.scenario_instance.fingerprint}"
            )
        return 0
    except AuthorizationError as error:
        print(f"contextra: error: {terminal_label(str(error))}", file=sys.stderr)
        return 3
    except (ScenarioError, ContextraError) as error:
        print(f"contextra: error: {terminal_label(str(error))}", file=sys.stderr)
        return 2


def _suite_cmd(argv: Sequence[str]) -> int:
    parser = _ScenarioParser(
        prog="contextra suite",
        description="List and run reproducible offline benchmark suites",
        cmd_name="suite",
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="subcommand", required=True)

    list_p = sub.add_parser("list", help="list built-in offline benchmark suites")
    list_p.add_argument("--format", choices=["summary", "json"], default="summary")

    show_p = sub.add_parser("show", help="inspect a built-in benchmark suite definition")
    show_p.add_argument("suite_id")
    show_p.add_argument("--format", choices=["summary", "json"], default="summary")

    run_p = sub.add_parser("run", help="run an offline benchmark suite into a new directory")
    run_p.add_argument("suite_id")
    run_p.add_argument("--output-dir", required=True, type=Path)
    run_p.add_argument("--evaluate", action="store_true")
    run_p.add_argument("--format", choices=["summary", "json"], default="summary")

    sum_p = sub.add_parser(
        "summary", help="derive or source-verify an M9 retrieval study summary from a suite run"
    )
    sum_p.add_argument("suite_dir", type=Path)
    sum_p.add_argument("--verify", action="store_true")
    sum_p.add_argument("--study", type=Path)
    sum_p.add_argument("--output-dir", type=Path)
    sum_p.add_argument("--format", choices=["summary", "json"], default="summary")

    try:
        args = parser.parse_args(argv)
        if args.subcommand == "list":
            suites = list_suites()
            if args.format == "json":
                print(canonical({"suites": [s.to_dict() for s in suites]}))
            else:
                for suite in suites:
                    obs_total = sum(e.expected_observations() for e in suite.entries)
                    print(
                        f"{terminal_label(suite.suite_id)} tier={terminal_label(suite.tier)} "
                        f"entries={len(suite.entries)} expected_observations={obs_total}: "
                        f"{terminal_label(suite.description)}"
                    )
            return 0

        if args.subcommand == "show":
            suite = get_suite(args.suite_id)
            if args.format == "json":
                print(canonical(suite.to_dict()))
            else:
                obs_total = sum(e.expected_observations() for e in suite.entries)
                print(
                    f"suite={terminal_label(suite.suite_id)} tier={terminal_label(suite.tier)} "
                    f"version={terminal_label(suite.version)} entries={len(suite.entries)} "
                    f"expected_observations={obs_total}"
                )
                for entry in suite.entries:
                    print(
                        f"- {terminal_label(entry.entry_id)}: "
                        f"scenario={terminal_label(entry.scenario_id)} "
                        f"strategies={','.join(entry.strategies)} "
                        f"expected={entry.expected_observations()}"
                    )
            return 0

        if args.subcommand == "summary":
            if args.verify and args.output_dir is not None:
                raise ReportingError("suite summary: --verify cannot combine with --output-dir")
            study: RetrievalStudySummary
            if args.verify:
                study_path = (
                    args.study
                    if args.study is not None
                    else args.suite_dir / "retrieval_study.json"
                )
                study = verify_retrieval_study(study_path, args.suite_dir)
            else:
                study = derive_retrieval_study(args.suite_dir)
                if args.output_dir is not None:
                    write_retrieval_study(study, args.output_dir)
            if args.format == "json":
                print(canonical(study.to_dict()))
            elif args.verify:
                totals = as_object(study.to_dict()["totals"])
                print(
                    f"Retrieval study verified: runs={totals['scheduled_runs']} "
                    f"observations={totals['scheduled_observations']} "
                    f"content_sha256={study.content_sha256}"
                )
            else:
                print(render_retrieval_study_markdown(study), end="")
            return 0

        suite = get_suite(args.suite_id)
        res = run_suite(suite, args.output_dir, evaluate=bool(args.evaluate))
        if args.format == "json":
            print(canonical(res.to_dict()))
        else:
            print(
                f"suite={terminal_label(res.suite_id)} tier={terminal_label(res.tier)} "
                f"entries={len(res.entries)} evaluated={str(res.evaluated).lower()}\n"
                f"summary={terminal_label(str(res.summary_path))}\n"
                f"report={terminal_label(str(res.report_path))}"
            )
            for item in res.entries:
                print(
                    f"- {terminal_label(item.entry_id)}: "
                    f"completed={item.completed_observations}/{item.configured_observations} "
                    f"incompatible={item.incompatible_observations} "
                    f"eval={terminal_label(item.evaluation_status)}"
                )
        return 0
    except AuthorizationError as error:
        print(f"contextra: error: {terminal_label(str(error))}", file=sys.stderr)
        return 3
    except (ScenarioError, ContextraError) as error:
        print(f"contextra: error: {terminal_label(str(error))}", file=sys.stderr)
        return 2


class _LanguageParser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        raise ReportingError("language-report: invalid arguments; see --help")


def _language_report_cmd(argv: Sequence[str]) -> int:
    parser = _LanguageParser(
        prog="contextra language-report",
        description="Derive or verify multilingual analysis from original offline sources",
    )
    parser.add_argument("result", type=Path)
    parser.add_argument("--version", action="version", version=__version__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--builtin")
    source.add_argument("--dataset", type=Path)
    parser.add_argument("--reference-profile", type=Path)
    parser.add_argument("--projection", type=Path)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--output-dir", type=Path)
    operation.add_argument("--verify", type=Path)
    try:
        args = parser.parse_args(argv)
        if args.builtin is None:
            if args.reference_profile is None:
                raise ReportingError("language-report: --dataset requires --reference-profile")
            dataset = _read_bounded_dataset(args.dataset, allow_directory_symlinks=False)
        else:
            dataset = _read_bounded_builtin_dataset(args.builtin)
        if args.reference_profile is None:
            profile = load_builtin_reference_profile(args.builtin, dataset=dataset)
        else:
            raw = _read_language_file(args.reference_profile, MAX_PROFILE_BYTES, "profile")
            profile = _bounded_reference_profile_bytes(raw, dataset=dataset)
        if args.verify is not None:
            verify_language_report(
                args.verify,
                args.result,
                dataset=dataset,
                profile=profile,
                projection=args.projection,
            )
            print("Language report verified against original sources.")
        else:
            report = derive_language_report(
                args.result,
                dataset=dataset,
                profile=profile,
                projection=args.projection,
            )
            write_language_report(report, args.output_dir)
            print("Language report written.")
    except KeyboardInterrupt:
        return 130
    except (ContextraError, OSError, ValueError, RecursionError, OverflowError) as error:
        detail = str(error) if isinstance(error, ReportingError) else "invalid dataset or profile"
        print(f"contextra: error: {terminal_label(detail)}", file=sys.stderr)
        return 2
    return 0


class _CodeParser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        raise ReportingError("code-report: invalid arguments; see --help")


def _code_report_cmd(argv: Sequence[str]) -> int:
    parser = _CodeParser(
        prog="contextra code-report",
        description="Derive or verify REF-007 code-workload analysis from original offline sources",
    )
    parser.add_argument("result", type=Path)
    parser.add_argument("--version", action="version", version=__version__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--builtin")
    source.add_argument("--dataset", type=Path)
    parser.add_argument("--reference-profile", type=Path)
    parser.add_argument("--code-profile", type=Path)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--output-dir", type=Path)
    operation.add_argument("--verify", type=Path)
    try:
        args = parser.parse_args(argv)
        if args.builtin is not None:
            if args.reference_profile is not None or args.code_profile is not None:
                raise ReportingError(
                    "code-report: --builtin forbids --reference-profile and --code-profile"
                )
            if args.builtin not in CODE_DATASETS:
                raise ReportingError(f"code-report: unknown builtin code dataset {args.builtin!r}")
            dataset = _read_bounded_builtin_dataset(args.builtin)
            reference_profile = load_builtin_reference_profile(args.builtin, dataset=dataset)
            code_profile = load_builtin_code_profile(
                args.builtin, dataset=dataset, reference_profile=reference_profile
            )
        else:
            if args.reference_profile is None or args.code_profile is None:
                raise ReportingError(
                    "code-report: --dataset requires both --reference-profile and --code-profile"
                )
            dataset = _read_bounded_dataset(args.dataset, allow_directory_symlinks=False)
            raw_ref = _read_language_file(args.reference_profile, MAX_PROFILE_BYTES, "profile")
            reference_profile = _bounded_reference_profile_bytes(raw_ref, dataset=dataset)
            code_profile = load_code_profile(
                args.code_profile, dataset=dataset, reference_profile=reference_profile
            )
        if args.verify is not None:
            verify_code_report(
                args.verify,
                args.result,
                dataset=dataset,
                reference_profile=reference_profile,
                code_profile=code_profile,
            )
            print("Code report verified against original sources.")
        else:
            report = derive_code_report(
                args.result,
                dataset=dataset,
                reference_profile=reference_profile,
                code_profile=code_profile,
            )
            write_code_report(report, args.output_dir)
            print("Code report written.")
    except KeyboardInterrupt:
        return 130
    except (ContextraError, OSError, ValueError, RecursionError, OverflowError) as error:
        detail = str(error) if isinstance(error, ReportingError) else "invalid dataset or profile"
        print(f"contextra: error: {terminal_label(detail)}", file=sys.stderr)
        return 2
    return 0


class _CatalogueParser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        raise ReportingError("catalogue: invalid arguments; see --help")


def _catalogue_cmd(argv: Sequence[str]) -> int:
    parser = _CatalogueParser(
        prog="contextra catalogue",
        description="Derive, inspect, or source-verify REF-006/010/012 catalogue reports offline",
    )
    parser.add_argument("result", nargs="?", type=Path)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--builtin")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--reference-profile", type=Path)
    parser.add_argument("--catalogue-profile", type=Path)
    parser.add_argument("--layout", type=Path)
    parser.add_argument("--pricing", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--inspect", type=Path)
    parser.add_argument("--format", choices=("summary", "json"), default="summary")
    try:
        args = parser.parse_args(argv)
        if args.inspect is not None:
            if any(
                x is not None
                for x in (
                    args.result,
                    args.builtin,
                    args.dataset,
                    args.reference_profile,
                    args.catalogue_profile,
                    args.layout,
                    args.pricing,
                    args.output_dir,
                    args.verify,
                )
            ):
                raise ReportingError(
                    "catalogue: --inspect cannot combine with result, source, or write flags"
                )
            inspected = load_catalogue_report(args.inspect)
            if args.format == "json":
                print(canonical(inspected.to_dict()))
            else:
                print(
                    f"verification_tier={inspected.verification_tier} "
                    f"content_sha256={inspected.content_sha256}"
                )
                print(render_catalogue_report_markdown(inspected), end="")
            return 0

        if args.result is None:
            raise ReportingError("catalogue: RESULT path is required unless --inspect is used")
        if (args.builtin is None) == (args.dataset is None):
            raise ReportingError("catalogue: provide exactly one of --builtin or --dataset")
        if (args.output_dir is None) == (args.verify is None):
            raise ReportingError("catalogue: provide exactly one of --output-dir or --verify")

        if args.builtin is not None:
            if (
                args.reference_profile is not None
                or args.catalogue_profile is not None
                or args.layout is not None
            ):
                raise ReportingError(
                    "catalogue: --builtin forbids --reference-profile, "
                    "--catalogue-profile, and --layout"
                )
            if args.builtin not in CATALOGUE_DATASETS:
                raise ReportingError(
                    f"catalogue: unknown builtin catalogue dataset {args.builtin!r}"
                )
            dataset = _read_bounded_builtin_dataset(args.builtin)
            reference_profile = load_builtin_reference_profile(args.builtin, dataset=dataset)
            catalogue_profile = load_builtin_catalogue_profile(
                args.builtin, dataset=dataset, reference_profile=reference_profile
            )
            layout_obj = None
        else:
            if args.reference_profile is None or args.catalogue_profile is None:
                raise ReportingError(
                    "catalogue: --dataset requires --reference-profile and --catalogue-profile"
                )
            dataset = _read_bounded_dataset(args.dataset, allow_directory_symlinks=False)
            raw_ref = _read_language_file(args.reference_profile, MAX_PROFILE_BYTES, "profile")
            reference_profile = _bounded_reference_profile_bytes(raw_ref, dataset=dataset)
            layout_obj = None
            if args.layout is not None:
                raw_layout = _read_language_file(
                    args.layout, MAX_CATALOGUE_PROFILE_BYTES, "catalogue layout"
                )
                layout_obj = as_object(
                    _loads_bounded_strict_json(
                        raw_layout,
                        "catalogue layout",
                        max_bytes=MAX_CATALOGUE_PROFILE_BYTES,
                        max_depth=MAX_JSON_DEPTH,
                        error_cls=EvaluationError,
                    )
                )
            catalogue_profile = load_catalogue_profile(
                args.catalogue_profile,
                dataset=dataset,
                reference_profile=reference_profile,
                layout=layout_obj,
            )

        pricing = load_pricing(args.pricing) if args.pricing is not None else None
        if args.verify is not None:
            verified = verify_catalogue_report(
                args.verify,
                args.result,
                dataset=dataset,
                reference_profile=reference_profile,
                catalogue_profile=catalogue_profile,
                layout=layout_obj,
                pricing=pricing,
            )
            if args.format == "json":
                print(canonical(verified.to_dict()))
            else:
                print(
                    f"Catalogue report verified against original sources "
                    f"(content_sha256={verified.content_sha256})."
                )
        else:
            derived = derive_catalogue_report(
                args.result,
                dataset=dataset,
                reference_profile=reference_profile,
                catalogue_profile=catalogue_profile,
                layout=layout_obj,
                pricing=pricing,
            )
            written = write_catalogue_report(derived, args.output_dir)
            if args.format == "json":
                print(canonical(derived.to_dict()))
            else:
                print(
                    f"Catalogue report written to {terminal_label(str(written))} "
                    f"(content_sha256={derived.content_sha256})."
                )
    except KeyboardInterrupt:
        return 130
    except (
        ContextraError,
        OSError,
        UnicodeDecodeError,
        ValueError,
        RecursionError,
        OverflowError,
    ) as error:
        detail = (
            str(error)
            if isinstance(error, (ReportingError, EvaluationError))
            else "invalid dataset, profile, or result"
        )
        print(f"contextra: error: {terminal_label(detail)}", file=sys.stderr)
        return 2
    return 0


class _AnalyzeParser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        raise StatisticsError("analyze: invalid arguments; see --help")


class _OperateParser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        raise OperationsError("operate: invalid arguments; see --help")


class _TrustParser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        raise TrustError("trust: invalid arguments; see --help")


def _trust_cmd(argv: Sequence[str]) -> int:
    from .trust import (
        format_trust_cli_summary,
        load_trust_plan,
        load_trust_study,
        run_trust_study,
        verify_trust_study,
    )

    parser = _TrustParser(
        prog="contextra trust",
        description="Execute, inspect, or source-verify offline K01-K08 trust studies",
    )
    parser.add_argument("plan", nargs="?", type=Path)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--inspect", type=Path)
    parser.add_argument("--format", choices=("summary", "json"), default="summary")
    try:
        args = parser.parse_args(argv)
        if args.inspect is not None:
            if (
                args.plan is not None
                or args.source_root is not None
                or args.output_dir is not None
                or args.verify is not None
            ):
                raise TrustError(
                    "trust: --inspect cannot be combined with execution or verification flags"
                )
            study = load_trust_study(args.inspect)
            if args.format == "json":
                print(canonical(study.to_dict()))
            else:
                print(format_trust_cli_summary(study, mode="inspected"))
            return 0

        if args.plan is None or args.source_root is None:
            raise TrustError("trust: PLAN.json and --source-root are required")
        if (args.output_dir is None) == (args.verify is None):
            raise TrustError("trust: provide exactly one of --output-dir or --verify")

        plan = load_trust_plan(args.plan)
        if args.verify is not None:
            study = verify_trust_study(args.verify, plan=plan, source_root=args.source_root)
            if args.format == "json":
                print(canonical(study.to_dict()))
            else:
                print(format_trust_cli_summary(study, mode="verified"))
            return 0

        study = run_trust_study(plan, source_root=args.source_root, output_dir=args.output_dir)
        if args.format == "json":
            print(canonical(study.to_dict()))
        else:
            print(format_trust_cli_summary(study, mode=study.publication_state))
        if study.publication_state == "valid_partial":
            return 130
        if study.publication_state == "invariant_failed":
            return 3
        return 0
    except KeyboardInterrupt:
        return 130
    except AuthorizationError:
        print("contextra: error: trust authorization required", file=sys.stderr)
        return 3
    except (ContextraError, OSError, ValueError, RecursionError, OverflowError) as error:
        detail = str(error) if isinstance(error, TrustError) else "trust operation failed"
        print(f"contextra: error: {terminal_label(detail)}", file=sys.stderr)
        return 2
    except Exception:
        print("contextra: error: trust operation failed", file=sys.stderr)
        return 2


def _operate_cmd(argv: Sequence[str]) -> int:
    from .operations import (
        OperationalAuthorization,
        load_operational_plan,
        load_operational_study,
        run_operational_study,
        verify_operational_study,
    )

    parser = _OperateParser(
        prog="contextra operate",
        description="Execute or verify operational benchmarking studies offline or with consent",
    )
    parser.add_argument("plan", nargs="?", type=Path)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--inspect", type=Path)
    parser.add_argument("--format", choices=("summary", "json"), default="summary")
    parser.add_argument("--authorize-external", action="store_true")
    parser.add_argument("--authorize-corpus-transmission", action="store_true")
    parser.add_argument("--authorize-repeated-sends", action="store_true")
    parser.add_argument("--authorize-loopback-http", action="store_true")
    try:
        args = parser.parse_args(argv)
        auth_flags_set = any(
            (
                args.authorize_external,
                args.authorize_corpus_transmission,
                args.authorize_repeated_sends,
                args.authorize_loopback_http,
            )
        )
        if args.inspect is not None:
            if (
                args.plan is not None
                or args.source_root is not None
                or args.output_dir is not None
                or args.verify is not None
                or auth_flags_set
            ):
                raise OperationsError(
                    "operate: --inspect cannot be combined with execution or verification flags"
                )
            study = load_operational_study(args.inspect)
            doc = study.to_dict()
            totals = as_object(doc["study_totals"])
            if args.format == "json":
                print(canonical(doc))
            else:
                print(
                    f"status=inspected schema={terminal_label(study.schema)} "
                    f"tier={terminal_label(study.source_binding_tier)} "
                    f"publication_state={terminal_label(study.publication_state)} "
                    f"conditions={len(as_array(doc['conditions']))} "
                    f"scheduled={totals['scheduled_slots']} "
                    f"completed={totals['completed_slots']} "
                    f"attempts={totals['total_physical_attempts']} "
                    f"content_sha256={terminal_label(study.content_sha256)}"
                )
            return 0

        if args.plan is None or args.source_root is None:
            raise OperationsError("operate: PLAN.json and --source-root are required")
        if (args.output_dir is None) == (args.verify is None):
            raise OperationsError("operate: provide exactly one of --output-dir or --verify")

        plan = load_operational_plan(args.plan)
        if args.verify is not None:
            if auth_flags_set:
                raise OperationsError(
                    "operate: --verify cannot be combined with authorization flags"
                )
            study = verify_operational_study(args.verify, plan=plan, source_root=args.source_root)
            doc = study.to_dict()
            totals = as_object(doc["study_totals"])
            if args.format == "json":
                print(canonical(doc))
            else:
                print(
                    f"status=verified schema={terminal_label(study.schema)} "
                    f"tier={terminal_label(study.source_binding_tier)} "
                    f"publication_state={terminal_label(study.publication_state)} "
                    f"conditions={len(as_array(doc['conditions']))} "
                    f"scheduled={totals['scheduled_slots']} "
                    f"completed={totals['completed_slots']} "
                    f"attempts={totals['total_physical_attempts']} "
                    f"content_sha256={terminal_label(study.content_sha256)}"
                )
            return 0

        auth = OperationalAuthorization(
            authorize_external_requests=bool(args.authorize_external),
            authorize_corpus_transmission=bool(args.authorize_corpus_transmission),
            authorize_repeated_sends=bool(args.authorize_repeated_sends),
            authorize_loopback_http=bool(args.authorize_loopback_http),
            authorize_injected_provider=False,
        )
        study = run_operational_study(
            plan,
            source_root=args.source_root,
            output_dir=args.output_dir,
            authorization=auth,
        )
        doc = study.to_dict()
        totals = as_object(doc["study_totals"])
        out_json = Path(args.output_dir) / "study.json"
        if args.format == "json":
            print(canonical(doc))
        else:
            print(
                f"status={terminal_label(study.publication_state)} "
                f"path={terminal_label(str(out_json))} "
                f"schema={terminal_label(study.schema)} "
                f"tier={terminal_label(study.source_binding_tier)} "
                f"conditions={len(as_array(doc['conditions']))} "
                f"scheduled={totals['scheduled_slots']} "
                f"completed={totals['completed_slots']} "
                f"attempts={totals['total_physical_attempts']} "
                f"stop_reason={terminal_label(str(totals['stop_reason']))} "
                f"content_sha256={terminal_label(study.content_sha256)}"
            )
        return 130 if totals["stop_reason"] == "cooperative_interrupt" else 0
    except KeyboardInterrupt:
        return 130
    except AuthorizationError as error:
        print(f"contextra: error: {terminal_label(str(error))}", file=sys.stderr)
        return 3
    except (ContextraError, OSError, ValueError, RecursionError, OverflowError) as error:
        detail = str(error) if isinstance(error, OperationsError) else "operation failed"
        print(f"contextra: error: {terminal_label(detail)}", file=sys.stderr)
        return 2


def _analyze_cmd(argv: Sequence[str]) -> int:
    from .statistics import (
        derive_analysis,
        load_analysis_plan,
        verify_analysis,
        write_analysis,
    )

    parser = _AnalyzeParser(
        prog="contextra analyze",
        description="Derive or verify reproducible statistical analysis from original sources",
    )
    parser.add_argument("plan", type=Path)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--source-root", required=True, type=Path)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--output-dir", type=Path)
    operation.add_argument("--verify", type=Path)
    parser.add_argument("--format", choices=("summary", "json"), default="summary")
    try:
        args = parser.parse_args(argv)
        plan = load_analysis_plan(args.plan)
        if args.verify is not None:
            analysis = verify_analysis(
                args.verify,
                plan=plan,
                source_root=args.source_root,
            )
            doc = analysis.to_dict()
            da = as_object(doc["design_assessment"])
            if args.format == "json":
                print(canonical(doc))
            else:
                print(
                    f"status=verified schema={terminal_label(analysis.schema)} "
                    f"tier={terminal_label(analysis.source_binding_tier)} "
                    f"warrant={terminal_label(str(da['scientific_warrant']))} "
                    f"contrasts={len(as_array(doc['contrasts']))} "
                    f"content_sha256={terminal_label(analysis.content_sha256)}"
                )
        else:
            analysis = derive_analysis(plan, source_root=args.source_root)
            out_path = write_analysis(analysis, args.output_dir)
            doc = analysis.to_dict()
            da = as_object(doc["design_assessment"])
            if args.format == "json":
                print(canonical(doc))
            else:
                print(
                    f"status=written path={terminal_label(str(out_path))} "
                    f"schema={terminal_label(analysis.schema)} "
                    f"tier={terminal_label(analysis.source_binding_tier)} "
                    f"warrant={terminal_label(str(da['scientific_warrant']))} "
                    f"contrasts={len(as_array(doc['contrasts']))} "
                    f"content_sha256={terminal_label(analysis.content_sha256)}"
                )
    except KeyboardInterrupt:
        return 130
    except AuthorizationError as error:
        print(f"contextra: error: {terminal_label(str(error))}", file=sys.stderr)
        return 3
    except (ContextraError, OSError, ValueError, RecursionError, OverflowError) as error:
        detail = str(error) if isinstance(error, StatisticsError) else "analysis failed"
        print(f"contextra: error: {terminal_label(detail)}", file=sys.stderr)
        return 2
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    inputs = list(sys.argv[1:] if argv is None else argv)
    if inputs[:1] == ["analyze"]:
        return _analyze_cmd(inputs[1:])
    if inputs[:1] == ["operate"]:
        return _operate_cmd(inputs[1:])
    if inputs[:1] == ["trust"]:
        return _trust_cmd(inputs[1:])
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
    if inputs[:1] == ["scenarios"]:
        return _scenarios_cmd(inputs[1:])
    if inputs[:1] == ["language-report"]:
        return _language_report_cmd(inputs[1:])
    if inputs[:1] == ["code-report"]:
        return _code_report_cmd(inputs[1:])
    if inputs[:1] == ["catalogue"]:
        return _catalogue_cmd(inputs[1:])
    if inputs[:1] == ["suite"]:
        return _suite_cmd(inputs[1:])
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
    commands.add_parser("analyze", help="derive or verify statistical analysis offline")
    commands.add_parser("operate", help="run, inspect, or verify operational studies")
    commands.add_parser("trust", help="run, inspect, or verify offline trust studies")
    commands.add_parser("evaluate", help="evaluate an existing saved result offline")
    commands.add_parser("economics", help="derive workload economics from a saved run")
    commands.add_parser("inspect", help="project and inspect a run safely offline")
    commands.add_parser("compare", help="compare 2+ runs with compatibility checks")
    commands.add_parser("export", help="export a 5-file portable bundle offline")
    commands.add_parser("verify", help="verify portable bundle integrity offline")
    commands.add_parser("scenarios", help="discover, inspect, and generate scenarios offline")
    commands.add_parser("suite", help="list and run offline benchmark suites")
    commands.add_parser("language-report", help="derive or verify multilingual analysis offline")
    commands.add_parser("code-report", help="derive or verify code-workload analysis offline")
    commands.add_parser(
        "catalogue", help="derive, inspect, or verify M13 catalogue-workload reports offline"
    )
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
