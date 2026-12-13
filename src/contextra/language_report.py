"""Exact-source multilingual analysis and portable companions."""

from __future__ import annotations

import inspect
import os
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from decimal import Context, Decimal, localcontext
from itertools import combinations
from pathlib import Path

from .cache import CACHE_SCHEMA, CACHE_SOURCES
from .dataset import Dataset, _validate_economics_dataset, load_builtin_dataset
from .expanded_metrics import summarize
from .jsonio import (
    MAX_MARKDOWN_BYTES,
    MAX_PROJECTION_JSON_BYTES,
    MAX_SOURCE_BYTES,
    MAX_SUITE_BYTES,
    ContextraError,
    Json,
    ReportingError,
    _check_canonical_reporting_budget,
    _loads_bounded_strict_json,
    _open_directory,
    as_array,
    as_object,
    as_string,
    canonical,
    fingerprint,
    loads,
)
from .multilingual import CONDITIONS, PRIMARY_STRATEGIES, evidence_relation, language_instruction
from .passages import segment
from .reference_profile import (
    PROFILE_SCHEMA_V2,
    ReferenceProfile,
    _validate_economics_profile,
    load_builtin_reference_profile,
)
from .replay import EvaluationArtifact, _evaluate_replay
from .replay_source import _read_replay_with_data
from .reporting import (
    _is_ours,
    _load_projection_bytes,
    _read_dir_member_bounded,
    _write_new,
)
from .reporting_model import (
    DEFAULT_LIMITS,
    AliasRegistry,
    _cache_execution_mode,
    _execution_mode,
    _extract_timing_cell,
    _extract_token_cell,
    domain_digest,
    normalize_reason_token,
    normalize_version_token,
)
from .retrieval_treatments import RESULT_V5_SCHEMA

_DEFAULT_WRITE_NEW = _write_new
LANGUAGE_REPORT_SCHEMA = "contextra.language-report/1"
LANGUAGE_SUITE_SCHEMA = "contextra.language-suite/1"
_METHOD = "declared-route-strata-v1"
_LIMITATIONS = (
    "Languages are declared. Linguistic review is separate from original-source verification.",
    "Answer-language adherence is not measured. Variant containment can match negated, "
    "contradictory or mixed-language answers.",
    "Ranking scores use the union of annotated gold passages. Sufficiency uses all AND/OR routes.",
    "The offline extractive and hash fixtures simulate lexical behavior. "
    "They provide no empirical multilingual quality, latency or billing evidence.",
    "Tokens differ by origin. Byte estimates, simulated usage and provider-reported usage "
    "are distinct. Equal facts can have unequal token counts.",
    "Costs are not derived. Consult run-level economics for preparation, caching and costs.",
    "Hashes and aliases link artifacts. They provide no authentication or anonymity guarantee.",
)
_ROW_LINK = (
    "question_alias",
    "question_match_digest",
    "strategy_id",
    "status",
    "outcome",
    "request_attempted",
)


@dataclass(frozen=True, slots=True, init=False)
class LanguageReport:
    """Immutable companion derived from validated original sources."""

    _snapshot: str

    def __init__(self) -> None:
        raise TypeError("use derive_language_report")

    def to_dict(self) -> dict[str, Json]:
        return as_object(loads(self._snapshot))


def _read_language_file(path: str | Path, limit: int, stage: str) -> bytes:
    source = Path(path)
    if not source.name or source.name == ".." or len(source.name) > 255:
        raise ReportingError(f"{stage}: invalid file path")
    try:
        with _open_directory(source.parent, stage, ReportingError) as fd:
            return _read_dir_member_bounded(fd, source.name, max_bytes=limit, stage=stage)
    except (OSError, ValueError) as error:
        if isinstance(error, ReportingError):
            raise
        raise ReportingError(f"{stage}: cannot read input") from None


def _facts(raw: Json, *measure_keys: str) -> dict[str, Json]:
    item = as_object(raw)
    keys = ("state", "reason") if item["state"] != "measured" else ("state", *measure_keys)
    return {key: item[key] for key in keys}


def _metric_facts(row: dict[str, Json]) -> dict[str, Json]:
    return {
        "component": _facts(row["component"], "coverage"),
        "ranking": _facts(row["ranking"], "k", "recall", "precision_fixed_k", "reciprocal_rank"),
        "evidence": {
            name: _facts(item, "value") for name, item in as_object(row["evidence"]).items()
        },
        "delivery_comparison": _facts(
            row["delivery_comparison"],
            "gold_count",
            "returned_gold_count",
            "delivered_gold_count",
            "returned_gold_missing_from_delivery_count",
        ),
        "sufficiency": _facts(row["sufficiency"], "sufficient", "best_route_group_coverage"),
    }


def _resource_facts(row: dict[str, Json]) -> dict[str, Json]:
    tokens = as_object(row["tokens"])
    timings = as_object(row["timings"])
    embedding = as_object(row.get("embedding", {}))
    return {
        **{
            f"{name}_tokens": _extract_token_cell(tokens.get(name), "not_applicable")
            for name in ("context", "prompt", "completion")
        },
        "query_embedding_tokens": _extract_token_cell(
            embedding.get("tokens"), "strategy_not_dense"
        ),
        **{
            key: _extract_timing_cell(timings, key, "not_applicable")
            for key in (
                "end_to_end_ms",
                "retrieval_ms",
                "generation_ms",
                "query_embedding_ms",
                "similarity_search_ms",
            )
        },
    }


def _resources(rows: list[dict[str, Json]]) -> dict[str, Json]:
    by_name: dict[str, list[dict[str, Json]]] = defaultdict(list)
    for row in rows:
        for name, raw_cell in as_object(row["resources"]).items():
            by_name[name].append(as_object(raw_cell))
    summaries: dict[str, Json] = {}
    for name, cells in sorted(by_name.items()):
        known: dict[str, list[Decimal]] = defaultdict(list)
        excluded: Counter[tuple[str, str]] = Counter()
        for cell in cells:
            if cell["state"] == "known":
                key = canonical({k: cell.get(k) for k in ("origin", "unit", "source", "method")})
                known[key].append(Decimal(as_string(cell["value"])))
            else:
                excluded[as_string(cell["state"]), as_string(cell["reason_code"])] += 1
        groups: list[Json] = []
        # Arithmetic is independent of the caller's decimal context.
        with localcontext(Context(prec=32)):
            for key, values in sorted(known.items()):
                total = sum(values, start=Decimal(0))
                groups.append(
                    as_object(loads(key))
                    | {
                        "count": len(values),
                        "sum": str(total),
                        "mean": str(total / len(values)),
                    }
                )
        summaries[name] = {
            "population": len(cells),
            "known_groups": groups,
            "exclusions": [
                {"state": state, "reason": reason, "count": count}
                for (state, reason), count in sorted(excluded.items())
            ],
        }
    return summaries


def _strata(rows: list[dict[str, Json]]) -> list[Json]:
    partitions: dict[str, list[dict[str, Json]]] = defaultdict(list)
    for row in rows:
        key = canonical(
            {
                name: row[name]
                for name in ("strategy_id", "feasible_evidence_language_sets", "relation")
            }
        )
        partitions[key].append(row)
    result: list[Json] = []
    for key, group in sorted(partitions.items()):
        scope = as_object(loads(key))
        strategy = as_string(scope["strategy_id"])
        # Expanded evaluator only needs these safe metric facts and opaque question aliases.
        inputs = [
            as_object(row["metrics"])
            | {
                "question_id": row["question_alias"],
                "strategy_id": strategy,
                "status": row["status"],
                "outcome": row["outcome"],
                "effective_route": row["effective_route"],
            }
            for row in group
        ]
        answerable = {as_string(row["question_alias"]) for row in group if row["answerable"]}
        result.append(
            scope
            | {
                "row_count": len(group),
                "answerable": len(answerable),
                "unanswerable": len(group) - len(answerable),
                "attempted": sum(row["request_attempted"] is True for row in group),
                "metrics": summarize(inputs, (strategy,), answerable, include_sufficiency=True)[0],
                "resources": _resources(group),
            }
        )
    return result


def _contrast(
    left: Mapping[str, dict[str, Json]],
    right: Mapping[str, dict[str, Json]],
    planned: tuple[str, ...],
) -> dict[str, Json]:
    pairs: list[Json] = []
    excluded: Counter[tuple[str, str]] = Counter()
    complete = comparable = left_hits = right_hits = 0
    for alias in planned:
        base, cand = left.get(alias), right.get(alias)
        ls = "missing" if base is None else as_string(base["status"])
        rs = "missing" if cand is None else as_string(cand["status"])
        pair: dict[str, Json] = {"alias": alias, "left_status": ls, "right_status": rs}
        if base is not None and cand is not None and ls == rs == "completed":
            complete += 1
            if base["answerable"] is True and cand["answerable"] is True:
                comparable += 1
                lh = base["outcome"] == "strict_component_match"
                rh = cand["outcome"] == "strict_component_match"
                left_hits += lh
                right_hits += rh
                pair.update(state="comparable", left_strict_match=lh, right_strict_match=rh)
            else:
                pair["state"] = "excluded_answerability"
                excluded[("complete", "outside_answerable_population")] += 1
        else:
            pair["state"] = "excluded_status"
            excluded[(ls, rs)] += 1
        pairs.append(pair)
    return {
        "planned_pair_count": len(planned),
        "matched_complete_pairs": complete,
        "left_denominator": comparable,
        "right_denominator": comparable,
        "left_strict_matches": left_hits,
        "right_strict_matches": right_hits,
        "strict_match_difference_right_minus_left": (
            (right_hits - left_hits) / comparable if comparable else None
        ),
        "pairs": pairs,
        "exclusions": [
            {"left": left_state, "right": right_state, "count": count}
            for (left_state, right_state), count in sorted(excluded.items())
        ],
    }


def _by_strategy(
    rows: list[dict[str, Json]], alias_field: str
) -> dict[str, dict[str, dict[str, Json]]]:
    index: dict[str, dict[str, dict[str, Json]]] = defaultdict(dict)
    for row in rows:
        strategy, alias = as_string(row["strategy_id"]), as_string(row[alias_field])
        if alias in index[strategy]:
            raise ReportingError("language report: duplicate observation alias")
        index[strategy][alias] = row
    return index


def _companion_provenance(
    result: dict[str, Json],
    rows: list[dict[str, Json]],
    *,
    provider_domain: str = "language-provider",
) -> dict[str, Json]:
    provider = as_object(result["provider"])
    schema = result["schema"]
    # Result/1 has no embedding contract. Optional legacy extensions are opaque.
    embedding = {} if schema == "contextra.result/1" else as_object(result["embedding"])
    embed_kind = embedding.get("kind")
    cache_source = None
    if schema == CACHE_SCHEMA:
        candidate = result.get("generation_execution_source")
        if not isinstance(candidate, str) or candidate not in CACHE_SOURCES:
            raise ReportingError("language report: invalid cache execution source")
        cache_source = candidate
        mode = _cache_execution_mode(cache_source, embed_kind, embedding.get("simulated"))
    elif schema == "contextra.result/5":
        gen_src = result.get("generation_execution_source")
        emb_src = embedding.get("execution_source") if embed_kind is not None else None
        if (
            gen_src == "injected_provider"
            or emb_src == "injected_provider"
            or gen_src == "simulated_transport"
            or emb_src == "simulated_transport"
        ):
            mode = "mixed_or_unknown"
        elif gen_src == "offline_fixture" and emb_src in (None, "offline_fixture"):
            mode = "offline_fixture"
        elif gen_src == "endpoint" and emb_src in (None, "endpoint"):
            mode = "live_endpoint"
        else:
            mode = "mixed_or_unknown"
    else:
        # Legacy extensions cannot supply embedding provenance outside a validated treatment.
        observations = (
            rows if embed_kind is not None else [{"tokens": row["tokens"]} for row in rows]
        )
        preparation = result.get("embedding_preparation") if embed_kind is not None else None
        mode = _execution_mode(provider, observations, embedding, preparation)

    # An Ollama-shaped identity can come from an injected implementation. Older
    # artifacts record no invocation marker that could resolve that uncertainty.
    uncertain_ollama = embed_kind == "ollama" and (
        as_object(embedding["settings"]).get("authorize_injected_provider") is True
    )
    if uncertain_ollama or (provider["kind"] == "offline" and embed_kind not in (None, "offline")):
        mode = "mixed_or_unknown"
    # Bind arbitrary observed identities by digest only. Preserve known/unknown per fact.
    embedding_facts: dict[str, Json] = {}
    for field in (
        "requested_model",
        "resolved_model",
        "tokenizer",
        "digest",
        "version",
        "dimension",
    ):
        value = embedding.get(field)
        if isinstance(value, dict):
            value = value.get("value")
        embedding_facts[field] = (
            {"state": "unavailable"}
            if value is None
            else {
                "state": "recorded",
                "identity_sha256": domain_digest(f"embedding-{field}", value),
            }
        )
    return {
        "execution_mode": mode,
        "generation_cache_source": cache_source,
        "provider_identity_sha256": domain_digest(
            provider_domain, {key: provider.get(key) for key in ("kind", "model", "name")}
        ),
        "generation_model": "extractive-v1" if provider["model"] == "extractive-v1" else None,
        "embedding_model": "hash-bow-v1"
        if embedding.get("requested_model") == "hash-bow-v1"
        else None,
        "embedding_kind": embed_kind,
        "embedding_mode": embedding.get("mode", "independent") if embed_kind is not None else None,
        "embedding_simulated": embedding.get("simulated", embedding.get("fixture")),
        "embedding_facts": embedding_facts,
        "python_version": normalize_version_token(as_object(result["run"])["python_version"]),
        "execution_unicode_data_version": None,
        "replay_unicode_data_version": unicodedata.unidata_version,
        "resource_facts": "recorded_source_observations",
    }


def _provenance(result: dict[str, Json], rows: list[dict[str, Json]]) -> dict[str, Json]:
    return _companion_provenance(result, rows, provider_domain="language-provider")


def _projection_binding(path: str | Path, report: dict[str, Json]) -> Json:
    raw = _read_language_file(path, MAX_PROJECTION_JSON_BYTES, "projection")
    projection = _load_projection_bytes(raw, limits=DEFAULT_LIMITS).to_dict()
    hashes = as_object(projection["hashes"])
    binding = as_object(report["bindings"])
    binding_digests = as_object(hashes["binding_digests"])
    projected = [as_object(row) for row in as_array(projection["observations"])]
    rows = [as_object(row) for row in as_array(report["rows"])]
    if not (
        projection["evidence_tier"] == "verified_join"
        and as_object(hashes["source_bytes"])["result_sha256"] == binding["result_sha256"]
        and as_object(hashes["match_digests"])["dataset_identity_sha256"]
        == binding["dataset_identity_sha256"]
        and binding_digests["profile_fingerprint"] == binding["profile_fingerprint"]
        and binding_digests["evaluation_content_sha256"] == binding["evaluation_content_sha256"]
        and as_object(projection["provenance"])["evaluation_method"] == "eval-v2"
        and len(projected) == len(rows)
        and {tuple(row[k] for k in _ROW_LINK) + (row["answerable"],) for row in projected}
        == {
            tuple(row[k] for k in _ROW_LINK) + ("true" if row["answerable"] else "false",)
            for row in rows
        }
    ):
        raise ReportingError("language report: projection contradicts verified source bindings")
    return projection["content_sha256"]


def _derive(
    source: str | Path,
    dataset: Dataset,
    profile: ReferenceProfile,
    *,
    projection: str | Path | None = None,
) -> tuple[LanguageReport, EvaluationArtifact]:
    try:
        _validate_economics_dataset(dataset)
        _validate_economics_profile(profile, dataset)
        languages = dataset.language_profile
        if languages is None or profile.schema != PROFILE_SCHEMA_V2:
            raise ReportingError(
                "language report: dataset schema 3 and reference-profile/2 required"
            )
        raw = _read_language_file(source, MAX_SOURCE_BYTES, "source")
        replay, result = _read_replay_with_data(
            raw, dataset, economics_mode=True, allow_v5=True, max_entries=DEFAULT_LIMITS.max_rows
        )
        if result.get("schema") == RESULT_V5_SCHEMA:
            raise ReportingError(
                "language report: contextra.result/5 is not supported; "
                "use native 'contextra report' or retrieval study summary"
            )
        artifact = _evaluate_replay(replay, dataset, profile, "eval-v2")
    except ReportingError:
        raise
    except (ContextraError, ValueError, TypeError, RecursionError, OverflowError):
        raise ReportingError(
            "language report: invalid or mismatched dataset, profile or result"
        ) from None

    references = {ref.question_id: ref for ref in profile.questions}
    answerable = {
        annotation.question_id for annotation in dataset.annotations if annotation.answerable
    }
    try:
        relations = {
            q.id: evidence_relation(
                languages,
                references[q.id].sufficient_routes,
                answerable=q.id in answerable,
            )
            for q in dataset.questions
        }
    except ValueError as error:
        raise ReportingError(f"language report: {error}") from None

    manifest = dataset.manifest.to_dict()
    candidate = as_string(manifest["dataset_id"])
    condition = (
        candidate
        if candidate in CONDITIONS
        and replay.dataset.fingerprint == load_builtin_dataset(candidate).fingerprint
        else None
    )
    packaged_profile = (
        condition is not None
        and load_builtin_reference_profile(condition, dataset=dataset).fingerprint
        == profile.fingerprint
    )
    aliases = AliasRegistry()
    dataset_alias = aliases.alias_dataset(replay.dataset.to_dict())
    dataset_digest = domain_digest("dataset", replay.dataset.to_dict())
    case_scope = "tidal-workshop-v1" if condition is not None else dataset_digest
    cases = {
        q.id: (
            f"case-{index:03d}",
            domain_digest("language-case", [case_scope, languages.case_ids[q.id]]),
        )
        for index, q in enumerate(dataset.questions, 1)
    }
    source_rows = [as_object(row) for row in as_array(result["observations"])]
    source_index = {(row["question_id"], row["strategy_id"]): row for row in source_rows}
    evaluation = artifact.to_dict()
    rows: list[dict[str, Json]] = []
    for obs, score_raw in zip(replay.observations, as_array(evaluation["rows"]), strict=True):
        question, strategy = obs.key
        score, raw_row = as_object(score_raw), source_index[obs.key]
        q_alias, q_digest = aliases.alias_question(question)
        case_alias, case_digest = cases[question]
        relation = relations[question]
        rows.append(
            {
                "question_alias": q_alias,
                "question_match_digest": q_digest,
                "case_alias": case_alias,
                "case_match_digest": case_digest,
                "strategy_id": strategy,
                "effective_route": obs.effective_route,
                "answerable": obs.annotation.answerable,
                "status": obs.status,
                "reason_code": normalize_reason_token(raw_row.get("reason")),
                "request_attempted": obs.request_attempted,
                "outcome": score["outcome"],
                "feasible_evidence_language_sets": [
                    list[Json](tags) for tags in relation.feasible_sets
                ],
                "feasible_evidence_languages": list[Json](
                    sorted({tag for tags in relation.feasible_sets for tag in tags})
                ),
                "relation": relation.relation,
                "cross_language_required": relation.cross_language_required,
                "metrics": _metric_facts(score),
                "resources": _resource_facts(raw_row),
            }
        )
    composition: dict[str, dict[str, Json]] = {}
    passages = Counter(languages.document_languages[p.document_id] for p in segment(dataset.corpus))
    for language in languages.corpus_languages:
        documents = [d for d in dataset.corpus if languages.document_languages[d.id] == language]
        composition[language] = {
            "document_count": len(documents),
            "passage_count": passages[language],
            "body_code_point_count": sum(len(doc.text) for doc in documents),
        }

    experiment = as_object(result["experiment"])
    effective_config = as_object(experiment["effective_config"])
    prompt = as_object(effective_config["prompt"])["instructions"]
    prompt_aligned = prompt == language_instruction(languages.requested_answer_language)
    controlled_config = (
        condition is not None
        and replay.strategies == PRIMARY_STRATEGIES
        and as_object(result["provider"]).get("model") == "extractive-v1"
        and as_object(result.get("embedding") or {}).get("requested_model") == "hash-bow-v1"
        and effective_config["generation"]
        == {"max_output_tokens": 256, "seed": 0, "temperature": 0.0}
        and effective_config["budget"] == {"context_window_tokens": 8192}
        and effective_config["rag"] == {"top_k": 3}
    )
    if controlled_config and not prompt_aligned:
        raise ReportingError(
            "language report: REF-004 primary configuration requires its canonical prompt"
        )
    scope: dict[str, Json] = {
        "dataset_alias": dataset_alias,
        "condition": condition,
        "corpus_languages": list[Json](languages.corpus_languages),
        "query_language": languages.query_language,
        "requested_answer_language": languages.requested_answer_language,
    }
    indexed = _by_strategy(rows, "question_alias")
    planned = tuple(aliases.alias_question(q.id)[0] for q in dataset.questions)
    required = sum(relation.cross_language_required is True for relation in relations.values())
    fields: dict[str, Json] = {
        "schema": LANGUAGE_REPORT_SCHEMA,
        "method": _METHOD,
        "source_verification": "verified_original_source_join",
        "scope": scope,
        "declared_composition": dict(composition),
        "language_declaration_method": "declared-v1",
        "prompt_alignment": "canonical" if prompt_aligned else "unverified",
        "answer_language_adherence": "not_measured",
        "linguistic_review": "pending" if packaged_profile else "not_verified",
        "cost": {"state": "unavailable", "reason": "see_run_level_economics"},
        "provenance": _provenance(result, source_rows),
        "bindings": {
            "result_sha256": replay.identity.sha256,
            "result_schema": replay.identity.schema,
            "deterministic_content_sha256": replay.identity.deterministic_content_sha256,
            "dataset_fingerprint": replay.dataset.fingerprint,
            "dataset_identity_sha256": dataset_digest,
            "config_fingerprint": experiment["config_fingerprint"],
            "experiment_fingerprint": experiment["experiment_fingerprint"],
            "profile_fingerprint": profile.fingerprint,
            "profile_revision": profile.revision,
            "evaluation_method": "eval-v2",
            "evaluation_content_sha256": evaluation["content_sha256"],
            "evaluation_methods": evaluation["methods"],
            "execution_methods": experiment["methods"],
            "projection_content_sha256": None,
        },
        "cross_language_required_questions": {
            "numerator": required,
            "denominator": len(answerable),
            "fraction": required / len(answerable) if answerable else None,
        },
        "population": {
            "question_count": len(dataset.questions),
            "scheduled": len(rows),
            "answerable": len(answerable) * len(replay.strategies),
            "unanswerable": (len(dataset.questions) - len(answerable)) * len(replay.strategies),
        },
        "strategies": list[Json](replay.strategies),
        "rows": list[Json](rows),
        "strata": [scope | as_object(item) for item in _strata(rows)],
        "within_condition_contrasts": [
            dict[str, Json](left_strategy=left, right_strategy=right)
            | _contrast(indexed[left], indexed[right], planned)
            for left, right in combinations(replay.strategies, 2)
        ],
        "limitations": list[Json](_LIMITATIONS),
    }
    if projection is not None:
        as_object(fields["bindings"])["projection_content_sha256"] = _projection_binding(
            projection, fields
        )
    fields["content_sha256"] = fingerprint(fields)
    encoded = _check_canonical_reporting_budget(
        fields, "language report", max_bytes=MAX_PROJECTION_JSON_BYTES
    )
    report = object.__new__(LanguageReport)
    object.__setattr__(report, "_snapshot", encoded[:-1].decode("utf-8"))
    return report, artifact


def derive_language_report(
    source: str | Path,
    *,
    dataset: Dataset,
    profile: ReferenceProfile,
    projection: str | Path | None = None,
) -> LanguageReport:
    """Derive a deterministic eval-v2 language companion without provider requests."""
    return _derive(source, dataset, profile, projection=projection)[0]


def verify_language_report(
    artifact: str | Path,
    source: str | Path,
    *,
    dataset: Dataset,
    profile: ReferenceProfile,
    projection: str | Path | None = None,
) -> LanguageReport:
    """Require canonical equality with the recomputed original-source companion."""
    try:
        candidate = _loads_bounded_strict_json(
            _read_language_file(artifact, MAX_PROJECTION_JSON_BYTES, "language report"),
            "language report",
            max_bytes=MAX_PROJECTION_JSON_BYTES,
        )
        snapshot = canonical(candidate)
    except ReportingError:
        raise
    except (ValueError, RecursionError, OverflowError):
        raise ReportingError("language report: invalid companion") from None
    expected = derive_language_report(
        source, dataset=dataset, profile=profile, projection=projection
    )
    if snapshot != expected._snapshot:
        raise ReportingError("language report: artifact contradicts verified original sources")
    return expected


def _render(report: dict[str, Json]) -> str:
    scope = as_object(report["scope"])
    lines = [
        "# Multilingual workload analysis",
        "",
        f"Condition **{scope['condition'] or scope['dataset_alias']}**.",
        f"Corpus {', '.join(map(as_string, as_array(scope['corpus_languages'])))}. "
        f"Query {scope['query_language']}. Requested answer {scope['requested_answer_language']}.",
        f"Prompt alignment {report['prompt_alignment']}. "
        f"Linguistic review {report['linguistic_review']}.",
        "",
        "## Observation strata",
        "",
        "| Strategy | Evidence language sets | Relation | Scheduled | Completed | Failed | "
        "Incompatible | Skipped | Interrupted | Answerable | Unanswerable | Attempts |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in as_array(report["strata"]):
        stratum = as_object(item)
        counts = as_object(as_object(as_object(stratum["metrics"])["population"])["status_counts"])
        sets = ", ".join(
            "+".join(map(as_string, as_array(signature)))
            for signature in as_array(stratum["feasible_evidence_language_sets"])
        )
        cells: list[Json] = [
            stratum["strategy_id"],
            sets or "—",
            stratum["relation"],
            stratum["row_count"],
            *(
                counts[status]
                for status in ("completed", "failed", "incompatible", "skipped", "interrupted")
            ),
            stratum["answerable"],
            stratum["unanswerable"],
            stratum["attempted"],
        ]
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    lines.extend(["", "## Metrics and denominators", ""])
    for item in as_array(report["strata"]):
        stratum = as_object(item)
        metrics = as_object(stratum["metrics"])
        signatures = ", ".join(
            "+".join(map(as_string, as_array(s)))
            for s in as_array(stratum["feasible_evidence_language_sets"])
        )
        lines.extend(
            ["", f"### {stratum['strategy_id']} · {stratum['relation']} ({signatures or '—'})", ""]
        )
        outcomes = as_object(as_object(metrics["population"])["outcome_counts"])
        lines.append(
            "Outcomes · " + " · ".join(f"{key} {count}" for key, count in sorted(outcomes.items()))
        )
        measures = {
            "Strict match among completed answerable rows": as_object(metrics["rates"])[
                "completed_answerable_success"
            ],
            "Sufficiency": as_object(metrics["sufficiency"])["sufficiency_rate"],
        }
        measures.update(
            {
                f"{key.title()} evidence coverage": value
                for key, value in as_object(metrics["evidence"]).items()
            }
        )
        ranking = as_object(metrics["ranking"])
        for cutoff in map(as_object, as_array(ranking["by_cutoff"])):
            for key, name in (
                ("mean_recall", "Recall"),
                ("mean_precision_fixed_k", "Fixed-k precision"),
                ("mrr", "Reciprocal rank"),
            ):
                measures[f"{name} at {cutoff['k']}"] = cutoff[key]
        for name, value in measures.items():
            measure = as_object(value)
            shown = (
                f"{measure['value']:.6g}"
                if isinstance(measure.get("value"), (float, int))
                else str(measure["state"])
            )
            lines.append(
                f"- {name} · {shown} "
                f"(denominator {measure['denominator']} of {measure['population']})."
            )
        if not as_array(ranking["by_cutoff"]):
            lines.append(f"- Ranking · {ranking['state']} (0 of {ranking['population']} eligible).")
        for name, summary in sorted(as_object(stratum["resources"]).items()):
            resource = as_object(summary)
            groups = as_array(resource["known_groups"])
            for group in map(as_object, groups):
                origin = group["source"] or group["method"] or group["origin"]
                lines.append(
                    f"- {name} · {origin}, {group['count']} of {resource['population']} known, "
                    f"sum {group['sum']}, mean {group['mean']} {group['unit']}."
                )
            if not groups:
                lines.append(f"- {name} · 0 of {resource['population']} known.")

    lines.extend(["", "## Within-condition contrasts", ""])
    for item in map(as_object, as_array(report["within_condition_contrasts"])):
        lines.append(
            f"- {item['left_strategy']} → {item['right_strategy']} · "
            f"{item['matched_complete_pairs']}/{item['planned_pair_count']} complete pairs, "
            f"{item['right_denominator']} comparable answerable pairs, "
            f"strict-match difference {item['strict_match_difference_right_minus_left']}."
        )
    lines.extend(
        [
            "",
            "The JSON companion includes resource origins, exclusions and safe row linkage.",
            "",
            "## Limitations",
            "",
        ]
    )
    lines.extend(f"- {line}" for line in as_array(report["limitations"]))
    return "\n".join(lines) + "\n"


def _write_new_with_identity(directory: int, name: str, data: bytes) -> tuple[int, int] | None:
    writer = _write_new
    if writer is _DEFAULT_WRITE_NEW:
        return writer(directory, name, data, return_identity=True)
    if "return_identity" in inspect.signature(writer).parameters:
        identity = writer(directory, name, data, return_identity=True)
    else:
        identity = writer(directory, name, data)
    if identity is not None:
        return identity
    with suppress(OSError):
        st = os.stat(name, dir_fd=directory, follow_symlinks=False)
        return (st.st_dev, st.st_ino)
    return None


def _publish_companion(
    payload: dict[str, Json],
    markdown: str,
    output_dir: str | Path,
    stem: str,
    *,
    stage: str,
    temp_name: str,
    max_bytes: int = MAX_PROJECTION_JSON_BYTES,
    write_fn: Callable[[int, str, bytes], tuple[int, int] | None] | None = None,
) -> Path:
    raw = _check_canonical_reporting_budget(payload, stage, max_bytes=max_bytes)
    text = markdown.encode("utf-8")
    if len(text) > MAX_MARKDOWN_BYTES:
        raise ReportingError(f"{stage}: Markdown exceeds byte limit")
    dest = Path(output_dir)
    if (
        not str(output_dir).strip()
        or not dest.name
        or dest.name in {".", ".."}
        or len(dest.name) > 255
    ):
        raise ReportingError(f"{stage}: invalid output path")
    markdown_name, json_name = f"{stem}.md", f"{stem}.json"
    writer = _write_new_with_identity if write_fn is None else write_fn
    with _open_directory(dest.parent, stage, ReportingError) as parent:
        try:
            os.mkdir(dest.name, mode=0o700, dir_fd=parent)
            fd = os.open(dest.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
        except OSError:
            raise ReportingError(f"{stage}: cannot reserve new output directory") from None
        owned: dict[str, tuple[int, int]] = {}

        def _remove_owned(name: str) -> None:
            identity = owned.get(name)
            if identity is not None and _is_ours(fd, name, identity):
                with suppress(OSError):
                    os.unlink(name, dir_fd=fd)

        promoted = False
        try:
            markdown_identity = writer(fd, markdown_name, text)
            if markdown_identity is not None:
                owned[markdown_name] = markdown_identity
            temp_identity = writer(fd, temp_name, raw)
            if temp_identity is not None:
                owned[temp_name] = temp_identity
                if not _is_ours(fd, temp_name, temp_identity):
                    raise OSError("staging temporary file identity changed before promotion")
            os.link(temp_name, json_name, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
            promoted = True
            if temp_identity is not None and _is_ours(fd, temp_name, temp_identity):
                os.unlink(temp_name, dir_fd=fd)
            os.fsync(fd)
        except (OSError, KeyboardInterrupt) as error:
            if promoted:
                # The JSON companion is committed: never delete it or its Markdown sibling.
                with suppress(OSError):
                    _remove_owned(temp_name)
                if isinstance(error, KeyboardInterrupt):
                    raise
                raise ReportingError(
                    f"{stage}: published companion committed but cleanup or durability "
                    "could not be confirmed"
                ) from None
            # Pre-promotion: remove only files this call provably created.
            for name in (temp_name, markdown_name):
                _remove_owned(name)
            with suppress(OSError):
                os.rmdir(dest.name, dir_fd=parent)
            if isinstance(error, KeyboardInterrupt):
                raise
            raise ReportingError(f"{stage}: failed to publish companion") from None
        finally:
            os.close(fd)
    return dest / json_name


def _publish(
    payload: dict[str, Json],
    markdown: str,
    output_dir: str | Path,
    stem: str,
    *,
    max_bytes: int = MAX_PROJECTION_JSON_BYTES,
) -> Path:
    return _publish_companion(
        payload,
        markdown,
        output_dir,
        stem,
        stage="language report",
        temp_name=".language-report.tmp",
        max_bytes=max_bytes,
    )


def write_language_report(report: LanguageReport, output_dir: str | Path) -> Path:
    """Publish JSON and Markdown into a new directory under an existing parent."""
    if type(report) is not LanguageReport:
        raise ReportingError("language report: expected a derived companion")
    data = report.to_dict()
    return _publish(data, _render(data), output_dir, "language_report")


_SUITE_CONTRASTS = (
    (1, 3, "French corpus and output, changed query"),
    (3, 4, "French corpus and English query, changed requested output"),
    (4, 5, "French corpus, changed query and requested output"),
    (2, 5, "Portuguese query and output, changed corpus"),
    (0, 1, "English and French monolingual controls"),
    (0, 2, "English and Portuguese monolingual controls"),
    (1, 2, "French and Portuguese monolingual controls"),
    (0, 6, "English query and output, changed source-language placement"),
)


def _write_suite_companion(reports: list[LanguageReport], output_dir: Path) -> Path:
    names = tuple(CONDITIONS)
    if len(reports) != len(names):
        raise ReportingError("language suite: expected all seven curated conditions")
    entries: list[Json] = []
    by_condition: dict[str, dict[str, dict[str, dict[str, Json]]]] = {}
    for name, artifact in zip(names, reports, strict=True):
        report = artifact.to_dict()
        if (
            as_object(report["scope"])["condition"] != name
            or report["strategies"] != list(PRIMARY_STRATEGIES)
            or report["prompt_alignment"] != "canonical"
            or report["linguistic_review"] != "pending"
        ):
            raise ReportingError("language suite: condition does not match the fixed matrix")
        by_condition[name] = _by_strategy(
            list(map(as_object, as_array(report["rows"]))), "case_match_digest"
        )
        entries.append({"condition": name, "content_sha256": report["content_sha256"]})
    first = by_condition[names[0]][PRIMARY_STRATEGIES[0]]
    planned = tuple(first)
    if len(planned) != 8 or any(
        set(population) != set(planned)
        or any(population[key]["answerable"] != first[key]["answerable"] for key in planned)
        for condition in by_condition.values()
        for population in condition.values()
    ):
        raise ReportingError("language suite: invalid paired case population")
    contrasts: list[Json] = []
    lines = [
        "# Paired multilingual workload",
        "",
        "Seven conditions, eight aligned cases and 168 scheduled observations.",
        "Comparisons are descriptive. Translation can change difficulty and token length.",
        "",
        "| Left condition | Right condition | Strategy | Complete / planned | "
        "Comparable answerable | Strict-match difference |",
        "|---|---|---|---:|---:|---:|",
    ]
    for i, j, interpretation in _SUITE_CONTRASTS:
        left, right = names[i], names[j]
        for strategy in PRIMARY_STRATEGIES:
            view = _contrast(by_condition[left][strategy], by_condition[right][strategy], planned)
            contrasts.append(
                dict[str, Json](
                    left_condition=left,
                    right_condition=right,
                    strategy_id=strategy,
                    interpretation=interpretation,
                )
                | view
            )
            lines.append(
                f"| {left} | {right} | {strategy} | {view['matched_complete_pairs']} / "
                f"{view['planned_pair_count']} | {view['right_denominator']} | "
                f"{view['strict_match_difference_right_minus_left']} |"
            )
    payload: dict[str, Json] = {
        "schema": LANGUAGE_SUITE_SCHEMA,
        "method": _METHOD,
        "execution_unicode_data_version": unicodedata.unidata_version,
        "entries": entries,
        "contrasts": contrasts,
        "case_count": len(planned),
        "question_instances": len(planned) * len(entries),
        "scheduled_observations": len(planned) * len(entries) * len(PRIMARY_STRATEGIES),
        "answerable_observations": sum(v["answerable"] is True for v in first.values())
        * len(entries)
        * len(PRIMARY_STRATEGIES),
        "unanswerable_observations": sum(v["answerable"] is False for v in first.values())
        * len(entries)
        * len(PRIMARY_STRATEGIES),
        "limitations": list[Json](_LIMITATIONS)
        + [
            "Pairing is restricted to fixed aligned case identities. Contrasts are descriptive "
            "and translation can change difficulty and token length."
        ],
    }
    payload["content_sha256"] = fingerprint(payload)
    return _publish(
        payload, "\n".join(lines) + "\n", output_dir, "language_suite", max_bytes=MAX_SUITE_BYTES
    )
