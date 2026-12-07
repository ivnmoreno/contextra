"""Markdown rendering of results only; no execution or evaluation."""

import html
import string
import unicodedata
from typing import TYPE_CHECKING

from .accounting import ESTIMATOR
from .cache import CACHE_SCHEMA
from .jsonio import EconomicsError, Json, as_array, as_number, as_object, as_string, canonical
from .results import ExperimentResult
from .retrieval_treatments import RESULT_V5_SCHEMA

if TYPE_CHECKING:
    from .economics import EconomicsArtifact
    from .replay import EvaluationArtifact


def _cell(value: Json) -> str:
    return html.escape(str(value)).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def _measurement(value: Json) -> str:
    data = as_object(value)
    if "value" not in data:
        return _cell(data.get("origin", "unavailable"))
    return f"{_cell(data['value'])} ({_cell(data.get('origin', 'calculated'))})"


def _detail(value: Json) -> str:
    if not isinstance(value, dict):
        return _cell(value)
    label = _measurement(value)
    if "reason" in value:
        return label + " (" + _cell(value["reason"]) + ")"
    if "currency" in value:
        return label + " " + _cell(value["currency"])
    return label


def _provider_cost_detail(value: Json) -> str:
    data = as_object(value)
    if "total_cost" not in data:
        return _detail(data)
    return (
        f"{_cell(data['total_cost'])} {_cell(data['currency'])} "
        f"({_cell(data['origin'])}, non-invoice, {_cell(data['completeness'])}, "
        f"{_cell(data['observed_requests'])}/{_cell(data['attempted_requests'])} requests)"
    )


def render_report(result: ExperimentResult) -> str:
    data = result.to_dict()
    hybrid = "hybrid_preparation" in data
    v5 = data["schema"] == RESULT_V5_SCHEMA
    run = as_object(data["run"])
    provider = as_object(data["provider"])
    dataset = as_object(data["dataset"])
    experiment = as_object(data["experiment"])
    lines = [
        "# Contextra comparison",
        "",
        f"Run: {_cell(run['run_id'])}; status: {_cell(run['status'])}.",
        f"Dataset: {_cell(dataset['dataset_id'])} / {_cell(dataset['version'])}; "
        f"fingerprint: {_cell(dataset['fingerprint'])}.",
        f"Provider: {_cell(provider['kind'])}; model: {_cell(provider['model'])}.",
        "",
    ]
    if provider["kind"] == "offline":
        if v5 and data.get("generation_execution_source") == "injected_provider":
            lines += [
                "**Authorized injected Python provider executing under `offline` identity. "
                "Verify supplied test-double provenance before interpreting results.**",
                "",
            ]
        else:
            lines += [
                "**Deterministic offline test provider. These results verify software behavior "
                "only; they are not evidence of real model performance or billing.**",
                "",
            ]
    embedding = as_object(data.get("embedding", {}))
    has_dense = "kind" in embedding
    passage_evidence = as_object(experiment["methods"]).get("evidence_coverage") == "doc-passage-v1"
    if v5:
        rt = as_object(data["retrieval_treatment"])
        rp = as_object(data["retrieval_preparation"])
        obs_resolved = sorted(
            {
                as_string(o["resolved_model"])
                for o in map(as_object, as_array(data["observations"]))
                if "resolved_model" in o
            }
        )
        gen_src = as_string(data["generation_execution_source"])
        lines.extend(
            [
                "## Retrieval treatment",
                "",
                f"Generation execution source: {_cell(gen_src)}."
                + (
                    f" Observed resolved models: {', '.join(_cell(m) for m in obs_resolved)}."
                    if obs_resolved
                    else ""
                ),
                f"Strategy: {_cell(rt['strategy_id'])}. Segmentation: {_cell(rt['segmentation'])}. "
                f"Scoring: {_cell(rt['scoring'])}. Reranker: {_cell(rt['reranker'])}.",
                f"Candidate depth (C): {_cell(rt['candidate_depth'])}; "
                f"selected top-k: {_cell(rt['top_k'])}. "
                f"Assembly: {_cell(rt['assembly'])}.",
                f"Treatment fingerprint: {_cell(rt['treatment_fingerprint'])}. "
                f"Index SHA-256: {_cell(rt['retrieval_index_sha256'])}.",
                f"Manifest chunks: {_cell(rp['chunk_count'])}; "
                f"bytes total/unique/redundant: {_cell(rp['total_chunk_utf8_bytes'])}"
                f"/{_cell(rp['unique_chunk_utf8_bytes'])}"
                f"/{_cell(rp['redundant_chunk_utf8_bytes'])}; "
                f"chars total/unique/redundant: {_cell(rp['total_chunk_chars'])}/"
                f"{_cell(rp['unique_chunk_chars'])}/{_cell(rp['redundant_chunk_chars'])}.",
                f"Preparation timings (ms): segmentation={_detail(rp['segmentation_ms'])}, "
                f"lexical_setup={_detail(rp['lexical_setup_ms'])}, "
                f"corpus_embedding={_detail(rp['corpus_embedding_ms'])}.",
                "",
            ]
        )
        if "chunk_size" in rt:
            lines.insert(
                -1,
                f"Window parameters: chunk_size={_cell(rt['chunk_size'])}, "
                f"chunk_overlap={_cell(rt['chunk_overlap'])}.",
            )
        if "lexical_analyzer" in rt:
            lines.insert(-1, f"Lexical analyzer: {_cell(rt['lexical_analyzer'])}.")
        if "fusion_constant" in rt:
            lines.insert(-1, f"RRF fusion constant: {_cell(rt['fusion_constant'])}.")
    if has_dense:
        preparation = as_object(data["embedding_preparation"])
        prep_timings = as_object(data["embedding_preparation_timings"])
        lines.extend(
            [
                "## Dense RAG",
                "",
                f"Embedding provider: {_cell(embedding['kind'])}. "
                + (
                    f"Execution source: {_cell(embedding['execution_source'])}. "
                    if "execution_source" in embedding
                    else ""
                )
                + f"Requested model: {_cell(embedding['requested_model'])}. "
                f"Resolved model: {_detail(embedding['resolved_model'])}.",
                f"Dimension: {_detail(embedding['dimension'])}. "
                f"Digest: {_detail(embedding['digest'])}. "
                f"Version: {_detail(embedding['version'])}.",
                "Embedding tokenizer: "
                + _detail(
                    embedding.get(
                        "tokenizer",
                        {"origin": "unavailable", "reason": "not recorded in this result"},
                    )
                )
                + ".",
                f"Corpus preparation: {_detail(prep_timings['segmentation_ms'])} ms segmentation, "
                f"{_detail(prep_timings['corpus_embedding_ms'])} ms corpus embedding.",
                f"Corpus embedding tokens: {_detail(preparation['tokens'])}. "
                f"Supplied-price cost: {_detail(preparation['cost'])}.",
                "Dense RAG uses vector similarity and runs as a standalone comparator."
                if hybrid
                else "Dense RAG uses vector similarity. "
                "Hybrid knowledge delivery is outside this comparison.",
                "The results describe one workload and model pairing.",
                "",
            ]
        )
        if "mode" in embedding:
            remote_lines = [
                f"Embedding mode: {_cell(embedding['mode'])}. "
                f"Role contract: {_cell(embedding['role_contract'])}. "
                f"Encoding: {_cell(embedding['encoding_format'])}. "
                f"Execution source: {_cell(embedding['execution_source'])}. "
                f"Simulated: {_cell(embedding['simulated'])}.",
            ]
            if embedding["mode"] == "contextual":
                remote_lines.append(
                    f"Contextual document groups: {_cell(preparation['groups_completed'])}/"
                    f"{_cell(preparation['groups_attempted'])} completed/attempted."
                )
            if embedding["kind"] == "openrouter":
                remote_lines.append(
                    "OpenRouter routing (requested): "
                    f"{_cell(canonical(embedding['requested_routing']))}; "
                    f"resolved upstream provider: {_detail(embedding['upstream_provider'])}."
                )
            if "provider_reported_cost" in preparation:
                remote_lines.append(
                    "Provider-reported corpus cost (non-invoice): "
                    + _provider_cost_detail(preparation["provider_reported_cost"])
                    + "."
                )
            lines = lines[:-4] + remote_lines + lines[-4:]
        if embedding["fixture"]:
            lines.extend(
                [
                    "**Deterministic offline embedding fixture. Similarities exercise the software "
                    "and do not measure semantic quality.**",
                    "",
                ]
            )
        elif embedding.get("simulated") is True:
            lines.extend(
                [
                    "**Simulated remote embedding transport. Similarities, tokens, and costs "
                    "exercise the software and are not live remote model results.**",
                    "",
                ]
            )
    if hybrid:
        config = as_object(experiment["effective_config"])
        policy = as_object(config["hybrid"])
        preparation = as_object(data["hybrid_preparation"])
        prep_time = as_object(data["strategy_preparation_ms"])["hybrid"]
        group = as_object(as_object(data["aggregates"])["hybrid"])
        routing_summary = as_object(group["routing"])
        prep_reason = f" ({_cell(preparation['reason'])})" if "reason" in preparation else ""
        lines += [
            "## Hybrid delivery",
            "",
            f"Policy: {_cell(policy['policy'])}. "
            f"Routing cap: {_cell(policy['full_context_max_tokens'])} tokens including output. "
            f"Hard window: {_cell(as_object(config['budget'])['context_window_tokens'])} tokens.",
            f"Estimator: {_cell(ESTIMATOR)}. Output reservation: "
            f"{_cell(as_object(config['generation'])['max_output_tokens'])} tokens.",
            "The router estimates the complete request before selecting Full Context or "
            "the lexical BM25 delegate. Generation uses the shared hard budget.",
            f"Route counts: {_cell(canonical(routing_summary['route_counts']))}. "
            f"Decision reasons: {_cell(canonical(routing_summary['reason_counts']))}.",
            f"Hybrid preparation: {_cell(preparation['status'])}{prep_reason}, "
            f"{_detail(prep_time)} ms. "
            f"Lexical delegate starts: {_cell(routing_summary['lexical_retrieval_started'])}. "
            "Preparation is counted once for Hybrid, including when unused.",
            "Routing elapsed includes rendering and estimating the full candidate. "
            "End-to-end timing includes routing, and generation usage excludes unsubmitted "
            "candidates. Routing itself makes no model requests.",
            "",
        ]
    if data["schema"] == CACHE_SCHEMA:
        lines += [
            "## Generation prefix cache",
            "",
            f"Execution source: {_cell(data['generation_execution_source'])}.",
            "The first attempt records ordering. Provider cache state before it is unknown.",
            "Offline cache evidence verifies software behavior only.",
            "",
        ]
        for sid, value in as_object(data["aggregates"]).items():
            cache = as_object(as_object(value)["cache"])
            hits = as_object(cache["hit_rate"])
            fraction = as_object(cache["cache_read_fraction"])
            lines.append(
                f"- {_cell(sid)}: {cache['attempted']}/{cache['scheduled']} attempts, "
                f"{hits['hits']}/{hits['known']} observed reads ({hits['unknown']} unknown), "
                f"{fraction['read_tokens']}/{fraction['logical_input_tokens']} read tokens "
                f"over {fraction['complete_attempts']} complete partitions."
            )
        lines.append("")
    lines += ["## Strategy differences", ""]
    lines += ["- " + _cell(item) for item in as_array(experiment["strategy_differences"])]
    columns = [
        "Question",
        "Strategy",
        "Status",
        "Outcome",
        "Answer",
        "Span coverage",
        "End-to-end ms",
        "Prompt tokens",
        "Completion tokens",
        "Generation cost",
    ]
    if data["schema"] == CACHE_SCHEMA:
        columns.extend(("Cache activity", "Prefix attempt", "Ordinary / write / read tokens"))
    if hybrid:
        columns.extend(
            (
                "Effective route",
                "Routing reason",
                "Full estimate + reserve",
                "Chosen budget",
                "Routing ms",
                "Retrieval ms",
                "Delivered references",
            )
        )
        if not has_dense:
            columns.append("Generation ms")
        if as_object(data["retention"])["delivered_context"] == "full_text":
            columns.append("Retained context")
    if passage_evidence:
        columns.extend(("Document coverage", "Passage coverage", "Category"))
    if has_dense:
        columns.extend(
            ("Query embed ms", "Search ms", "Generation ms", "Embed tokens", "Embed cost")
        )
    if v5:
        columns.extend(("Candidate pool", "Selected chunks", "Redundant bytes", "Retrieval ms"))
    lines += [
        "",
        "## Per-question observations",
        "",
        "| " + " | ".join(columns) + " |",
        "|" + "---|" * len(columns),
    ]
    evaluations = {
        (as_object(e)["question_id"], as_object(e)["strategy_id"]): as_object(e)
        for e in as_array(data["evaluation"])
    }
    for raw in as_array(data["observations"]):
        o = as_object(raw)
        e = evaluations[(o["question_id"], o["strategy_id"])]
        evidence = as_object(e["evidence"])
        times, tokens = as_object(o["timings"]), as_object(o["tokens"])
        total = as_object(as_object(o["cost"])["total"])
        price = (
            _measurement(total)
            + " "
            + _cell(total.get("currency", ""))
            + " "
            + _cell(total.get("completeness", ""))
        )
        cells = [
            _cell(o["question_id"]),
            _cell(o["strategy_id"]),
            _cell(o["status"]),
            _cell(e["outcome"]),
            _cell(o.get("answer", "unavailable")),
            _cell(evidence.get("coverage", evidence.get("origin"))),
            _measurement(times["end_to_end_ms"]),
            _measurement(tokens["prompt"]),
            _measurement(tokens["completion"]),
            price,
        ]
        if data["schema"] == CACHE_SCHEMA:
            cache = as_object(o["cache"])
            usage = as_object(cache["usage"])
            cells.extend(
                (
                    _cell(cache["activity"]),
                    _cell(cache["attempt"] if cache["attempt"] is not None else "not applicable"),
                    " / ".join(
                        _cell(usage[key] if usage[key] is not None else "unknown")
                        for key in ("ordinary", "write", "read")
                    ),
                )
            )
        if hybrid:
            routing = as_object(o.get("routing", {}))
            budget = as_object(o["budget_check"])
            delivered = as_object(o["delivered_context"])
            cells.extend(
                (
                    _cell(routing.get("route", "no decision" if routing else "not applicable")),
                    _cell(routing.get("reason", "not applicable")),
                    _cell(
                        routing.get(
                            "full_context_total_tokens",
                            "unavailable" if routing else "not applicable",
                        )
                    ),
                    _cell(
                        f"{budget['estimated_prompt_tokens']} + {budget['max_output_tokens']} / "
                        f"{budget['context_window_tokens']} "
                        f"({'fits' if budget['compatible'] else 'incompatible'})"
                    )
                    if "compatible" in budget
                    else _detail(budget),
                    _detail(times["routing_ms"]) if routing else "not applicable",
                    _detail(times["retrieval_ms"]),
                    _cell(canonical(delivered["segments"])),
                )
            )
            if not has_dense:
                cells.append(_detail(times["generation_ms"]))
            if as_object(data["retention"])["delivered_context"] == "full_text":
                cells.append(_cell(delivered.get("text", "unavailable")))
        if passage_evidence:
            for name in ("document_coverage", "passage_coverage"):
                metric = as_object(e[name])
                if "value" in metric:
                    cells.append(
                        f"{_cell(metric['delivered_count'])}/{_cell(metric['gold_count'])}"
                    )
                else:
                    cells.append(_detail(metric))
            cells.append(_cell(as_object(e["reference"])["category"]))
        if has_dense:
            query = as_object(o["embedding"])
            cells.extend(
                [
                    _detail(times[name]) if name in times else "not applicable"
                    for name in ("query_embedding_ms", "similarity_search_ms", "generation_ms")
                ]
            )
            cells.extend(
                _detail(query[name]) if name in query else "not applicable"
                for name in ("tokens", "cost")
            )
        if v5:
            trace = as_object(o["trace"])
            if "stages" in trace:
                pool_n = len(as_array(trace.get("candidate_pool", [])))
                sel_n = len(as_array(trace.get("selected", [])))
                red_b = (
                    as_object(trace["context_redundancy"]).get(
                        "redundant_selected_utf8_bytes", "unavailable"
                    )
                    if "context_redundancy" in trace
                    else "unavailable"
                )
            else:
                pool_n = 0
                sel_n = 0
                red_b = "unavailable"
            cells.extend(
                (
                    _cell(pool_n),
                    _cell(sel_n),
                    _cell(red_b),
                    _detail(times["retrieval_ms"]),
                )
            )
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Failures, incompatibility and interruption", ""]
    failures = [
        as_object(v)
        for v in as_array(data["observations"])
        if as_object(v)["status"] != "completed"
    ]
    lines += [
        f"- {_cell(o['question_id'])} / {_cell(o['strategy_id'])}: "
        f"{_cell(o['status'])}; {_cell(o['reason'])}"
        for o in failures
    ] or ["None."]
    lines += [
        "",
        "## Measurements and populations",
        "",
        "Correct outcome rate = (correct + justified abstention) / completed; "
        "answerable correctness = correct / completed answerable. Failed or interrupted "
        "executions receive no answer score.",
        "Span coverage = delivered gold quotes / gold quotes, after whitespace "
        "collapsing within a segment of the same document. Evidence mean includes "
        "applicable numeric observations, including valid zeros and failed requests; "
        "interruption is excluded.",
        "Successful latency summaries describe completed requests. All-attempt time "
        "sums include measured failed/incompatible/interrupted work; preparation is "
        "separate. Timing components overlap and must not be added together. End-to-end "
        "spans context construction through response or terminal failure; generation "
        "spans the provider call; retrieval spans ranking. Evaluation time is excluded.",
        "Token estimates use ceil(UTF-8 bytes/4); prompt estimates sum the two "
        "separately rounded rendered messages. Context size is separate. Provider "
        "framing is omitted. Offline-reported counts are fixture word counts, never "
        "real model usage. Unsent size estimates are excluded from consumption.",
        "Cost = applicable tokens × supplied per-million price / 1,000,000. It is a "
        "calculated estimate, not billing; missing components make totals partial. Even "
        "complete generation-token totals exclude preparation, retrieval "
        "infrastructure, evaluation and other unmodeled experiment costs.",
        "The following per-strategy aggregates disclose formulas, units, sample sizes, "
        "ratio denominators, included observation pairs, excluded counts, origin "
        "splits, missing cost components and pricing basis:",
        "",
        "```json",
        canonical(data["aggregates"]),
        "```",
        "",
        "## Configuration and retention",
        "",
        "Effective configuration (no credentials or output paths):",
        "",
        "```json",
        canonical(experiment["effective_config"]),
        "```",
        "",
        "Retention: " + canonical(data["retention"]),
        "",
        "Results retain generated answers and evaluator references and may reveal "
        "sensitive corpus content. Full delivered text is retained only when explicitly "
        "authorized; otherwise references reconstruct it from the identified dataset. "
        "Review before sharing.",
        "",
        "## Limitations",
        "",
    ]
    if has_dense:
        lines.extend(
            [
                "- Corpus embedding is counted once in preparation. Query embedding and exact "
                "cosine search are timed separately. Vectors are kept only for the current run.",
                "- Embedding tokens are reported by the provider or estimated per submitted input "
                "using ceil(UTF-8 bytes/4). Embedding costs use only the configured input price. "
                "Generation costs are separate. Fixture estimates are illustrative.",
            ]
        )
    if passage_evidence:
        lines.append(
            "- Document coverage is the number of distinct gold documents with any delivered "
            "passage divided by distinct gold documents. Passage coverage is delivered gold "
            "passages divided by distinct gold passages. Reported means use the applicable "
            "per-observation ratios. Unanswerable questions have no applicable coverage."
        )
    lines += ["- " + _cell(value) for value in as_array(data["limitations"])]
    return "\n".join(lines) + "\n"


def terminal_label(text: str) -> str:
    return "".join(
        ascii(c)[1:-1] if unicodedata.category(c) in {"Cc", "Cf", "Zl", "Zp"} else c for c in text
    )


def _label(value: Json) -> str:
    return "".join(
        f"&#{ord(c)};" if c in string.punctuation else c for c in terminal_label(str(value))
    )


def _exclusion_label(measure: dict[str, Json]) -> str:
    return ", ".join(
        f"{item['state']}/{item['reason']}={item['count']}"
        for item in map(as_object, as_array(measure.get("exclusions", [])))
    )


def _summary_line(key: str, value: Json) -> str:
    measure = as_object(value)
    detail = (
        f"{as_number(measure['value']):.6g}"
        if "value" in measure
        else f"{measure['state']} ({measure['reason']})"
    )
    exclusions = _exclusion_label(measure)
    denominator = measure.get("denominator", measure.get("eligible_rows"))
    return f"- {key}: {detail}, n={denominator}/{measure['population']}" + (
        f"; excluded {exclusions}" if exclusions else ""
    )


def render_evaluation_report(artifact: "EvaluationArtifact") -> str:
    """Render a concise, presentation-safe report of validated derived measurements."""
    data = artifact.to_dict()
    source = as_object(data["source"])
    profile = as_object(data["profile"])
    dataset = as_object(data["dataset"])
    methods = as_object(data["methods"])
    lines = [
        "# Contextra offline evaluation",
        "",
        f"Source run: {_label(source['run_id'])} ({_label(source['schema'])}).",
        f"Source SHA-256: {_label(source['sha256'])}.",
        f"Dataset: {_label(dataset['dataset_id'])} / {_label(dataset['version'])}; "
        f"digest {_label(dataset['fingerprint'])}.",
        f"Reference profile: {_label(profile['profile_id'])} revision {profile['revision']}; "
        f"digest {_label(profile['fingerprint'])}.",
        "- Methods: " + ", ".join(_label(v) for v in methods.values()),
        "",
        "Component matches indicate lexical presence. Negation, role reversal, contradictions "
        "and irrelevant mentions can match. Retrieval uses annotated relevance at configured k; "
        "short fully relevant lists can have precision below 1. Full Context supplies no ranks. "
        "An attempted request does not prove provider receipt. Actual attribution is unavailable. "
        "Offline fixtures verify software behavior. Evaluation made no new generation requests "
        "or charges.",
        "",
    ]
    for summary in map(as_object, as_array(data["summaries"])):
        route = f" / {_label(summary['effective_route'])}" if summary["effective_route"] else ""
        lines += [f"## {_label(summary['strategy_id'])}{route}", ""]
        population = as_object(summary["population"])
        lines.append(
            f"Configured {population['configured']}, completed {population['completed']}, "
            f"completed answerable {population['completed_answerable']}."
        )
        lines.append(
            "- Outcomes: "
            + ", ".join(f"{k}={v}" for k, v in as_object(population["outcome_counts"]).items())
        )
        lines.append(
            "- Status counts: "
            + ", ".join(f"{k}={v}" for k, v in as_object(population["status_counts"]).items())
        )
        if "no_reached_route" in population:
            lines.append(f"- No reached route: {population['no_reached_route']}")
        for key, value in as_object(summary["rates"]).items():
            lines.append(_summary_line(key, value))
        ranking = as_object(summary["ranking"])
        if ranking["state"] != "measured":
            lines.append(_summary_line("ranking", ranking))
        else:
            for cutoff in map(as_object, as_array(ranking["by_cutoff"])):
                for metric in ("mean_recall", "mean_precision_fixed_k", "mrr"):
                    lines.append(_summary_line(f"{metric}@{cutoff['k']}", cutoff[metric]))
        for key, value in as_object(summary["evidence"]).items():
            lines.append(_summary_line(f"delivered {key} coverage", value))
        comparison = as_object(summary["delivery_comparison"])
        if comparison["state"] == "measured":
            missing = comparison["returned_gold_missing_from_delivery_count"]
            line = (
                f"- Retrieval-to-delivery: {comparison['returned_gold_count']} returned gold, "
                f"{comparison['delivered_gold_count']} delivered gold, "
                f"{missing} returned and undelivered across "
                f"{comparison['eligible_rows']}/{comparison['population']} rows."
            )
            excluded = _exclusion_label(comparison)
            lines.append(line + (f" Excluded {excluded}." if excluded else ""))
        else:
            lines.append(_summary_line("retrieval-to-delivery", comparison))
        if "sufficiency" in summary:
            suf = as_object(summary["sufficiency"])
            lines.append(_summary_line("evidence sufficiency rate", suf["sufficiency_rate"]))
            lines.append(
                _summary_line("best-route group coverage", suf["best_route_group_coverage_mean"])
            )
            joint = as_object(suf["joint_outcomes"])
            j_counts = as_object(joint["counts"])
            lines.append(
                "- Joint outcomes (correct/incorrect vs sufficient/insufficient, "
                f"n={joint['denominator']}/{joint['population']}): "
                f"correct_sufficient={j_counts['correct_sufficient']}, "
                f"correct_insufficient={j_counts['correct_insufficient']}, "
                f"incorrect_sufficient={j_counts['incorrect_sufficient']}, "
                f"incorrect_insufficient={j_counts['incorrect_insufficient']}"
            )
            lines.append(
                _summary_line("correctness | sufficient", joint["correctness_given_sufficient"])
            )
            lines.append(
                _summary_line("correctness | insufficient", joint["correctness_given_insufficient"])
            )
        lines.append("")
    lines += [
        "## Observation keys",
        "",
        "| Question | Strategy | Status | Original eval-v1 | Expanded outcome |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in map(as_object, as_array(data["rows"])):
        values = (
            _label(row[k])
            for k in (
                "question_id",
                "strategy_id",
                "status",
                "legacy_outcome",
                "outcome",
            )
        )
        lines.append("| " + " | ".join(values) + " |")
    lines += [
        "",
        "See the matching rows in evaluation.json for component flags, rank counts, "
        "delivery fractions and per-measure applicability.",
        "",
    ]
    return "\n".join(lines)


def _format_econ_cost(cost_obj: dict[str, Json]) -> str:
    state = _label(cost_obj["state"])
    currency = _label(cost_obj["currency"])
    parts = [f"state={state}", f"currency={currency}"]
    if cost_obj.get("complete_total") is not None:
        parts.append(f"complete_total={_label(cost_obj['complete_total'])}")
    if cost_obj.get("known_subtotal") is not None:
        parts.append(f"known_subtotal={_label(cost_obj['known_subtotal'])}")
    if cost_obj.get("zero_origin") is not None:
        parts.append(f"zero_origin={_label(cost_obj['zero_origin'])}")
    if cost_obj.get("reason") is not None:
        parts.append(f"reason={_label(cost_obj['reason'])}")
    missing = as_array(cost_obj.get("missing_reasons", []))
    if missing:
        parts.append(
            "missing="
            + ", ".join(
                f"{_label(as_object(m)['reason'])}:{as_object(m)['count']}" for m in missing
            )
        )
    return "; ".join(parts)


def _opt_label(value: Json, default: str = "none") -> str:
    return _label(value) if value is not None else default


def render_economics_report(artifact: "EconomicsArtifact") -> str:
    """Render a presentation-safe Markdown report for a validated ``EconomicsArtifact``."""
    from .economics import EconomicsArtifact, _snapshot

    if type(artifact) is not EconomicsArtifact:
        raise EconomicsError("economics: invalid artifact object")
    try:
        _snapshot(artifact)
        data = artifact.to_dict()
    except (AttributeError, ValueError, TypeError):
        raise EconomicsError("economics: invalid artifact object") from None

    methods = as_object(data["methods"])
    source = as_object(data["source"])
    dataset = as_object(data["dataset"])
    prov = as_object(data["execution_provenance"])
    provider = as_object(prov["provider"])
    embedding = as_object(prov["embedding"]) if prov["embedding"] is not None else None
    orig_pricing = as_object(prov["original_pricing_provenance"])
    pricing = as_object(data["pricing"])
    binding = as_object(data["evaluation_binding"])

    basis_kind = pricing["basis_kind"]
    basis_notice = (
        "Schedule is `uniform_hypothetical`: uniform modeled rates across architectures, "
        "not provider billing or real-world TCO."
        if basis_kind == "uniform_hypothetical"
        else "Schedule is `provider_model_bound`: modeled rates bound to declared provider/model "
        "targets, not actual billing or real-world TCO."
    )
    excl_cats = ", ".join(_label(c) for c in as_array(pricing["excluded_categories"])) or "none"
    excl_trigs = ", ".join(_label(t) for t in as_array(pricing["excluded_triggers"])) or "none"

    whole_summaries = [
        as_object(s) for s in as_array(data["summaries"]) if as_object(s)["effective_route"] is None
    ]
    configured_qs = (
        as_object(whole_summaries[0]["population"])["configured"]
        if whole_summaries
        else len({row["question_id"] for row in map(as_object, as_array(data["rows"]))})
    )
    gen_exec_source = (
        "offline_fixture"
        if provider["kind"] == "offline"
        else "simulated_transport"
        if provider["simulated"] is True
        else "endpoint"
    )
    emb_exec_source: str | None = None
    if embedding is not None:
        raw_emb_source = embedding.get("execution_source")
        if isinstance(raw_emb_source, str):
            emb_exec_source = raw_emb_source
        elif embedding["kind"] in {"openrouter", "perplexity"}:
            emb_exec_source = (
                "simulated_transport" if embedding["simulated"] is True else "endpoint"
            )
        else:
            emb_exec_source = "offline_fixture" if embedding["simulated"] is True else "endpoint"

    lines = [
        "# Contextra offline workload economics",
        "",
        f"Source run: {_label(source['run_id'])} ({_label(source['schema'])}).",
        f"Source SHA-256: {_label(source['sha256'])}.",
        f"Dataset: {_label(dataset['dataset_id'])} / {_label(dataset['version'])}; "
        f"digest {_label(dataset['fingerprint'])}; questions={configured_qs}.",
        f"Methods: economics={_label(methods['economics_method'])}, "
        f"arithmetic={_label(methods['arithmetic'])}, "
        f"ledger_model={_label(methods['ledger_model'])}, "
        f"completeness={_label(methods['completeness'])}, "
        f"evaluator={_label(methods['evaluator'])}, "
        f"normalization={_label(methods['normalization'])}, "
        f"abstention={_label(methods['abstention'])}, "
        f"evaluation_source={_label(methods['evaluation_source'])}.",
        "",
        "## Pricing schedule and binding",
        "",
        f"- Pricing: {_label(pricing['pricing_id'])} v{_label(pricing['version'])}; "
        f"currency={_label(pricing['currency'])}; basis_kind={_label(basis_kind)}; "
        f"fingerprint={_label(pricing['fingerprint'])}.",
        f"- Basis description: {_label(pricing['basis_description'])}.",
        f"- Excluded categories: {excl_cats}.",
        f"- Excluded triggers: {excl_trigs}.",
        f"- Pricing assumption: {basis_notice} Non-overlap assumed across modeled "
        "fixed and variable categories.",
        "- Fixed-charge provenance: fixed preparation and declared infrastructure entries carry "
        "`modeled_assumption` provenance when modeled, distinct from "
        "`observed_or_estimated_usage` token entries.",
    ]
    raw_bindings = pricing.get("bindings")
    if raw_bindings is not None:
        bindings_obj = as_object(raw_bindings)
        target_parts: list[str] = []
        if "generation" in bindings_obj:
            gen_target = as_object(bindings_obj["generation"])
            target_parts.append(
                f"generation={_label(gen_target['provider_kind'])}/{_label(gen_target['model'])} "
                "(active)"
            )
        if "embedding" in bindings_obj:
            emb_target = as_object(bindings_obj["embedding"])
            emb_state = (
                "active" if embedding is not None else "declared in pricing; unused in workload"
            )
            target_parts.append(
                f"embedding={_label(emb_target['provider_kind'])}/{_label(emb_target['model'])} "
                f"({emb_state})"
            )
        if target_parts:
            lines.append("- Declared pricing bindings: " + "; ".join(target_parts) + ".")
    lines.append(f"- Evaluation binding: evaluator={_label(binding['evaluator'])}.")
    if binding.get("profile") is not None:
        prof = as_object(binding["profile"])
        lines.append(
            f"- Profile: {_label(prof['schema'])} / {_label(prof['profile_id'])} "
            f"rev {prof['revision']} ({_label(prof['fingerprint'])})."
        )
    if binding.get("evaluation_artifact") is not None:
        ev = as_object(binding["evaluation_artifact"])
        lines.append(
            f"- Evaluation artifact: {_label(ev['schema'])} ({_label(ev['content_sha256'])})."
        )

    lines += [
        "",
        "## Execution provenance",
        "",
        f"- Provider: kind={_label(provider['kind'])}, name={_label(provider['name'])}, "
        f"model={_label(provider['model'])}, label={_label(provider['label'])}, "
        f"simulated={provider['simulated']}, "
        f"generation_execution_source={_label(gen_exec_source)}.",
    ]
    if embedding is not None:
        mode_part = (
            f"mode={_opt_label(embedding.get('mode'))}, "
            if embedding.get("mode") is not None
            else ""
        )
        lines.append(
            f"- Embedding: kind={_label(embedding['kind'])}, "
            f"{mode_part}"
            f"requested={_label(embedding['requested_model'])}, "
            f"resolved={_opt_label(embedding['resolved_model'])}, "
            f"fixture={embedding['fixture']}, simulated={embedding['simulated']}, "
            f"embedding_execution_source={_label(emb_exec_source)}."
        )
    gen_orig_id = _opt_label(orig_pricing["generation_pricing_id"])
    emb_orig_id = _opt_label(orig_pricing["embedding_pricing_id"])
    lines += [
        f"- Original pricing provenance (non-additive reference only): "
        f"generation_pricing_id={gen_orig_id}, "
        f"embedding_pricing_id={emb_orig_id}, "
        f"any_saved_cost_present={orig_pricing['any_saved_cost_present']}. "
        "Saved result cost records are never added to derived economics.",
        "- Measurement disclosure: attempt_is_local — attempted requests do not confirm provider "
        "processing or billing; offline fixtures reflect synthetic or test execution only; "
        "lexical evaluation is not semantic accuracy.",
        "",
        "## Strategy and route summaries",
        "",
    ]

    for summary in map(as_object, as_array(data["summaries"])):
        route = (
            f" / route={_label(summary['effective_route'])}"
            if summary["effective_route"] is not None
            else ""
        )
        lines.append(f"### {_label(summary['strategy_id'])}{route}")
        lines.append("")
        pop = as_object(summary["population"])
        lines.append(
            f"- Population: configured={pop['configured']}, completed={pop['completed']}, "
            f"successful={pop['successful_count']}"
            + (f", no_reached_route={pop['no_reached_route']}" if "no_reached_route" in pop else "")
            + "."
        )
        lines.append(
            "- Status counts: "
            + ", ".join(f"{_label(k)}={v}" for k, v in as_object(pop["status_counts"]).items())
        )
        lines.append(
            "- Outcome counts: "
            + ", ".join(f"{_label(k)}={v}" for k, v in as_object(pop["outcome_counts"]).items())
        )
        cfg_cnt = pop["configured"]
        cmp_cnt = pop["completed"]
        if isinstance(cfg_cnt, int) and isinstance(cmp_cnt, int) and cmp_cnt < cfg_cnt:
            noncompleted = cfg_cnt - cmp_cnt
            lines.append(
                f"- Noncompleted observations: {noncompleted} of {cfg_cnt} configured "
                "did not complete and remain reflected in workload population and costs."
            )
        if summary["effective_route"] is None:
            cost_obj = as_object(summary["cost"])
            cps_obj = as_object(summary["cps"])
            lines.append(f"- Total cost: {_format_econ_cost(cost_obj)}")
            lines.append(
                "- Cost by category: "
                + "; ".join(
                    f"{_label(cat)}({_format_econ_cost(as_object(sub))})"
                    for cat, sub in as_object(cost_obj["by_category"]).items()
                )
            )
            cps_missing = as_array(cps_obj.get("missing_reasons", []))
            cps_val = _opt_label(cps_obj["value"], "null")
            cps_num = _opt_label(cps_obj["numerator_cost"], "null")
            lines.append(
                f"- CPS: state={_label(cps_obj['state'])}, "
                f"value={cps_val}, numerator={cps_num}, "
                f"denominator_successes={cps_obj['denominator_successes']}, "
                f"reason={_opt_label(cps_obj['reason'])}"
                + (
                    ", missing="
                    + ", ".join(
                        f"{_label(as_object(m)['reason'])}:{as_object(m)['count']}"
                        for m in cps_missing
                    )
                    if cps_missing
                    else ""
                )
                + "."
            )
            if "hybrid_reconciliation" in summary:
                rec = as_object(summary["hybrid_reconciliation"])
                unalloc = _format_econ_cost(as_object(rec["unallocated_strategy"]))
                unreached = _format_econ_cost(as_object(rec["unreached_observations"]))
                lines.append("- Hybrid reconciliation (disjoint union; no per-route CPS):")
                lines.append(f"  - unallocated_strategy: {unalloc}")
                for rname, rcost in as_object(rec["reached_routes"]).items():
                    lines.append(
                        f"  - reached_route {_label(rname)}: {_format_econ_cost(as_object(rcost))}"
                    )
                lines.append(f"  - unreached_observations: {unreached}")
        else:
            var_cost = _format_econ_cost(as_object(summary["variable_cost"]))
            lines.append(f"- Variable cost (no route CPS): {var_cost}")
        lines.append("")

    lines += [
        "## Ledger components",
        "",
        "| Strategy | Question | Scope | Category | Trigger | Origin | Source | "
        "Provenance | State | Amount | Known | Reason |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for entry in map(as_object, as_array(data["ledger"])):
        cells = [
            _label(entry["strategy_id"]),
            _label(entry["question_id"]) if entry["question_id"] is not None else "strategy",
            _label(entry["scope"]),
            _label(entry["category"]),
            _label(entry["trigger"]) if entry["trigger"] is not None else "none",
            _label(entry["quantity_origin"]) if entry["quantity_origin"] is not None else "none",
            _label(entry["execution_source"]) if entry["execution_source"] is not None else "none",
            _label(entry["provenance_kind"]),
            _label(entry["state"]),
            _label(entry["amount"]) if entry["amount"] is not None else "null",
            _label(entry["known_amount"]) if entry["known_amount"] is not None else "null",
            _label(entry["reason"]) if entry["reason"] is not None else "none",
        ]
        lines.append("| " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Observations",
        "",
        "| Question | Strategy | Route | Status | Outcome | Successful | Cost |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in map(as_object, as_array(data["rows"])):
        lines.append(
            "| "
            + " | ".join(
                [
                    _label(row["question_id"]),
                    _label(row["strategy_id"]),
                    _label(row["effective_route"])
                    if row["effective_route"] is not None
                    else "none",
                    _label(row["status"]),
                    _label(row["outcome"]),
                    _label(row["successful"]),
                    _format_econ_cost(as_object(row["cost"])),
                ]
            )
            + " |"
        )

    if "observed_cost_prefix" in data:
        lines += [
            "",
            "## Cumulative scheduled observation costs",
            "",
            "Includes observation-owned modeled charges. Strategy-owned costs appear above.",
            "",
            "| Strategy | Scheduled through N | Known subtotal | Complete total | Incomplete |",
            "|---|---:|---:|---:|---:|",
        ]
        for sid, prefix in as_object(data["observed_cost_prefix"]).items():
            for value in as_array(prefix):
                point = as_object(value)
                lines.append(
                    f"| {_label(sid)} | {point['scheduled']} | "
                    f"{_label(point['known_subtotal'])} | {_label(point['complete_total'])} | "
                    f"{point['incomplete_observations']} |"
                )
    lines += ["", "## Limitations", ""]
    lines.extend("- " + _label(item) for item in as_array(data["limitations"]))
    lines.append("")
    return "\n".join(lines)
