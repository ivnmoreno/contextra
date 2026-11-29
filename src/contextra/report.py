"""Markdown rendering of results only; no execution or evaluation."""

import html

from .jsonio import Json, as_array, as_object, canonical
from .results import ExperimentResult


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


def render_report(result: ExperimentResult) -> str:
    data = result.to_dict()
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
        lines += [
            "**Deterministic offline test provider. These results verify software behavior "
            "only; they are not evidence of real model performance or billing.**",
            "",
        ]
    embedding = as_object(data.get("embedding", {}))
    has_dense = "kind" in embedding
    passage_evidence = as_object(experiment["methods"]).get("evidence_coverage") == "doc-passage-v1"
    if has_dense:
        preparation = as_object(data["embedding_preparation"])
        prep_timings = as_object(data["embedding_preparation_timings"])
        lines.extend(
            [
                "## Dense RAG",
                "",
                f"Embedding provider: {_cell(embedding['kind'])}. "
                f"Requested model: {_cell(embedding['requested_model'])}. "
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
                "Dense RAG uses vector similarity. "
                "Hybrid knowledge delivery is outside this comparison.",
                "The results describe one workload and model pairing.",
                "",
            ]
        )
        if embedding["fixture"]:
            lines.extend(
                [
                    "**Deterministic offline embedding fixture. Similarities exercise the software "
                    "and do not measure semantic quality.**",
                    "",
                ]
            )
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
    if passage_evidence:
        columns.extend(("Document coverage", "Passage coverage", "Category"))
    if has_dense:
        columns.extend(
            ("Query embed ms", "Search ms", "Generation ms", "Embed tokens", "Embed cost")
        )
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
