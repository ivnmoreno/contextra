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
    lines += ["## Strategy differences", ""]
    lines += ["- " + _cell(item) for item in as_array(experiment["strategy_differences"])]
    lines += [
        "",
        "## Per-question observations",
        "",
        "| Question | Strategy | Status | Outcome | Answer | Span coverage | End-to-end "
        "ms | Prompt tokens | Completion tokens | Generation cost |",
        "|---|---|---|---|---|---|---|---|---|---|",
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
    lines += ["- " + _cell(value) for value in as_array(data["limitations"])]
    return "\n".join(lines) + "\n"
