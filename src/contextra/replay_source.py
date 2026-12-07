"""Exact-byte admission and verified facts from historical result contracts."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from .accounting import prompt_estimate
from .cache import CACHE_METHOD, CACHE_SCHEMA
from .config import ExperimentConfig
from .dataset import Dataset, QuestionAnnotation
from .embeddings import EmbeddingRequest, OfflineEmbeddingProvider
from .evaluation import answer_evaluation, evaluate
from .jsonio import (
    MAX_ECONOMIC_ID_CHARS,
    MAX_JSON_DEPTH,
    MAX_LEDGER_ENTRIES,
    MAX_REPORTING_DEPTH,
    EconomicsError,
    EvaluationError,
    Json,
    _check_economic_id,
    _check_projected_ledger_count,
    _loads_bounded_economics_json,
    _validate_strict_tree,
    as_array,
    as_number,
    as_object,
    as_string,
    bounded_json,
    canonical,
    fields,
    fingerprint,
    nonempty,
)
from .passages import Passage, segment
from .reference_profile import DatasetIdentity
from .results import (
    HYBRID_SCHEMA,
    METHODS,
    _safe_read_result_bytes,
    _v3_budget,
    _validate_result,
)
from .retrieval import normalize_vector, rank_dense, tokenize
from .retrieval_treatments import (
    MAX_V5_ARTIFACT_BYTES,
    RESULT_V5_SCHEMA,
    ChunkRecord,
    build_chunk_manifest,
    build_lexical_index,
    canonical_manifest_entry_order,
    check_v5_corpus_bounds,
    compute_span_totals,
    fuse_rrf,
    manifest_index_sha256,
    rank_lexical_index,
    rerank_candidates,
    summarize_manifest_redundancy,
)
from .strategies import (
    DENSE_METHOD,
    HYBRID_POLICY,
    Segment,
    _render_chunks,
    render_user,
    render_user_prefix,
)

ObservationKey = tuple[str, str]


@dataclass(frozen=True, slots=True)
class SourceIdentity:
    schema: str
    run_id: str
    sha256: str
    deterministic_content_sha256: str

    def to_dict(self) -> dict[str, Json]:
        return {
            "schema": self.schema,
            "run_id": self.run_id,
            "sha256": self.sha256,
            "deterministic_content_sha256": self.deterministic_content_sha256,
        }


@dataclass(frozen=True, slots=True)
class SavedRanking:
    cutoff: int
    selected: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ReplayObservation:
    key: ObservationKey
    status: str
    request_attempted: bool
    answer: str | None
    annotation: QuestionAnnotation
    effective_route: str | None
    legacy_outcome: str
    ranking: SavedRanking | None
    ranking_reason: str
    delivered_segments: tuple[Segment, ...] | None
    candidate_segments: tuple[Segment, ...] | None = None
    selected_plan_segments: tuple[Segment, ...] | None = None


@dataclass(frozen=True, slots=True)
class ReplaySource:
    identity: SourceIdentity
    dataset: DatasetIdentity
    strategies: tuple[str, ...]
    observations: tuple[ReplayObservation, ...]
    passages: dict[str, Passage]
    dense_scores_verified: bool | None = None


def _key(row: dict[str, Json]) -> ObservationKey:
    return as_string(row["question_id"]), as_string(row["strategy_id"])


def _require(condition: bool) -> None:
    if not condition:
        raise ValueError("inconsistent historical result facts")


def _original_answer(
    row: dict[str, Json], evaluation: dict[str, Json], annotation: QuestionAnnotation
) -> tuple[str, bool, str | None]:
    status = as_string(row["status"])
    attempted = row["request_attempted"] is True
    answer = as_string(row["answer"]) if "answer" in row else None
    _require(answer is None or attempted)
    if status in {"incompatible", "skipped"}:
        _require(not attempted)
    expected: dict[str, Json] = {
        "answerable": annotation.answerable,
        "expected_answers": list(annotation.expected_answers),
        "gold_quotes": [e.to_dict() for e in annotation.evidence],
    }
    if annotation.category is not None:
        expected["category"] = annotation.category
    _require(canonical(evaluation["reference"]) == canonical(expected))
    if status == "completed":
        if not attempted or answer is None:
            raise ValueError("completed without an attempted answer")
        scored = answer_evaluation(answer, annotation.answerable, annotation.expected_answers)
        _require(all(canonical(evaluation[key]) == canonical(val) for key, val in scored.items()))
    else:
        _require(evaluation["outcome"] == "not_evaluated")
        _require("abstained" not in evaluation and "answer_score" not in evaluation)
        nonempty(evaluation["reason"])
    return status, attempted, answer


def _check_original_budget(row: dict[str, Json], config: dict[str, Json]) -> None:
    status = row["status"]
    attempted = row["request_attempted"] is True
    if "budget_check" not in row:
        _require(not attempted and status not in {"completed", "incompatible"})
        return
    budget = as_object(row["budget_check"])
    if "estimated_prompt_tokens" not in budget:
        fields(budget, {"origin", "reason"})
        _require(budget["origin"] in {"not_applicable", "unavailable"})
        nonempty(budget["reason"])
        _require(not attempted and status not in {"completed", "incompatible"})
        return

    window = _count(as_object(config["budget"])["context_window_tokens"])
    output = _count(as_object(config["generation"])["max_output_tokens"])
    _require(0 < output < window and status != "skipped")
    _v3_budget(row, window, output)  # The finalized chosen-budget fields are shared.
    if budget["compatible"] is False:
        _require(status in {"incompatible", "interrupted"})
    trace = as_object(row.get("trace", {}))
    if trace.get("origin") in {"unavailable", "not_applicable"}:
        _require(trace.get("reason") not in {"context not built", "ranking did not complete"})


_BM25 = "bm25(k1=1.5,b=0.75)"
_FULL_POLICY = "complete_authorized_corpus"


def _count(value: Json) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("invalid count")
    return value


def _claim(record: dict[str, Json]) -> str | None:
    if record.get("scoring") == _BM25:
        return "lexical_rag"
    if record.get("scoring") == DENSE_METHOD:
        return "dense_rag"
    if record.get("policy") == _FULL_POLICY or (
        record.get("strategy") in ("full_context", "cag")
        and any(
            k in record for k in ("document_order", "documents_delivered", "documents_in_corpus")
        )
    ):
        return "cag" if record.get("strategy") == "cag" else "full_context"
    return None


def _declaration(strategy: str, config: dict[str, Json]) -> dict[str, Json]:
    if strategy in ("full_context", "cag"):
        expected: dict[str, Json] = {"strategy": strategy, "policy": _FULL_POLICY}
        if strategy == "cag":
            expected.update(architecture="full_context", generation_cache_policy="explicit_prefix")
        return expected
    k = _count(as_object(config["rag"])["top_k"])
    _require(k > 0)
    expected = {"strategy": strategy, "top_k": k, "segmentation": "paragraph-v1"}
    if strategy == "lexical_rag":
        return expected | {"tokenizer": "lexical-v1", "scoring": _BM25}
    embedding = as_object(config["embedding"])
    result = expected | {
        "scoring": DENSE_METHOD,
        "document_prefix": embedding["document_prefix"],
        "query_prefix": embedding["query_prefix"],
    }
    if embedding.get("kind") in ("openrouter", "perplexity"):
        result["embedding_mode"] = embedding["mode"]
    return result


def _replay_contract(
    strategy: str,
    route: str | None,
    description: dict[str, Json],
    trace: dict[str, Json],
    config: dict[str, Json],
) -> str | None:
    if strategy == "hybrid":
        _require(route is not None or not trace)
        return route
    desc_claim = _claim(description)
    trace_claim = _claim(trace)
    if desc_claim is None and trace_claim is None:
        return None
    _require(desc_claim == strategy and (not trace or trace_claim == strategy))
    expected = _declaration(strategy, config)
    _require(all(canonical(description.get(k)) == canonical(v) for k, v in expected.items()))
    return "full_context" if strategy == "cag" else strategy


def _completed_ranking(
    contract: str,
    trace: dict[str, Json],
    config: dict[str, Json],
    row: dict[str, Json],
    question: str,
    passages: dict[str, Passage],
) -> SavedRanking:
    expected = _declaration(contract, config)
    specific = (
        {"qualifying_count", "query_tokens"}
        if contract == "lexical_rag"
        else {
            "candidate_count",
            "query_vector_sha256",
        }
    )
    fields(trace, set(expected) | specific | {"ranked", "selected"})
    _require(all(canonical(trace[k]) == canonical(v) for k, v in expected.items()))
    ranked = as_array(trace["ranked"])
    cutoff = _count(trace["top_k"])
    ids: list[str] = []
    previous = float("inf") if contract == "lexical_rag" else 1.0
    lower = 0 if contract == "lexical_rag" else -1
    for rank, record in enumerate(ranked, 1):
        entry = as_object(record)
        fields(entry, {"rank", "passage_id", "score"})
        ids.append(as_string(entry["passage_id"]))
        score = as_number(entry["score"])
        _require(lower <= score <= previous and _count(entry["rank"]) == rank)
        previous = score
    _require(len(ids) == len(set(ids)) and set(ids) <= passages.keys())
    _require(trace["selected"] == ids[:cutoff])
    if contract == "lexical_rag":
        _require(_count(trace["qualifying_count"]) == len(ids))
        _require(trace["query_tokens"] == list(tokenize(question)))
    else:
        query = as_object(row["embedding"])
        _require(
            query["completed"] is True
            and query["query_vector_sha256"] == trace["query_vector_sha256"]
        )
        _require(_count(trace["candidate_count"]) == len(ids) == len(passages))
    return SavedRanking(cutoff, tuple(ids[:cutoff]))


def _verified_delivery(
    raw: Json,
    contract: str | None,
    trace: dict[str, Json],
    ranking: SavedRanking | None,
    documents: dict[str, str],
    passages: dict[str, Passage],
    retain_text: bool,
) -> tuple[Segment, ...] | None:
    delivery = as_object(raw)
    if "text" in delivery:
        _require(retain_text)
        as_string(delivery["text"])
    if "segments" not in delivery:
        return None
    out: list[Segment] = []
    rendered: list[str] = []
    for value in as_array(delivery["segments"]):
        entry = as_object(value)
        fields(entry, {"document_id", "char_start", "char_end", "sha256"}, {"passage_id"})
        doc = as_string(entry["document_id"])
        start, end = _count(entry["char_start"]), _count(entry["char_end"])
        text = documents[doc]
        _require(start <= end <= len(text))
        excerpt = text[start:end]
        digest = hashlib.sha256(excerpt.encode()).hexdigest()
        _require(entry["sha256"] == digest)
        passage_id = as_string(entry["passage_id"]) if "passage_id" in entry else None
        if passage_id is not None:
            passage = passages[passage_id]
            _require(
                (doc, start, end, digest)
                == (
                    passage.document_id,
                    passage.char_start,
                    passage.char_end,
                    passage.sha256,
                )
            )
            rendered.append(
                f"[PASSAGE document={doc} position={passage.position}]\n{excerpt}\n[/PASSAGE]"
            )
        elif contract == "full_context":
            _require(start == 0 and end == len(text))
            rendered.append(f"[DOCUMENT id={doc}]\n{excerpt}\n[/DOCUMENT]")
        out.append(Segment(doc, start, end, digest, passage_id))
    if ranking is not None:
        _require(tuple(s.passage_id for s in out) == ranking.selected)
    if contract == "full_context" and trace:
        _require([s.document_id for s in out] == list(documents))
        _require(all(s.passage_id is None for s in out))
    if (ranking is not None or (contract == "full_context" and trace)) and "text" in delivery:
        _require(delivery["text"] == "\n\n".join(rendered))
    return tuple(out)


def _trace_facts(
    row: dict[str, Json],
    strategy: str,
    route: str | None,
    description: dict[str, Json],
    config: dict[str, Json],
    question: str,
    documents: dict[str, str],
    passages: dict[str, Passage],
    retain_text: bool,
) -> tuple[SavedRanking | None, str, tuple[Segment, ...] | None]:
    trace = as_object(row.get("trace", {}))
    if set(trace) == {"origin", "reason"} and trace["origin"] in {"unavailable", "not_applicable"}:
        as_string(trace["reason"])
        trace = {}
    contract = _replay_contract(strategy, route, description, trace, config)
    ranking = None
    reason = "missing_ranking"
    if contract == "full_context":
        reason = "full_context"
        if trace:
            fields(
                trace, {"strategy", "document_order", "documents_delivered", "documents_in_corpus"}
            )
            _require(trace["strategy"] == ("cag" if strategy == "cag" else "full_context"))
            _require(trace["document_order"] == list(documents))
            _require(
                _count(trace["documents_delivered"])
                == _count(trace["documents_in_corpus"])
                == len(documents)
            )
    elif contract in {"lexical_rag", "dense_rag"} and trace:
        assert contract is not None
        ranking = _completed_ranking(contract, trace, config, row, question, passages)
    elif strategy == "hybrid" and route is None:
        reason = "no_reached_route"
    elif contract is None:
        reason = "unsupported_trace" if trace or not _claim(description) else "missing_ranking"
    elif row["status"] in {"skipped", "failed", "interrupted"} and not row["request_attempted"]:
        retrieval = as_object(as_object(row["timings"])["retrieval_ms"])
        if "value" not in retrieval:
            reason = "ranking_not_completed"
    delivery = _verified_delivery(
        row.get("delivered_context", {}), contract, trace, ranking, documents, passages, retain_text
    )
    _require(row["status"] != "skipped" or (not trace and not delivery and route is None))
    # An empty reference list is only proof of delivery when the trace or the
    # retained context establishes an actual empty submission.
    if (
        delivery == ()
        and ranking is None
        and as_object(row.get("delivered_context", {})).get("text") != ""
    ):
        delivery = None
    return ranking, reason, delivery


def replay_evidence(
    observation: ReplayObservation,
    documents: dict[str, str],
    passages: dict[str, Passage],
) -> dict[str, Json] | None:
    segments = observation.delivered_segments
    if segments is None:
        return None
    slices = tuple(
        (s.document_id, documents[s.document_id][s.char_start : s.char_end]) for s in segments
    )
    return evaluate(
        observation.status,
        None,
        observation.annotation,
        slices,
        observation.request_attempted,
        delivered_segments=segments,
        passages=passages,
    )


def _check_original_evidence(
    observation: ReplayObservation,
    original: dict[str, Json],
    documents: dict[str, str],
    passages: dict[str, Passage],
) -> None:
    annotation = observation.annotation
    applicable = (
        observation.request_attempted
        and observation.status in {"completed", "failed"}
        and bool(annotation.evidence)
    )
    expected = replay_evidence(observation, documents, passages) if applicable else None
    gold_counts = {"evidence": len(annotation.evidence)}
    if annotation.category is not None:
        gold_counts["document_coverage"] = len({part.document_id for part in annotation.evidence})
        gold_counts["passage_coverage"] = len({part.passage_id for part in annotation.evidence})

    for name, gold_count in gold_counts.items():
        stored = as_object(original[name])
        origin = as_string(stored["origin"])
        if not applicable or (expected is None and origin == "unavailable"):
            fields(stored, {"origin", "reason"})
            _require(origin == ("unavailable" if applicable else "not_applicable"))
            nonempty(stored["reason"])
            continue

        ratio_key = "coverage" if name == "evidence" else "value"
        required = {"origin", "gold_count", "delivered_count", ratio_key}
        if name == "evidence":
            required.add("granularity")
            _require(stored["granularity"] == "span")
        fields(stored, required)
        delivered = _count(stored["delivered_count"])
        _require(
            origin == "calculated"
            and _count(stored["gold_count"]) == gold_count
            and delivered <= gold_count
            and as_number(stored[ratio_key]) == delivered / gold_count
        )
        if expected is not None:
            _require(delivered == _count(as_object(expected[name])["delivered_count"]))


def _segments_for_ids(
    chunk_ids: list[str],
    chunks_by_id: dict[str, ChunkRecord],
    *,
    is_canonical_paragraphs: bool,
) -> tuple[Segment, ...]:
    out: list[Segment] = []
    for cid in chunk_ids:
        chunk = chunks_by_id[cid]
        out.append(
            Segment(
                chunk.document_id,
                chunk.char_start,
                chunk.char_end,
                chunk.sha256,
                passage_id=chunk.chunk_id if is_canonical_paragraphs else None,
                chunk_id=None if is_canonical_paragraphs else chunk.chunk_id,
            )
        )
    return tuple(out)


def _read_replay_v5_with_data(
    raw: bytes,
    data: dict[str, Json],
    dataset: Dataset,
    *,
    economics_mode: bool,
    max_entries: int,
    max_id_chars: int,
) -> tuple[ReplaySource, dict[str, Json]]:
    check_v5_corpus_bounds(dataset.corpus, dataset.questions)
    manifest = dataset.manifest.to_dict()
    identity = DatasetIdentity.from_dataset(dataset)
    original_dataset = as_object(data["dataset"])
    binding = identity.to_dict() | {
        "license": manifest["license"],
        "language": manifest["language"],
    }
    _require(all(original_dataset.get(k) == v for k, v in binding.items()))
    questions = [q.id for q in dataset.questions]
    _require(original_dataset["question_ids"] == questions)
    _require(original_dataset["document_count"] == len(dataset.corpus))
    _require(
        original_dataset["document_order_sha256"] == fingerprint([d.id for d in dataset.corpus])
    )

    experiment = as_object(data["experiment"])
    raw_config = as_object(experiment["effective_config"])
    dataset_source = as_object(raw_config["dataset"])
    dataset_path = Path(".") if dataset_source == {"source": "external_directory"} else None
    cfg = ExperimentConfig(canonical(raw_config), dataset_path).validated()
    treatment = cfg.retrieval_treatment
    assert treatment is not None
    strategies = (treatment.strategy_id,)
    run = as_object(data["run"])
    raw_observations = as_array(data["observations"])
    raw_evaluations = as_array(data["evaluation"])
    if economics_mode:
        if len(raw_observations) > max_entries or len(raw_evaluations) > max_entries:
            raise EconomicsError("source: workload exceeds entry limit")
        _check_economic_id(identity.dataset_id, "source", max_chars=max_id_chars)
        _check_economic_id(identity.version, "source", max_chars=max_id_chars)
        _check_economic_id(run["run_id"], "source", max_chars=max_id_chars)
        _check_economic_id(treatment.strategy_id, "source", max_chars=max_id_chars)
        for question_id in questions:
            _check_economic_id(question_id, "source", max_chars=max_id_chars)

    expected_manifest = build_chunk_manifest(dataset.corpus, treatment)
    chunks_by_id = {c.chunk_id: c for c in expected_manifest}
    corpus_order = canonical_manifest_entry_order(expected_manifest)
    ret_prep = as_object(data["retrieval_preparation"])
    saved_manifest = as_array(data["retrieval_manifest"])
    if ret_prep["status"] == "completed" or saved_manifest:
        _require(saved_manifest == [c.to_manifest_dict() for c in expected_manifest])
        _require(
            as_object(data["retrieval_treatment"])["retrieval_index_sha256"]
            == manifest_index_sha256(dataset.fingerprint, expected_manifest, treatment)
        )
        red = summarize_manifest_redundancy(dataset.corpus, expected_manifest)
        _require(
            ret_prep["chunk_count"] == len(expected_manifest)
            and ret_prep["total_chunk_chars"] == red["total_chars"]
            and ret_prep["unique_chunk_chars"] == red["unique_chars"]
            and ret_prep["redundant_chunk_chars"] == red["redundant_chars"]
            and ret_prep["total_chunk_utf8_bytes"] == red["total_utf8_bytes"]
            and ret_prep["unique_chunk_utf8_bytes"] == red["unique_utf8_bytes"]
            and ret_prep["redundant_chunk_utf8_bytes"] == red["redundant_utf8_bytes"]
        )

    lexical_index = (
        build_lexical_index(expected_manifest, treatment.lexical_analyzer)
        if treatment.uses_lexical and treatment.lexical_analyzer is not None
        else None
    )

    dense_scores_verified: bool | None = None
    offline_vectors: tuple[tuple[float, ...], ...] | None = None
    offline_provider: OfflineEmbeddingProvider | None = None
    emb_cfg = as_object(raw_config["embedding"]) if treatment.uses_dense else {}
    if treatment.uses_dense:
        emb_prep = as_object(data["embedding_preparation"])
        emb_identity = as_object(data["embedding"])
        if (
            emb_cfg.get("kind") == "offline"
            and emb_identity.get("execution_source") == "offline_fixture"
        ):
            dense_scores_verified = True
            if emb_prep["status"] == "completed":
                emb_id = cfg.embedding_identity
                offline_provider = OfflineEmbeddingProvider(emb_id)
                doc_prefix = as_string(emb_id.settings["document_prefix"])
                batch_size = int(as_number(emb_id.settings["batch_size"]))
                raw_vecs: list[tuple[float, ...]] = []
                for idx in range(0, len(expected_manifest), batch_size):
                    batch_texts = tuple(
                        doc_prefix + c.text for c in expected_manifest[idx : idx + batch_size]
                    )
                    resp = offline_provider.embed(EmbeddingRequest(emb_id.model, batch_texts, 60.0))
                    raw_vecs.extend(resp.vectors)
                expected_vec_sha = fingerprint(
                    {
                        "method": "embedding-vectors-v1",
                        "dimension": as_object(data["embedding"])["dimension"],
                        "passages": [
                            (c.chunk_id, v)
                            for c, v in zip(expected_manifest, raw_vecs, strict=True)
                        ],
                    }
                )
                _require(emb_prep["corpus_vector_sha256"] == expected_vec_sha)
                offline_vectors = tuple(normalize_vector(v) for v in raw_vecs)
        else:
            dense_scores_verified = False

    keys = [(q, treatment.strategy_id) for q in questions]
    rows = {_key(row): row for row in map(as_object, raw_observations)}
    scores = {_key(row): row for row in map(as_object, raw_evaluations)}
    _require(set(keys) == rows.keys() == scores.keys())
    documents = {d.id: d.text for d in dataset.corpus}
    question_text = {q.id: q.text for q in dataset.questions}
    retain_text = as_object(data["retention"])["delivered_context"] == "full_text"
    annotations = {a.question_id: a for a in dataset.annotations}
    passages = {p.passage_id: p for p in segment(dataset.corpus)}
    manifest_passages = tuple(c.to_passage() for c in expected_manifest)
    system = as_string(as_object(raw_config["prompt"])["instructions"])

    observations: list[ReplayObservation] = []
    for key in keys:
        row, evaluation = rows[key], scores[key]
        annotation = annotations[key[0]]
        q_text = question_text[key[0]]
        status, attempted, answer = _original_answer(row, evaluation, annotation)
        _check_original_budget(row, raw_config)
        trace = as_object(row["trace"])
        candidate_segments: tuple[Segment, ...] | None = None
        selected_plan_segments: tuple[Segment, ...] | None = None
        delivered_segments: tuple[Segment, ...] | None = None
        ranking: SavedRanking | None = None
        ranking_reason = (
            "noncanonical_segmentation"
            if not treatment.is_canonical_paragraphs
            else "ranking_not_completed"
        )

        if "stages" in trace:
            stages = as_object(trace["stages"])
            lex_done = as_object(stages["lexical_search"])["completed"] is True
            dense_done = as_object(stages["dense_search"])["completed"] is True
            fus_done = as_object(stages["fusion"])["completed"] is True
            rerank_done = as_object(stages["rerank"])["completed"] is True
            asm_done = as_object(stages["assembly"])["completed"] is True

            lex_ids: list[str] = []
            if lex_done:
                assert lexical_index is not None
                q_toks, ranked_lex = rank_lexical_index(lexical_index, q_text)
                _require(trace["query_tokens"] == list(q_toks))
                _require(trace["lexical_qualifying_count"] == len(ranked_lex))
                expected_lex = [
                    {"chunk_id": c.chunk_id, "score": s, "rank": i}
                    for i, (c, s) in enumerate(ranked_lex[: treatment.candidate_depth], 1)
                ]
                _require(canonical(trace["lexical_candidates"]) == canonical(expected_lex))
                lex_ids = [c.chunk_id for c, _ in ranked_lex[: treatment.candidate_depth]]

            dense_ids: list[str] = []
            if dense_done:
                if offline_vectors is not None and offline_provider is not None:
                    emb_id = cfg.embedding_identity
                    q_prefix = as_string(emb_id.settings["query_prefix"])
                    q_vec = offline_provider.embed(
                        EmbeddingRequest(emb_id.model, (q_prefix + q_text,), 60.0)
                    ).vectors[0]
                    q_vec_sha = fingerprint(
                        {
                            "method": "embedding-vectors-v1",
                            "dimension": as_object(data["embedding"])["dimension"],
                            "vector": q_vec,
                        }
                    )
                    _require(trace["query_vector_sha256"] == q_vec_sha)
                    ranked_dense = rank_dense(manifest_passages, offline_vectors, q_vec)
                    pos_to_cid = {
                        (c.document_id, c.position): c.chunk_id for c in expected_manifest
                    }
                    expected_dense = [
                        {
                            "chunk_id": pos_to_cid[(p.document_id, p.position)],
                            "score": s,
                            "rank": i,
                        }
                        for i, (p, s) in enumerate(ranked_dense[: treatment.candidate_depth], 1)
                    ]
                    _require(canonical(trace["dense_candidates"]) == canonical(expected_dense))
                dense_ids = [
                    as_string(as_object(item)["chunk_id"])
                    for item in as_array(trace["dense_candidates"])
                ]

            pool_ids: list[str] = []
            if fus_done:
                fusion = fuse_rrf(
                    lex_ids,
                    dense_ids,
                    candidate_depth=treatment.candidate_depth,
                    corpus_order=corpus_order,
                )
                expected_union = [
                    {
                        "chunk_id": e.chunk_id,
                        "rank": e.rank,
                        "score": e.score,
                        "lexical_rank": e.lexical_rank,
                        "dense_rank": e.dense_rank,
                    }
                    for e in fusion.union
                ]
                _require(canonical(trace["fusion_union"]) == canonical(expected_union))
                pool_ids = [e.chunk_id for e in fusion.pool]
                _require(
                    [as_string(as_object(p)["chunk_id"]) for p in as_array(trace["candidate_pool"])]
                    == pool_ids
                )
            elif "candidate_pool" in trace:
                pool_ids = lex_ids if treatment.strategy_id == "lexical_rag" else dense_ids
                _require(
                    [as_string(as_object(p)["chunk_id"]) for p in as_array(trace["candidate_pool"])]
                    == pool_ids
                )

            if "candidate_pool" in trace:
                candidate_segments = _segments_for_ids(
                    pool_ids,
                    chunks_by_id,
                    is_canonical_paragraphs=treatment.is_canonical_paragraphs,
                )

            if rerank_done:
                reranked = rerank_candidates(
                    pool_ids,
                    q_text,
                    chunks_by_id,
                    reranker=treatment.reranker,
                )
                expected_reranked: list[dict[str, Json]] = []
                for entry in reranked:
                    item: dict[str, Json] = {
                        "chunk_id": entry.chunk_id,
                        "original_rank": entry.original_rank,
                        "final_rank": entry.final_rank,
                        "score": entry.score,
                    }
                    if entry.match_count is not None and entry.query_token_count is not None:
                        item["match_count"] = entry.match_count
                        item["query_token_count"] = entry.query_token_count
                    expected_reranked.append(item)
                _require(canonical(trace["reranked_pool"]) == canonical(expected_reranked))

                if asm_done:
                    selected_ids = [e.chunk_id for e in reranked[: treatment.top_k]]
                    _require(trace["selected"] == selected_ids)
                    selected_chunks = tuple(chunks_by_id[cid] for cid in selected_ids)
                    totals = compute_span_totals(
                        (c.document_id, c.char_start, c.char_end, documents[c.document_id])
                        for c in selected_chunks
                    )
                    expected_red = {
                        "selected_chars": totals["total_chars"],
                        "unique_selected_chars": totals["unique_chars"],
                        "redundant_selected_chars": totals["redundant_chars"],
                        "selected_utf8_bytes": totals["total_utf8_bytes"],
                        "unique_selected_utf8_bytes": totals["unique_utf8_bytes"],
                        "redundant_selected_utf8_bytes": totals["redundant_utf8_bytes"],
                    }
                    _require(canonical(trace["context_redundancy"]) == canonical(expected_red))
                    rendered_text, expected_segments = _render_chunks(selected_chunks)
                    delivered_obj = as_object(row["delivered_context"])
                    _require(
                        as_array(delivered_obj["segments"])
                        == [seg.to_dict() for seg in expected_segments]
                    )
                    if retain_text:
                        _require(delivered_obj.get("text") == rendered_text)
                    budget = as_object(row["budget_check"])
                    if "estimated_prompt_tokens" in budget:
                        _require(
                            budget["estimated_prompt_tokens"]
                            == prompt_estimate(system, render_user(rendered_text, q_text))
                        )
                    selected_plan_segments = expected_segments
                    delivered_segments = expected_segments
                    if treatment.is_canonical_paragraphs:
                        ranking = SavedRanking(treatment.top_k, tuple(selected_ids))
                        ranking_reason = "measured"

        observation = ReplayObservation(
            key,
            status,
            attempted,
            answer,
            annotation,
            None,
            as_string(evaluation["outcome"]),
            ranking,
            ranking_reason,
            delivered_segments,
            candidate_segments=candidate_segments,
            selected_plan_segments=selected_plan_segments,
        )
        _check_original_evidence(observation, evaluation, documents, passages)
        observations.append(observation)

    source = SourceIdentity(
        RESULT_V5_SCHEMA,
        as_string(run["run_id"]),
        hashlib.sha256(raw).hexdigest(),
        as_string(data["deterministic_content_sha256"]),
    )
    return (
        ReplaySource(
            source,
            identity,
            strategies,
            tuple(observations),
            passages,
            dense_scores_verified=dense_scores_verified,
        ),
        data,
    )


def _read_replay_with_data(
    raw: bytes,
    dataset: Dataset,
    *,
    economics_mode: bool = False,
    allow_v5: bool = False,
    max_depth: int = MAX_JSON_DEPTH,
    max_entries: int = MAX_LEDGER_ENTRIES,
    max_id_chars: int = MAX_ECONOMIC_ID_CHARS,
) -> tuple[ReplaySource, dict[str, Json]]:
    try:
        if len(raw) > MAX_V5_ARTIFACT_BYTES and b"contextra.result/5" in raw:
            raise ValueError("result/5 input exceeds MAX_V5_ARTIFACT_BYTES")
        if economics_mode:
            data = as_object(_loads_bounded_economics_json(raw, "source", max_depth=max_depth))
        else:
            data = as_object(bounded_json(raw.decode("utf-8")))
        if data.get("schema") == RESULT_V5_SCHEMA:
            if len(raw) > MAX_V5_ARTIFACT_BYTES:
                raise ValueError("result/5 input exceeds MAX_V5_ARTIFACT_BYTES")
            _validate_strict_tree(
                data,
                "source",
                max_depth=MAX_REPORTING_DEPTH,
                max_array_len=None,
                error_cls=EconomicsError if economics_mode else EvaluationError,
            )
        _validate_result(data)
        schema = as_string(data["schema"])
        if schema == RESULT_V5_SCHEMA:
            if economics_mode and not allow_v5:
                raise EconomicsError(
                    "source: contextra.result/5 is not supported by generic economics; "
                    "use native report or retrieval study summary"
                )
            return _read_replay_v5_with_data(
                raw,
                data,
                dataset,
                economics_mode=economics_mode,
                max_entries=max_entries,
                max_id_chars=max_id_chars,
            )
        manifest = dataset.manifest.to_dict()
        identity = DatasetIdentity.from_dataset(dataset)
        original_dataset = as_object(data["dataset"])
        binding = identity.to_dict() | {
            "license": manifest["license"],
            "language": manifest["language"],
        }
        _require(all(original_dataset.get(k) == v for k, v in binding.items()))
        questions = [q.id for q in dataset.questions]
        if schema != "contextra.result/1":
            _require(original_dataset["question_ids"] == questions)
        if schema in (HYBRID_SCHEMA, CACHE_SCHEMA):
            _require(original_dataset["document_count"] == len(dataset.corpus))
            _require(
                original_dataset["document_order_sha256"]
                == fingerprint([d.id for d in dataset.corpus])
            )
        experiment = as_object(data["experiment"])
        methods = dict(METHODS)
        if manifest["schema_version"] in (2, 3):
            methods["evidence_coverage"] = "doc-passage-v1"
        if "hybrid_preparation" in data:
            methods["hybrid_routing"] = HYBRID_POLICY
        if schema == CACHE_SCHEMA:
            methods["generation_cache"] = CACHE_METHOD
        _require(experiment["methods"] == methods)
        config = as_object(experiment["effective_config"])
        strategies = tuple(
            as_string(x) for x in as_array(as_object(config["strategies"])["enabled"])
        )
        _require(bool(strategies) and len(set(strategies)) == len(strategies))
        run = as_object(data["run"])
        raw_observations = as_array(data["observations"])
        raw_evaluations = as_array(data["evaluation"])
        if economics_mode:
            _check_projected_ledger_count(
                len(strategies),
                len(questions),
                max_entries=max_entries,
                stage="source",
                cache_aware=schema == CACHE_SCHEMA,
            )
            if len(raw_observations) > max_entries or len(raw_evaluations) > max_entries:
                raise EconomicsError("source: workload exceeds entry limit")
            _check_economic_id(identity.dataset_id, "source", max_chars=max_id_chars)
            _check_economic_id(identity.version, "source", max_chars=max_id_chars)
            _check_economic_id(run["run_id"], "source", max_chars=max_id_chars)
            for strategy_id in strategies:
                _check_economic_id(strategy_id, "source", max_chars=max_id_chars)
            for question_id in questions:
                _check_economic_id(question_id, "source", max_chars=max_id_chars)
        keys = [(q, s) for q in questions for s in strategies]
        rows = {_key(row): row for row in map(as_object, raw_observations)}
        scores = {_key(row): row for row in map(as_object, raw_evaluations)}
        _require(set(keys) == rows.keys() == scores.keys())
        descriptions = tuple(map(as_object, as_array(experiment["strategy_descriptions"])))
        _require(len(descriptions) == len(strategies))
        by_strategy = dict(zip(strategies, descriptions, strict=True))
        documents = {d.id: d.text for d in dataset.corpus}
        question_text = {q.id: q.text for q in dataset.questions}
        retain_text = as_object(data["retention"])["delivered_context"] == "full_text"
        annotations = {a.question_id: a for a in dataset.annotations}
        passages = {p.passage_id: p for p in segment(dataset.corpus)}
        observations = []
        for key in keys:
            row, evaluation = rows[key], scores[key]
            annotation = annotations[key[0]]
            status, attempted, answer = _original_answer(row, evaluation, annotation)
            _check_original_budget(row, config)
            route = None
            if key[1] == "hybrid":
                routing = as_object(row["routing"])
                if routing["state"] == "selected":
                    route = as_string(routing["route"])
            ranking, ranking_reason, delivery = _trace_facts(
                row,
                key[1],
                route,
                by_strategy[key[1]],
                config,
                question_text[key[0]],
                documents,
                passages,
                retain_text,
            )
            if schema == CACHE_SCHEMA and key[1] in ("cag", "full_context") and delivery:
                context = "\n\n".join(
                    f"[DOCUMENT id={part.document_id}]\n{documents[part.document_id]}\n[/DOCUMENT]"
                    for part in delivery
                )
                system = as_string(as_object(config["prompt"])["instructions"])
                budget = as_object(row["budget_check"])
                if "estimated_prompt_tokens" in budget:
                    _require(
                        budget["estimated_prompt_tokens"]
                        == prompt_estimate(system, render_user(context, question_text[key[0]]))
                    )
                cache = as_object(row["cache"])
                if cache["simulated_prefix_words"] is not None:
                    _require(
                        cache["simulated_prefix_words"]
                        == len(system.split()) + len(render_user_prefix(context).split())
                    )
            observation = ReplayObservation(
                key,
                status,
                attempted,
                answer,
                annotation,
                route,
                as_string(evaluation["outcome"]),
                ranking,
                ranking_reason,
                delivery,
            )
            _check_original_evidence(observation, evaluation, documents, passages)
            observations.append(observation)
        source = SourceIdentity(
            schema,
            as_string(run["run_id"]),
            hashlib.sha256(raw).hexdigest(),
            as_string(data["deterministic_content_sha256"]),
        )
        return ReplaySource(source, identity, strategies, tuple(observations), passages), data
    except EconomicsError:
        if economics_mode:
            raise
        raise
    except (ValueError, KeyError, TypeError, IndexError, RecursionError, OverflowError):
        if economics_mode:
            raise EconomicsError("source: invalid or inconsistent result") from None
        raise


def _read_replay(raw: bytes, dataset: Dataset) -> ReplaySource:
    return _read_replay_with_data(raw, dataset)[0]


def read_replay_source(path: str | Path, dataset: Dataset) -> ReplaySource:
    raw = _safe_read_result_bytes(path, "source", EvaluationError, use_path_read_bytes=True)
    try:
        return _read_replay(raw, dataset)
    except (ValueError, KeyError, TypeError, IndexError, RecursionError, OverflowError):
        raise EvaluationError("source: invalid or inconsistent result") from None
