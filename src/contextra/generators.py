"""Deterministic bounded offline scenario generators and dataset materialization."""

from __future__ import annotations

import os
import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from .config import ExperimentConfig
from .dataset import (
    Dataset,
    DatasetManifest,
    Document,
    Evidence,
    ExecutionQuestion,
    QuestionAnnotation,
)
from .jsonio import (
    MAX_GENERATED_CORPUS_BYTES,
    MAX_GENERATED_DOCS,
    MAX_GENERATED_QUESTIONS,
    Json,
    ScenarioError,
    canonical,
)
from .passages import segment
from .reference_profile import (
    PROFILE_SCHEMA_V2,
    DatasetIdentity,
    ReferenceProfile,
    _parse_profile,
)
from .scenarios import ScenarioDefinition, ScenarioInstance, get_scenario, instantiate_scenario

SUPPORTED_SPLITS: tuple[str, ...] = ("dev", "tuning", "validation", "evaluation")

_SPLIT_INDEX = {name: idx for idx, name in enumerate(SUPPORTED_SPLITS)}

_SPLIT_POOLS: dict[str, dict[str, tuple[str, ...]]] = {
    "dev": {
        "prefix": ("DV",),
        "sites": (
            "Alder Annex",
            "Birch Annex",
            "Cedar Depot",
            "Dogwood Bay",
            "Elm Shed",
            "Fir Lockup",
            "Gorse Room",
            "hazel Wing",
        ),
        "items": (
            "coolant canister",
            "calibration jig",
            "ballast crate",
            "telemetry reel",
            "valve manifold",
            "relay pack",
        ),
        "markers": ("Amber", "Beryl", "Copper", "Dune", "Emerald", "Flint"),
        "supervisors": ("warden Miller", "warden Park", "warden Soto", "warden Cho"),
    },
    "tuning": {
        "prefix": ("TN",),
        "sites": (
            "Jasper Wing",
            "Basalt Bay",
            "Granite Depot",
            "Obsidian Shed",
            "Quartz Lockup",
            "Slate Chamber",
            "Shale Annex",
            "Mica Hall",
        ),
        "items": (
            "dosimeter kit",
            "spectrograph tray",
            "actuator sleeve",
            "chronometer box",
            "filter cartridge",
            "nozzle block",
        ),
        "markers": ("Graphite", "Hematite", "Ivory", "Jade", "Kaolin", "Lapis"),
        "supervisors": ("steward Vance", "steward Nair", "steward Okafor", "steward Novak"),
    },
    "validation": {
        "prefix": ("VL",),
        "sites": (
            "Harbor Pier",
            "Estuary Quay",
            "Marina Dock",
            "Breakwater Berth",
            "Jetty Wharf",
            "Channel Lock",
            "Tidal Slip",
            "Seawall Hold",
        ),
        "items": (
            "mooring shackle",
            "sounding probe",
            "winch drum",
            "bilge strainer",
            "beacon cell",
            "sonar pod",
        ),
        "markers": ("Marine", "Nautical", "Ochre", "Pearl", "Reed", "Sable"),
        "supervisors": ("marshal Grant", "marshal Ito", "marshal Costa", "marshal Bello"),
    },
    "evaluation": {
        "prefix": ("EV",),
        "sites": (
            "Cobalt Gallery",
            "Saffron Gallery",
            "Vermilion Hold",
            "Indigo Alcove",
            "Ochre Loft",
            "Russet Bunker",
            "Teal Store",
            "Umber Niche",
        ),
        "items": (
            "archive folio",
            "cipher seal",
            "optic prism",
            "quartz resonator",
            "baffle plate",
            "thermal core",
        ),
        "markers": ("Cobalt", "Saffron", "Indigo", "Ochre", "Teal", "Umber"),
        "supervisors": ("keeper Holt", "keeper Demir", "keeper Silva", "keeper Zhou"),
    },
}

# Normalize dev site casing once cleanly
_SPLIT_POOLS["dev"]["sites"] = tuple(
    "Hazel Wing" if s == "hazel Wing" else s for s in _SPLIT_POOLS["dev"]["sites"]
)

_FILLER_CLAUSES = (
    "Routine custodial inspections verify door latches remain bolted after twilight checks.",
    "Standard pallet labels record gross tare weights and container inspection timestamps.",
    "Visitor escort logs exclude external couriers from entering archival storage corridors.",
    "Humidity sensors sample ambient corridor airflow every fifteen minutes throughout shifts.",
)


@dataclass(frozen=True, slots=True)
class GeneratedWorkload:
    """Bounded synthetic workload coupled to validated profile v2 and ScenarioInstance."""

    dataset: Dataset
    reference_profile: ReferenceProfile
    scenario_instance: ScenarioInstance
    generator_id: str
    seed: int
    split: str
    limitations: tuple[str, ...]


@dataclass(slots=True)
class _QuestionSpec:
    question_id: str
    text: str
    answerable: bool
    expected_answers: tuple[str, ...]
    category: str
    evidence_quotes: list[tuple[str, str]]  # (document_id, exact_sentence)
    component_defs: list[tuple[str, list[str], list[int]]]  # (cid, variants, gold_refs)
    routes_raw: list[tuple[str, list[tuple[str, list[tuple[str, str]]]]]] | None


def _rng_for(scenario_id: str, split: str, seed: int) -> random.Random:
    tag = f"{scenario_id}:{split}:{seed}".encode()
    # Deterministic seed integer across Python runs and platforms
    acc = 0
    for byte in tag:
        acc = (acc * 131 + byte) & 0xFFFFFFFFFFFFFFFF
    return random.Random(acc)


def _pool(split: str) -> dict[str, tuple[str, ...]]:
    return _SPLIT_POOLS[split]


def _code(split: str, idx: int, rng: random.Random) -> str:
    prefix = _pool(split)["prefix"][0]
    base = 100 + _SPLIT_INDEX[split] * 200
    num = base + ((idx * 7 + rng.randrange(5)) % 190)
    tag = chr(ord("A") + (idx + rng.randrange(3)) % 20)
    return f"{prefix}-{num}-{tag}"


def _build_filler_doc(doc_id: str, split: str, idx: int, min_chars: int = 0) -> Document:
    site = _pool(split)["sites"][idx % len(_pool(split)["sites"])]
    paras = [
        (
            f"Administrative circular for {site}: {(_FILLER_CLAUSES[idx % len(_FILLER_CLAUSES)])} "
            "No restricted hardware identifiers are listed in this shift memorandum."
        ),
        (f"Secondary notice for {site}: {_FILLER_CLAUSES[(idx + 1) % len(_FILLER_CLAUSES)]}"),
    ]
    text = "\n\n".join(paras)
    step = 0
    while len(text) < min_chars:
        clause = _FILLER_CLAUSES[(idx + step) % len(_FILLER_CLAUSES)]
        text += f"\n\nSupplemental note {step + 1} for {site}: {clause}"
        step += 1
    return Document(id=doc_id, text=text, metadata_json="{}", _metadata_supplied=True)


def _assemble_workload(
    definition: ScenarioDefinition,
    *,
    dims: dict[str, Json],
    seed: int,
    split: str,
    dataset_id: str,
    title: str,
    description: str,
    docs: list[Document],
    specs: list[_QuestionSpec],
) -> GeneratedWorkload:
    if len(docs) > MAX_GENERATED_DOCS:
        raise ScenarioError(f"generator: document count {len(docs)} exceeds MAX_GENERATED_DOCS")
    if len(specs) > MAX_GENERATED_QUESTIONS:
        raise ScenarioError(
            f"generator: question count {len(specs)} exceeds MAX_GENERATED_QUESTIONS"
        )
    corpus_bytes = sum(len(d.text.encode("utf-8")) for d in docs)
    if corpus_bytes > MAX_GENERATED_CORPUS_BYTES:
        raise ScenarioError(
            f"generator: corpus size {corpus_bytes} exceeds MAX_GENERATED_CORPUS_BYTES"
        )

    doc_tuple = tuple(docs)
    passages_all = segment(doc_tuple)
    by_doc_passages: dict[str, list[tuple[str, int, int, str]]] = {}
    for p in passages_all:
        by_doc_passages.setdefault(p.document_id, []).append(
            (p.passage_id, p.char_start, p.char_end, p.text)
        )
    doc_texts = {d.id: d.text for d in doc_tuple}

    def _find_evidence(doc_id: str, quote: str) -> tuple[str, int, int]:
        d_text = doc_texts[doc_id]
        start = d_text.index(quote)
        end = start + len(quote)
        for pid, ps, pe, _pt in by_doc_passages[doc_id]:
            if ps <= start and end <= pe:
                return pid, start, end
        raise ScenarioError(f"generator: quote escapes single passage in {doc_id}")

    questions: list[ExecutionQuestion] = []
    annotations: list[QuestionAnnotation] = []
    profile_questions: list[Json] = []

    if len({spec.text for spec in specs}) != len(specs):
        raise ScenarioError("generator: duplicate question text detected")

    for spec in specs:
        questions.append(ExecutionQuestion(spec.question_id, spec.text))
        ev_objs: list[Evidence] = []
        for did, quote in spec.evidence_quotes:
            pid, _, _ = _find_evidence(did, quote)
            ev_objs.append(Evidence(did, quote, pid))
        annotations.append(
            QuestionAnnotation(
                spec.question_id,
                spec.answerable,
                spec.expected_answers,
                tuple(ev_objs),
                spec.category,
            )
        )
        q_entry: dict[str, Json] = {
            "question_id": spec.question_id,
            "components": [
                {
                    "component_id": cid,
                    "variants": list[Json](variants),
                    "gold_refs": list[Json](refs),
                }
                for cid, variants, refs in spec.component_defs
            ],
        }
        if spec.answerable and spec.routes_raw is not None:
            routes_json: list[Json] = []
            for r_id, groups_spec in spec.routes_raw:
                groups_json: list[Json] = []
                for g_id, atoms_spec in groups_spec:
                    atoms_json: list[Json] = []
                    for a_idx, (did, quote) in enumerate(atoms_spec, 1):
                        pid, cs, ce = _find_evidence(did, quote)
                        atoms_json.append(
                            {
                                "atom_id": f"{g_id}_a{a_idx}",
                                "document_id": did,
                                "char_start": cs,
                                "char_end": ce,
                                "passage_id": pid,
                                "quote": quote,
                            }
                        )
                    groups_json.append({"group_id": g_id, "atoms": atoms_json})
                routes_json.append({"route_id": r_id, "groups": groups_json})
            q_entry["sufficient_routes"] = routes_json
        profile_questions.append(q_entry)

    manifest = DatasetManifest(
        canonical(
            {
                "schema_version": 2,
                "dataset_id": dataset_id,
                "version": "1.0.0",
                "title": title,
                "description": description,
                "license": "Apache-2.0",
                "provenance": (
                    f"Synthetic offline generator for {definition.scenario_id} "
                    f"(seed={seed}, split={split})."
                ),
                "language": str(dims.get("language", "en")),
                "files": {
                    "documents": "documents.jsonl",
                    "questions": "questions.jsonl",
                    "annotations": "annotations.jsonl",
                },
            }
        )
    )
    dataset = Dataset(manifest, doc_tuple, tuple(questions), tuple(annotations))
    profile_raw: Json = {
        "schema": PROFILE_SCHEMA_V2,
        "profile_id": f"{dataset_id}-profile",
        "revision": 1,
        "dataset": DatasetIdentity.from_dataset(dataset).to_dict(),
        "provenance": {
            "author": "Contextra deterministic generator",
            "basis": f"Constructed ground-truth spans for {definition.scenario_id} ({split}).",
        },
        "questions": profile_questions,
    }
    profile = _parse_profile(profile_raw, dataset)

    limitations = (
        "synthetic_offline_workload",
        "template_generated_facts",
        "controlled_near_duplicate_and_entity_templates",
        "shared_prose_templates_across_splits",
        *definition.limitations,
    )
    gen_prov: dict[str, Json] = {
        "generator_id": f"{definition.scenario_id}-v1",
        "generator_revision": "1.0.0",
        "template_revision": "1.0.0",
        "seed": seed,
        "split": split,
        "split_unit": "fact_entity_and_document",
        "synthetic": True,
        "limitations": list[Json](limitations),
    }
    instance = instantiate_scenario(
        definition,
        dataset,
        instance_id=f"{definition.scenario_id}-{split}-s{seed}",
        dimensions=dims,
        reference_profile=profile,
        generator_provenance=gen_prov,
    )
    return GeneratedWorkload(
        dataset=dataset,
        reference_profile=profile,
        scenario_instance=instance,
        generator_id=f"{definition.scenario_id}-v1",
        seed=seed,
        split=split,
        limitations=limitations,
    )


def _gen_ref_001(
    definition: ScenarioDefinition, dims: dict[str, Json], seed: int, split: str, dataset_id: str
) -> GeneratedWorkload:
    rng = _rng_for(definition.scenario_id, split, seed)
    pool = _pool(split)
    doc_count = int(dims["document_count"])  # type: ignore[arg-type]
    unans_count = int(dims["unanswerable_count"])  # type: ignore[arg-type]
    band = str(dims["corpus_size_band"])
    ans_count = min(max(2, doc_count // 2), 8)
    extra_chars = 650 if band == "small" else 0

    docs: list[Document] = []
    specs: list[_QuestionSpec] = []
    for i in range(ans_count):
        did = f"{split}_doc_{i + 1:03d}"
        site = pool["sites"][i % len(pool["sites"])]
        item = pool["items"][i % len(pool["items"])]
        marker = pool["markers"][i % len(pool["markers"])]
        code = _code(split, i + 1, rng)
        fact = f"The {marker} {item} assigned to {site} uses seal {code}."
        extra = (
            f"\n\nExtended facility handbook note for {site}: " + " ".join(_FILLER_CLAUSES)
            if extra_chars
            else ""
        )
        docs.append(Document(did, f"{fact}\n\n{_FILLER_CLAUSES[i % len(_FILLER_CLAUSES)]}{extra}"))
        qid = f"{split}_q_{i + 1:03d}"
        specs.append(
            _QuestionSpec(
                qid,
                f"What seal is assigned to the {marker} {item} in {site}?",
                True,
                (code,),
                "single_fact",
                [(did, fact)],
                [("seal_code", [code], [1])],
                [("route_1", [("g1", [(did, fact)])])],
            )
        )
    while len(docs) < doc_count:
        idx = len(docs)
        docs.append(_build_filler_doc(f"{split}_doc_{idx + 1:03d}", split, idx, extra_chars))
    for u in range(unans_count):
        site = pool["sites"][u % len(pool["sites"])]
        specs.append(
            _QuestionSpec(
                f"{split}_q_unans_{u + 1:03d}",
                f"What emergency keypad override unlocks {site} annex sub-vault {u + 1}?",
                False,
                (),
                "unanswerable",
                [],
                [],
                None,
            )
        )
    return _assemble_workload(
        definition,
        dims=dims,
        seed=seed,
        split=split,
        dataset_id=dataset_id,
        title=f"Generated {definition.scenario_id} ({split})",
        description="Synthetic REF-001 small monolingual corpus with controlled abstention.",
        docs=docs,
        specs=specs,
    )


def _gen_ref_002(
    definition: ScenarioDefinition, dims: dict[str, Json], seed: int, split: str, dataset_id: str
) -> GeneratedWorkload:
    rng = _rng_for(definition.scenario_id, split, seed)
    pool = _pool(split)
    doc_count = int(dims["document_count"])  # type: ignore[arg-type]
    unans_count = int(dims["unanswerable_count"])  # type: ignore[arg-type]
    band = str(dims["corpus_size_band"])
    ans_count = min(max(3, doc_count // 2), 8)
    extra_chars = 650 if band == "small" else 0

    docs: list[Document] = []
    specs: list[_QuestionSpec] = []
    paraphrase_templates = (
        ("cold chamber", "refrigerated storage vault", "keeps perishable samples"),
        ("nocturnal crew", "nighttime operations team", "must leave sealed parcels"),
        ("auxiliary berth", "secondary staging bay", "houses idle transport carts"),
    )
    for i in range(ans_count):
        did = f"{split}_sem_{i + 1:03d}"
        site = pool["sites"][i % len(pool["sites"])]
        marker = pool["markers"][i % len(pool["markers"])]
        code = _code(split, 50 + i, rng)
        q_phrase, d_phrase, verb = paraphrase_templates[i % len(paraphrase_templates)]
        fact = f"The {d_phrase} at {site} {verb} under {marker} designation {code}."
        extra = (
            f"\n\nAdditional procedural paragraph for {site}: " + " ".join(_FILLER_CLAUSES)
            if extra_chars
            else ""
        )
        docs.append(Document(did, f"{fact}\n\n{_FILLER_CLAUSES[(i + 2) % 4]}{extra}"))
        specs.append(
            _QuestionSpec(
                f"{split}_q_{i + 1:03d}",
                f"Which {marker} designation does the {q_phrase} at {site} hold?",
                True,
                (code,),
                "paraphrase",
                [(did, fact)],
                [("designation", [code], [1])],
                [("route_1", [("g1", [(did, fact)])])],
            )
        )
    while len(docs) < doc_count:
        idx = len(docs)
        docs.append(_build_filler_doc(f"{split}_sem_{idx + 1:03d}", split, idx, extra_chars))
    for u in range(unans_count):
        item = pool["items"][u % len(pool["items"])]
        specs.append(
            _QuestionSpec(
                f"{split}_q_unans_{u + 1:03d}",
                f"Who authorized external relocation of the unlogged {item} batch {u + 1}?",
                False,
                (),
                "unanswerable",
                [],
                [],
                None,
            )
        )
    return _assemble_workload(
        definition,
        dims=dims,
        seed=seed,
        split=split,
        dataset_id=dataset_id,
        title=f"Generated {definition.scenario_id} ({split})",
        description="Synthetic REF-002 paraphrased search corpus with bounded scale.",
        docs=docs,
        specs=specs,
    )


def _gen_ref_003(
    definition: ScenarioDefinition, dims: dict[str, Json], seed: int, split: str, dataset_id: str
) -> GeneratedWorkload:
    rng = _rng_for(definition.scenario_id, split, seed)
    pool = _pool(split)
    doc_count = int(dims["document_count"])  # type: ignore[arg-type]
    near_ratio = float(dims["near_match_ratio"])  # type: ignore[arg-type]
    target_count = min(max(3, doc_count // 3), doc_count)
    near_docs = round(doc_count * near_ratio)
    if target_count + near_docs > doc_count:
        raise ScenarioError(
            f"generator: document_count={doc_count} cannot host {target_count} targets and "
            f"{near_docs} near_match_ratio decoys"
        )

    docs: list[Document] = []
    specs: list[_QuestionSpec] = []
    target_codes: list[tuple[str, str, str]] = []
    for i in range(target_count):
        did = f"{split}_id_{i + 1:03d}"
        site = pool["sites"][i % len(pool["sites"])]
        item = pool["items"][(i // len(pool["sites"])) % len(pool["items"])]
        exact = f"{_code(split, i + 1, rng)}-{i + 10}"
        target_codes.append((exact, site, item))
        fact = f"Primary circuit token for {site} {item} is exact identifier {exact}."
        docs.append(Document(did, f"{fact}\n\nVerify checksum suffix before relay activation."))
        specs.append(
            _QuestionSpec(
                f"{split}_q_{i + 1:03d}",
                f"What exact identifier is assigned to the {site} {item}?",
                True,
                (exact,),
                "exact_identifier",
                [(did, fact)],
                [("identifier", [exact], [1])],
                [("route_1", [("g1", [(did, fact)])])],
            )
        )
    for j in range(near_docs):
        base_code, site, item = target_codes[j % len(target_codes)]
        decoy = base_code[:-1] + ("Z" if not base_code.endswith("Z") else "Y")
        did = f"{split}_near_{j + 1:03d}"
        docs.append(
            Document(
                did,
                f"Legacy deprecated token for {site} {item} was superseded code {decoy}.\n\n"
                "Do not confuse archived deprecated tokens with current active registers.",
            )
        )
    while len(docs) < doc_count:
        idx = len(docs)
        docs.append(_build_filler_doc(f"{split}_id_{idx + 1:03d}", split, idx))
    return _assemble_workload(
        definition,
        dims=dims,
        seed=seed,
        split=split,
        dataset_id=dataset_id,
        title=f"Generated {definition.scenario_id} ({split})",
        description="Synthetic REF-003 exact identifier lookup with near-match decoys.",
        docs=docs,
        specs=specs,
    )


def _gen_ref_005(
    definition: ScenarioDefinition, dims: dict[str, Json], seed: int, split: str, dataset_id: str
) -> GeneratedWorkload:
    rng = _rng_for(definition.scenario_id, split, seed)
    pool = _pool(split)
    doc_count = int(dims["document_count"])  # type: ignore[arg-type]
    q_count = int(dims["question_count"])  # type: ignore[arg-type]
    k_docs = int(dims["evidence_docs_per_question"])  # type: ignore[arg-type]
    include_alt = bool(dims["include_alternative_route"])
    if doc_count < k_docs:
        raise ScenarioError(
            f"generator: document_count={doc_count} < evidence_docs_per_question={k_docs}"
        )
    if include_alt and doc_count <= k_docs:
        raise ScenarioError(
            f"generator: include_alternative_route requires document_count ({doc_count}) > "
            f"evidence_docs_per_question ({k_docs})"
        )

    doc_paras: list[list[str]] = [[] for _ in range(doc_count)]
    specs: list[_QuestionSpec] = []

    for i in range(q_count):
        site = pool["sites"][i % len(pool["sites"])]
        marker = pool["markers"][(i // len(pool["sites"])) % len(pool["markers"])]
        base_doc = (i * k_docs) % doc_count
        chosen_indices = [(base_doc + j) % doc_count for j in range(k_docs)]
        part_facts: list[tuple[str, str, str]] = []
        for part_idx, doc_idx in enumerate(chosen_indices, 1):
            did = f"{split}_md_{doc_idx + 1:03d}"
            val = _code(split, i * 10 + part_idx, rng)
            item = pool["items"][(i + part_idx) % len(pool["items"])]
            sent = (
                f"Dispatch segment {part_idx} for {marker} assembly at {site} "
                f"records {item} code {val}."
            )
            doc_paras[doc_idx].append(sent)
            part_facts.append((did, sent, val))

        ev_quotes = [(did, sent) for did, sent, _val in part_facts]
        comp_defs = [
            (f"part_{idx}", [val], [idx]) for idx, (_d, _s, val) in enumerate(part_facts, 1)
        ]
        routes_raw: list[tuple[str, list[tuple[str, list[tuple[str, str]]]]]] = [
            (
                "split_route",
                [
                    (f"grp_{idx}", [(did, sent)])
                    for idx, (did, sent, _v) in enumerate(part_facts, 1)
                ],
            )
        ]
        if include_alt:
            alt_idx = (base_doc + k_docs) % doc_count
            assert alt_idx not in chosen_indices
            alt_did = f"{split}_md_{alt_idx + 1:03d}"
            summary_sent = (
                f"Consolidated manifest for {marker} assembly at {site}: "
                + ", ".join(val for _d, _s, val in part_facts)
                + "."
            )
            doc_paras[alt_idx].append(summary_sent)
            routes_raw.append(("consolidated_route", [("grp_all", [(alt_did, summary_sent)])]))

        specs.append(
            _QuestionSpec(
                f"{split}_q_{i + 1:03d}",
                f"Which {k_docs} assembly codes belong to {marker} assembly at {site}?",
                True,
                (" and ".join(v for _d, _s, v in part_facts),),
                "multi_doc",
                ev_quotes,
                comp_defs,
                routes_raw,
            )
        )

    docs = []
    for idx, paras in enumerate(doc_paras):
        did = f"{split}_md_{idx + 1:03d}"
        if not paras:
            docs.append(_build_filler_doc(did, split, idx))
        else:
            docs.append(Document(did, "\n\n".join([*paras, _FILLER_CLAUSES[idx % 4]])))

    return _assemble_workload(
        definition,
        dims=dims,
        seed=seed,
        split=split,
        dataset_id=dataset_id,
        title=f"Generated {definition.scenario_id} ({split})",
        description="Synthetic REF-005 multi-document conjunctive and alternative route dataset.",
        docs=docs,
        specs=specs,
    )


def _gen_ref_008(
    definition: ScenarioDefinition, dims: dict[str, Json], seed: int, split: str, dataset_id: str
) -> GeneratedWorkload:
    rng = _rng_for(definition.scenario_id, split, seed)
    pool = _pool(split)
    doc_count = int(dims["document_count"])  # type: ignore[arg-type]
    target_chars = int(dims["target_doc_chars"])  # type: ignore[arg-type]
    depth = float(dims["needle_depth"])  # type: ignore[arg-type]
    target_q = min(max(2, doc_count // 2), 4)

    docs: list[Document] = []
    specs: list[_QuestionSpec] = []
    unit_clause = _FILLER_CLAUSES[0] + " " + _FILLER_CLAUSES[1]
    for i in range(doc_count):
        did = f"{split}_nih_{i + 1:03d}"
        if i < target_q:
            site = pool["sites"][i % len(pool["sites"])]
            item = pool["items"][i % len(pool["items"])]
            code = _code(split, 30 + i, rng)
            needle = f"Calibrated {item} setting at {site} is verified token {code}."
            avail = max(0, target_chars - len(needle) - 4)
            before_target = int(avail * depth)
            after_target = max(0, avail - before_target)

            def _pad(budget: int, tag: str) -> str:
                buf = []
                total = 0
                block_n = 1
                while total < budget:
                    seg = f"[{tag}-{block_n}] {unit_clause}"
                    buf.append(seg)
                    total += len(seg) + 2
                    block_n += 1
                return "\n\n".join(buf)

            before = _pad(before_target, f"{did}B")
            after = _pad(after_target, f"{did}A")
            parts = [p for p in (before, needle, after) if p]
            docs.append(Document(did, "\n\n".join(parts)))
            specs.append(
                _QuestionSpec(
                    f"{split}_q_{i + 1:03d}",
                    f"What verified token sets the calibrated {item} at {site}?",
                    True,
                    (code,),
                    "needle_localization",
                    [(did, needle)],
                    [("needle_token", [code], [1])],
                    [("route_1", [("g1", [(did, needle)])])],
                )
            )
        else:
            docs.append(_build_filler_doc(did, split, i, min_chars=target_chars))

    return _assemble_workload(
        definition,
        dims=dims,
        seed=seed,
        split=split,
        dataset_id=dataset_id,
        title=f"Generated {definition.scenario_id} ({split})",
        description="Synthetic REF-008 controlled needle depth and doc size dataset.",
        docs=docs,
        specs=specs,
    )


def _gen_ref_009(
    definition: ScenarioDefinition, dims: dict[str, Json], seed: int, split: str, dataset_id: str
) -> GeneratedWorkload:
    rng = _rng_for(definition.scenario_id, split, seed)
    pool = _pool(split)
    doc_count = int(dims["document_count"])  # type: ignore[arg-type]
    distractors_per_q = int(dims["distractor_per_question"])  # type: ignore[arg-type]
    ctx_dep = bool(dims["context_dependent_variants"])
    target_q = min(doc_count // (1 + distractors_per_q), 4)
    if target_q < 2:
        raise ScenarioError(
            f"generator: document_count={doc_count} insufficient for >= 2 questions with "
            f"distractor_per_question={distractors_per_q}"
        )

    docs: list[Document] = []
    specs: list[_QuestionSpec] = []
    for i in range(target_q):
        did = f"{split}_ctx_{i + 1:03d}"
        site = pool["sites"][i % len(pool["sites"])]
        sup = pool["supervisors"][i % len(pool["supervisors"])]
        item = pool["items"][i % len(pool["items"])]
        code = _code(split, 60 + i, rng)
        if ctx_dep:
            p1 = f"{sup} directs daily operations inside {site} and inspects each {item}."
            p2 = (
                f"That supervisor registered active safety lock {code} "
                "on the primary cabinet after final shift handover."
            )
            docs.append(
                Document(
                    did,
                    f"{p1}\n\n{p2}",
                    metadata_json=canonical({"context_dependent": True}),
                    _metadata_supplied=True,
                )
            )
            specs.append(
                _QuestionSpec(
                    f"{split}_q_{i + 1:03d}",
                    f"What safety lock did the supervisor of {site} register?",
                    True,
                    (code,),
                    "context_dependent",
                    [(did, p2)],
                    [("lock_code", [code], [1])],
                    [("route_1", [("g_ctx", [(did, p1)]), ("g_fact", [(did, p2)])])],
                )
            )
        else:
            fact = f"{sup} of {site} registered active safety lock {code} on the {item}."
            docs.append(Document(did, f"{fact}\n\n{_FILLER_CLAUSES[i % 4]}"))
            specs.append(
                _QuestionSpec(
                    f"{split}_q_{i + 1:03d}",
                    f"What safety lock did {sup} of {site} register?",
                    True,
                    (code,),
                    "single_fact",
                    [(did, fact)],
                    [("lock_code", [code], [1])],
                    [("route_1", [("g_fact", [(did, fact)])])],
                )
            )

    distractor_target = target_q + target_q * distractors_per_q
    for d_idx in range(target_q, distractor_target):
        base_q = d_idx % target_q
        site = pool["sites"][base_q % len(pool["sites"])]
        item = pool["items"][base_q % len(pool["items"])]
        did = f"{split}_dist_{d_idx + 1:03d}"
        docs.append(
            Document(
                did,
                f"Archived maintenance check for {site} {item} reviewed outer hinges "
                f"and painted cabinet trim during off-season schedule {d_idx}.",
            )
        )
    while len(docs) < doc_count:
        idx = len(docs)
        docs.append(_build_filler_doc(f"{split}_ctx_{idx + 1:03d}", split, idx))

    return _assemble_workload(
        definition,
        dims=dims,
        seed=seed,
        split=split,
        dataset_id=dataset_id,
        title=f"Generated {definition.scenario_id} ({split})",
        description="Synthetic REF-009 distractor-heavy and context-dependent antecedent dataset.",
        docs=docs,
        specs=specs,
    )


def _gen_ref_011(
    definition: ScenarioDefinition, dims: dict[str, Json], seed: int, split: str, dataset_id: str
) -> GeneratedWorkload:
    rng = _rng_for(definition.scenario_id, split, seed)
    pool = _pool(split)
    doc_count = int(dims["document_count"])  # type: ignore[arg-type]
    ans_count = int(dims["answerable_count"])  # type: ignore[arg-type]
    unans_count = int(dims["unanswerable_count"])  # type: ignore[arg-type]
    trap_count = int(dims["near_sufficient_traps"])  # type: ignore[arg-type]

    if ans_count + trap_count > doc_count:
        raise ScenarioError(
            f"generator: document_count={doc_count} insufficient for {ans_count} answerable docs "
            f"and {trap_count} near_sufficient_traps"
        )

    doc_paras: list[list[str]] = [[] for _ in range(doc_count)]
    doc_names = [f"{split}_ans_{idx + 1:03d}" for idx in range(doc_count)]
    specs: list[_QuestionSpec] = []
    for i in range(ans_count):
        doc_idx = i
        did = doc_names[doc_idx]
        site = pool["sites"][i % len(pool["sites"])]
        marker = pool["markers"][(i // len(pool["sites"])) % len(pool["markers"])]
        code = _code(split, 80 + i, rng)
        fact = f"Authorized day-shift badge for {site} {marker} locker is {code}."
        doc_paras[doc_idx].append(fact)
        specs.append(
            _QuestionSpec(
                f"{split}_q_{i + 1:03d}",
                f"What day-shift badge opens the {site} {marker} locker?",
                True,
                (code,),
                "single_fact",
                [(did, fact)],
                [("badge", [code], [1])],
                [("route_1", [("g1", [(did, fact)])])],
            )
        )

    unans_sites: list[tuple[str, str]] = []
    for u in range(unans_count):
        site = pool["sites"][(ans_count + u) % len(pool["sites"])]
        marker = pool["markers"][((ans_count + u) // len(pool["sites"])) % len(pool["markers"])]
        unans_sites.append((site, marker))
        specs.append(
            _QuestionSpec(
                f"{split}_q_unans_{u + 1:03d}",
                (
                    f"What final decommissioning pin was issued for {site} {marker} "
                    f"reserve chamber {u + 1}?"
                ),
                False,
                (),
                "unanswerable",
                [],
                [],
                None,
            )
        )

    for t in range(trap_count):
        u_idx = t % unans_count
        site, marker = unans_sites[u_idx]
        trap_idx = ans_count + t
        doc_names[trap_idx] = f"{split}_trap_{t + 1:03d}"
        doc_paras[trap_idx].append(
            f"Preliminary audit {t + 1} for {site} {marker} reserve chamber {u_idx + 1} notes "
            "that external contractors submitted structural blueprints, though final pin "
            "issuance remains pending board ratification."
        )

    docs = [
        Document(
            doc_names[idx],
            "\n\n".join([*paras, _FILLER_CLAUSES[idx % 4]]),
        )
        if paras
        else _build_filler_doc(doc_names[idx], split, idx)
        for idx, paras in enumerate(doc_paras)
    ]

    return _assemble_workload(
        definition,
        dims=dims,
        seed=seed,
        split=split,
        dataset_id=dataset_id,
        title=f"Generated {definition.scenario_id} ({split})",
        description="Synthetic REF-011 abstention and near-sufficient trap workload.",
        docs=docs,
        specs=specs,
    )


def _gen_ref_014(
    definition: ScenarioDefinition, dims: dict[str, Json], seed: int, split: str, dataset_id: str
) -> GeneratedWorkload:
    rng = _rng_for(definition.scenario_id, split, seed)
    pool = _pool(split)
    docs = []
    specs = []
    for index in range(3):
        document_id = f"{split}_doc_{index + 1:03d}"
        site = pool["sites"][index]
        item = pool["items"][index]
        code = _code(split, index, rng)
        fact = f"The seal for the {item} at {site} is {code}."
        docs.append(Document(document_id, fact))
        specs.append(
            _QuestionSpec(
                f"{split}_q_{index + 1:03d}",
                f"What is the seal for the {item} at {site}?",
                True,
                (code,),
                "single_fact",
                [(document_id, fact)],
                [("seal_code", [code], [1])],
                [("route_1", [("g1", [(document_id, fact)])])],
            )
        )
    for index in range(3, 6):
        docs.append(_build_filler_doc(f"{split}_doc_{index + 1:03d}", split, index, 1400))
    specs.append(
        _QuestionSpec(
            f"{split}_q_004",
            "Who invented the lunar spectrograph?",
            False,
            (),
            "unanswerable",
            [],
            [],
            None,
        )
    )
    return _assemble_workload(
        definition,
        dims=dims,
        seed=seed,
        split=split,
        dataset_id=dataset_id,
        title=f"Generated {definition.scenario_id} ({split})",
        description="Synthetic static corpus and ordered questions for prefix reuse.",
        docs=docs,
        specs=specs,
    )


_GENERATOR_FN = Callable[[ScenarioDefinition, dict[str, Json], int, str, str], GeneratedWorkload]

_GENERATORS: dict[str, _GENERATOR_FN] = {
    "ref-001-small-monolingual": _gen_ref_001,
    "ref-002-semantic-search": _gen_ref_002,
    "ref-003-exact-identifier": _gen_ref_003,
    "ref-005-multi-doc-evidence": _gen_ref_005,
    "ref-008-needle-in-haystack": _gen_ref_008,
    "ref-009-distractor-heavy": _gen_ref_009,
    "ref-011-no-answer-abstention": _gen_ref_011,
    "ref-014-repeated-query-caching": _gen_ref_014,
}


def list_generators() -> tuple[str, ...]:
    """Return sorted ScenarioDefinition IDs with built-in offline generators."""
    return tuple(sorted(_GENERATORS))


def generate_scenario_dataset(
    scenario_id: str,
    *,
    seed: int = 0,
    split: str = "evaluation",
    dimensions: Mapping[str, Json] | None = None,
    dataset_id: str | None = None,
) -> GeneratedWorkload:
    """Generate a deterministic bounded dataset, profile v2, and ScenarioInstance."""
    if type(seed) is not int or seed < 0:
        raise ScenarioError("generator: seed must be a non-negative integer")
    if not isinstance(split, str) or split not in _SPLIT_INDEX:
        raise ScenarioError(
            f"generator: unsupported split {split!r} (expected one of {SUPPORTED_SPLITS})"
        )
    definition = get_scenario(scenario_id)
    fn = _GENERATORS.get(scenario_id)
    if fn is None or definition.support_status in {"planned", "unsupported"}:
        raise ScenarioError(
            f"generator: scenario {scenario_id!r} does not have an offline generator"
        )
    merged: dict[str, Json] = dict(dimensions) if dimensions is not None else {}
    if "split" in merged and merged["split"] != split and split != "evaluation":
        raise ScenarioError("generator: split argument conflicts with dimensions['split']")
    effective_split = str(merged.get("split", split))
    if effective_split not in _SPLIT_INDEX:
        raise ScenarioError(f"generator: unsupported split {effective_split!r}")
    merged["split"] = effective_split
    resolved_dims = definition.resolve_dimensions(merged)
    resolved_ds_id = (
        dataset_id.strip()
        if dataset_id is not None and dataset_id.strip()
        else f"{scenario_id}-{effective_split}-s{seed}"
    )
    return fn(definition, resolved_dims, seed, effective_split, resolved_ds_id)


def _write_new_bytes(directory: int, name: str, data: bytes) -> None:
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(name, flags, 0o600, dir_fd=directory)
    try:
        view = memoryview(data)
        written = 0
        while written < len(view):
            written += os.write(fd, view[written:])
    finally:
        os.close(fd)


def _generated_config_toml(
    workload: GeneratedWorkload,
    *,
    context_window_tokens: int = 8192,
    strategies: tuple[str, ...] | None = None,
) -> str:
    if strategies is None:
        strategies = (
            ("full_context", "cag", "lexical_rag", "hybrid")
            if workload.scenario_instance.scenario_id == "ref-014-repeated-query-caching"
            else ("full_context", "lexical_rag", "hybrid")
        )
    strategies_list = ", ".join(f'"{s}"' for s in strategies)
    lines = [
        "schema_version = 1",
        "",
        "[dataset]",
        'path = "."',
        "",
        "[strategies]",
        f"enabled = [{strategies_list}]",
        "",
        "[rag]",
        "top_k = 3",
        "",
        "[generation]",
        "temperature = 0.0",
        "max_output_tokens = 256",
        f"seed = {workload.seed}",
        "",
        "[budget]",
        f"context_window_tokens = {context_window_tokens}",
        "",
        "[provider]",
        'kind = "offline"',
        "",
        "[output]",
        "retain_delivered_context = false",
        "",
    ]
    if "hybrid" in strategies:
        hybrid_limit = max(257, min(1630, context_window_tokens - 300))
        lines.extend(["[hybrid]", f"full_context_max_tokens = {hybrid_limit}", ""])
    return "\n".join(lines)


def write_generated_dataset(
    workload: GeneratedWorkload,
    output_dir: str | Path,
    *,
    context_window_tokens: int = 8192,
) -> Path:
    """Materialize dataset files, profile v2, scenario_instance.json, and config.toml."""
    if type(workload) is not GeneratedWorkload:
        raise ScenarioError("generator: expected GeneratedWorkload")
    if type(context_window_tokens) is not int or context_window_tokens <= 256:
        raise ScenarioError("generator: context_window_tokens must be integer > 256")
    dest = Path(output_dir)
    if not str(output_dir).strip():
        raise ScenarioError("output: destination directory is empty")

    # Pre-validate configuration BEFORE reserving or creating any output directory
    ExperimentConfig.from_dict(
        {
            "dataset": {"path": str(dest)},
            "strategies": {"enabled": ["full_context", "lexical_rag", "hybrid"]},
            "budget": {"context_window_tokens": context_window_tokens},
            "hybrid": {"full_context_max_tokens": max(257, min(1630, context_window_tokens))},
        },
        base=dest,
    )

    try:
        dest.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError):
        raise ScenarioError(
            "output: destination directory already exists or cannot be created"
        ) from None

    docs_jsonl = "\n".join(canonical(d.to_dict()) for d in workload.dataset.corpus) + "\n"
    qs_jsonl = (
        "\n".join(canonical({"id": q.id, "text": q.text}) for q in workload.dataset.questions)
        + "\n"
    )
    anns_jsonl = "\n".join(canonical(a.to_dict()) for a in workload.dataset.annotations) + "\n"
    manifest_json = canonical(workload.dataset.manifest.to_dict()) + "\n"
    profile_json = workload.reference_profile._snapshot + "\n"
    instance_json = canonical(workload.scenario_instance.to_dict()) + "\n"
    toml_text = _generated_config_toml(workload, context_window_tokens=context_window_tokens)

    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        dir_fd = os.open(dest, flags)
    except OSError:
        raise ScenarioError("output: cannot open newly created destination directory") from None

    try:
        files: list[tuple[str, bytes]] = [
            ("manifest.json", manifest_json.encode("utf-8")),
            ("documents.jsonl", docs_jsonl.encode("utf-8")),
            ("questions.jsonl", qs_jsonl.encode("utf-8")),
            ("annotations.jsonl", anns_jsonl.encode("utf-8")),
            ("reference_profile.json", profile_json.encode("utf-8")),
            ("scenario_instance.json", instance_json.encode("utf-8")),
            ("config.toml", toml_text.encode("utf-8")),
        ]
        for filename, data in files:
            _write_new_bytes(dir_fd, filename, data)
    except OSError as exc:
        raise ScenarioError(f"output: failed writing generated dataset ({exc})") from None
    finally:
        os.close(dir_fd)

    return dest
