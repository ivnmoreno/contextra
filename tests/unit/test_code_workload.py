"""Unit, property and adversarial boundary tests for REF-007 code-workload contracts."""

from __future__ import annotations

import hashlib
import json
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from contextra.code_report import (
    load_builtin_code_profile,
    load_code_profile,
)
from contextra.code_workload import (
    CODE_CATEGORIES,
    CODE_DATASETS,
    MAX_CODE_FILE_BYTES,
    MAX_CODE_RESPONSE_BYTES,
    compute_snapshot_sha256,
    derive_line_range,
    evaluate_code_answer,
    min_distinct_route_documents,
    validate_code_dataset,
    validate_code_document_metadata,
    validate_code_path,
    validate_code_source_text,
    view_code_lines,
)
from contextra.dataset import (
    Dataset,
    DatasetManifest,
    Document,
    Evidence,
    ExecutionQuestion,
    QuestionAnnotation,
    load_builtin_dataset,
    load_dataset,
)
from contextra.jsonio import EvaluationError
from contextra.passages import segment
from contextra.reference_profile import (
    DatasetIdentity,
    EvidenceAtom,
    EvidenceGroup,
    SufficientRoute,
    load_builtin_reference_profile,
    load_reference_profile,
)


def _tiny_code_files(tmp_path: Path) -> dict[str, Any]:
    """Write a minimal valid 2-file schema-2 code dataset + reference-profile/2 + code-profile/1."""
    ds_dir = tmp_path / "ds"
    ds_dir.mkdir(parents=True, exist_ok=True)
    files = [
        ("a.py", "python", "source", 'FIRST = "Alpha"\n'),
        ("b.py", "python", "source", 'SECOND = "Beta"\n'),
    ]
    docs_jsonl = []
    inv = []
    for path, lang, role, text in files:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        meta = {
            "repository_id": "tiny-repo",
            "revision": "r1",
            "programming_language": lang,
            "file_role": role,
            "license": "Apache-2.0",
            "source_sha256": digest,
        }
        docs_jsonl.append(json.dumps({"id": path, "text": text, "title": path, "metadata": meta}))
        inv.append({"path": path, **meta})

    manifest = {
        "schema_version": 2,
        "dataset_id": "tiny-code-v1",
        "version": "1.0.0",
        "title": "Tiny Code",
        "description": "Tiny synthetic test dataset.",
        "license": "Apache-2.0",
        "provenance": "Unit test fixture",
        "language": "en",
        "files": {
            "documents": "documents.jsonl",
            "questions": "questions.jsonl",
            "annotations": "annotations.jsonl",
        },
    }
    (ds_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (ds_dir / "documents.jsonl").write_text("\n".join(docs_jsonl) + "\n", encoding="utf-8")
    questions = [
        {"id": "q1", "text": 'What is FIRST? Return JSON with key "value".'},
        {"id": "q2", "text": 'Combine FIRST and SECOND. Return JSON with key "pair".'},
        {"id": "q3", "text": 'What is MISSING? Return JSON with key "value".'},
    ]
    (ds_dir / "questions.jsonl").write_text(
        "\n".join(json.dumps(q) for q in questions) + "\n", encoding="utf-8"
    )
    annotations = [
        {
            "question_id": "q1",
            "answerable": True,
            "category": "exact_lookup",
            "expected_answers": ["Alpha"],
            "evidence": [
                {"document_id": "a.py", "passage_id": "a.py#1", "quote": 'FIRST = "Alpha"'}
            ],
        },
        {
            "question_id": "q2",
            "answerable": True,
            "category": "cross_file_reasoning",
            "expected_answers": ["AlphaBeta"],
            "evidence": [
                {"document_id": "a.py", "passage_id": "a.py#1", "quote": 'FIRST = "Alpha"'},
                {"document_id": "b.py", "passage_id": "b.py#1", "quote": 'SECOND = "Beta"'},
            ],
        },
        {
            "question_id": "q3",
            "answerable": False,
            "category": "exact_lookup",
            "expected_answers": [],
            "evidence": [],
        },
    ]
    (ds_dir / "annotations.jsonl").write_text(
        "\n".join(json.dumps(a) for a in annotations) + "\n", encoding="utf-8"
    )
    dataset = load_dataset(ds_dir)
    ds_ident = DatasetIdentity.from_dataset(dataset).to_dict()
    ref_obj = {
        "schema": "contextra.reference-profile/2",
        "profile_id": "tiny-ref",
        "revision": 1,
        "dataset": ds_ident,
        "provenance": {"author": "Test", "basis": "Unit test fixture"},
        "questions": [
            {
                "question_id": "q1",
                "components": [{"component_id": "c1", "variants": ["Alpha"], "gold_refs": [1]}],
                "sufficient_routes": [
                    {
                        "route_id": "r1",
                        "groups": [
                            {
                                "group_id": "g1",
                                "atoms": [
                                    {
                                        "atom_id": "a1",
                                        "document_id": "a.py",
                                        "passage_id": "a.py#1",
                                        "char_start": 0,
                                        "char_end": 15,
                                        "quote": 'FIRST = "Alpha"',
                                    }
                                ],
                            }
                        ],
                    }
                ],
            },
            {
                "question_id": "q2",
                "components": [
                    {"component_id": "c1", "variants": ["AlphaBeta"], "gold_refs": [1, 2]}
                ],
                "sufficient_routes": [
                    {
                        "route_id": "r1",
                        "groups": [
                            {
                                "group_id": "g1",
                                "atoms": [
                                    {
                                        "atom_id": "a1",
                                        "document_id": "a.py",
                                        "passage_id": "a.py#1",
                                        "char_start": 0,
                                        "char_end": 15,
                                        "quote": 'FIRST = "Alpha"',
                                    }
                                ],
                            },
                            {
                                "group_id": "g2",
                                "atoms": [
                                    {
                                        "atom_id": "a1",
                                        "document_id": "b.py",
                                        "passage_id": "b.py#1",
                                        "char_start": 0,
                                        "char_end": 15,
                                        "quote": 'SECOND = "Beta"',
                                    }
                                ],
                            },
                        ],
                    }
                ],
            },
            {"question_id": "q3", "components": []},
        ],
    }
    ref_path = ds_dir / "profile.json"
    ref_path.write_text(json.dumps(ref_obj), encoding="utf-8")
    ref_profile = load_reference_profile(ref_path, dataset=dataset)
    snap_sha = compute_snapshot_sha256(inv)
    code_obj = {
        "schema": "contextra.code-profile/1",
        "profile_id": "tiny-code",
        "revision": 1,
        "dataset": ds_ident,
        "reference_profile": {
            "schema": "contextra.reference-profile/2",
            "profile_id": ref_profile.profile_id,
            "revision": ref_profile.revision,
            "fingerprint": ref_profile.fingerprint,
        },
        "repository": {"repository_id": "tiny-repo", "revision": "r1", "snapshot_sha256": snap_sha},
        "provenance": {
            "author": "Test",
            "authored_on": "2026-12-06",
            "basis": "Unit fixture",
            "review_status": "provisional",
        },
        "questions": [
            {
                "question_id": "q1",
                "category": "exact_lookup",
                "answer_keys": ["value"],
                "alternatives": [{"value": "Alpha"}],
                "rationale": "Reads FIRST from a.py.",
            },
            {
                "question_id": "q2",
                "category": "cross_file_reasoning",
                "answer_keys": ["pair"],
                "alternatives": [{"pair": "AlphaBeta"}],
                "rationale": "Combines a.py and b.py.",
            },
            {
                "question_id": "q3",
                "category": "exact_lookup",
                "answer_keys": ["value"],
                "alternatives": [],
                "rationale": "MISSING is absent.",
            },
        ],
    }
    code_path = ds_dir / "code-profile.json"
    code_path.write_text(json.dumps(code_obj), encoding="utf-8")
    return {
        "dir": ds_dir,
        "dataset": dataset,
        "ref_path": ref_path,
        "ref_profile": ref_profile,
        "code_path": code_path,
        "ref_obj": ref_obj,
        "code_obj": code_obj,
    }


def test_validate_code_path_and_text_bounds() -> None:
    assert validate_code_path("README.md") == "README.md"
    assert validate_code_path("src/pkg/sub_module-1.py") == "src/pkg/sub_module-1.py"
    for bad_path in (
        "",
        "   ",
        "/abs/path.py",
        "./rel.py",
        "../escape.py",
        "src/../a.py",
        "src\\a.py",
        "src//a.py",
        "src/with space.py",
        "src/frag#1.py",
        "a" * 241,
    ):
        with pytest.raises(ValueError):
            validate_code_path(bad_path)

    encoded = validate_code_source_text("Côte Nord — 500 µs\nnext\n")
    assert encoded == "Côte Nord — 500 µs\nnext\n".encode()
    for bad_text in (
        "",
        "   \n\t",
        "\ufeffx\n",
        "a\x00b\n",
        "a\r\nb\n",
        "x\ud800",
        "a" * (MAX_CODE_FILE_BYTES + 1),
    ):
        with pytest.raises(ValueError):
            validate_code_source_text(bad_text)


def test_validate_metadata_and_dataset_constraints(tmp_path: Path) -> None:
    src = 'FIRST = "Alpha"\n'
    raw_bytes = src.encode("utf-8")
    good_meta = {
        "repository_id": "repo-1",
        "revision": "r1",
        "programming_language": "python",
        "file_role": "source",
        "license": "Apache-2.0",
        "source_sha256": hashlib.sha256(raw_bytes).hexdigest(),
    }
    assert validate_code_document_metadata(good_meta, raw_bytes)["license"] == "Apache-2.0"
    with pytest.raises(ValueError, match="source_sha256"):
        validate_code_document_metadata(good_meta | {"source_sha256": "0" * 64}, raw_bytes)
    with pytest.raises(ValueError, match="programming_language"):
        validate_code_document_metadata(good_meta | {"programming_language": "rust"}, raw_bytes)

    bundle = _tiny_code_files(tmp_path)
    ds: Dataset = bundle["dataset"]
    info = validate_code_dataset(ds)
    assert info.repository_id == "tiny-repo"
    assert info.total_paragraphs == 2

    # Unsorted path inventory rejected
    unsorted = Dataset(
        manifest=ds.manifest,
        corpus=(ds.corpus[1], ds.corpus[0]),
        questions=ds.questions,
        annotations=ds.annotations,
    )
    with pytest.raises(ValueError, match="ordered lexicographically"):
        validate_code_dataset(unsorted)

    # Non-code dataset rejected (no python/typescript files)
    manifest = DatasetManifest(json.dumps(ds.manifest.to_dict()))
    only_txt_meta = {
        "repository_id": "tiny-repo",
        "revision": "r1",
        "programming_language": "none",
        "file_role": "documentation",
        "license": "Apache-2.0",
        "source_sha256": hashlib.sha256(b"hello\n").hexdigest(),
    }
    doc = Document("README.md", "hello\n", "README.md", json.dumps(only_txt_meta), True)
    q = ExecutionQuestion("q1", "Where?")
    p = segment((doc,))[0]
    ann = QuestionAnnotation(
        "q1",
        True,
        ("hello",),
        (Evidence("README.md", "hello", p.passage_id),),
        category="exact_lookup",
    )
    with pytest.raises(ValueError, match="at least one"):
        validate_code_dataset(Dataset(manifest, (doc,), (q,), (ann,)))


def test_code_exact_v1_scoring_semantics() -> None:
    keys = ("path", "symbol")
    alts = ({"path": "src/a.py", "symbol": "Router"}, {"path": "src/b.py", "symbol": "RouterV2"})

    # Positives: exact, reordered JSON keys, outer whitespace, JSON string escape equivalence
    assert (
        evaluate_code_answer(
            "completed",
            '{"symbol":"Router","path":"src/a.py"}',
            answerable=True,
            answer_keys=keys,
            alternatives=alts,
        ).outcome
        == "exact_match"
    )
    assert (
        evaluate_code_answer(
            "completed",
            '\n  { "path" : "src/\\u0062.py", "symbol": "RouterV2" }  ',
            answerable=True,
            answer_keys=keys,
            alternatives=alts,
        ).outcome
        == "exact_match"
    )

    # Negatives: case sensitivity, extra whitespace inside value, wrong value
    for mismatch in (
        '{"path": "SRC/a.py", "symbol": "Router"}',
        '{"path": "src/a.py ", "symbol": "Router"}',
        '{"path": "src/a.py", "symbol": "Other"}',
    ):
        score = evaluate_code_answer(
            "completed", mismatch, answerable=True, answer_keys=keys, alternatives=alts
        )
        assert score.outcome == "exact_mismatch" and score.format_state == "valid"

    for invalid in (
        '{"path": "src/a.py"}',
        '{"path": "src/a.py", "symbol": "Router", "extra": "x"}',
        '{"path": "src/a.py", "symbol": "Router", "symbol": "Router"}',
        '{"path": "src/a.py", "symbol": 123}',
        '{"path": "src/a.py", "symbol": null}',
        '{"path": ["src/a.py"], "symbol": "Router"}',
        '{"path": "src/a.py", "symbol": NaN}',
        '```json\n{"path": "src/a.py", "symbol": "Router"}\n```',
        'Here is the answer: {"path": "src/a.py", "symbol": "Router"}',
        '"INSUFFICIENT_INFORMATION"',
        '["src/a.py", "Router"]',
        '{"path": "' + ("x" * (MAX_CODE_RESPONSE_BYTES + 1)) + '", "symbol": "Router"}',
    ):
        score = evaluate_code_answer(
            "completed", invalid, answerable=True, answer_keys=keys, alternatives=alts
        )
        assert score.outcome == "invalid_format" and score.format_state == "invalid_format"

    # Sentinel handling
    s1 = evaluate_code_answer(
        "completed",
        "  INSUFFICIENT_INFORMATION\n",
        answerable=True,
        answer_keys=keys,
        alternatives=alts,
    )
    assert s1.outcome == "unjustified_abstention" and s1.format_state == "sentinel"

    s2 = evaluate_code_answer(
        "completed",
        "insufficient_information",
        answerable=False,
        answer_keys=keys,
        alternatives=(),
    )
    assert s2.outcome == "justified_abstention" and s2.format_state == "sentinel"

    # Unanswerable non-abstention distinguishes format validity
    u_valid = evaluate_code_answer(
        "completed",
        '{"path": "src/a.py", "symbol": "INSUFFICIENT_INFORMATION"}',
        answerable=False,
        answer_keys=keys,
        alternatives=(),
    )
    assert u_valid.outcome == "non_abstention_on_unanswerable" and u_valid.format_state == "valid"
    u_bad = evaluate_code_answer(
        "completed", "Cannot tell from files", answerable=False, answer_keys=keys, alternatives=()
    )
    assert (
        u_bad.outcome == "non_abstention_on_unanswerable" and u_bad.format_state == "invalid_format"
    )

    # Non-completed rows are never fabricated as invalid/wrong answers
    for st_name in ("failed", "incompatible", "skipped", "interrupted"):
        s_nc = evaluate_code_answer(
            st_name, None, answerable=True, answer_keys=keys, alternatives=alts
        )
        assert s_nc.outcome == "not_evaluated" and s_nc.format_state == "not_evaluated"


@given(
    st.lists(
        st.lists(
            st.lists(st.sampled_from(["a.py", "b.py", "c.py", "d.py"]), min_size=1, max_size=3),
            min_size=1,
            max_size=4,
        ),
        min_size=1,
        max_size=3,
    )
)
def test_min_distinct_route_documents_matches_brute_force(
    raw_routes: list[list[list[str]]],
) -> None:
    routes = tuple(
        SufficientRoute(
            route_id=f"r{ri}",
            groups=tuple(
                EvidenceGroup(
                    group_id=f"g{gi}",
                    atoms=tuple(
                        EvidenceAtom(atom_id=f"a{ai}", document_id=doc_id, char_start=0, char_end=1)
                        for ai, doc_id in enumerate(group_docs)
                    ),
                )
                for gi, group_docs in enumerate(route_groups)
            ),
        )
        for ri, route_groups in enumerate(raw_routes)
    )
    expected = min(
        len({atom.document_id for atom in choice})
        for route in routes
        for choice in product(*(group.atoms for group in route.groups))
    )
    assert min_distinct_route_documents(routes, answerable=True) == expected


def test_cross_file_necessity_and_profile_rejection(tmp_path: Path) -> None:
    bundle = _tiny_code_files(tmp_path)
    loaded = load_code_profile(
        bundle["code_path"], dataset=bundle["dataset"], reference_profile=bundle["ref_profile"]
    )
    assert loaded.snapshot_sha256
    assert set(CODE_CATEGORIES)

    # Multi-group route where picking "a.py" in both groups collapses to 1 file must fail.
    ref_bad = dict(bundle["ref_obj"])
    ref_bad_q = [dict(q) for q in ref_bad["questions"]]
    ref_bad_q[1] = {
        **ref_bad_q[1],
        "sufficient_routes": [
            {
                "route_id": "r_shortcut",
                "groups": [
                    {
                        "group_id": "g1",
                        "atoms": [
                            {
                                "atom_id": "a1",
                                "document_id": "a.py",
                                "passage_id": "a.py#1",
                                "char_start": 0,
                                "char_end": 15,
                                "quote": 'FIRST = "Alpha"',
                            }
                        ],
                    },
                    {
                        "group_id": "g2",
                        "atoms": [
                            {
                                "atom_id": "a1",
                                "document_id": "a.py",
                                "passage_id": "a.py#1",
                                "char_start": 8,
                                "char_end": 15,
                                "quote": '"Alpha"',
                            },
                            {
                                "atom_id": "a2",
                                "document_id": "b.py",
                                "passage_id": "b.py#1",
                                "char_start": 0,
                                "char_end": 15,
                                "quote": 'SECOND = "Beta"',
                            },
                        ],
                    },
                ],
            }
        ],
    }
    ref_bad["questions"] = ref_bad_q
    ref_bad_path = tmp_path / "ref_bad.json"
    ref_bad_path.write_text(json.dumps(ref_bad), encoding="utf-8")
    bad_ref = load_reference_profile(ref_bad_path, dataset=bundle["dataset"])
    bad_code = dict(bundle["code_obj"])
    bad_code["reference_profile"] = {
        "schema": "contextra.reference-profile/2",
        "profile_id": bad_ref.profile_id,
        "revision": bad_ref.revision,
        "fingerprint": bad_ref.fingerprint,
    }
    bad_code_path = tmp_path / "code_bad.json"
    bad_code_path.write_text(json.dumps(bad_code), encoding="utf-8")
    with pytest.raises(EvaluationError, match="cross_file_reasoning requires >= 2 distinct files"):
        load_code_profile(bad_code_path, dataset=bundle["dataset"], reference_profile=bad_ref)

    # Path answer not in snapshot inventory rejected
    inv_code = dict(bundle["code_obj"])
    inv_qs = [dict(q) for q in inv_code["questions"]]
    inv_qs[0] = {
        **inv_qs[0],
        "answer_keys": ["path"],
        "alternatives": [{"path": "missing/file.py"}],
    }
    inv_code["questions"] = inv_qs
    inv_path = tmp_path / "inv_bad.json"
    inv_path.write_text(json.dumps(inv_code), encoding="utf-8")
    with pytest.raises(EvaluationError, match="does not exist in snapshot inventory"):
        load_code_profile(
            inv_path, dataset=bundle["dataset"], reference_profile=bundle["ref_profile"]
        )


def test_derive_line_range_and_view_code_lines(tmp_path: Path) -> None:
    text = "# Côte Nord — 500 µs\nFIRST = 1\nSECOND = 2\n"
    start_first = text.index("FIRST")
    end_first_nl = start_first + len("FIRST = 1\n")
    # Ends at newline -> end_line uses end-1 so line stays line 2, not line 3
    assert derive_line_range(text, start_first, end_first_nl) == (2, 2)
    assert derive_line_range(text, 0, len(text)) == (1, 3)

    bundle = _tiny_code_files(tmp_path)
    ds: Dataset = bundle["dataset"]
    rendered = view_code_lines(ds, "a.py", start_line=1, end_line=1)
    assert rendered == '   1: FIRST = "Alpha"'
    with pytest.raises(ValueError, match="unknown document_id"):
        view_code_lines(ds, "nope.py")
    with pytest.raises(ValueError, match="invalid 1-based inclusive line span"):
        view_code_lines(ds, "a.py", start_line=2, end_line=1)


def test_lf_unicode_line_separators_consistent_across_counts_and_view() -> None:
    """Unicode U+2028/U+2029 must not split LF lines in view_code_lines or metrics."""
    text = "α\u2028β\nγ\u2029δ\n"
    encoded = validate_code_source_text(text)
    meta = {
        "repository_id": "unicode-repo",
        "revision": "r1",
        "programming_language": "python",
        "file_role": "source",
        "license": "Apache-2.0",
        "source_sha256": hashlib.sha256(encoded).hexdigest(),
    }
    doc = Document("u.py", text, "u.py", json.dumps(meta), True)
    q = ExecutionQuestion("q1", 'Return JSON with key "v".')
    p = segment((doc,))[0]
    ann = QuestionAnnotation(
        "q1", True, ("γ",), (Evidence("u.py", "γ", p.passage_id),), category="exact_lookup"
    )
    manifest = DatasetManifest(
        json.dumps(
            {
                "schema_version": 2,
                "dataset_id": "unicode-code-v1",
                "version": "1.0.0",
                "title": "Unicode LF",
                "description": "LF coordination check.",
                "license": "Apache-2.0",
                "provenance": "Unit fixture",
                "language": "en",
                "files": {
                    "documents": "documents.jsonl",
                    "questions": "questions.jsonl",
                    "annotations": "annotations.jsonl",
                },
            }
        )
    )
    info = validate_code_dataset(Dataset(manifest, (doc,), (q,), (ann,)))
    assert info.total_lines == 2

    start, end = derive_line_range(text, text.index("γ"), text.index("γ") + 1)
    assert (start, end) == (2, 2)
    ns_ds = SimpleNamespace(corpus=[SimpleNamespace(id="u.py", text=text)])
    assert view_code_lines(ns_ds, "u.py", start_line=start, end_line=end).strip() == "2: γ\u2029δ"  # type: ignore[arg-type]


def test_nested_profile_scalar_types_and_deep_immutability(tmp_path: Path) -> None:
    bundle = _tiny_code_files(tmp_path)
    cp = load_code_profile(
        bundle["code_path"], dataset=bundle["dataset"], reference_profile=bundle["ref_profile"]
    )
    original = cp.to_dict()
    orig_fp = cp.fingerprint

    # Deep immutability across nested profile mappings and CodeSnapshotInfo
    with pytest.raises(TypeError):
        cp.questions[0].alternatives[0]["value"] = "wrong"  # type: ignore[index]
    with pytest.raises(TypeError):
        cp.provenance["author"] = "tamper"  # type: ignore[index]
    with pytest.raises(TypeError):
        cp.reference_profile["revision"] = 99  # type: ignore[index]
    assert cp.to_dict() == original
    assert cp.fingerprint == orig_fp

    info = validate_code_dataset(bundle["dataset"])
    with pytest.raises(TypeError):
        info.document_metadata["a.py"]["license"] = "MIT"  # type: ignore[index]

    # Wrong scalar JSON types (bool True and float 1.0 == int 1) rejected strictly
    for bad_rev in (True, 1.0):
        raw = json.loads(json.dumps(bundle["code_obj"]))
        raw["reference_profile"]["revision"] = bad_rev
        bad_path = tmp_path / f"bad_rev_{type(bad_rev).__name__}.json"
        bad_path.write_text(json.dumps(raw), encoding="utf-8")
        with pytest.raises(EvaluationError):
            load_code_profile(
                bad_path, dataset=bundle["dataset"], reference_profile=bundle["ref_profile"]
            )


def test_validate_code_dataset_checks_bounds_before_segment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = _tiny_code_files(tmp_path)
    ds: Dataset = bundle["dataset"]

    def _fail_segment(*args: object, **kwargs: object) -> object:
        raise AssertionError("segment should not run before byte and metadata checks")

    monkeypatch.setattr("contextra.code_workload.segment", _fail_segment)
    oversized_text = 'FIRST = "Alpha"\n' + ("x" * MAX_CODE_FILE_BYTES)
    bad_doc = Document(
        ds.corpus[0].id,
        oversized_text,
        ds.corpus[0].title,
        json.dumps(
            {
                "repository_id": "tiny-repo",
                "revision": "r1",
                "programming_language": "python",
                "file_role": "source",
                "license": "Apache-2.0",
                "source_sha256": hashlib.sha256(oversized_text.encode("utf-8")).hexdigest(),
            }
        ),
        True,
    )
    bad_ds = Dataset(ds.manifest, (bad_doc, ds.corpus[1]), ds.questions, ds.annotations)
    with pytest.raises(ValueError, match="byte limit"):
        validate_code_dataset(bad_ds)


def test_semantic_retrieval_packaged_questions_require_path_and_symbol() -> None:
    for name in CODE_DATASETS:
        ds = load_builtin_dataset(name)
        rp = load_builtin_reference_profile(name, dataset=ds)
        cp = load_builtin_code_profile(name, dataset=ds, reference_profile=rp)
        q_text_by_id = {q.id: q.text for q in ds.questions}
        for q in cp.questions:
            if q.category == "semantic_retrieval" and q.alternatives:
                assert {"path", "symbol"} <= set(q.answer_keys), (name, q.question_id)
                for alt in q.alternatives:
                    assert alt["symbol"] not in q_text_by_id[q.question_id]
