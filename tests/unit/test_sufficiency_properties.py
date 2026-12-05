"""Unit and Hypothesis property tests for M6 evidence sufficiency evaluation."""

import json
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from contextra import ExperimentConfig, load_dataset, run_experiment
from contextra.dataset import Evidence, QuestionAnnotation
from contextra.expanded_metrics import (
    atom_satisfied,
    merge_delivered_intervals,
    sufficiency_measure,
)
from contextra.jsonio import EvaluationError, Json, as_array, as_number, as_object, loads
from contextra.passages import segment
from contextra.reference_profile import (
    DatasetIdentity,
    EvidenceAtom,
    EvidenceGroup,
    SufficientRoute,
    load_reference_profile,
)
from contextra.replay_source import ReplayObservation, SavedRanking
from contextra.strategies import Segment
from tests.helpers import RecordingProvider


def _obs(segments: tuple[Segment, ...] | None, *, answerable: bool = True) -> ReplayObservation:
    ann = QuestionAnnotation(
        "q1",
        answerable,
        ("Alpha",) if answerable else (),
        (Evidence("d1", "Alpha evidence span.", "d1#1"),) if answerable else (),
        "fact" if answerable else "unanswerable",
    )
    return ReplayObservation(
        ("q1", "lexical_rag"),
        "completed",
        True,
        "Alpha",
        ann,
        None,
        "correct" if answerable else "justified_abstention",
        SavedRanking(3, ("d1#1",)),
        "",
        segments,
    )


def _write_minimal_dataset(root: Path) -> Path:
    ds_dir = root / "ds"
    ds_dir.mkdir(parents=True, exist_ok=True)
    docs = [
        {"id": "d1", "text": "Alpha token lives here.\n\nBeta token lives there."},
        {"id": "d2", "text": "Gamma token bridges across reports."},
    ]
    questions = [
        {"id": "q1", "text": "Where do Alpha and Beta live?"},
        {"id": "q2", "text": "What is the unknown secret?"},
    ]
    annotations = [
        {
            "question_id": "q1",
            "answerable": True,
            "expected_answers": ["Alpha Beta"],
            "evidence": [
                {"document_id": "d1", "quote": "Alpha token lives here.", "passage_id": "d1#1"}
            ],
            "category": "multi",
        },
        {
            "question_id": "q2",
            "answerable": False,
            "expected_answers": [],
            "evidence": [],
            "category": "unanswerable",
        },
    ]
    (ds_dir / "documents.jsonl").write_text("\n".join(json.dumps(x) for x in docs) + "\n")
    (ds_dir / "questions.jsonl").write_text("\n".join(json.dumps(x) for x in questions) + "\n")
    (ds_dir / "annotations.jsonl").write_text("\n".join(json.dumps(x) for x in annotations) + "\n")
    (ds_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "dataset_id": "sufficiency-unit-ds",
                "version": "1.0.0",
                "title": "Unit sufficiency test dataset",
                "description": "Tiny controlled corpus for reference-profile/2 checks.",
                "license": "Apache-2.0",
                "provenance": "Unit test fixture.",
                "language": "en",
                "files": {
                    "documents": "documents.jsonl",
                    "questions": "questions.jsonl",
                    "annotations": "annotations.jsonl",
                },
            }
        )
    )
    return ds_dir


def test_interval_merge_handles_contiguous_overlapping_and_unordered_spans() -> None:
    merged = merge_delivered_intervals(
        (
            Segment("d1", 10, 20, "a" * 64, "d1#2"),
            Segment("d1", 5, 10, "b" * 64, "d1#1"),
            Segment("d1", 25, 30, "c" * 64, "d1#3"),
            Segment("d1", 18, 22, "d" * 64, "d1#2"),
            Segment("d1", 0, 0, "e" * 64, "d1#0"),
            Segment("d2", 2, 7, "f" * 64, "d2#1"),
        )
    )
    assert merged == {
        "d1": ((5, 22), (25, 30)),
        "d2": ((2, 7),),
    }
    assert atom_satisfied(EvidenceAtom("a1", "d1", 5, 22, None, None), merged)
    assert atom_satisfied(EvidenceAtom("a2", "d1", 6, 15, None, None), merged)
    assert not atom_satisfied(EvidenceAtom("a3", "d1", 21, 26, None, None), merged)


@settings(max_examples=60)
@given(
    spans_a=st.lists(
        st.tuples(
            st.sampled_from(["d1", "d2"]),
            st.integers(min_value=0, max_value=40),
            st.integers(min_value=1, max_value=15),
        ),
        min_size=0,
        max_size=6,
    ),
    spans_b=st.lists(
        st.tuples(
            st.sampled_from(["d1", "d2"]),
            st.integers(min_value=0, max_value=40),
            st.integers(min_value=1, max_value=15),
        ),
        min_size=0,
        max_size=6,
    ),
)
def test_sufficiency_monotonicity_under_delivered_superset(
    spans_a: list[tuple[str, int, int]],
    spans_b: list[tuple[str, int, int]],
) -> None:
    routes = (
        SufficientRoute(
            "r1",
            (
                EvidenceGroup(
                    "g1",
                    (
                        EvidenceAtom("a1", "d1", 5, 12, None, None),
                        EvidenceAtom("a2", "d2", 0, 8, None, None),
                    ),
                ),
                EvidenceGroup(
                    "g2",
                    (EvidenceAtom("a3", "d2", 18, 28, None, None),),
                ),
            ),
        ),
        SufficientRoute(
            "r2",
            (EvidenceGroup("g3", (EvidenceAtom("a4", "d1", 25, 35, None, None),)),),
        ),
    )
    segs_a = tuple(Segment(doc, start, start + length, "0" * 64) for doc, start, length in spans_a)
    segs_b = segs_a + tuple(
        Segment(doc, start, start + length, "0" * 64) for doc, start, length in spans_b
    )
    m_a = sufficiency_measure(_obs(segs_a), routes)
    m_b = sufficiency_measure(_obs(segs_b), routes)
    assert as_number(m_b["best_route_group_coverage"]) >= as_number(
        m_a["best_route_group_coverage"]
    )
    if m_a["sufficient"] is True:
        assert m_b["sufficient"] is True


@settings(max_examples=50)
@given(
    spans=st.lists(
        st.tuples(
            st.sampled_from(["d1", "d2"]),
            st.integers(min_value=0, max_value=30),
            st.integers(min_value=1, max_value=12),
        ),
        min_size=1,
        max_size=6,
    )
)
def test_sufficiency_duplicate_and_order_invariance(spans: list[tuple[str, int, int]]) -> None:
    routes = (
        SufficientRoute(
            "r1",
            (
                EvidenceGroup("g1", (EvidenceAtom("a1", "d1", 4, 10, None, None),)),
                EvidenceGroup("g2", (EvidenceAtom("a2", "d2", 8, 16, None, None),)),
            ),
        ),
    )
    segs = tuple(Segment(doc, s, s + length, "0" * 64) for doc, s, length in spans)
    duplicated_reversed = tuple(reversed(segs)) + segs
    assert sufficiency_measure(_obs(segs), routes) == sufficiency_measure(
        _obs(duplicated_reversed), routes
    )


def test_ground_truth_routes_do_not_leak_into_execution(tmp_path: Path) -> None:
    ds_dir = _write_minimal_dataset(tmp_path)
    dataset = load_dataset(ds_dir)
    secret_marker = "SECRET_ROUTE_MARKER"
    profile_payload = {
        "schema": "contextra.reference-profile/2",
        "profile_id": "unit-v2",
        "revision": 1,
        "dataset": DatasetIdentity.from_dataset(dataset).to_dict(),
        "provenance": {"author": "unit-test", "basis": "authored ground truth"},
        "questions": [
            {
                "question_id": "q1",
                "components": [{"component_id": "c1", "variants": ["Alpha"], "gold_refs": [1]}],
                "sufficient_routes": [
                    {
                        "route_id": f"route_{secret_marker}",
                        "groups": [
                            {
                                "group_id": "g1",
                                "atoms": [
                                    {
                                        "atom_id": "a1",
                                        "document_id": "d1",
                                        "char_start": 0,
                                        "char_end": 23,
                                        "passage_id": "d1#1",
                                        "quote": "Alpha token lives here.",
                                    }
                                ],
                            }
                        ],
                    }
                ],
            },
            {"question_id": "q2", "components": []},
        ],
    }
    profile_path = tmp_path / "profile_v2.json"
    profile_path.write_text(json.dumps(profile_payload))
    profile = load_reference_profile(profile_path, dataset=dataset)
    assert profile.questions[0].sufficient_routes is not None

    cfg = ExperimentConfig.from_dict(
        {
            "dataset": {"path": str(ds_dir)},
            "strategies": {"enabled": ["full_context", "lexical_rag", "hybrid"]},
            "provider": {"authorize_injected_provider": True},
        }
    )
    rec = RecordingProvider(cfg)
    result = run_experiment(cfg, provider=rec)
    serialized = json.dumps(result.to_dict())
    assert secret_marker not in serialized
    for req in rec.calls:
        assert secret_marker not in req.system
        assert secret_marker not in req.user


@pytest.mark.parametrize(
    "case",
    [
        "unanswerable-empty-list",
        "unanswerable-nonempty-routes",
        "answerable-empty-routes",
        "duplicate-atom-span",
        "duplicate-group",
        "duplicate-route",
        "out-of-bounds-span",
        "whitespace-only-span",
        "passage-escape",
        "mismatched-quote",
        "bool-coord",
    ],
)
def test_reference_profile_v2_rejects_invalid_sufficient_routes(tmp_path: Path, case: str) -> None:
    ds_dir = _write_minimal_dataset(tmp_path)
    dataset = load_dataset(ds_dir)
    passages = {p.passage_id: p for p in segment(dataset.corpus)}
    p1 = passages["d1#1"]
    p2 = passages["d1#2"]
    assert p1.char_end > p1.char_start and p2.char_end > p2.char_start

    base_atom: dict[str, Json] = {
        "atom_id": "a1",
        "document_id": "d1",
        "char_start": 0,
        "char_end": 23,
        "passage_id": "d1#1",
        "quote": "Alpha token lives here.",
    }
    q1: dict[str, Json] = {
        "question_id": "q1",
        "components": [{"component_id": "c1", "variants": ["Alpha"], "gold_refs": [1]}],
        "sufficient_routes": [
            {"route_id": "r1", "groups": [{"group_id": "g1", "atoms": [dict(base_atom)]}]}
        ],
    }
    q2: dict[str, Json] = {"question_id": "q2", "components": []}

    routes = as_array(q1["sufficient_routes"])
    r0 = as_object(routes[0])
    groups = as_array(r0["groups"])
    atoms = as_array(as_object(groups[0])["atoms"])
    a0 = as_object(atoms[0])

    match case:
        case "unanswerable-empty-list":
            q2["sufficient_routes"] = []
        case "unanswerable-nonempty-routes":
            q2["sufficient_routes"] = [
                {"route_id": "rx", "groups": [{"group_id": "gx", "atoms": [dict(base_atom)]}]}
            ]
        case "answerable-empty-routes":
            q1["sufficient_routes"] = []
        case "duplicate-atom-span":
            dup = dict(base_atom)
            dup["atom_id"] = "a2"
            atoms.append(dup)
        case "duplicate-group":
            groups.append({"group_id": "g2", "atoms": [dict(base_atom, atom_id="a2")]})
        case "duplicate-route":
            routes.append(
                {
                    "route_id": "r2",
                    "groups": [{"group_id": "g2", "atoms": [dict(base_atom, atom_id="a2")]}],
                }
            )
        case "out-of-bounds-span":
            a0.pop("passage_id")
            a0.pop("quote")
            a0["char_end"] = 999
        case "whitespace-only-span":
            a0.pop("passage_id")
            a0.pop("quote")
            # "\n\n" between p1 and p2
            a0["char_start"] = p1.char_end
            a0["char_end"] = p2.char_start
        case "passage-escape":
            a0["char_end"] = p2.char_end
            a0.pop("quote")
        case "mismatched-quote":
            a0["quote"] = "Wrong quote text"
        case "bool-coord":
            a0["char_start"] = False

    payload = {
        "schema": "contextra.reference-profile/2",
        "profile_id": "bad-v2",
        "revision": 1,
        "dataset": DatasetIdentity.from_dataset(dataset).to_dict(),
        "provenance": {"author": "unit-test", "basis": "invalid check"},
        "questions": [q1, q2],
    }
    path = tmp_path / "bad_profile.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(EvaluationError, match="^profile: invalid input$"):
        load_reference_profile(path, dataset=dataset)
    assert loads(path.read_text()) is not None
