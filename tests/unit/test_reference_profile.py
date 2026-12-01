import json
from pathlib import Path

import pytest

from contextra import jsonio, load_dataset
from contextra.jsonio import as_array, as_object

BASE = Path(__file__).parents[2] / "examples/evaluation-demo"


def read_profile(path: Path) -> object:
    from importlib import import_module

    return import_module("contextra.reference_profile").load_reference_profile(
        path, dataset=load_dataset(BASE / "dataset")
    )


def test_authored_identity_and_overlap(tmp_path: Path) -> None:
    data = as_object(jsonio.loads((BASE / "profile.json").read_text()))
    dst = tmp_path / "profile.json"
    material = as_array(data["questions"])
    components = as_array(as_object(material[0])["components"])
    as_object(components[1])["variants"] = ["locker RT-7"]
    dst.write_text(json.dumps(data))
    profile = read_profile(dst)
    dst.write_text(json.dumps(data, indent=4))
    assert profile == read_profile(dst)
    material.reverse()
    dst.write_text(json.dumps(data))
    assert profile != read_profile(dst)


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "duplicate",
        "unknown",
        "zero",
        "wrong-dataset",
        "bad-date",
        "unknown-key",
        "citation",
        "unanswerable",
        "empty",
        "variant-duplicate",
        "containment",
        "boolean-revision",
    ],
)
def test_invalid_profile(tmp_path: Path, case: str) -> None:
    data = as_object(jsonio.loads((BASE / "profile.json").read_text()))
    qs = as_array(data["questions"])
    cs = as_array(as_object(qs[0])["components"])
    first, second = map(as_object, cs)
    match case:
        case "missing":
            qs.pop()
        case "duplicate":
            qs[1] = qs[0]
        case "unknown":
            as_object(qs[0])["question_id"] = "alien"
        case "zero":
            cs.clear()
        case "wrong-dataset":
            as_object(data["dataset"])["fingerprint"] = "f" * 64
        case "bad-date":
            as_object(data["provenance"])["reviewed_on"] = "2026-02-31"
        case "unknown-key":
            data["private-key"] = True
        case "citation":
            first["gold_refs"] = [2]
        case "unanswerable":
            as_object(qs[1])["components"] = list(cs)
        case "empty":
            first["variants"] = ["!!!"]
        case "variant-duplicate":
            first["variants"] = ["BLUE LOCKER", "blue locker"]
        case "containment":
            second["variants"] = ["locker"]
        case "boolean-revision":
            data["revision"] = True
    dst = tmp_path / "profile.json"
    dst.write_text(json.dumps(data))
    with pytest.raises(jsonio.EvaluationError, match="^profile: invalid input$"):
        read_profile(dst)
