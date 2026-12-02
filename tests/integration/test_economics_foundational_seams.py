from importlib import import_module
from pathlib import Path
from typing import Any

import pytest

from contextra import (
    evaluate_result,
    load_builtin_dataset,
    load_config,
    load_dataset,
    run_experiment,
)
from contextra.dataset import _read_bounded_builtin_dataset, _read_bounded_dataset
from contextra.jsonio import EconomicsError, EvaluationError, Json, as_object, canonical
from contextra.reference_profile import (
    _load_bounded_reference_profile,
    _validate_economics_profile,
    load_reference_profile,
)
from contextra.replay import _evaluate_replay, _validate_evaluation_payload
from contextra.replay_source import _read_replay_with_data, read_replay_source

ROOT = Path(__file__).parents[2]
DEMO = ROOT / "examples/evaluation-demo"
M1_PIN = ROOT / "tests/fixtures/results/m1-offline-v1.json"
M1_PROFILE = DEMO / "reference-v1-profile.json"


def _make_demo_result(tmp_path: Path) -> tuple[Path, Path, Path]:
    result = run_experiment(load_config(DEMO / "config.toml"))
    res_path = tmp_path / "demo-result.json"
    res_path.write_text(canonical(result.to_dict()))
    return res_path, DEMO / "dataset", DEMO / "profile.json"


def test_single_read_replay_and_evaluate_replay_seams(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    res_path, ds_path, prof_path = _make_demo_result(tmp_path)
    dataset = load_dataset(ds_path)
    profile = load_reference_profile(prof_path, dataset=dataset)

    raw = res_path.read_bytes()
    replay, payload = _read_replay_with_data(raw, dataset, economics_mode=True)
    assert isinstance(payload, dict)
    assert replay.identity.schema == "contextra.result/2"

    # Public read_replay_source remains unchanged
    legacy_replay = read_replay_source(res_path, dataset)
    assert legacy_replay == replay

    # _evaluate_replay and _validate_evaluation_payload do not reopen source files
    open_calls: list[Path] = []
    real_open = Path.open

    def spy_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self == res_path:
            open_calls.append(self)
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", spy_open)
    artifact = _evaluate_replay(replay, dataset, profile, "eval-v2")
    validated = _validate_evaluation_payload(
        artifact.to_dict(), replay, dataset, profile, "eval-v2"
    )
    assert validated.to_dict() == artifact.to_dict()
    assert open_calls == []

    # Public evaluate_result still works identically
    direct = evaluate_result(res_path, dataset=dataset, profile=profile, evaluator="eval-v2")
    assert direct.to_dict() == artifact.to_dict()


def test_early_projected_grid_rejects_before_replay_materialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    res_path, ds_path, _ = _make_demo_result(tmp_path)
    dataset = load_dataset(ds_path)
    raw = res_path.read_bytes()

    replay_mod = import_module("contextra.replay_source")
    calls = 0
    real_orig = replay_mod._original_answer

    def spy_original(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return real_orig(*args, **kwargs)

    monkeypatch.setattr(replay_mod, "_original_answer", spy_original)
    # 2 strategies * (3 + 5 * 2 questions) = 26 entries; cap 25 must fail before row construction
    with pytest.raises(EconomicsError, match="^source: workload exceeds entry limit$"):
        _read_replay_with_data(raw, dataset, economics_mode=True, max_entries=25)
    assert calls == 0

    replay, _ = _read_replay_with_data(raw, dataset, economics_mode=True, max_entries=26)
    assert len(replay.observations) == 4
    assert calls == 4


def test_long_nonidentity_legacy_text_permitted_while_long_id_rejected(tmp_path: Path) -> None:
    # Build a valid schema-1 dataset with non-identity document/question/answer text > 4096 chars
    long_ds_dir = tmp_path / "long_ds"
    long_ds_dir.mkdir()
    manifest = dict(
        as_object(
            import_module("contextra.jsonio").loads((DEMO / "dataset/manifest.json").read_text())
        )
    )
    manifest["schema_version"] = 1
    (long_ds_dir / "manifest.json").write_text(canonical(manifest))
    long_doc_text = "The blue locker in hallway RT-7 is unlocked. " + (
        "archive filler sentence. " * 250
    )
    assert len(long_doc_text) > 5000
    (long_ds_dir / "documents.jsonl").write_text(
        canonical({"id": "doc1", "title": "Notes", "text": long_doc_text}) + "\n"
    )
    long_q_text = "Which locker is unlocked in hallway RT-7? " + ("clarification " * 350)
    assert len(long_q_text) > 4500
    (long_ds_dir / "questions.jsonl").write_text(
        canonical({"id": "q01", "text": long_q_text}) + "\n"
    )
    (long_ds_dir / "annotations.jsonl").write_text(
        canonical(
            {
                "question_id": "q01",
                "answerable": True,
                "expected_answers": ["blue locker in hallway RT-7"],
                "evidence": [
                    {"document_id": "doc1", "quote": "The blue locker in hallway RT-7 is unlocked."}
                ],
            }
        )
        + "\n"
    )
    cfg = load_config(DEMO / "config.toml")
    long_cfg_path = tmp_path / "config.toml"
    long_cfg_path.write_text(
        f'[dataset]\npath = "{long_ds_dir}"\n[strategies]\nenabled = ["full_context"]\n'
        f'[provider]\nkind = "offline"\n'
    )
    long_ds = _read_bounded_dataset(long_ds_dir)
    assert len(long_ds.corpus[0].text) > 5000
    assert cfg.provider_identity.kind == "offline"
    long_result = run_experiment(load_config(long_cfg_path))
    long_raw = canonical(long_result.to_dict()).encode()
    replay_long, _ = _read_replay_with_data(long_raw, long_ds, economics_mode=True)
    assert len(replay_long.observations) == 1

    # Economic identity at 4096 code points is permitted, while 4097 rejects in economics seams
    # and remains permitted in legacy load_dataset/read_replay_source/load_reference_profile.
    base_manifest = dict(
        as_object(
            import_module("contextra.jsonio").loads((DEMO / "dataset/manifest.json").read_text())
        )
    )
    for id_len, allowed in ((4096, True), (4097, False)):
        ds_dir = tmp_path / f"ds_{id_len}"
        ds_dir.mkdir()
        m_copy = dict(base_manifest)
        m_copy["dataset_id"] = "d" * id_len
        (ds_dir / "manifest.json").write_text(canonical(m_copy))
        for fname in ("documents.jsonl", "questions.jsonl", "annotations.jsonl"):
            (ds_dir / fname).write_bytes((DEMO / "dataset" / fname).read_bytes())
        legacy_ds = load_dataset(ds_dir)
        cfg_file = tmp_path / f"cfg_{id_len}.toml"
        cfg_file.write_text(
            f'[dataset]\npath = "{ds_dir}"\n[strategies]\nenabled = ["full_context"]\n'
            f'[provider]\nkind = "offline"\n'
        )
        res_bytes = canonical(run_experiment(load_config(cfg_file)).to_dict()).encode()
        res_file = tmp_path / f"res_{id_len}.json"
        res_file.write_bytes(res_bytes)
        assert read_replay_source(res_file, legacy_ds).dataset.dataset_id == "d" * id_len
        if allowed:
            bounded_ds = _read_bounded_dataset(ds_dir)
            replay_ok, _ = _read_replay_with_data(res_bytes, bounded_ds, economics_mode=True)
            assert len(replay_ok.dataset.dataset_id) == 4096
        else:
            with pytest.raises(EconomicsError, match="^dataset: invalid identifier$"):
                _read_bounded_dataset(ds_dir)
            with pytest.raises(EconomicsError, match="^source: invalid identifier$"):
                _read_replay_with_data(res_bytes, legacy_ds, economics_mode=True)


def test_bounded_dataset_and_builtin_limits(tmp_path: Path) -> None:
    from contextra.dataset import _validate_economics_dataset

    # Valid bounded local & builtin datasets
    ds = _read_bounded_dataset(DEMO / "dataset")
    assert (
        ds.manifest.to_dict()["dataset_id"]
        == load_dataset(DEMO / "dataset").manifest.to_dict()["dataset_id"]
    )
    builtin_ds = _read_bounded_builtin_dataset("reference-v1")
    assert builtin_ds.fingerprint == load_builtin_dataset("reference-v1").fingerprint

    # Manifest > max_manifest_bytes
    manifest_len = len((DEMO / "dataset/manifest.json").read_bytes())
    with pytest.raises(EconomicsError, match="^dataset: input exceeds byte limit$"):
        _read_bounded_dataset(DEMO / "dataset", max_manifest_bytes=manifest_len - 1)

    # Combined JSONL remaining budget including newline bytes
    docs_b = len((DEMO / "dataset/documents.jsonl").read_bytes())
    qs_b = len((DEMO / "dataset/questions.jsonl").read_bytes())
    ans_b = len((DEMO / "dataset/annotations.jsonl").read_bytes())
    total_jsonl = docs_b + qs_b + ans_b
    ok_ds = _read_bounded_dataset(DEMO / "dataset", max_jsonl_bytes=total_jsonl)
    assert len(ok_ds.questions) == 2
    with pytest.raises(EconomicsError, match="^dataset: input exceeds byte limit$"):
        _read_bounded_dataset(DEMO / "dataset", max_jsonl_bytes=total_jsonl - 1)

    # Record count ceiling & builtin cap enforcement
    with pytest.raises(EconomicsError, match="^dataset: invalid input$"):
        _read_bounded_dataset(DEMO / "dataset", max_records=1)
    with pytest.raises(EconomicsError, match="^dataset: input exceeds byte limit$"):
        _read_bounded_builtin_dataset("reference-v1", max_jsonl_bytes=10)
    assert load_builtin_dataset("reference-v1").fingerprint == builtin_ds.fingerprint

    # Depth > 24 in JSONL document metadata fails economics precheck, plus injectable max_depth
    bad_ds = tmp_path / "deep_ds"
    bad_ds.mkdir()
    for fname in ("manifest.json", "questions.jsonl", "annotations.jsonl"):
        (bad_ds / fname).write_bytes((DEMO / "dataset" / fname).read_bytes())
    doc_line = (DEMO / "dataset/documents.jsonl").read_text().splitlines()[0]
    doc_obj = as_object(import_module("contextra.jsonio").loads(doc_line))
    meta_nested: Json = 1
    for _ in range(25):
        meta_nested = {"a": meta_nested}
    doc_obj["metadata"] = meta_nested
    rest_docs = "\n".join((DEMO / "dataset/documents.jsonl").read_text().splitlines()[1:])
    (bad_ds / "documents.jsonl").write_text(
        canonical(doc_obj) + ("\n" + rest_docs if rest_docs else "") + "\n"
    )
    with pytest.raises(EconomicsError, match="^dataset: invalid input$"):
        _read_bounded_dataset(bad_ds)

    shallow_ds = tmp_path / "shallow_ds"
    shallow_ds.mkdir()
    for fname in ("manifest.json", "questions.jsonl", "annotations.jsonl"):
        (shallow_ds / fname).write_bytes((DEMO / "dataset" / fname).read_bytes())
    shallow_doc = as_object(import_module("contextra.jsonio").loads(doc_line))
    shallow_doc["metadata"] = {"tag": "ok"}  # depth 2 (root=0, metadata=1, tag=2)
    (shallow_ds / "documents.jsonl").write_text(
        canonical(shallow_doc) + ("\n" + rest_docs if rest_docs else "") + "\n"
    )
    with pytest.raises(EconomicsError, match="^dataset: invalid input$"):
        _read_bounded_dataset(shallow_ds, max_depth=2)
    assert len(_read_bounded_dataset(shallow_ds, max_depth=3).corpus) == 1
    assert len(load_dataset(shallow_ds).corpus) == 1

    # Supplied Dataset object validation
    _validate_economics_dataset(ds)
    with pytest.raises(EconomicsError, match="^dataset: invalid input$"):
        _validate_economics_dataset(ds, max_records=1)


def test_bounded_profile_and_evaluation_artifact_limits(tmp_path: Path) -> None:
    from contextra.replay import _validate_bounded_evaluation_artifact

    dataset = load_builtin_dataset("reference-v1")
    prof_bytes = len(M1_PROFILE.read_bytes())
    loaded = _load_bounded_reference_profile(M1_PROFILE, dataset=dataset, max_bytes=prof_bytes)
    assert loaded == load_reference_profile(M1_PROFILE, dataset=dataset)
    with pytest.raises(EconomicsError, match="^profile: input exceeds byte limit$"):
        _load_bounded_reference_profile(M1_PROFILE, dataset=dataset, max_bytes=prof_bytes - 1)
    with pytest.raises(EconomicsError, match="^profile: invalid input$"):
        _load_bounded_reference_profile(M1_PROFILE, dataset=dataset, max_questions=1)
    with pytest.raises(EconomicsError, match="^profile: invalid input$"):
        _load_bounded_reference_profile(M1_PROFILE, dataset=dataset, max_components=1)
    # Public load_reference_profile raises EvaluationError cleanly
    with pytest.raises(EvaluationError):
        load_reference_profile(tmp_path / "missing.json", dataset=dataset)

    _validate_economics_profile(loaded, dataset)
    with pytest.raises(EconomicsError, match="^profile: invalid input$"):
        _validate_economics_profile(loaded, dataset, max_questions=1)

    eval_art = evaluate_result(M1_PIN, dataset=dataset, profile=loaded, evaluator="eval-v2")
    _validate_bounded_evaluation_artifact(eval_art)
    with pytest.raises(EconomicsError, match="^evaluation: invalid input$"):
        _validate_bounded_evaluation_artifact(eval_art, max_rows=1)
