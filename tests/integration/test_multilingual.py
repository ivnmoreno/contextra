from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from shutil import copytree

import pytest

from contextra import (
    ExperimentConfig,
    ReportingError,
    ScenarioError,
    compare_runs,
    derive_economics,
    derive_language_report,
    evaluate_result,
    generate_scenario_dataset,
    get_scenario,
    instantiate_scenario,
    load_builtin_dataset,
    load_builtin_reference_profile,
    load_dataset,
    load_pricing,
    load_reference_profile,
    project_run,
    run_experiment,
    run_suite,
    verify_bundle,
    verify_language_report,
    write_export_bundle,
    write_language_report,
)
from contextra.cli import main
from contextra.dataset import DatasetManifest
from contextra.embeddings import EmbeddingRequest, EmbeddingResponse, ResolvedIdentity
from contextra.jsonio import Json, as_array, as_object, as_string, canonical, fingerprint, loads
from contextra.language_report import _contrast
from contextra.multilingual import CONDITIONS, PRIMARY_STRATEGIES, language_instruction
from contextra.passages import segment
from contextra.providers import GenerationRequest, GenerationResponse, ProviderError
from contextra.results import deterministic_fingerprint
from contextra.retrieval import tokenize
from contextra.suites import SuiteRunResult
from tests.helpers import RecordingEmbedding, RecordingProvider, dense_config, rows
from tests.helpers_reporting import block_network_sockets

NAME = "ref004-mul-en-en-v1"
SCENARIO = "ref-004-multilingual"
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "src/contextra/data"


def _read(path: Path) -> dict[str, Json]:
    return as_object(loads(path.read_text(encoding="utf-8")))


def _config(strategies: tuple[str, ...], extra: dict[str, Json] | None = None) -> ExperimentConfig:
    data: dict[str, Json] = {
        "dataset": {"builtin": NAME},
        "strategies": {"enabled": list[Json](strategies)},
        "prompt": {"instructions": language_instruction("en")},
    }
    return ExperimentConfig.from_dict(data | (extra or {}))


@pytest.fixture
def suite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SuiteRunResult:
    with block_network_sockets(monkeypatch):
        return run_suite("multilingual", tmp_path / "suite", evaluate=True)


def test_fixed_matrix_and_independently_counted_mixed_relations(suite: SuiteRunResult) -> None:
    summary = _read(suite.output_dir / "language/language_suite.json")
    assert summary["scheduled_observations"] == 168
    assert summary["answerable_observations"] == 126
    assert summary["unanswerable_observations"] == 42
    assert summary["case_count"] == 8
    assert summary["question_instances"] == 56
    assert [entry.entry_id for entry in suite.entries] == list(CONDITIONS)
    french = load_builtin_dataset("ref004-fr-fr-fr-v1")
    query_control = load_builtin_dataset("ref004-fr-en-fr-v1")
    assert query_control.questions == load_builtin_dataset("ref004-fr-en-en-v1").questions
    for entry in suite.entries:
        dataset = load_builtin_dataset(entry.entry_id)
        instance = instantiate_scenario(SCENARIO, dataset)
        assert instance.dimensions["condition"] == entry.entry_id
        assert len(dataset.corpus) == 12 and len(dataset.questions) == 8
        assert sum(a.answerable for a in dataset.annotations) == 6
        if entry.entry_id.startswith("ref004-fr-"):
            assert dataset.corpus == french.corpus
        assert entry.strategies == PRIMARY_STRATEGIES
        assert entry.completed_observations == entry.configured_observations == 24
        assert entry.evaluation_status == "evaluated_v2"
        result = _read(entry.result_path)
        assert result["schema"] == "contextra.result/2"
        for row in map(as_object, as_array(result["observations"])):
            if row["strategy_id"] == "full_context":
                assert row["status"] == "completed"
                assert len(as_array(as_object(row["delivered_context"])["segments"])) == 12
    mixed = load_builtin_dataset(NAME)
    mixed_entry = suite.entries[-1]
    report = _read(mixed_entry.result_path.parents[2] / "language/language_report.json")
    assert report["cross_language_required_questions"] == {
        "numerator": 3,
        "denominator": 6,
        "fraction": 0.5,
    }
    assert report["answer_language_adherence"] == "not_measured"
    safe_rows = list(map(as_object, as_array(report["rows"])))
    expected = (
        "same_only",
        "same_only",
        "cross_only",
        "cross_only",
        "mixed_required",
        "same_available_alternative",
        "not_applicable",
        "not_applicable",
    )
    for strategy in PRIMARY_STRATEGIES:
        selected = [r for r in safe_rows if r["strategy_id"] == strategy]
        assert [r["relation"] for r in selected] == list(expected)
    assert sum(int(str(as_object(x)["row_count"])) for x in as_array(report["strata"])) == 24
    assert {as_object(x)["question_alias"] for x in safe_rows} == {
        f"q-{i:03d}" for i in range(1, 9)
    }
    assert set(tokenize(mixed.questions[2].text)).isdisjoint(tokenize(mixed.corpus[2].text))
    assert {"lantern", "inspection", "tag"} <= set(tokenize(mixed.questions[0].text)) & set(
        tokenize(mixed.corpus[0].text)
    )
    assert mixed.annotations[6].answerable is False
    assert "storm warning" in mixed.questions[6].text
    assert "alerte de tempête" in mixed.corpus[9].text
    evidence = mixed.annotations[1].evidence[0]
    passage = segment(mixed.corpus)[1]
    assert passage.sha256 == sha256(passage.text.encode()).hexdigest()
    assert passage.text[2:].startswith("E\u0301clat")
    assert evidence.quote.startswith("E\u0301clat")
    contrasts = [as_object(x) for x in as_array(summary["contrasts"])]
    assert len(contrasts) == 24
    assert all(c["matched_complete_pairs"] == 8 and c["left_denominator"] == 6 for c in contrasts)


def test_discovery_legacy_mismatch_and_no_evaluation(tmp_path: Path) -> None:
    dataset = load_builtin_dataset(NAME)
    assert get_scenario(SCENARIO).support_status == "supported"
    assert instantiate_scenario(SCENARIO, dataset).measured_workload.languages == ("en", "fr", "pt")
    with pytest.raises(ScenarioError, match="contradict"):
        instantiate_scenario(SCENARIO, dataset, dimensions={"query_language": "fr"})
    with pytest.raises(ScenarioError):
        instantiate_scenario(SCENARIO, load_builtin_dataset("semantic-v1"))
    with pytest.raises(ScenarioError, match="generator"):
        generate_scenario_dataset(SCENARIO, seed=0)
    diagnostics = run_suite("multilingual", tmp_path / "diagnostics")
    assert {e.evaluation_status for e in diagnostics.entries} == {
        "omitted_evaluation_not_requested"
    }
    assert not (diagnostics.output_dir / "language").exists()


@pytest.mark.parametrize("tamper", ["label", "drop", "duplicate", "population", "tier"])
def test_verify_rejects_even_rehashed_artifacts(
    suite: SuiteRunResult, tmp_path: Path, tamper: str
) -> None:
    source = suite.entries[-1].result_path
    dataset = load_builtin_dataset(NAME)
    profile = load_builtin_reference_profile(NAME, dataset=dataset)
    report = derive_language_report(source, dataset=dataset, profile=profile)
    assert (
        report.to_dict()
        == derive_language_report(source, dataset=dataset, profile=profile).to_dict()
    )
    artifact = write_language_report(report, tmp_path / "companion")
    assert verify_language_report(artifact, source, dataset=dataset, profile=profile) == report
    changed = _read(artifact)
    observations = as_array(changed["rows"])
    if tamper == "label":
        as_object(observations[0])["relation"] = "cross_only"
    elif tamper == "drop":
        observations.pop()
    elif tamper == "duplicate":
        observations[-1] = observations[0]
    elif tamper == "population":
        as_object(changed["population"])["scheduled"] = 25
    else:
        changed["source_verification"] = "independently_reviewed"
    changed["content_sha256"] = fingerprint(
        {k: v for k, v in changed.items() if k != "content_sha256"}
    )
    artifact.write_text(canonical(changed))
    with pytest.raises(ReportingError, match="contradicts"):
        verify_language_report(artifact, source, dataset=dataset, profile=profile)


def test_projection_binding_replay_and_privacy(suite: SuiteRunResult, tmp_path: Path) -> None:
    path = suite.entries[-1].result_path
    dataset = load_builtin_dataset(NAME)
    profile = load_builtin_reference_profile(NAME, dataset=dataset)
    evaluation = evaluate_result(path, dataset=dataset, profile=profile, evaluator="eval-v2")
    projection = project_run(
        path, dataset=dataset, profile=profile, evaluator="eval-v2", evaluation=evaluation
    )
    bundle = write_export_bundle(projection, tmp_path / "bundle")
    digest = verify_bundle(bundle).artifact_content_sha256
    allowed = bundle / "report.json"
    assert (
        main(
            [
                "language-report",
                str(path),
                "--builtin",
                NAME,
                "--projection",
                str(allowed),
                "--output-dir",
                str(tmp_path / "linked"),
            ]
        )
        == 0
    )
    report_path = tmp_path / "linked/language_report.json"
    report = _read(report_path)
    assert as_object(report["bindings"])["projection_content_sha256"] == digest
    assert (
        main(
            [
                "language-report",
                str(path),
                "--builtin",
                NAME,
                "--projection",
                str(allowed),
                "--verify",
                str(report_path),
            ]
        )
        == 0
    )
    for term in (
        dataset.questions[0].text,
        dataset.annotations[0].expected_answers[0],
        dataset.corpus[0].text,
        '"d01"',
        '"q01"',
        '"c01"',
        '"a01"',
        "Codex authored",
    ):
        assert term not in report_path.read_text() + report_path.with_suffix(".md").read_text()
    recorded = write_export_bundle(project_run(path), tmp_path / "recorded") / "report.json"
    with pytest.raises(ReportingError, match="projection contradicts"):
        derive_language_report(path, dataset=dataset, profile=profile, projection=recorded)
    unrelated = suite.entries[0]
    assert unrelated.evaluation_path is not None
    other_dataset = load_builtin_dataset(unrelated.entry_id)
    other_profile = load_builtin_reference_profile(unrelated.entry_id, dataset=other_dataset)
    wrong = project_run(
        unrelated.result_path,
        dataset=other_dataset,
        profile=other_profile,
        evaluator="eval-v2",
        evaluation=unrelated.evaluation_path,
    )
    wrong_path = write_export_bundle(wrong, tmp_path / "wrong") / "report.json"
    with pytest.raises(ReportingError, match="projection contradicts"):
        derive_language_report(path, dataset=dataset, profile=profile, projection=wrong_path)


def test_exact_source_profile_and_dataset_bindings(suite: SuiteRunResult, tmp_path: Path) -> None:
    source = suite.entries[-1].result_path
    dataset_path = copytree(DATA / NAME, tmp_path / "external")
    dataset = load_dataset(dataset_path)
    profile_path = dataset_path / "profile.json"
    profile = load_reference_profile(profile_path, dataset=dataset)
    report = derive_language_report(source, dataset=dataset, profile=profile)
    artifact = write_language_report(report, tmp_path / "language")
    manifest = dataset.manifest.to_dict()
    as_object(as_object(manifest["language_profile"])["case_ids"])["q01"] = "case-identity-changed"
    changed = replace(dataset, manifest=DatasetManifest(canonical(manifest)))
    with pytest.raises(ReportingError, match="mismatched"):
        derive_language_report(source, dataset=changed, profile=profile)
    profile_data = _read(profile_path)
    profile_data["revision"] = 2
    profile_path.write_text(canonical(profile_data))
    other_profile = load_reference_profile(profile_path, dataset=dataset)
    with pytest.raises(ReportingError, match="contradicts"):
        verify_language_report(artifact, source, dataset=dataset, profile=other_profile)
    source_copy = tmp_path / "bytes.json"
    source_copy.write_bytes(source.read_bytes() + b"\n")
    with pytest.raises(ReportingError, match="contradicts"):
        verify_language_report(artifact, source_copy, dataset=dataset, profile=profile)
    assert (
        main(
            [
                "language-report",
                str(source),
                "--dataset",
                str(dataset_path),
                "--reference-profile",
                str(DATA / NAME / "profile.json"),
                "--verify",
                str(artifact),
            ]
        )
        == 0
    )


def test_safe_file_publication_failure_and_symlinks(
    suite: SuiteRunResult, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextra import language_report as module

    source = suite.entries[-1].result_path
    dataset = load_builtin_dataset(NAME)
    profile = load_builtin_reference_profile(NAME, dataset=dataset)
    report = derive_language_report(source, dataset=dataset, profile=profile)
    parent = tmp_path / "symlink"
    parent.symlink_to(tmp_path, target_is_directory=True)
    for dest in (tmp_path, parent / "outside", tmp_path / ".." / "outside"):
        with pytest.raises(ReportingError):
            write_language_report(report, dest)
    source_alias = tmp_path / "source-link"
    source_alias.symlink_to(source)
    with pytest.raises(ReportingError):
        derive_language_report(source_alias, dataset=dataset, profile=profile)

    from contextra.reporting import _write_new

    def fail(directory: int, name: str, data: bytes) -> tuple[int, int] | None:
        if name.startswith("."):
            raise OSError("private failure marker")
        return _write_new(directory, name, data)

    monkeypatch.setattr(module, "_write_new", fail)
    with pytest.raises(ReportingError, match="failed to publish"):
        write_language_report(report, tmp_path / "broken")
    assert not (tmp_path / "broken").exists()


@pytest.mark.parametrize(
    ("extra", "strategies", "version"),
    [
        ({}, ("full_context",), 2),
        ({"hybrid": {"full_context_max_tokens": 64}}, ("full_context", "lexical_rag", "hybrid"), 3),
        ({}, ("full_context", "cag"), 4),
    ],
)
def test_multilingual_historical_wire_selection_and_generic_joins(
    tmp_path: Path, extra: dict[str, Json], strategies: tuple[str, ...], version: int
) -> None:
    dataset = load_builtin_dataset(NAME)
    profile = load_builtin_reference_profile(NAME, dataset=dataset)
    path = tmp_path / "run"
    result = run_experiment(_config(strategies, extra), dataset=dataset, output_dir=path)
    assert result.to_dict()["schema"] == f"contextra.result/{version}"
    source = path / as_string(result.run["run_id"]) / "result.json"
    assert all(row["status"] == "completed" for row in rows(result))
    evaluation = evaluate_result(source, dataset=dataset, profile=profile, evaluator="eval-v2")
    report = derive_language_report(source, dataset=dataset, profile=profile).to_dict()
    for row in map(as_object, as_array(report["rows"])):
        if row["strategy_id"] in {"full_context", "cag"}:
            assert as_object(as_object(row["metrics"])["ranking"])["state"] == "not_applicable"
    pricing = load_pricing(
        ROOT / "examples" / ("cag" if version == 4 else "economics-demo") / "pricing.json"
    )
    economics = derive_economics(
        source,
        dataset=dataset,
        profile=profile,
        evaluator="eval-v2",
        evaluation=evaluation,
        pricing=pricing,
    )
    assert economics.to_dict()["schema"] in {"contextra.economics/1", "contextra.economics/2"}
    projection = project_run(
        source,
        dataset=dataset,
        profile=profile,
        evaluator="eval-v2",
        evaluation=evaluation,
    )
    comparison = compare_runs([projection, projection])
    assert comparison.classification == "controlled"
    for name, portable in (("projection", projection), ("comparison", comparison)):
        assert (
            verify_bundle(write_export_bundle(portable, tmp_path / name)).artifact_schema
            == portable.schema
        )


def test_partial_strata_pair_denominators_and_resources(tmp_path: Path) -> None:
    dataset = load_builtin_dataset(NAME)
    profile = load_builtin_reference_profile(NAME, dataset=dataset)
    config = _config(
        ("full_context", "lexical_rag"),
        {
            "provider": {
                "kind": "offline",
                "offline": {
                    "simulate_failure": [
                        {"when_question_contains": "lantern inspection", "category": "timeout"}
                    ],
                    "simulate_missing_usage": True,
                },
            },
        },
    )
    result = run_experiment(config, output_dir=tmp_path)
    source = tmp_path / as_string(result.run["run_id"]) / "result.json"
    report = derive_language_report(source, dataset=dataset, profile=profile).to_dict()
    statuses = Counter(as_object(r)["status"] for r in as_array(report["rows"]))
    assert statuses == {"failed": 2, "completed": 14}
    contrast = as_object(as_array(report["within_condition_contrasts"])[0])
    assert contrast["planned_pair_count"] == 8
    assert contrast["matched_complete_pairs"] == 7
    assert contrast["left_denominator"] == contrast["right_denominator"] == 5
    assert contrast["strict_match_difference_right_minus_left"] == 0.0
    full = next(
        s
        for s in map(as_object, as_array(report["strata"]))
        if s["strategy_id"] == "full_context" and s["relation"] == "same_only"
    )
    stats = as_object(full["metrics"])
    assert as_object(as_object(stats["rates"])["completed_answerable_success"])["denominator"] == 1
    assert as_object(stats["ranking"])["eligible_rows"] == 0
    prompt = as_object(as_object(full["resources"])["prompt_tokens"])
    assert as_object(as_array(prompt["known_groups"])[0])["origin"] == "estimated"
    example: dict[str, Json] = {
        "status": "completed",
        "answerable": True,
        "outcome": "strict_component_match",
    }
    missing = _contrast({"a": example}, {}, ("a",))
    assert missing["left_denominator"] == missing["right_denominator"] == 0
    assert missing["strict_match_difference_right_minus_left"] is None
    assert missing["exclusions"] == [{"left": "completed", "right": "missing", "count": 1}]


def _aligned_embedding(request: EmbeddingRequest) -> EmbeddingResponse:
    features = ({"acoustic", "sound-signal", "sonore"}, {"lane", "terrace", "hall"})
    vectors = []
    for text in request.inputs:
        words = set(tokenize(text))
        vectors.append(
            tuple(float(bool(words & concept)) for concept in features) + (0.25,) + (0.0,) * 61
        )
    return EmbeddingResponse(tuple(vectors), ResolvedIdentity(request.model))


def _contextual_answer(request: GenerationRequest) -> GenerationResponse:
    context = request.user.removesuffix(request.question_suffix)
    if "balise sonore" in context and "sound-signal" in request.question_text:
        for original, localized in (("mode silencieux", "silent mode"), ("mode lent", "slow mode")):
            if original in context:
                return GenerationResponse(localized)
    return GenerationResponse("INSUFFICIENT_INFORMATION")


def test_aligned_doubles_counterfactual_context_and_ground_truth_isolation() -> None:
    dataset = load_builtin_dataset(NAME)
    config = dense_config(
        {"dataset": {"builtin": NAME}, "prompt": {"instructions": language_instruction("en")}}
    )
    provider, embedding = (
        RecordingProvider(config, _contextual_answer),
        RecordingEmbedding(config, _aligned_embedding),
    )
    original = run_experiment(
        config, dataset=dataset, provider=provider, embedding_provider=embedding
    )
    target = [r for r in rows(original) if r["question_id"] == "q03"]
    assert [r["answer"] for r in target] == [
        "silent mode",
        "INSUFFICIENT_INFORMATION",
        "silent mode",
    ]
    watched = "PRIVATE-evaluator-c4e7"
    changed_annotations = replace(
        dataset,
        annotations=tuple(
            replace(a, category=watched, expected_answers=(watched,) if a.answerable else ())
            for a in dataset.annotations
        ),
    )
    other_provider = RecordingProvider(config, _contextual_answer)
    other_embedding = RecordingEmbedding(config, _aligned_embedding)
    changed = run_experiment(
        config,
        dataset=changed_annotations,
        provider=other_provider,
        embedding_provider=other_embedding,
    )
    assert provider.calls == other_provider.calls
    assert embedding.calls == other_embedding.calls
    assert watched not in repr(other_provider.calls) + repr(other_embedding.calls)
    assert [r["trace"] for r in rows(original)] == [r["trace"] for r in rows(changed)]
    assert watched in canonical(changed.to_dict()["evaluation"])
    patched_corpus = tuple(
        replace(d, text=d.text.replace("mode silencieux", "mode lent")) for d in dataset.corpus
    )
    patched_annotations = tuple(
        replace(
            a,
            evidence=tuple(
                replace(e, quote=e.quote.replace("mode silencieux", "mode lent"))
                for e in a.evidence
            ),
        )
        for a in dataset.annotations
    )
    patched = replace(dataset, corpus=patched_corpus, annotations=patched_annotations)
    alternate = run_experiment(
        config,
        dataset=patched,
        provider=RecordingProvider(config, _contextual_answer),
        embedding_provider=RecordingEmbedding(config, _aligned_embedding),
    )
    assert [r["answer"] for r in rows(alternate) if r["question_id"] == "q03"] == [
        "slow mode",
        "INSUFFICIENT_INFORMATION",
        "slow mode",
    ]


@pytest.mark.parametrize("interrupt", [False, True])
def test_multilingual_execution_status_population(tmp_path: Path, interrupt: bool) -> None:
    settings = _config(
        ("full_context", "lexical_rag"),
        {
            "provider": {"authorize_injected_provider": True},
        },
    )
    dataset = load_builtin_dataset(NAME)
    profile = load_builtin_reference_profile(NAME, dataset=dataset)

    def stop(request: GenerationRequest) -> GenerationResponse:
        if interrupt:
            raise KeyboardInterrupt
        raise ProviderError("authentication")

    result = run_experiment(
        settings, dataset=dataset, output_dir=tmp_path, provider=RecordingProvider(settings, stop)
    )
    source = tmp_path / as_string(result.run["run_id"]) / "result.json"
    report = derive_language_report(source, dataset=dataset, profile=profile).to_dict()
    statuses = Counter(as_object(r)["status"] for r in as_array(report["rows"]))
    assert statuses == ({"interrupted": 16} if interrupt else {"failed": 1, "skipped": 15})
    contrast = as_object(as_array(report["within_condition_contrasts"])[0])
    assert contrast["planned_pair_count"] == 8
    assert contrast["matched_complete_pairs"] == 0
    assert contrast["left_denominator"] == contrast["right_denominator"] == 0


def test_private_ids_profile_and_provenance_never_enter_companion(tmp_path: Path) -> None:
    dataset = load_builtin_dataset(NAME)
    old = dataset.questions[0].id
    canary = "=PRIVATE-Reviewer-秘密"
    document = dataset.corpus[0]
    manifest = dataset.manifest.to_dict()
    declarations = as_object(manifest["language_profile"])
    cases = as_object(declarations["case_ids"])
    del cases[old]
    cases[canary] = "case-" + canary
    as_object(declarations["provenance"])["source_family"] = canary
    manifest["dataset_id"] = "dataset-" + canary
    changed = replace(
        dataset,
        manifest=DatasetManifest(canonical(manifest)),
        corpus=(
            replace(
                document, metadata_json=canonical({"private": canary}), _metadata_supplied=True
            ),
            *dataset.corpus[1:],
        ),
        questions=(replace(dataset.questions[0], id=canary), *dataset.questions[1:]),
        annotations=(
            replace(dataset.annotations[0], question_id=canary, category=canary),
            *dataset.annotations[1:],
        ),
    )
    source_profile = _read(DATA / NAME / "profile.json")
    as_object(source_profile["dataset"]).update(
        dataset_id=manifest["dataset_id"], fingerprint=changed.fingerprint
    )
    as_object(source_profile["provenance"])["author"] = canary
    as_object(as_array(source_profile["questions"])[0])["question_id"] = canary
    profile_path = tmp_path / "source_profile.json"
    profile_path.write_text(canonical(source_profile))
    profile = load_reference_profile(profile_path, dataset=changed)
    result = run_experiment(_config(("full_context",)), dataset=changed, output_dir=tmp_path)
    source = tmp_path / as_string(result.run["run_id"]) / "result.json"
    report = derive_language_report(source, dataset=changed, profile=profile)
    assert as_object(report.to_dict()["scope"])["condition"] is None
    assert report.to_dict()["linguistic_review"] == "not_verified"
    artifact = write_language_report(report, tmp_path / "language")
    assert canary in source.read_text()
    assert canary not in artifact.read_text() + artifact.with_suffix(".md").read_text()


@pytest.mark.parametrize(
    "injected", ["simulated_prefix", "private-canary", {"nested": ["private-canary"]}]
)
def test_language_report_ignores_noncache_execution_source_extension(
    tmp_path: Path, injected: Json
) -> None:
    source = tmp_path / "historical.json"
    dataset = load_builtin_dataset(NAME)
    profile = load_builtin_reference_profile(NAME, dataset=dataset)
    result = run_experiment(_config(("full_context",)), dataset=dataset).to_dict()
    assert result["schema"] == "contextra.result/2"
    result["generation_execution_source"] = injected
    result["deterministic_content_sha256"] = deterministic_fingerprint(result)
    source.write_text(canonical(result), encoding="utf-8")
    report = derive_language_report(source, dataset=dataset, profile=profile)
    assert as_object(report.to_dict()["provenance"])["generation_cache_source"] is None
    artifact = write_language_report(report, tmp_path / "out")
    assert "private-canary" not in artifact.read_text() + artifact.with_suffix(".md").read_text()
    assert verify_language_report(artifact, source, dataset=dataset, profile=profile) == report


def test_language_report_accepts_only_validated_cache_provenance(tmp_path: Path) -> None:
    source = tmp_path / "cache-result.json"
    dataset = load_builtin_dataset(NAME)
    profile = load_builtin_reference_profile(NAME, dataset=dataset)
    result = run_experiment(_config(("full_context", "cag")), dataset=dataset).to_dict()
    source.write_text(canonical(result), encoding="utf-8")
    report = derive_language_report(source, dataset=dataset, profile=profile)
    provenance = as_object(report.to_dict()["provenance"])
    assert provenance["execution_mode"] == "offline_fixture"
    assert provenance["generation_cache_source"] == "simulated_prefix"

    result["generation_execution_source"] = {"private-canary": "simulated_prefix"}
    result["deterministic_content_sha256"] = deterministic_fingerprint(result)
    source.write_text(canonical(result), encoding="utf-8")
    with pytest.raises(ReportingError) as rejected:
        derive_language_report(source, dataset=dataset, profile=profile)
    assert "private-canary" not in str(rejected.value)


@pytest.mark.parametrize("strategies", [PRIMARY_STRATEGIES, (*PRIMARY_STRATEGIES, "cag")])
def test_language_report_separates_recorded_ollama_from_offline_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, strategies: tuple[str, ...]
) -> None:
    dataset = load_builtin_dataset(NAME)
    profile = load_builtin_reference_profile(NAME, dataset=dataset)
    config = _config(
        strategies,
        {
            "embedding": {
                "kind": "ollama",
                "authorize_injected_provider": True,
                "ollama": {
                    "base_url": "http://127.0.0.1:11434",
                    "model": "bge-m3",
                    "authorize_external_requests": True,
                    "authorize_loopback_http": True,
                },
            }
        },
    )

    def simulate(request: EmbeddingRequest) -> EmbeddingResponse:
        return EmbeddingResponse(
            ((1.0, 2.0, 3.0),) * len(request.inputs), ResolvedIdentity(request.model)
        )

    with block_network_sockets(monkeypatch):
        result = run_experiment(
            config,
            dataset=dataset,
            output_dir=tmp_path,
            embedding_provider=RecordingEmbedding(config, simulate),
        )
        source = tmp_path / as_string(result.run["run_id"]) / "result.json"
        report = derive_language_report(source, dataset=dataset, profile=profile)
    provenance = as_object(report.to_dict()["provenance"])
    assert provenance["execution_mode"] == "mixed_or_unknown"
    assert provenance["embedding_kind"] == "ollama"
    assert provenance["embedding_simulated"] is False
    assert provenance["generation_cache_source"] == (
        "simulated_prefix" if "cag" in strategies else None
    )
