"""Adversarial canary isolation and no-execution guard tests across all portable outputs."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from contextra import (
    compare_runs,
    evaluate_result,
    load_dataset,
    load_pricing,
    load_reference_profile,
    project_run,
    run_experiment,
    verify_bundle,
    write_export_bundle,
)
from contextra.cli import main
from contextra.config import ExperimentConfig
from contextra.jsonio import Json, as_array, as_object, canonical, fingerprint
from contextra.providers import GenerationRequest, GenerationResponse, ProviderError
from contextra.reference_profile import DatasetIdentity
from contextra.results import deterministic_fingerprint
from tests.helpers_reporting import (
    ALL_RESTRICTED_CANARIES,
    CANARY_ANSWER_TEXT,
    CANARY_API_KEY_ENV,
    CANARY_CATEGORY,
    CANARY_CORPUS_TEXT,
    CANARY_DATASET_ID,
    CANARY_DOCUMENT_ID,
    CANARY_EMBED_MODEL,
    CANARY_ENDPOINT,
    CANARY_EXPECTED,
    CANARY_GOLD_QUOTE,
    CANARY_MODEL_NAME,
    CANARY_PASSAGE_ID,
    CANARY_PRICING_ID,
    CANARY_PROFILE_ID,
    CANARY_PROMPT_TEXT,
    CANARY_PROVIDER_LABEL,
    CANARY_PROVIDER_NAME,
    CANARY_QUESTION_ID,
    CANARY_QUESTION_TEXT,
    CANARY_REASON_TEXT,
    CANARY_RUN_ID,
    block_network_sockets,
    build_canary_dataset_dir,
)


class _CanaryProvider:
    def __init__(self, identity_cfg: ExperimentConfig) -> None:
        self.identity = identity_cfg.provider_identity
        self.calls = 0

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.calls += 1
        if self.calls == 1:
            raise ProviderError("provider_error", diagnostic=CANARY_REASON_TEXT)
        return GenerationResponse(text=f"{CANARY_ANSWER_TEXT} 42 psi")


def test_default_portable_bundle_and_errors_isolate_all_restricted_canaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: object
) -> None:
    ds_dir = build_canary_dataset_dir(tmp_path)
    ds = load_dataset(ds_dir)

    profile_path = tmp_path / "profile.json"
    profile_doc: dict[str, Json] = {
        "schema": "contextra.reference-profile/1",
        "profile_id": CANARY_PROFILE_ID,
        "revision": 1,
        "dataset": DatasetIdentity.from_dataset(ds).to_dict(),
        "provenance": {"author": "canary-author", "basis": "canary-test"},
        "questions": [
            {
                "question_id": CANARY_QUESTION_ID,
                "components": [
                    {
                        "component_id": "valve",
                        "variants": ["42 psi", CANARY_EXPECTED],
                        "gold_refs": [1],
                    }
                ],
            }
        ],
    }
    profile_path.write_text(canonical(profile_doc) + "\n", encoding="utf-8")
    prof = load_reference_profile(profile_path, dataset=ds)

    cfg = ExperimentConfig.from_dict(
        {
            "dataset": {"path": str(ds_dir)},
            "prompt": {"instructions": CANARY_PROMPT_TEXT},
            "provider": {
                "authorize_injected_provider": True,
                "kind": "offline",
            },
            "strategies": {"enabled": ["full_context", "lexical_rag"]},
        }
    )
    res = run_experiment(cfg, provider=_CanaryProvider(cfg))
    src_file = tmp_path / "canary-verified-result.json"
    src_file.write_text(canonical(res.to_dict()) + "\n", encoding="utf-8")
    res_prov = as_object(res.to_dict()["provider"])

    pricing_path = tmp_path / "pricing.json"
    pricing_doc: dict[str, Json] = {
        "schema": "contextra.pricing/1",
        "pricing_id": CANARY_PRICING_ID,
        "version": "1.0.0",
        "currency": "USD",
        "basis_kind": "provider_model_bound",
        "basis_description": f"Canary pricing prose {CANARY_REASON_TEXT}",
        "bindings": {
            "generation": {
                "provider_kind": str(res_prov["kind"]),
                "model": str(res_prov["model"]),
            },
            "embedding": {"provider_kind": "offline", "model": CANARY_EMBED_MODEL},
        },
        "excluded_categories": [
            "corpus_embeddings",
            "query_embeddings",
            "declared_infrastructure",
        ],
        "excluded_triggers": [],
        "token_rates": {
            "generation_input": {"state": "known", "unit": "per_million_tokens", "rate": "2.0"},
            "generation_output": {"state": "known", "unit": "per_million_tokens", "rate": "8.0"},
        },
        "fixed_charges": [
            {
                "charge_id": CANARY_CATEGORY,
                "category": "fixed_preparation",
                "trigger": "preparation_started",
                "unit": "per_preparation",
                "state": "unavailable",
                "reason": CANARY_REASON_TEXT,
            }
        ],
    }
    pricing_path.write_text(canonical(pricing_doc) + "\n", encoding="utf-8")
    pricing = load_pricing(pricing_path)

    ev = evaluate_result(src_file, dataset=ds, profile=prof, evaluator="eval-v2")
    verified_bundle = tmp_path / "canary-verified-bundle"
    with block_network_sockets(monkeypatch):
        proj_verified = project_run(
            src_file,
            dataset=ds,
            evaluator="eval-v2",
            profile=prof,
            evaluation=ev,
            pricing=pricing,
        )
        write_export_bundle(proj_verified, verified_bundle)
        assert (
            verify_bundle(verified_bundle).artifact_content_sha256 == proj_verified.content_sha256
        )

    verified_texts = "\n".join(
        (verified_bundle / member).read_text(encoding="utf-8")
        for member in ("report.json", "report.csv", "report.md", "report.html", "manifest.json")
    )
    for token in (
        CANARY_CORPUS_TEXT,
        CANARY_QUESTION_TEXT,
        CANARY_ANSWER_TEXT,
        CANARY_GOLD_QUOTE,
        CANARY_EXPECTED,
        CANARY_PROMPT_TEXT,
        CANARY_DATASET_ID,
        CANARY_QUESTION_ID,
        CANARY_DOCUMENT_ID,
        CANARY_PASSAGE_ID,
        CANARY_REASON_TEXT,
        CANARY_PRICING_ID,
        CANARY_PROFILE_ID,
        CANARY_CATEGORY,
    ):
        assert token not in verified_texts, f"Verified canary leaked: {token}"

    # Recorded-tier canary check covering free-form provider/model/embed/endpoint/key_env/run_id
    res_doc = res.to_dict()
    as_object(res_doc["run"])["run_id"] = CANARY_RUN_ID
    as_object(res_doc["provider"])["name"] = CANARY_PROVIDER_NAME
    as_object(res_doc["provider"])["model"] = CANARY_MODEL_NAME
    as_object(res_doc["provider"])["label"] = CANARY_PROVIDER_LABEL
    as_object(res_doc["provider"])["settings"] = {
        "endpoint": CANARY_ENDPOINT,
        "api_key_env": CANARY_API_KEY_ENV,
        "embed_model": CANARY_EMBED_MODEL,
    }
    exp = as_object(res_doc["experiment"])
    eff = dict(as_object(exp["effective_config"]))
    eff["provider"] = {
        "kind": "openai_compatible",
        "openai_compatible": {
            "base_url": CANARY_ENDPOINT,
            "model": CANARY_MODEL_NAME,
            "api_key_env": CANARY_API_KEY_ENV,
            "timeout_seconds": 60.0,
            "authorize_external_requests": False,
            "authorize_loopback_http": False,
        },
        "authorize_injected_provider": True,
    }
    exp["effective_config"] = eff
    exp["config_fingerprint"] = fingerprint(eff)
    obs_list = as_array(res_doc["observations"])
    as_object(obs_list[0])["status"] = "failed"
    as_object(obs_list[0])["reason"] = CANARY_REASON_TEXT
    exp["experiment_fingerprint"] = fingerprint(
        {
            "dataset_fingerprint": as_object(res_doc["dataset"])["fingerprint"],
            "config_fingerprint": exp["config_fingerprint"],
            "contextra_version": as_object(res_doc["run"])["contextra_version"],
            "methods": exp["methods"],
            "provider": res_doc["provider"],
        }
    )
    res_doc["deterministic_content_sha256"] = deterministic_fingerprint(res_doc)

    recorded_file = tmp_path / "canary-recorded-result.json"
    recorded_file.write_text(canonical(res_doc) + "\n", encoding="utf-8")

    recorded_bundle = tmp_path / "canary-recorded-bundle"
    cmp_bundle = tmp_path / "canary-cmp-bundle"
    with block_network_sockets(monkeypatch):
        proj_rec = project_run(recorded_file)
        write_export_bundle(proj_rec, recorded_bundle)
        assert verify_bundle(recorded_bundle).artifact_content_sha256 == proj_rec.content_sha256
        cmp_art = compare_runs(
            [proj_rec, proj_rec], strategy_pairs=[("full_context", "lexical_rag")]
        )
        write_export_bundle(cmp_art, cmp_bundle)
        assert verify_bundle(cmp_bundle).artifact_content_sha256 == cmp_art.content_sha256

    combined_texts: list[str] = [verified_texts]
    for target in (recorded_bundle, cmp_bundle):
        for member in ("report.json", "report.csv", "report.md", "report.html", "manifest.json"):
            p = target / member
            if p.exists():
                combined_texts.append(p.read_text(encoding="utf-8"))
    all_output = "\n".join(combined_texts)

    for canary in ALL_RESTRICTED_CANARIES:
        assert canary not in all_output, f"Canary leaked into default portable bundle: {canary}"

    assert str(tmp_path) not in all_output
    assert "os.environ" not in all_output

    # Safe error path never echoes canary or secret env tokens
    secret_env_file = tmp_path / f"{CANARY_REASON_TEXT}.json"
    secret_env_file.write_text("{bad json", encoding="utf-8")
    assert main(["inspect", str(secret_env_file)]) == 2
    err = capsys.readouterr().err  # type: ignore[attr-defined]
    assert CANARY_REASON_TEXT not in err
    assert str(tmp_path) not in err

    # Guard: running inspect/export/verify cannot trigger provider generation or env secrets
    os.environ["CONTEXTRA_TEST_CANARY_KEY"] = "TOP_SECRET_ENV_VALUE"
    try:
        assert main(["inspect", str(src_file), "--format", "md"]) == 0
        md_out = capsys.readouterr().out  # type: ignore[attr-defined]
        assert "TOP_SECRET_ENV_VALUE" not in md_out
    finally:
        os.environ.pop("CONTEXTRA_TEST_CANARY_KEY", None)
