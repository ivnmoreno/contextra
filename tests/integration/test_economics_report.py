import json
from pathlib import Path
from typing import cast

import pytest

from contextra.config import load_config
from contextra.dataset import load_builtin_dataset, load_dataset
from contextra.economics import EconomicsArtifact, derive_economics
from contextra.jsonio import EconomicsError, canonical
from contextra.pricing import load_pricing
from contextra.providers import GenerationRequest, GenerationResponse, ProviderError, Usage
from contextra.reference_profile import load_reference_profile
from contextra.replay import evaluate_result
from contextra.report import _label, render_economics_report, terminal_label
from contextra.runner import run_experiment
from tests.helpers import RecordingProvider, hybrid_config
from tests.helpers import config as helper_config

ROOT = Path(__file__).parents[2]
DEMO = ROOT / "examples/evaluation-demo"
PRICING_DEMO = ROOT / "examples/economics-demo/pricing.json"


def test_report_disclosures_hybrid_reconciliation_and_untrusted_sanitization(
    tmp_path: Path,
) -> None:
    ds = load_dataset(DEMO / "dataset")
    prof = load_reference_profile(DEMO / "profile.json", dataset=ds)
    pricing = load_pricing(PRICING_DEMO)
    src = tmp_path / "src.json"
    src.write_text(
        canonical(run_experiment(load_config(DEMO / "config.toml")).to_dict()), encoding="utf-8"
    )
    eval_art = evaluate_result(src, dataset=ds, profile=prof, evaluator="eval-v2")
    art = derive_economics(
        src, dataset=ds, pricing=pricing, evaluator="eval-v2", profile=prof, evaluation=eval_art
    )
    md = render_economics_report(art)

    for required_fragment in (
        _label("eval-v2"),
        _label("workload-economics-v1"),
        "USD",
        _label("uniform_hypothetical"),
        "non-overlap",
        "complete",
        "known",
        _label("attempt_is_local"),
        "simulated",
        "original pricing",
        pricing.fingerprint,
    ):
        assert required_fragment.lower() in md.lower()

    # Hybrid artifact report shows whole strategy + route reconciliation without route CPS
    hyb_ds = load_builtin_dataset("reference-v1")
    hyb_cfg = hybrid_config()
    hyb_src = tmp_path / "hyb.json"
    hyb_src.write_text(
        canonical(run_experiment(hyb_cfg, provider=RecordingProvider(hyb_cfg)).to_dict()),
        encoding="utf-8",
    )
    hyb_art = derive_economics(hyb_src, dataset=hyb_ds, pricing=pricing, evaluator="eval-v1")
    hyb_md = render_economics_report(hyb_art)
    assert "hybrid_reconciliation" in hyb_md.lower() or "reconciliation" in hyb_md.lower()
    assert "unallocated" in hyb_md.lower()
    assert "unreached" in hyb_md.lower()

    # Untrusted control/terminal/Markdown/script/bidi injection in pricing_id & basis_description
    evil = "bad|\n\x1b[31m\u202e<script>alert(1)</script> ![x](https://evil.invalid) ```bash"
    evil_p_path = tmp_path / "evil_pricing.json"
    raw_p = json.loads(PRICING_DEMO.read_text(encoding="utf-8"))
    raw_p["pricing_id"] = evil
    raw_p["basis_description"] = evil
    evil_p_path.write_text(json.dumps(raw_p), encoding="utf-8")
    evil_art = derive_economics(
        src,
        dataset=ds,
        pricing=load_pricing(evil_p_path),
        evaluator="eval-v2",
        profile=prof,
        evaluation=eval_art,
    )
    evil_md = render_economics_report(evil_art)
    assert "\x1b" not in evil_md
    assert "\u202e" not in evil_md
    assert "<script>" not in evil_md
    assert "![x](https://evil.invalid)" not in evil_md
    assert "```bash" not in evil_md
    assert terminal_label(evil) != evil

    # Uninitialized / raw dict rejected cleanly
    with pytest.raises(EconomicsError):
        render_economics_report(cast(EconomicsArtifact, {}))
    with pytest.raises(EconomicsError):
        render_economics_report(object.__new__(EconomicsArtifact))


def test_ir005_03_report_contract_keys_bound_wording_and_zero_success_notes(
    tmp_path: Path,
) -> None:
    ds = load_dataset(DEMO / "dataset")
    prof = load_reference_profile(DEMO / "profile.json", dataset=ds)
    raw_p = json.loads(PRICING_DEMO.read_text(encoding="utf-8"))
    raw_p["basis_kind"] = "provider_model_bound"
    raw_p["bindings"] = {"generation": {"provider_kind": "offline", "model": "extractive-v1"}}
    p_bound_path = tmp_path / "bound_pricing.json"
    p_bound_path.write_text(json.dumps(raw_p), encoding="utf-8")
    p_bound = load_pricing(p_bound_path)

    src = tmp_path / "src_bound.json"
    src.write_text(
        canonical(run_experiment(load_config(DEMO / "config.toml")).to_dict()), encoding="utf-8"
    )
    eval_art = evaluate_result(src, dataset=ds, profile=prof, evaluator="eval-v2")
    art = derive_economics(
        src, dataset=ds, pricing=p_bound, evaluator="eval-v2", profile=prof, evaluation=eval_art
    )
    md = render_economics_report(art)

    assert "provider_model_bound" in md
    assert "provider_bound" not in md
    assert "pricing_schema=" not in md
    for required in (
        _label("exact-scaled-decimal-1e-24-cps-34-half-even"),
        _label("six-category-nonoverlapping-v1"),
        _label("conservative-applicability-v1"),
        _label("norm-v1"),
        _label("sentinel-exact-v1"),
        _label("validated_derived_eval_v2"),
        "original pricing",
        "not actual billing",
    ):
        assert required.lower() in md.lower()

    from contextra.accounting import estimate

    zero_calls = 0

    def wrong_then_fail(req: GenerationRequest) -> GenerationResponse:
        nonlocal zero_calls
        zero_calls += 1
        if zero_calls == 2:
            raise ProviderError("timeout", diagnostic="transient outage")
        ans = "wrong answer with no matching facts"
        return GenerationResponse(
            text=ans,
            usage=Usage(
                input_tokens=estimate(req.user),
                output_tokens=estimate(ans),
            ),
        )

    zero_cfg = helper_config({"dataset": {"path": str(DEMO / "dataset")}})
    zero_src = tmp_path / "src_zero.json"
    zero_src.write_text(
        canonical(
            run_experiment(
                zero_cfg, provider=RecordingProvider(zero_cfg, wrong_then_fail)
            ).to_dict()
        ),
        encoding="utf-8",
    )
    zero_eval = evaluate_result(zero_src, dataset=ds, profile=prof, evaluator="eval-v2")
    zero_art = derive_economics(
        zero_src,
        dataset=ds,
        pricing=p_bound,
        evaluator="eval-v2",
        profile=prof,
        evaluation=zero_eval,
    )
    zero_md = render_economics_report(zero_art)
    assert _label("zero_successful_outcomes") in zero_md
    assert "Noncompleted observations:" in zero_md


def test_ir005_03a_report_declared_bindings_and_modeled_assumption_disclosures(
    tmp_path: Path,
) -> None:
    ds = load_dataset(DEMO / "dataset")
    prof = load_reference_profile(DEMO / "profile.json", dataset=ds)
    raw_p = json.loads(PRICING_DEMO.read_text(encoding="utf-8"))
    raw_p["basis_kind"] = "provider_model_bound"
    raw_p["bindings"] = {
        "generation": {"provider_kind": "offline", "model": "extractive-v1"},
        "embedding": {"provider_kind": "ollama", "model": "nomic-embed-text|evil\n<x>"},
    }
    bound_path = tmp_path / "bound_unused_emb.json"
    bound_path.write_text(json.dumps(raw_p), encoding="utf-8")
    p_bound = load_pricing(bound_path)

    src = tmp_path / "src_demo.json"
    src.write_text(
        canonical(run_experiment(load_config(DEMO / "config.toml")).to_dict()), encoding="utf-8"
    )
    eval_art = evaluate_result(src, dataset=ds, profile=prof, evaluator="eval-v2")
    art = derive_economics(
        src, dataset=ds, pricing=p_bound, evaluator="eval-v2", profile=prof, evaluation=eval_art
    )
    md = render_economics_report(art)

    # Declared pricing bindings MUST appear explicitly (escaped, distinguishing unused embedding
    # from active execution provenance so unused embedding is NOT misrepresented as executed).
    assert _label("offline") in md
    assert _label("extractive-v1") in md
    assert _label("ollama") in md
    assert _label("nomic-embed-text|evil\n<x>") in md
    assert "<x>" not in md
    assert "|evil" not in md
    assert "unused" in md.lower()
    exec_section = md.split("## Execution provenance", 1)[1].split("## ", 1)[0]
    assert "Embedding:" not in exec_section

    # Fixed charges in an actual Hybrid run MUST carry explicit modeled_assumption disclosure.
    hyb_ds = load_builtin_dataset("reference-v1")
    hyb_cfg = hybrid_config()
    hyb_src = tmp_path / "hyb_fixed.json"
    hyb_src.write_text(
        canonical(run_experiment(hyb_cfg, provider=RecordingProvider(hyb_cfg)).to_dict()),
        encoding="utf-8",
    )
    hyb_p = load_pricing(PRICING_DEMO)
    hyb_art = derive_economics(hyb_src, dataset=hyb_ds, pricing=hyb_p, evaluator="eval-v1")
    hyb_md = render_economics_report(hyb_art)
    assert "modeled_assumption" in hyb_md
    assert _label("modeled_assumption") in hyb_md
    assert _label("observed_or_estimated_usage") in hyb_md
    assert "uniform_hypothetical" in hyb_md
