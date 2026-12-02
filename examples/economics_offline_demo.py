"""Demonstrate credential-free offline workload economics via the Python API."""

from pathlib import Path

import contextra
from contextra.jsonio import as_string


def main() -> None:
    here = Path(__file__).resolve().parent
    eval_demo = here / "evaluation-demo"
    econ_demo = here / "economics-demo"
    m1_pin = (
        here / "m1-offline-v1.json"
        if (here / "m1-offline-v1.json").is_file()
        else here.parent / "tests" / "fixtures" / "results" / "m1-offline-v1.json"
    )

    dataset = contextra.load_dataset(eval_demo / "dataset")
    profile = contextra.load_reference_profile(eval_demo / "profile.json", dataset=dataset)
    pricing = contextra.load_pricing(econ_demo / "pricing.json")

    config = contextra.load_config(eval_demo / "config.toml")
    run_out = Path("economics-demo-runs")
    result = contextra.run_experiment(config, dataset=dataset, output_dir=run_out)
    run_id = as_string(result.run["run_id"])
    source_path = run_out / run_id / "result.json"

    eval_art = contextra.evaluate_result(
        source_path, dataset=dataset, profile=profile, evaluator="eval-v2"
    )
    art_v1 = contextra.derive_economics(
        source_path, dataset=dataset, pricing=pricing, evaluator="eval-v1"
    )
    art_v2 = contextra.derive_economics(
        source_path,
        dataset=dataset,
        pricing=pricing,
        evaluator="eval-v2",
        profile=profile,
        evaluation=eval_art,
    )

    out_root = Path("economics-demo-out") / run_id
    path_v1 = contextra.write_economics(art_v1, out_root / "eval-v1")
    path_v2 = contextra.write_economics(art_v2, out_root / "eval-v2")
    reloaded = contextra.load_economics(
        path_v2,
        source=source_path,
        dataset=dataset,
        pricing=pricing,
        evaluator="eval-v2",
        profile=profile,
        evaluation=eval_art,
    )
    assert reloaded.to_dict() == art_v2.to_dict()
    assert path_v1.is_file() and path_v2.is_file()

    # Historical M1 result/1 admission under curated reference-v1 dataset
    ref_ds = contextra.load_builtin_dataset("reference-v1")
    m1_art = contextra.derive_economics(
        m1_pin, dataset=ref_ds, pricing=pricing, evaluator="eval-v1"
    )
    contextra.write_economics(m1_art, out_root / "historical-m1")

    print("Synthetic uniform_hypothetical pricing demo (not billing or real-world TCO):")
    print(contextra.render_economics_report(art_v2))


if __name__ == "__main__":
    main()
