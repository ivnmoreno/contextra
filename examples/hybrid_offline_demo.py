"""Run the offline Hybrid comparison with the existing Python API."""

from pathlib import Path

import contextra


def main() -> None:
    config = contextra.load_config(Path(__file__).parent / "hybrid-offline" / "config.toml")
    result = contextra.run_experiment(config, output_dir=Path("out"))
    print(contextra.render_report(result))


if __name__ == "__main__":
    main()
