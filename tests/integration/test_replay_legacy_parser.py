import hashlib
from pathlib import Path

import pytest

from contextra import load_result, results, run_experiment
from tests.helpers import hybrid_config

FIXTURES = Path(__file__).parents[1] / "fixtures" / "results"


@pytest.mark.parametrize("name", ["m1-offline-v1", "m2-offline-v2", "v3"])
def test_decoded_and_path_parsing_agree(name: str, tmp_path: Path) -> None:
    if name == "v3":
        run_experiment(hybrid_config(), output_dir=tmp_path)
        path = next(tmp_path.glob("*/result.json"))
    else:
        path = FIXTURES / f"{name}.json"
    raw = path.read_bytes()
    variant = b"\r\n" + raw.replace(b"\n", b"\r\n")
    assert hashlib.sha256(raw).digest() != hashlib.sha256(variant).digest()
    assert results._parse_result(variant.decode()) == load_result(path)


def test_missing_path_retains_legacy_error(tmp_path: Path) -> None:
    with pytest.raises(results.ResultError, match="^invalid result: schema"):
        load_result(tmp_path / "missing.json")
