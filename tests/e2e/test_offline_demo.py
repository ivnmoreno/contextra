import socket

import pytest

from contextra.config import ExperimentConfig
from contextra.jsonio import as_array, as_object
from contextra.runner import run_experiment


def test_offline_reproducibility_and_difference(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("offline execution attempted network")

    monkeypatch.setattr(socket, "socket", refuse)
    config = ExperimentConfig.from_dict({"dataset": {"builtin": "reference-v1"}})
    first, second = run_experiment(config).to_dict(), run_experiment(config).to_dict()
    assert first["deterministic_content_sha256"] == second["deterministic_content_sha256"]
    assert as_object(first["run"])["run_id"] != as_object(second["run"])["run_id"]
    observations = [as_object(o) for o in as_array(first["observations"])]
    assert len(observations) == 24
    assert observations[0]["answer"] != observations[1]["answer"]
