import json
from pathlib import Path

import pytest

from contextra.cli import main
from contextra.jsonio import as_array, as_object, canonical
from contextra.results import load_result
from contextra.runner import run_experiment
from tests.helpers import rows
from tests.integration.test_openai_compat import endpoint, real_config


def test_local_endpoint_shared_runner_and_credential_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = "DUMMY-TEST-KEY-NEVER-ACTUAL-CREDENTIAL"
    monkeypatch.setenv("CONTEXTRA_LOCAL_TEST_KEY", key)
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:9999")
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:9999")
    body = json.dumps(
        {"choices": [{"message": {"content": "answer " + key}}], "usage": {"prompt_tokens": 10}}
    ).encode()
    with endpoint(body) as (url, calls):
        settings = real_config(url, {"api_key_env": "CONTEXTRA_LOCAL_TEST_KEY"})
        result = run_experiment(settings, output_dir=tmp_path)
        assert len(calls) == 24 and result.run["status"] == "complete"
        assert as_object(result.to_dict()["provider"])["endpoint"] == url
        assert key not in canonical(result.to_dict())
        assert "[REDACTED]" in str(rows(result)[0]["answer"])
        for row in rows(result):
            tokens = as_object(row["tokens"])
            assert as_object(tokens["prompt"])["source"] == "endpoint"
            assert as_object(tokens["completion"])["origin"] == "estimated"
        artifact = tmp_path / str(result.run["run_id"]) / "result.json"
        assert load_result(artifact).to_dict() == result.to_dict()
        assert key not in artifact.with_name("report.md").read_text()
        before = len(calls)
        assert main(["report", str(artifact)]) == 0
        assert len(calls) == before


def test_local_authentication_failure_preserves_usage_and_skips() -> None:
    body = b'{"error":{"message":"sensitive provider diagnostic"},"usage":{"prompt_tokens":100}}'
    with endpoint(body, 401) as (url, calls):
        result = run_experiment(real_config(url))
        records = rows(result)
        assert len(calls) == 1
        assert records[0]["failure_category"] == "authentication"
        assert as_object(as_object(records[0]["tokens"])["prompt"])["value"] == 100
        assert all(o["status"] == "skipped" for o in records[1:])
        assert "sensitive provider diagnostic" not in canonical(result.to_dict())
        assert all(
            "answer_score" not in as_object(e) for e in as_array(result.to_dict()["evaluation"])
        )
