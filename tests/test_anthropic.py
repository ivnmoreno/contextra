from http.client import HTTPMessage
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, HTTPSHandler, ProxyHandler, Request

import pytest

from contextra.anthropic import API_VERSION, ENDPOINT, MODEL, RESPONSE_LIMIT, AnthropicProvider
from contextra.cache import CacheUsage
from contextra.config import ConfigError, ExperimentConfig
from contextra.economics import derive_economics
from contextra.generators import generate_scenario_dataset
from contextra.jsonio import Json, as_array, as_object, as_string, canonical, loads
from contextra.openai_compat import _NoRedirect
from contextra.providers import AuthorizationError, GenerationRequest, ProviderError
from contextra.reporting import compare_runs, project_run
from contextra.results import _validate_result
from contextra.runner import run_experiment
from tests.test_cag import cache_rows, pricing


def native_config(*, consent: bool = True, external: bool = True) -> ExperimentConfig:
    return ExperimentConfig.from_dict(
        {
            "dataset": {"builtin": "reference-v1"},
            "strategies": {"enabled": ["full_context", "cag"]},
            "generation": {"temperature": 1.0},
            "provider": {
                "kind": "anthropic",
                "authorize_injected_provider": True,
                "anthropic": {
                    "model": MODEL,
                    "api_key_env": "CONTEXTRA_TEST_NATIVE_KEY",
                    "authorize_external_requests": external,
                    "authorize_prompt_caching": consent,
                },
            },
        }
    )


def reply(usage: dict[str, Json] | None = None, **extra: Json) -> bytes:
    return canonical(
        {
            "type": "message",
            "role": "assistant",
            "model": MODEL,
            "content": [{"type": "text", "text": "safe answer"}],
            "stop_reason": "end_turn",
            "usage": usage,
        }
        | extra
    ).encode()


def test_native_request_equivalence_and_safe_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONTEXTRA_TEST_NATIVE_KEY", "synthetic-native-canary")
    captured: list[dict[str, Json]] = []
    config = native_config()

    def transport(request: Request, timeout: float) -> bytes:
        assert request.full_url == ENDPOINT
        assert request.get_method() == "POST"
        assert request.get_header("Anthropic-version") == API_VERSION
        assert request.get_header("X-api-key") == "synthetic-native-canary"
        assert timeout == 60
        assert isinstance(request.data, bytes)
        payload = as_object(loads(request.data.decode()))
        captured.append(payload)
        write = 100 if len(captured) == 2 else 0
        read = 100 if len(captured) > 2 and len(captured) % 2 == 0 else 0
        return reply(
            {
                "input_tokens": 150 - write - read,
                "cache_creation_input_tokens": write,
                "cache_read_input_tokens": read,
                "output_tokens": 20,
            },
            content=[{"type": "text", "text": "safe answer synthetic-native-canary"}],
            diagnostics={"canary": "do-not-export"},
        )

    data = run_experiment(config, provider=AnthropicProvider(config.provider_identity, transport))
    _validate_result(data.to_dict())
    assert "synthetic-native-canary" not in data.snapshot
    assert "do-not-export" not in data.snapshot
    assert len(captured) >= 8
    for control, treated in zip(captured[::2], captured[1::2], strict=True):
        assert treated["thinking"] == {"type": "between_tools"}
        assert treated["output_config"] == {"effort": "high"}
        assert treated["model"] == MODEL
        assert not {"temperature", "top_p", "top_k", "cache_control", "tools"} & treated.keys()
        message = as_object(as_array(treated["messages"])[0])
        assert message["role"] == "user"
        prefix, suffix = map(as_object, as_array(message["content"]))
        assert prefix.pop("cache_control") == {"type": "ephemeral"}
        assert str(prefix["text"]).startswith("Context:\n")
        assert str(suffix["text"]).startswith("\n\nQuestion: ")
        assert treated == control


@pytest.mark.parametrize("consent,external", [(False, True), (True, False)])
def test_separate_native_authorizations(
    monkeypatch: pytest.MonkeyPatch, consent: bool, external: bool
) -> None:
    monkeypatch.setenv("CONTEXTRA_TEST_NATIVE_KEY", "synthetic-native-canary")
    config = native_config(consent=consent, external=external)

    def transport(request: Request, timeout: float) -> bytes:
        pytest.fail("unauthorized transport called")

    with pytest.raises(AuthorizationError):
        run_experiment(config, provider=AnthropicProvider(config.provider_identity, transport))


@pytest.mark.parametrize(
    ("raw", "category", "state"),
    [
        (reply({"input_tokens": 12, "output_tokens": 2}), None, "unknown"),
        (reply({"input_tokens": 12, "cache_read_input_tokens": 20}), None, "unknown"),
        (reply({"cache_creation_input_tokens": 8, "cache_read_input_tokens": 20}), None, "mixed"),
        (
            reply({"cache_creation_input_tokens": True, "cache_read_input_tokens": 20}),
            "malformed_response",
            "unknown",
        ),
        (
            reply({"cache_creation_input_tokens": 10, "cache_read_input_tokens": 10**18}),
            "malformed_response",
            "unknown",
        ),
        (
            reply({"input_tokens": 10**18 - 1, "cache_read_input_tokens": 20}),
            "malformed_response",
            "unknown",
        ),
        (
            reply(
                {
                    "cache_creation_input_tokens": 5,
                    "cache_read_input_tokens": 4,
                    "cache_creation": {
                        "ephemeral_5m_input_tokens": 2,
                        "ephemeral_1h_input_tokens": 0,
                    },
                }
            ),
            "malformed_response",
            "unknown",
        ),
        (
            reply(
                {"cache_creation_input_tokens": 5, "cache_read_input_tokens": 4},
                model="other-identifier",
            ),
            "malformed_response",
            "unknown",
        ),
        (
            reply(
                {"cache_creation_input_tokens": 5, "cache_read_input_tokens": 4},
                content=[{"type": "tool_use", "text": "unsafe"}],
            ),
            "malformed_response",
            "mixed",
        ),
        (
            reply(
                {"cache_creation_input_tokens": 5, "cache_read_input_tokens": 4},
                stop_reason="max_tokens",
            ),
            "provider_error",
            "mixed",
        ),
        (b'{"usage":{},"usage":{}}', "malformed_response", "unknown"),
        (b'{"usage":{"input_tokens":1e999}}', "malformed_response", "unknown"),
        (b"x" * (RESPONSE_LIMIT + 1), "malformed_response", "unknown"),
    ],
)
def test_native_response_evidence(
    raw: bytes, category: str | None, state: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CONTEXTRA_TEST_NATIVE_KEY", "synthetic-native-canary")
    config = native_config()
    adapter = AnthropicProvider(config.provider_identity, lambda req, timeout: raw)
    request = GenerationRequest(
        MODEL,
        "instructions",
        "Context:\ntext\n\nQuestion: q",
        "q",
        1,
        256,
        None,
        60,
        "Context:\ntext",
        "explicit_prefix",
    )
    if category is None:
        usage = adapter.generate(request).usage
    else:
        with pytest.raises(ProviderError, match=category) as caught:
            adapter.generate(request)
        usage = caught.value.usage
    evidence = usage.cache if usage and usage.cache else CacheUsage()
    assert evidence.activity == state
    if b'"cache_read_input_tokens":20' in raw and b"999999999999999999" not in raw:
        assert evidence.read == 20


def test_native_exact_ledger_from_independent_expected_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CONTEXTRA_TEST_NATIVE_KEY", "synthetic-native-canary")
    dataset = generate_scenario_dataset("ref-014-repeated-query-caching").dataset
    config = native_config()
    # Four requests per arm, with P=1000, Q=50, O=20.
    counters = iter(
        [
            (1050, 0, 0),
            (50, 1000, 0),
            (1050, 0, 0),
            (50, 0, 1000),
            (1050, 0, 0),
            (50, 0, 1000),
            (1050, 0, 0),
            (50, 0, 1000),
        ]
    )

    def transport(request: Request, timeout: float) -> bytes:
        ordinary, write, read = next(counters)
        return reply(
            {
                "input_tokens": ordinary,
                "cache_creation_input_tokens": write,
                "cache_read_input_tokens": read,
                "output_tokens": 20,
            }
        )

    result = run_experiment(
        config,
        dataset=dataset,
        provider=AnthropicProvider(config.provider_identity, transport),
        output_dir=tmp_path,
        clock=lambda: 0,
    )
    assert next(counters, None) is None
    path = tmp_path / as_string(result.run["run_id"]) / "result.json"
    data = derive_economics(path, dataset=dataset, pricing=pricing(), evaluator="eval-v1").to_dict()
    amounts = [
        as_object(as_object(raw)["cost"])["complete_total"] for raw in as_array(data["rows"])
    ]
    assert amounts == ["0.0023", "0.0028", "0.0023", "0.0005"] + ["0.0023", "0.0005"] * 2
    prefix = as_object(data["observed_cost_prefix"])
    assert [as_object(row)["complete_total"] for row in as_array(prefix["full_context"])] == [
        "0.0023",
        "0.0046",
        "0.0069",
        "0.0092",
    ]
    assert [as_object(row)["complete_total"] for row in as_array(prefix["cag"])] == [
        "0.0028",
        "0.0033",
        "0.0038",
        "0.0043",
    ]
    aggregates = as_object(result.to_dict()["aggregates"])
    cache = as_object(as_object(aggregates["cag"])["cache"])
    assert cache["hit_rate"] == {"hits": 3, "known": 4, "unknown": 0, "value": 0.75}
    assert cache["cache_read_fraction"] == {
        "read_tokens": 3000,
        "logical_input_tokens": 4200,
        "complete_attempts": 4,
        "value": 5 / 7,
    }
    assert {
        key: as_object(value)["total"] for key, value in as_object(cache["tokens"]).items()
    } == {
        "ordinary": 200,
        "write": 1000,
        "read": 3000,
        "output": 80,
        "logical_input": 4200,
    }
    partial = derive_economics(
        path, dataset=dataset, pricing=pricing(cache_rates=False), evaluator="eval-v1"
    ).to_dict()
    partial_prefix = as_object(partial["observed_cost_prefix"])
    assert as_object(as_array(partial_prefix["full_context"])[-1])["complete_total"] == "0.0092"
    assert as_object(as_array(partial_prefix["cag"])[-1]) == {
        "scheduled": 4,
        "known_subtotal": "0.0012",
        "complete_total": None,
        "incomplete_observations": 4,
    }


@pytest.mark.parametrize("first_result", ["timeout", "interrupt", "access", "contamination"])
def test_failed_attempts_and_control_qualification(
    first_result: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CONTEXTRA_TEST_NATIVE_KEY", "synthetic-native-canary")
    workload = generate_scenario_dataset("ref-014-repeated-query-caching")
    config = native_config()
    invocations = 0

    def transport(request: Request, timeout: float) -> bytes | tuple[int, bytes]:
        nonlocal invocations
        invocations += 1
        counts: dict[str, Json] = {
            "input_tokens": 50,
            "cache_read_input_tokens": 100,
            "cache_creation_input_tokens": 0,
            "output_tokens": 5,
        }
        if invocations == 1:
            if first_result == "timeout":
                raise TimeoutError("do-not-log")
            if first_result == "interrupt":
                raise KeyboardInterrupt
            if first_result == "access":
                return 403, reply(counts)
        return reply(counts)

    result = run_experiment(
        config,
        dataset=workload.dataset,
        provider=AnthropicProvider(config.provider_identity, transport),
        output_dir=tmp_path,
        clock=lambda: 0,
    )
    data = result.to_dict()
    _validate_result(data)
    control = cache_rows(data, "full_context")
    if first_result in ("interrupt", "access"):
        assert invocations == 1
        expected = "interrupted" if first_result == "interrupt" else "skipped"
        assert all(row["status"] == expected for row in cache_rows(data))
        assert as_object(control[0]["cache"])["activity"] == (
            "read" if first_result == "access" else "unknown"
        )
    else:
        assert invocations == 8
        assert as_object(cache_rows(data)[0]["cache"])["activity"] == "read"
    path = tmp_path / as_string(result.run["run_id"]) / "result.json"
    projection = project_run(path, dataset=workload.dataset)
    comparison = compare_runs([projection, projection], strategy_pairs=[("full_context", "cag")])
    assert comparison.classification == "exploratory"
    assert as_object(as_array(comparison.to_dict()["cache_pairs"])[0])["control_cache_status"] == (
        "unverified" if first_result == "interrupt" else "observed_cache_activity"
    )
    assert "do-not-log" not in result.snapshot


def test_redirect_is_blocked_by_native_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CONTEXTRA_TEST_NATIVE_KEY", "synthetic-native-canary")
    config = native_config()
    calls = 0

    class RedirectingConnection:
        def open(self, request: Request, timeout: float) -> None:
            nonlocal calls
            calls += 1
            new_url = "https://unrelated.example.invalid/collect"
            headers = HTTPMessage()
            headers["Location"] = new_url
            # The configured redirect handler is exercised before an HTTPError leaves the opener.
            assert (
                redirect.redirect_request(request, BytesIO(), 302, "redirect", headers, new_url)
                is None
            )
            raise HTTPError(request.full_url, 302, "redirect", headers, BytesIO())

    redirect: HTTPRedirectHandler = _NoRedirect()

    def opener(*handlers: object) -> RedirectingConnection:
        nonlocal redirect
        redirect = next(handler for handler in handlers if isinstance(handler, _NoRedirect))
        proxy = next(handler for handler in handlers if isinstance(handler, ProxyHandler))
        assert getattr(proxy, "proxies", None) == {}
        assert any(isinstance(handler, HTTPSHandler) for handler in handlers)
        return RedirectingConnection()

    monkeypatch.setattr("contextra.anthropic.urllib.request.build_opener", opener)
    provider = AnthropicProvider(config.provider_identity)
    request = GenerationRequest(
        MODEL,
        "instructions",
        "Context:\ntext\n\nQuestion: q",
        "q",
        1,
        256,
        None,
        60,
        "Context:\ntext",
        "explicit_prefix",
    )
    with pytest.raises(ProviderError, match="provider_error") as caught:
        provider.generate(request)
    assert calls == 1
    assert caught.value.usage is None
    assert "unrelated" not in str(caught.value)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model", "different"),
        ("api_key_env", "../secret"),
        ("timeout_seconds", 10000),
        ("authorize_external_requests", "yes"),
        ("authorize_prompt_caching", 1),
        ("base_url", "https://example.test"),
    ],
)
def test_native_invalid_configuration_options(field: str, value: Json) -> None:
    raw = native_config().effective_config()
    as_object(as_object(raw["provider"])["anthropic"])[field] = value
    raw.pop("pricing")
    with pytest.raises(ConfigError):
        ExperimentConfig.from_dict(raw)


def test_unmarked_native_control_uses_no_cache_consent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CONTEXTRA_TEST_NATIVE_KEY", "synthetic-native-canary")
    raw = native_config(consent=False).effective_config()
    raw["strategies"] = {"enabled": ["full_context"]}
    raw.pop("pricing")
    config = ExperimentConfig.from_dict(raw)

    def transport(request: Request, timeout: float) -> bytes:
        assert isinstance(request.data, bytes)
        assert b"cache_control" not in request.data
        return reply(
            {
                "input_tokens": 40,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "output_tokens": 2,
            }
        )

    result = run_experiment(config, provider=AnthropicProvider(config.provider_identity, transport))
    data = result.to_dict()
    _validate_result(data)
    for row in cache_rows(data, "full_context"):
        cache = as_object(row["cache"])
        assert cache["policy"] == "not_requested"
        assert cache["activity"] == "no_activity"
        assert cache["attempt"] is None
