import pytest

from contextra import render_report, run_experiment
from contextra.jsonio import Json
from tests.helpers import hybrid_config


@pytest.mark.parametrize("workload", ["reference-v1", "semantic-v1"])
@pytest.mark.parametrize("dense", [False, True])
def test_report_routes_resources_and_table_width(workload: str, dense: bool) -> None:
    settings: dict[str, Json] = {"dataset": {"builtin": workload}}
    if dense:
        settings.update(
            strategies={"enabled": ["hybrid", "dense_rag"]}, embedding={"kind": "offline"}
        )
    report = render_report(run_experiment(hybrid_config(settings)))
    assert "## Hybrid delivery" in report and "Effective route" in report
    assert "context_capacity_router_v1" in report and "Delivered references" in report
    assert "Lexical delegate starts" in report
    table = [line for line in report.splitlines() if line.startswith("|")]
    assert len({line.count("|") for line in table}) == 1
    assert "Hybrid knowledge delivery is outside this comparison." not in report
