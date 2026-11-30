from collections import Counter

import pytest

from contextra import run_experiment
from contextra.jsonio import as_object
from tests.helpers import config, rows


@pytest.mark.parametrize(
    ("window", "cap", "full", "compatible"),
    [
        (2048, 2048, 12, 36),
        (2048, 1024, 0, 36),
        (2048, 1630, 5, 36),
        (512, 512, 0, 24),
        (300, 300, 0, 0),
    ],
)
def test_offline_capacity_treatments(window: int, cap: int, full: int, compatible: int) -> None:
    settings = config(
        {
            "strategies": {"enabled": ["full_context", "lexical_rag", "hybrid"]},
            "budget": {"context_window_tokens": window},
            "hybrid": {"full_context_max_tokens": cap},
        }
    )
    observations = rows(run_experiment(settings))
    hybrid = [o for o in observations if o["strategy_id"] == "hybrid"]
    assert len(observations) == 36 and len(hybrid) == 12
    counts = Counter(str(as_object(o["routing"])["route"]) for o in hybrid)
    assert counts["full_context"] == full and counts["lexical_rag"] == 12 - full
    assert sum(o["request_attempted"] is True for o in observations) == compatible
    assert sum(o["status"] == "incompatible" for o in observations) == 36 - compatible
    assert sum(o["request_attempted"] is True for o in hybrid) == (12 if compatible else 0)
