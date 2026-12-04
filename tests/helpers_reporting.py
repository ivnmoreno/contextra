"""Independent test helpers, rational/Decimal oracle and canary builders for Feature 006."""

from __future__ import annotations

import socket
from collections.abc import Iterator
from contextlib import contextmanager
from decimal import ROUND_HALF_EVEN, Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

from contextra.dataset import load_dataset
from contextra.jsonio import Json, canonical
from contextra.runner import run_experiment
from tests.helpers import RecordingEmbedding, RecordingProvider, config

CANARY_CORPUS_TEXT = "SECRET_CORPUS_BANANA_8472"
CANARY_QUESTION_TEXT = "What is the confidential launch code SECRET_QUESTION_9182?"
CANARY_ANSWER_TEXT = "SECRET_MODEL_ANSWER_7391"
CANARY_GOLD_QUOTE = "SECRET_GOLD_QUOTE_5514"
CANARY_EXPECTED = "SECRET_EXPECTED_VARIANT_6620"
CANARY_PROMPT_TEXT = "SECRET_SYSTEM_PROMPT_4418"
CANARY_RUN_ID = "ffffffff-ffff-4fff-8fff-ffffffffffff"
CANARY_DATASET_ID = "secret-dataset-canary-3301"
CANARY_QUESTION_ID = "secret-question-canary-2204"
CANARY_DOCUMENT_ID = "secret-doc-canary-1109"
CANARY_PASSAGE_ID = "secret-doc-canary-1109#1"
CANARY_PROVIDER_NAME = "secret-provider-name-9901"
CANARY_PROVIDER_LABEL = "secret-provider-label-9902"
CANARY_MODEL_NAME = "secret-model-canary-9903"
CANARY_EMBED_MODEL = "secret-embed-canary-9904"
CANARY_ENDPOINT = "https://secret-endpoint.internal.example:8443/v1"
CANARY_API_KEY_ENV = "SECRET_API_KEY_ENV_VAR_9905"
CANARY_REASON_TEXT = "SECRET_ERROR_TOKEN_Bearer_sk_canary_9906"
CANARY_PRICING_ID = "secret-pricing-id-canary-9907"
CANARY_PROFILE_ID = "secret-profile-id-canary-9908"
CANARY_CATEGORY = "secret-category-canary-9909"

ALL_RESTRICTED_CANARIES: tuple[str, ...] = (
    CANARY_CORPUS_TEXT,
    CANARY_QUESTION_TEXT,
    CANARY_ANSWER_TEXT,
    CANARY_GOLD_QUOTE,
    CANARY_EXPECTED,
    CANARY_PROMPT_TEXT,
    CANARY_RUN_ID,
    CANARY_DATASET_ID,
    CANARY_QUESTION_ID,
    CANARY_DOCUMENT_ID,
    CANARY_PASSAGE_ID,
    CANARY_PROVIDER_NAME,
    CANARY_PROVIDER_LABEL,
    CANARY_MODEL_NAME,
    CANARY_EMBED_MODEL,
    CANARY_ENDPOINT,
    CANARY_API_KEY_ENV,
    CANARY_REASON_TEXT,
    CANARY_PRICING_ID,
    CANARY_PROFILE_ID,
    CANARY_CATEGORY,
)


def independent_decimal_delta(candidate: str, baseline: str) -> str:
    """Compute exact candidate - baseline decimal delta independently via Fraction/Decimal."""
    diff = Fraction(candidate) - Fraction(baseline)
    num, den = diff.numerator, diff.denominator
    if num == 0:
        return "0"
    dec = Decimal(num) / Decimal(den)
    rendered = format(dec.normalize(), "f")
    if "." in rendered:
        rendered = rendered.rstrip("0").rstrip(".")
    return "0" if rendered == "-0" else rendered


def independent_decimal_mean(values: list[str]) -> str:
    """Compute exact arithmetic mean independently using 34-digit half-even rounding."""
    if not values:
        raise ValueError("empty mean")
    total = sum((Fraction(v) for v in values), Fraction(0))
    avg = total / len(values)
    # Exact decimal check via integer scaled math / Decimal prec=34
    sign = "-" if avg < 0 else ""
    abs_avg = abs(avg)
    with Decimal_local_prec34() as ctx:
        q = ctx.divide(Decimal(abs_avg.numerator), Decimal(abs_avg.denominator))
        rendered = sign + format(q.normalize(), "f")
        if "." in rendered:
            rendered = rendered.rstrip("0").rstrip(".")
        return "0" if rendered == "-0" else rendered


@contextmanager
def Decimal_local_prec34() -> Iterator[Any]:
    import decimal

    with decimal.localcontext(decimal.Context(prec=34, rounding=ROUND_HALF_EVEN)) as ctx:
        yield ctx


@contextmanager
def block_network_sockets(monkeypatch: Any) -> Iterator[None]:
    """Fail immediately if any code attempts to construct a network socket."""

    def _blocked(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("network socket access is forbidden in reporting/export/verify")

    monkeypatch.setattr(socket, "socket", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)
    yield


def build_canary_dataset_dir(base_dir: Path) -> Path:
    """Write a valid synthetic v2 dataset containing recognizable canary tokens everywhere."""
    ds_dir = base_dir / "canary-dataset"
    ds_dir.mkdir(parents=True, exist_ok=True)
    docs = [
        {
            "id": CANARY_DOCUMENT_ID,
            "title": "Canary Document",
            "text": f"{CANARY_CORPUS_TEXT} {CANARY_GOLD_QUOTE} Harbor valve setting is 42 psi.",
        }
    ]
    questions = [
        {"id": CANARY_QUESTION_ID, "text": CANARY_QUESTION_TEXT},
    ]
    annotations = [
        {
            "question_id": CANARY_QUESTION_ID,
            "category": CANARY_CATEGORY,
            "answerable": True,
            "expected_answers": [CANARY_EXPECTED, "42 psi"],
            "evidence": [
                {
                    "document_id": CANARY_DOCUMENT_ID,
                    "passage_id": CANARY_PASSAGE_ID,
                    "quote": CANARY_GOLD_QUOTE,
                }
            ],
        }
    ]
    (ds_dir / "documents.jsonl").write_text(canonical(docs[0]) + "\n", encoding="utf-8")
    (ds_dir / "questions.jsonl").write_text(canonical(questions[0]) + "\n", encoding="utf-8")
    (ds_dir / "annotations.jsonl").write_text(canonical(annotations[0]) + "\n", encoding="utf-8")
    manifest: dict[str, Json] = {
        "schema_version": 2,
        "dataset_id": CANARY_DATASET_ID,
        "version": "1.0.0",
        "title": "Synthetic Canary Dataset",
        "description": "Synthetic canary isolation fixture for reporting security tests.",
        "license": "Apache-2.0",
        "provenance": "Synthetic test fixture",
        "language": "en",
        "files": {
            "documents": "documents.jsonl",
            "questions": "questions.jsonl",
            "annotations": "annotations.jsonl",
        },
    }
    (ds_dir / "manifest.json").write_text(canonical(manifest) + "\n", encoding="utf-8")
    load_dataset(ds_dir)
    return ds_dir


def build_offline_result_file(
    path: Path,
    *,
    strategies: list[str] | None = None,
    extra_config: dict[str, Json] | None = None,
    simulate_failure: list[str] | None = None,
) -> Path:
    """Produce a real validated result/2 or result/3 JSON on disk using offline doubles."""
    from typing import cast

    cfg_raw: dict[str, Json] = {
        "dataset": {"builtin": "reference-v1"},
        "provider": {
            "authorize_injected_provider": True,
            "kind": "offline",
            "offline": {"simulate_failure": cast(list[Json], simulate_failure or [])},
        },
        "strategies": {"enabled": cast(list[Json], strategies or ["full_context", "lexical_rag"])},
    }
    if extra_config:
        cfg_raw.update(extra_config)
    cfg = config(cfg_raw)
    provider = RecordingProvider(cfg)
    embedding = RecordingEmbedding(cfg) if cfg.embedding_identity is not None else None
    result = run_experiment(cfg, provider=provider, embedding_provider=embedding)
    payload = result.to_dict()
    path.write_text(canonical(payload) + "\n", encoding="utf-8")
    return path
