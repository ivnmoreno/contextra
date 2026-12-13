# Release Readiness & Verification Evidence (`v0.2.0` Baseline + M13 Feature 016)

This document summarizes the engineering release-readiness audit, packaging checks, dependency posture, platform compatibility boundaries, and remaining open human/certification gates for Contextra at the Feature 016 (**Expanded Catalogue and Release Maturity**, M13) offline completion boundary.

> **Release status**: Package version remains **`0.2.0`** (`Development Status :: 3 - Alpha`). Feature 016 / M13 adds bounded offline catalogue evaluation (`REF-010`, `REF-012`, `REF-006`) and release-readiness verification without integrating, bumping the package version, changing PyPI classifiers, or publishing.

---

## 1. Bounded Scope & Canonical 4-Entry / 120-Slot Reference Matrix

| Suite Entry (`suite: catalogue`) | Builtin Dataset / Scenario | Budget / Configuration | Scheduled Slots & Offline Terminal Outcomes |
|---|---|---|---|
| `ref010-temporal-8192` | `ref010-temporal-v1` (`ref-010-temporal-conflict`, `partial` `v0.2.0`, 6 docs, 10 questions `T01`–`T10`) | `context_window_tokens = 8,192`, `full_context_max_tokens = 8,192`, `top_k = 4`, `max_output_tokens = 256`, `empty_embedding_prefixes = true`; fixed general temporal policy (`field_memo < division_notice < corporate_policy < regulatory_directive`, cutoff, validity, supersession, conflict, explicit revision) equally visible in `REF010_SYSTEM_PROMPT` (`fc_max = 1,317`, `lex_max = 878`) | **40 scheduled** (`10 × 4`): **40 `completed`**, **0 `incompatible`** |
| `ref012-long-table-8192` | `ref012-long-table-v1` (`ref-012-long-doc-table`, `partial` `v0.2.0`, 4 docs incl. `doc_manual_01` 17,006 UTF-8 bytes / 65 paragraphs, 8 questions `L01`–`L08`) | `context_window_tokens = 8,192`, `full_context_max_tokens = 8,192`, `top_k = 4`, `max_output_tokens = 256`, `empty_embedding_prefixes = true` | **32 scheduled** (`8 × 4`): **32 `completed`**, **0 `incompatible`** (`max_fc = 4,871`, `max_rag = 710`) |
| `ref012-long-table-2048` | `ref012-long-table-v1` (`ref-012-long-doc-table`, `partial` `v0.2.0`, 4 docs, 8 questions `L01`–`L08`) | `context_window_tokens = 2,048`, `full_context_max_tokens = 2,048`, `top_k = 4`, `max_output_tokens = 256`, `empty_embedding_prefixes = true` (identical prompt to `ref012-long-table-8192`) | **32 scheduled** (`8 × 4`): **24 `completed`**, **8 `incompatible`** (`full_context` `8/8` incompatible; `lexical_rag`, `dense_rag`, `hybrid` lexical fallback `8/8` each) |
| `ref006-two-hop-8192` | `ref006-two-hop-v1` (`ref-006-multi-hop-reasoning`, `partial` `v0.2.0`, 5 docs, 4 questions `H01`–`H04`) | `context_window_tokens = 8,192`, `full_context_max_tokens = 8,192`, `top_k = 4`, `max_output_tokens = 256`, `empty_embedding_prefixes = true`; exact two-field response format `'bridge=<entity>; final=<value>'` (`answer_format = "two_hop_bridge_final_v1"`) under `REF006_SYSTEM_PROMPT` | **16 scheduled** (`4 × 4`): **16 `completed`**, **0 `incompatible`** |
| **Total `catalogue` offline suite** | **3 distinct fixture datasets across 4 canonical entries** | Strategies in fixed order (`full_context`, `lexical_rag`, `dense_rag`, `hybrid`), `paragraph-v1`, `hash-bow-v1`, `extractive-v1` (`temperature=0`, `seed=0`) | **120 scheduled**: **112 `completed`**, **8 `incompatible`** (`full_context` 30 scheduled / 22 completed / 8 incompatible; `lexical_rag`, `dense_rag`, `hybrid` 30/30 completed each) |
| Historical scenarios (`REF-001`–`005`, `007`–`009`, `011`, `013`–`015`) | Unchanged | Zero redefinitions, fingerprint changes, or status alterations | Unchanged |

Exclusions remain explicit: live clock drift and ambiguous natural-language dates (`REF-010`), PDF/OCR layout extraction and native spreadsheets (`REF-012`), 3+ hop graph chains (`REF-006`), and unimplemented future scenarios (`REF-016+`). All built-in offline executions use `extractive-v1` and `hash-bow-v1`; offline results verify deterministic software behavior, admission ceilings, and source-verified reporting contracts rather than live LLM reasoning quality or architectural superiority.

---

## 2. Public Interfaces & Schema Contracts Added in Feature 016

- **Schemas**: `contextra.catalogue-profile/1`, `contextra.catalogue-layout/1`, `contextra.catalogue-report/1`, `catalogue-exact-v1`.
- **CLI**: `contextra catalogue [RESULT] (--builtin NAME | --dataset DIR --reference-profile FILE --catalogue-profile FILE) [--layout FILE] [--pricing FILE] (--output-dir NEW_DIR | --verify FILE)` or `contextra catalogue --inspect REPORT.json`, plus `contextra suite show|run catalogue`. Note `--builtin` admits `ref010-temporal-v1`, `ref012-long-table-v1`, and `ref006-two-hop-v1`.
- **Python API**: Top-level `contextra` exports `CatalogueProfile`, `CatalogueQuestionSpec`, `CatalogueReport`, `load_builtin_catalogue_profile`, `load_catalogue_profile`, `derive_catalogue_report`, `load_catalogue_report`, `verify_catalogue_report`, `write_catalogue_report`, and `render_catalogue_report_markdown` (plus `CATALOGUE_PROFILE_SCHEMA`, `CATALOGUE_REPORT_SCHEMA`, `CATALOGUE_EVALUATION_METHOD`, `CatalogueBoundTracker`, and `CatalogueCeilingError` in `contextra.catalogue_workload`). Standalone `load_catalogue_report` enforces closed nested schema/population consistency (`contextra.catalogue_schema`) and stays pinned at `schema_digest_only`.
- **Example**: [examples/catalogue_offline_demo.py](../examples/catalogue_offline_demo.py).
- **Canonical Tutorial**: [assets/tutorials/tutorial.html](../assets/tutorials/tutorial.html) remains the single canonical cumulative HTML tutorial (M0–M13).

---

## 3. Dependency, Licensing & Distribution Inventory

- **Mandatory runtime dependencies**: `dependencies = []` in `pyproject.toml` (Python `>=3.11` standard library only; zero runtime dependencies added).
- **Optional extras** (`[project.optional-dependencies]` in `pyproject.toml`): defines `dev = ["pytest>=8", "pytest-cov>=5", "hypothesis>=6", "ruff>=0.9", "mypy>=1.14"]` only. There are no runtime provider extras (`openai`, `anthropic`, or `tiktoken`) in `pyproject.toml`; external HTTP adapters use Python stdlib directly.
- **License metadata**: `license = "Apache-2.0"` and `license-files = ["LICENSE"]` in `pyproject.toml` (there is no separate `NOTICE` file in the repository or built distributions).
- **Distribution contents** (`[tool.setuptools.package-data]`): packages `contextra/py.typed` and curated data directories under `src/contextra/data/` (`reference-v1`, `semantic-v1`, `ref004-*`, `ref007-*`, `ref013-*`, `trust-ref-v1`, `ref010-*`, `ref012-*`, `ref006-*`, plus provenance Markdown notes) in both wheel (`164` members) and sdist (`196` members). Actual sdist top-level entries are `LICENSE`, `PKG-INFO`, `README.md`, `pyproject.toml`, `setup.cfg`, `src/`, and `tests/` only (`docs/`, `examples/`, `assets/`, `NOTICE`, `AGENTS.md`, `.specify/`, `agent-notes/`, `agy-logs/`, and external test scripts are excluded from built `sdist` and `wheel` distributions). Direct wheel builds and wheels rebuilt cleanly from unpacked `sdist` produce `164` identical member names and identical decompressed member payloads; differing `.whl` archive SHA-256 digests reflect archive timestamps/metadata rather than differing payloads.
- **No external network / advisory scan**: Offline environment; live `pip-audit` or online PyPI advisory DB queries were not executed (`not_run`).

---

## 4. Product Intent §19 & Constitutional Release-Gate Evidence Matrix

This matrix maps Feature 016 against Product Intent `§19` (release readiness criteria) and `.specify/memory/constitution.md`:

| Gate / Check | Status | Scope & Observed Result |
|---|---|---|
| Full offline `pytest` + branch coverage (`§19`) | `passed_locally` | `.venv/bin/pytest --cov=contextra --cov-branch --cov-fail-under=85` on local Python `3.12.3` (all unit, integration, e2e, and Feature 016 suites). |
| Independent Feature 015 & Feature 016 regression tests | `passed_locally` | Unmodified independent suites run cleanly against candidate (`~/Downloads/test_feature015_independent.py`, `~/Downloads/test_feature015_supplemental.py`, `~/Downloads/test_feature016_independent.py`, `~/Downloads/test_feature016_reacceptance_supplemental.py`). |
| Formatting, lint, strict typing (`ruff format --check`, `ruff check`, `mypy --strict`) | `passed_locally` | Covers `src/`, `tests/`, and all 15 CI-listed `examples/*_demo.py` including `examples/catalogue_offline_demo.py`. |
| Offline packaging build (`python -m build --no-isolation --wheel --sdist`, `twine check`, `§19`) | `passed_locally` | Builds `contextra-0.2.0-py3-none-any.whl` (`164` members) and `contextra-0.2.0.tar.gz` (`196` members), passes `twine check`, and confirms zero `AGENTS.md`, `.specify/`, `agent-notes/`, `docs/`, `examples/`, or external test leakage. |
| Wheel-from-sdist & isolated clean-venv execution outside checkout (`§19`) | `passed_locally` | Unpacks sdist, builds wheel (`--no-isolation`), confirms `164` identical member names and identical decompressed payloads against direct wheel (do not equate differing archive hashes with differing payloads), installs with `--no-deps --no-index` into a clean venv, passes `pip check`, CLI `validate-dataset`/`suite show catalogue`/`catalogue`, `examples/catalogue_offline_demo.py`, and representative offline demos outside checkout. |
| GitHub Actions CI run on candidate branch (`.github/workflows/ci.yml`) | `not_run` | Candidate branch `016-expanded-catalogue-release-maturity` has not been pushed or committed; workflow checks & `installed-demo` jobs run on PR/push after maintainer authorization. |
| Python `3.11` local test execution | `not_run` | Host provides Python `3.12.3` only (`python3.11` not installed locally); covered in `.github/workflows/ci.yml` (`python-version: ["3.11", "3.12"]`). |
| Live network / PyPI advisory check & live real-model validation (`§19`) | `not_run` | Prohibited offline (`authorize_external_requests = false`, no paid/remote calls). Live LLM execution remains separately authorization-gated. |
| Human scientific certifications (`REF-004` A05, `REF-007`, `M13` `REF-006`/`010`/`012`) | `pending_human_decision` | Packaged `catalogue-profile/1` and `reference-profile/2` specifications retain explicit `provisional` human-review status until independent scientific sign-off. |
| Git integration, `0.2.0` -> higher version bump, PyPI tag/publish (`§19`) | `pending_maintainer_authorization` | Stopped at independent technical acceptance boundary; no git commits, merges, tags, version bumps, or publishing performed. |
