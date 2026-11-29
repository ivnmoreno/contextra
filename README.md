# Contextra

**Measure. Compare. Understand.**

A Python library and CLI for controlled Full Context versus deterministic lexical
RAG comparisons. Python 3.11+, Apache-2.0, no runtime dependencies.

```bash
python -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/contextra validate-dataset --builtin reference-v1
.venv/bin/contextra run examples/offline-demo/config.toml --output-dir out
.venv/bin/python examples/offline_demo.py
.venv/bin/contextra report out/<run_id>/result.json
```

Ordinary installation may download packages. The offline example needs no network
or credentials after installation. It executes both strategies on the shipped
original English fixture and writes `result.json` and `report.md` in a uniquely
reserved run directory. Existing results are never overwritten. Two equal offline
runs have different run identities/timing but equal deterministic result hashes.

```python
from pathlib import Path
import contextra

config = contextra.load_config("examples/offline-demo/config.toml")
result = contextra.run_experiment(config, output_dir=Path("out"))
# Explicit in-memory mode needs no output destination:
in_memory = contextra.run_experiment(config, output_dir=None)
print(contextra.render_report(in_memory))
```

Persisted CLI/API runs reserve output before strategy preparation or provider
calls. Later storage failure is an explicit `OutputError` with the in-memory result
and reserved/partial paths. `write_result` optionally saves an already computed
in-memory result; it cannot preflight that earlier execution retroactively.

The offline provider is an extractive test heuristic, not an LLM: overlap of at
least two lexical query tokens selects the first maximally overlapping context
sentence. Fixture usage is reported word counts; output is limited with a byte
heuristic. Offline costs, if illustrative prices are supplied, are not billing.
The lexical baseline is not representative of all RAG systems. This small fixture
cannot establish general architecture superiority.

By default results retain generated answers, evaluator references, metrics,
configuration without secrets, and reconstructable context references; full
delivered context requires `output.retain_delivered_context = true`. Answers and
results can reveal sensitive corpus content. Review before sharing.

Development and acceptance commands are in [CONTRIBUTING.md](CONTRIBUTING.md).

## Comparison method

Full Context renders every authorized document, in corpus file order, with document
identifiers. It never query-selects, summarizes or truncates the corpus. RAG splits
on blank lines, preserving character offsets; empty paragraphs are omitted.
`lexical-v1` applies Unicode NFKC, casefold and `\w+(?:[-_.]\w+)*` tokens.
Its fixed stopwords are: a, an, and, are, as, at, be, by, for, from, how, in, is,
it, of, on, or, that, the, this, to, was, what, when, where, which, who, with.

BM25 sums over distinct query tokens, with k1=1.5, b=0.75 and
`idf = ln(1 + (N - df + 0.5)/(df + 0.5))`. N counts retained paragraphs;
average token length includes stopword-only paragraphs of length zero. Empty
queries, no passages, zero average length or no shared tokens produce an empty
ranking without division by zero. Shared-token positive unrounded scores qualify;
scores rounded to nine decimals sort descending, then corpus order and paragraph
position. Up to top_k qualifying passages are delivered. An empty retrieval still
invokes the provider with the same instructions.

Both strategies share question order, provider/model, system instructions,
generation settings and the same budget check:
`estimate(text) = ceil(len(text.encode("utf-8"))/4)`;
`estimate(system) + estimate(user) + max_output_tokens <= context_window_tokens`.
The rendered messages include identifiers, delimiters, context and question. The
estimate may under- or overestimate and omits provider-specific framing. Failure
to fit is incompatible, with no provider invocation; provider context rejection
is a failure, never retried with less context. Intentional rendering, selection,
retrieval and preparation differences are recorded. Ground truth stays in the
evaluator partition and never enters retrieval or provider inputs.

## Measurements and results

Answer scoring uses NFKC, casefold, alphanumeric tokens and internal `-_.`
joiners, then whitespace collapsing. A reference variant must occur on token
boundaries. This is variant containment, not semantic evaluation: it can miss
paraphrases or accept contradictory extra text. Abstention is recognized separately
by `answer.strip().casefold() == "insufficient_information"`; punctuation,
paraphrases and substantive answers containing that sentinel are not abstentions.
An exact sentinel is justified on unanswerable questions and unjustified otherwise.
Substantive answers to unanswerable questions are incorrect. Non-completed
executions have no fabricated zero answer scores.

Span evidence coverage is delivered gold quotes / all gold quotes, using
whitespace collapsing within a segment of the same document. Merely retrieving
the document identifier earns no span credit. The evidence mean includes numeric
coverage from applicable completed/failed requests, including zero; it excludes
interruption even after submission. No applicable samples means unavailable.
Correct-outcome rate is (correct + justified abstention) / completed; answerable
correctness is correct / completed answerable. Every aggregate reports population,
formula, n, unit, applicable denominator and exclusion counts.

Monotonic end-to-end time spans context construction through parsed response or
terminal failure; generation spans the provider call and retrieval spans ranking.
Preparation is separate and evaluation is excluded. Successful-request summaries
and all-attempt consumption use different populations. Failed requests retain
legitimate usage and elapsed time; pending observations have no invented timing.
Provider-reported and estimated prompt/output tokens stay distinct; context size
is separate. Unsent estimates describe size and are excluded from consumption.

Optional pricing uses `tokens * supplied_price / 1_000_000`, per component. For
example, these prices are **illustrative arithmetic only**, not a provider tariff:

```toml
[pricing]
pricing_id = "illustrative-v1"
currency = "USD"
input_per_million_tokens = 1.0
output_per_million_tokens = 2.0
```

Missing prices or all unknown applicable costs mean unavailable. Known components
of incomplete requests contribute explicitly partial subtotals, including failed
attempts. A complete generation-token estimate still excludes unmodeled setup,
infrastructure and evaluator costs; it is not complete experiment cost or billing.

Results use `contextra.result/1` UTF-8 JSON. Loading rejects duplicate keys,
non-finite constants/overflow, invalid sections/counts and fingerprint mismatches.
Dataset `(id, version)` names a workload; its content SHA-256 covers corpus,
questions, annotations and their order. Manifest descriptive prose is excluded.
The effective configuration hash identifies settings, while the experiment hash
also includes dataset content, software/methods and actual provider identity.
UUID4 identifies one execution.

The deterministic result hash uses sorted-key, compact UTF-8 JSON, with finite
numbers only. It excludes itself, artifact paths, run id/timestamps/environment,
preparation and observation timings, and all timing-derived aggregate containers.
Dataset, effective configuration, rankings, references, answers, evaluation and
deterministic token/cost accounting remain included. It is independently
recalculable from the saved JSON and does not guarantee external reproducibility.

## Failures and interruption

```bash
.venv/bin/contextra run examples/failure-demo/config.toml --output-dir out
```

The tight-budget example records Full Context incompatibility and a question-only
simulated RAG timeout, retaining the other observations. Failure rules inspect
question text only, in configuration order; the first match wins. Categories are
timeout, authentication, access_denied, rate_limit, context_limit, provider_error and
malformed_response. No retries occur. Authentication (HTTP 401) and access_denied (HTTP 403)
are fatal: the triggering failure is recorded and every pending observation is
skipped (`aborted after authentication failure` / `aborted after access denied failure`).
Real-endpoint failure reasons carry a bounded diagnostic, e.g. `provider access_denied
(HTTP 403, code 1010)`; requests send `User-Agent: Contextra/<version>` and
`Accept: application/json`. Credentials, messages and request content are never recorded.
Other per-request provider errors allow later observations to continue. Ctrl-C
retains completed observations, marks in-flight/pending work interrupted and writes
partial results when storage remains available.

CLI exit codes: 0 for successfully persisted complete/partial runs, 2 for invalid
input or explicit storage failure, 3 for missing authorization/credentials, 130 for
successfully persisted interruption, and 1 for unexpected internal errors.
Storage errors take precedence over a claimed successful partial save. Diagnostics
go to stderr; paths/reports go to stdout. Provider error bodies and credentials
are not echoed. Generated artifacts remain local under the ignored `out/`.

## Dataset and configuration inputs

`contextra.load_dataset(Path("my-data"))` and `contextra validate-dataset my-data`
load an external directory. `load_builtin_dataset()` loads installed package data.
A directory contains UTF-8 `manifest.json` and three JSONL files. The manifest has
schema_version=1, dataset_id, version, title, description, license (SPDX), provenance,
language, and a files object naming documents/questions/annotations. Names must be
plain relative filenames resolving inside the directory, including the manifest
itself; symlink escapes are rejected. Each nonblank JSONL line is one object:

```json
{"id":"d1","text":"The service port is 7443.","metadata":{"category":"operations"}}
{"id":"q1","text":"What is the service port?"}
{"question_id":"q1","answerable":true,"expected_answers":["7443"],"evidence":[{"document_id":"d1","quote":"service port is 7443"}]}
```

These three records belong in documents.jsonl, questions.jsonl and annotations.jsonl
respectively. Document title/metadata are optional; metadata values are scalar.
An unanswerable annotation uses false and empty answer/evidence arrays. Every
question needs exactly one annotation. IDs are unique, references valid, answer
variants nonempty after normalization, and quotes nonblank excerpts of their
referenced documents after whitespace collapsing. Unknown fields, duplicate keys,
invalid UTF-8, non-finite numbers (including exponent overflow), malformed records
and unsupported schema versions are rejected with file/record diagnostics.
Evaluator metadata keys are rejected in corpus metadata as an accidental-leak guard;
this is not complete access control or prompt-injection immunity.

TOML experiments select exactly one dataset builtin/path (relative paths resolve
against the config file), ordered unique supported strategies, positive rag.top_k,
prompt.instructions, generation temperature/max_output_tokens/optional seed,
budget.context_window_tokens, provider options, optional pricing and output
retention. Defaults are recorded in the effective immutable snapshot. Output
reservation is mandatory for persisted execution; paths, retention settings and
credential values are excluded from the effective-settings hash. Examples show
valid minimal configurations. All numeric settings must be finite and ranges are
validated before execution. No corpus text is executed as Python or a template.

## Authorized real-model adapter

Copy `examples/real-model/config.toml`, set your endpoint/model and named credential
environment variable, and explicitly set `authorize_external_requests = true`
only when you authorize transmission of this corpus/questions to that endpoint.
Remote endpoints require HTTPS with certificate and hostname verification.
HTTP is allowed only for explicit localhost, 127.0.0.0/8 or ::1 loopback endpoints
with `authorize_loopback_http = true`; adapter authorization is still required.
Malformed URLs, embedded credentials, query strings/fragments and redirects are
rejected. Proxies are disabled. A named but unset/invalid credential variable
refuses before execution. No credential value belongs in TOML.

```bash
# After configuring an authorized endpoint and credentials in your environment:
.venv/bin/contextra run path/to/authorized-config.toml --output-dir out
```

The adapter sends an OpenAI-compatible `/chat/completions` POST with two messages,
model, temperature, max_tokens and optional seed. It uses configured socket
operation timeouts, caps responses at 1 MiB, validates JSON, and maps provider
failures without retries. Provider-specific framing/tokenization can still reject
a request that passed the heuristic budget. Valid usage components from errors
are retained. Only a bounded diagnostic (HTTP status and a short sanitized provider error
code, omitted if it contains the configured key) is persisted from error bodies,
never message text. HTTP 429 is recorded as `rate_limit` and, as with other
non-fatal categories, is not retried or rate-limited by Contextra, so a run may
be `partial`. Configured key values echoed in answer text are redacted, which can affect evaluation.

Python provider injection passes through the same preflight. Actual kind, model,
endpoint and nonsecret settings must agree with recorded effective configuration.
The built-in offline provider needs no external authorization. Other injected
objects require `provider.authorize_injected_provider = true`; known network-capable
identities also require endpoint authorization/transport checks. Arbitrary injected
Python is caller-trusted code that can misrepresent itself or perform I/O outside
its contract; these checks are not a sandbox or complete permission system.

Local fake-endpoint integration tests exercise this adapter; their outputs are
software protocol evidence, not empirical LLM observations. No live empirical
validation has been performed: **AC-M1-07 live empirical validation outstanding**.
A live run needs separately authorized access and credentials. Acceptance of that
outstanding evidence remains a maintainer decision. External responses may remain
nondeterministic even with a seed.

CI is configured for Linux Python 3.11 and 3.12. This configuration is distinct from
actually observed remote CI results; Python 3.11+ is declared compatibility. See
CONTRIBUTING.md for local gates. Publishing and integration require maintainer
approval.
