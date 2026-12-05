# Cache-Augmented Generation

Select `cag` to benchmark Full Context with explicit generation-prefix caching.
Every question sends the same complete authorized corpus, with the current
question in a separate suffix. CAG uses Full Context's context budget, output
reservation, segment evidence, and evaluator. Retrieval ranking is inapplicable.
The comparison studies reuse of provider-managed inference state. The benchmark
still generates a fresh answer for each question.

## Run REF-014 offline

From a clean installed package, run the [Python demo](../examples/cag_offline_demo.py)
with the sibling [pricing example](../examples/cag/pricing.json) in place:

```bash
python cag_offline_demo.py --output-dir cag-demo-run
```

The demo generates four ordered, distinct questions over one static synthetic
corpus, including an abstention case. It compares Full Context, CAG, lexical RAG,
and Hybrid, then replays evaluation, derives economics, and verifies both bundles.
The expected CAG sequence is one write and three reads when the requests fit
and start within the simulator's lifetime. The offline simulator uses a
64-whitespace-word eligibility threshold, one active prefix per run, and a
monotonic five-minute lifetime refreshed by a read. These are simulation rules.
The extractive answer fixture and token-count convention remain the same for
the paired arms.

The installed CLI can run the same workload:

```bash
contextra scenarios generate ref-014-repeated-query-caching --output-dir workload --seed 140
contextra run workload/config.toml --output-dir runs
set -- runs/*/result.json
contextra report "$1"
contextra evaluate "$1" --dataset workload --evaluator eval-v2 \
  --reference-profile workload/reference_profile.json --output-dir replay
contextra economics "$1" --dataset workload --evaluator eval-v2 \
  --reference-profile workload/reference_profile.json --evaluation replay/evaluation.json \
  --pricing cag/pricing.json --output-dir costs
contextra export "$1" --dataset workload --evaluator eval-v2 \
  --reference-profile workload/reference_profile.json --evaluation replay/evaluation.json \
  --pricing cag/pricing.json --economics costs/economics.json --output-dir projection
contextra compare projection/report.json projection/report.json --from-projections \
  --strategy-pair full_context:cag --output-dir comparison
contextra verify projection
contextra verify comparison
```

Use new output directories. Copy the `examples/cag` directory to the working
directory for the pricing path in this example. The comparison uses the same
verified projection in two input slots to select the two treatments from one
run. `contextra suite run cache --output-dir cache-suite --evaluate` runs the
predefined offline REF-014 suite.

## Native Anthropic contract

| Provider | Cache treatment and control | Verification |
| --- | --- | --- |
| `offline` | Simulated exact-prefix reuse and unmarked controls | Deterministic fixtures |
| `anthropic` | Explicit five-minute ephemeral breakpoint and same-model unmarked control | Offline request capture and synthetic transport responses |
| `openai_compatible` | Existing generation strategies | Explicit CAG unsupported |

The [native config](../examples/cag/anthropic.toml) uses `claude-sonnet-5-5`,
Messages API `2026-10-21`, and the fixed HTTPS Messages URL. It sends system
instructions separately, with the context and question in two user text
blocks. CAG marks the context block with `cache_control.type = ephemeral`.
All other treatments send no cache marker. Native configuration requires
`generation.temperature = 1.0` to declare the provider sampling default, with no
seed. The adapter omits sampling parameters and sends `thinking.type =
between_tools` with `output_config.effort = high`. It supports nonstreaming text,
a configured context window at most 1,000,000 tokens and output reservation at
most 128,000 tokens. The local estimate excludes provider framing. Anthropic
documents a 512-token minimum for this model, and actual eligibility remains
observable only through telemetry. [Model overview](https://platform.claude.com/docs/en/models/sonnet-5-5/overview)
· [Messages reference](https://platform.claude.com/docs/en/api/messages/create)
· [API migration](https://platform.claude.com/docs/en/api/migration-2026-10-21)
· [Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)

The template disables external requests and prompt caching consent. After
explicit authorization for generation and provider cache processing of the
selected corpus, set the respective flags to `true`, make the named credential
available through a secret manager or the environment, and run
`contextra run examples/cag/anthropic.toml --output-dir native-runs`. For an
ordinary-only native run, omit `cag` from the strategies. Provider caching still
requires telemetry to verify a control's observed activity. The entire
authorized corpus is transmitted per Full Context or CAG request. See
[Security and privacy](security-privacy-and-exports.md#8-generation-prefix-cache).

## Read the evidence

First and subsequent counts refer to local dispatches for a constructed CAG
prefix. A first read can reflect existing provider state. Writes do not establish
a global cold start, and reads can cover only part of the prefix. The experimental
prefix digest binds ordered context, rendering policy and generation settings.
It is a linkage identifier and exposes no provider cache handle. The runner
records observed spacing between actual dispatches, without issuing warm-up,
cache-management or token-count calls.

The cache partition records ordinary input, write input, read input and output.
Total logical prompt usage is ordinary input plus writes plus reads when all
three are known. Estimates can coexist with unavailable provider totals.
Reported activity is read-only, write-only, mixed, or zero activity when both
cache counters are known. Incomplete counters leave activity unknown. The
read rate divides attempted rows with positive reads by attempted rows with a
known read count. The read-token fraction uses the sum of reads divided by the
sum of logical input over complete input partitions. A zero denominator leaves
the fraction undefined. Failed, skipped, incompatible and interrupted rows
remain visible. Timings are local elapsed observations, and cache creation time
cannot be isolated from the first generation.

Use [pricing/2](schemas-and-metrics.md#7-generation-cache-evidence) for
result/4 economics. Each user-supplied rate is per million tokens, with a
currency and effective date. The exact ledger prices each component once.
A missing positive rate or applicable unknown count makes the total incomplete.
A measured zero consumes no charge for that component. Cumulative prefixes are
limited to observed scheduled questions. Economics shows observation-owned
charges through each prefix and reports strategy-owned charges separately.
Native rates must reflect the selected model and cache policy. The bundled
schedule uses invented rates and cannot establish billing.

Verified Full Context–CAG comparisons check common source, question order,
generation settings and evaluator. Cache-active or unknown controls are
qualified, as are historical results without cache evidence. A simulated
controlled comparison supports software verification only. Live cache behavior,
latency, quality and billing for this integration remain unverified.
