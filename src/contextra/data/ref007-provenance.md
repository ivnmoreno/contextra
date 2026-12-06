# REF-007 Code Workload Fixture Provenance

The three packaged REF-007 datasets are original, self-contained Apache-2.0
fictional software repositories created for Contextra Feature 011 (M8):

- `ref007-python-r1-v1`: `harbor-routing` (Python, revision `r1`, 10 files, 16 questions)
- `ref007-python-r2-v1`: `harbor-routing` (Python, revision `r2`, 10 files, 16 questions; 4 changed gold answers)
- `ref007-typescript-r1-v1`: `orchard-routing` (TypeScript, revision `r1`, 14 files, 16 questions)

## Authorship & Review Status

- **Authorship**: Original synthetic repositories and benchmark questions AI-authored for Contextra.
- **Review Status**: `provisional` — deterministic schema, exact span/offset, static Python AST / TypeScript text, cross-file necessity, and prompt-budget verification completed; independent human scientific review remains pending.
- **License**: `Apache-2.0` across every file and manifest.
- **Safety**: Benchmark source fixtures are static text artifacts loaded by Contextra; they are never imported, compiled, built, or executed.

- **Pre-acceptance fixture update note**: Under `IR-011-05`/`IR-011-06`/`IR-011-07`, pre-publication draft `q06` items were updated to require `path` + `symbol`, semantic/implementation/cross-file route spans were expanded to full behavioral definitions, `q16`/`dispatch.py` stub docstrings and `q05`/`q07`/`r1 q10` premises/rationales were refined, and budget estimates were aligned to actual `budget_check.estimated_prompt_tokens` (`[DOCUMENT id=...]` + `render_user`) with `256` output tokens reserved.
- **Budget distinction**: Reported token capacities below come from the `utf8-bytes-div4-v1` pre-flight capacity estimator (`budget_check.estimated_prompt_tokens`), which is distinct from simulated offline `provider_reported` token usage.

## Snapshot Digests

| Dataset | Repository | Revision | Files | Max Est. Prompt (`budget_check`) | Max Est. Prompt + 256 Reserve | Dataset Fingerprint | Snapshot SHA-256 | Reference Profile Fingerprint | Code Profile Fingerprint |
|---|---|---|---|---|---|---|---|---|---|
| `ref007-python-r1-v1` | `harbor-routing` | `r1` | 10 | 2349 | 2605 | `e6085e6a0c63e0a00637991cb3037bc906a0a59713181ce3fb9fae0eae97cf12` | `12f0b70b41748ba117962204d88ea84b01e88479f4bd6b072e4b6866212af0fb` | `133fb05be098fee75cfc08e3e727d1d920478e8dfa1c44d37cd6a13c90c91970` | `ca538523b9709c3ae7cf71986ceecc561e8bf96aa54cf55679f3f1a4e376bb98` |
| `ref007-python-r2-v1` | `harbor-routing` | `r2` | 10 | 2370 | 2626 | `bbf12b194af134c10ecd71f3079828245b019c7c3424ef946e2834fd1e980c30` | `604d907e35b41959fbcd8bffbd40ba8283ffee018e501572c4a1602ed505a800` | `3ce9ad7ced910ba6e0ae67583f006764a28c2472d34cf71b56ff566b9cb8cf8a` | `c8af8df1576c5fc7b976cc484bfd969157a664a6a6ac976d429519aeea317a85` |
| `ref007-typescript-r1-v1` | `orchard-routing` | `r1` | 14 | 1658 | 1914 | `fd0bce7b93b7043c0fa6b22c49f3f46650f5ff13e2d14e032825093211124141` | `6521374b78835571ef7e9bfec96397ee33a509ffb583d373a3c70989934bc4d6` | `3223f5e8aff453150e9c93b57e0f358f16e8df5ce4dc35f17b9ad7122bd81a80` | `68b51558a0db3281eaf5337d56ba740b0d2e80f0890426e54513f88950f29ce4` |
