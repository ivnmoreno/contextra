# REF-006 Bounded Dependent Two-Hop Fixture Provenance

The packaged `ref006-two-hop-v1` dataset is an original, self-contained Apache-2.0 synthetic procurement and engineering fixture created for Contextra Feature 016 (M13):

- `ref006-two-hop-v1`: 5 synthetic documents (`doc_eq_catalog`, `doc_asm_bay`, `doc_asm_parts`, `doc_distractor_bay`, `doc_distractor_asm`), 4 questions (`H01`–`H04`: 2 dependent two-hop positives requiring `bridge=<entity>; final=<value>`, 2 matched negatives for missing second link and ambiguous bridge).

## Authorship & Review Status

- **Authorship**: Original synthetic procurement/engineering records and two-hop questions AI-authored for Contextra.
- **Review Status**: `provisional` — deterministic schema, exact span SHA-256, and cross-document necessity/ablation verified; independent human scientific review remains pending.
- **License**: `Apache-2.0` across all files and manifests.
- **Scope Limitations**: Bounded two-link cross-document dependency (`B03` partial); iterative retrieval, decomposition agents, knowledge graphs, and reasoning-trace capture remain out of scope.

## Snapshot Digests

| Dataset | Docs | Questions | Dataset Fingerprint | Reference Profile Fingerprint | Catalogue Profile Fingerprint |
|---|---|---|---|---|---|
| `ref006-two-hop-v1` | 5 | 4 | `c342efa6f79b03d79a6a1d4c49ea90393daddbf90decf5560230c2a3c8fb54d4` | `956779833092ea6b5a40abda70b333ae9e3c589d6c51b79fefe639884e3d3bbe` | `3e4fbad733f7bd6507b342b9b267607e17a77c9bb8f13fc8ca7ba8b1bb472274` |
