# REF-010 Temporal and Conflict Policy Fixture Provenance

The packaged `ref010-temporal-v1` dataset is an original, self-contained Apache-2.0 synthetic enterprise policy fixture created for Contextra Feature 016 (M13):

- `ref010-temporal-v1`: 6 synthetic policy documents, 11 versioned records, 10 questions (`T01`–`T10`: 7 answerable, 3 unanswerable).
- Declared snapshot cutoff: `2026-01-31` (Gregorian ISO `YYYY-MM-DD`).
- Ordered authority vocabulary (lowest to highest): `field_memo` < `division_notice` < `corporate_policy` < `regulatory_directive`.

## Authorship & Review Status

- **Authorship**: Original synthetic policy records and questions AI-authored for Contextra.
- **Review Status**: `provisional` — deterministic schema, span/offset SHA-256, temporal policy oracle, and isolation checks completed; independent human scientific review remains pending.
- **License**: `Apache-2.0` across all files and manifests.
- **Scope Limitations**: Models one declared synthetic policy (`D01`–`D03`, `D05`–`D06`), not universal legal or historical truth; `D04` general snapshot change and `D07`/`D08` update/delete mechanisms remain out of scope.

## Snapshot Digests

| Dataset | Docs | Questions | Dataset Fingerprint | Reference Profile Fingerprint | Layout SHA-256 | Catalogue Profile Fingerprint |
|---|---|---|---|---|---|---|
| `ref010-temporal-v1` | 6 | 10 | `a446b9c26a6391d82c20d1fe648185df539b3d58bdc7550fad533e74672d5990` | `0cb0305e7b5466f15dfde603772cdcd52ec9e6d32dac010616797b2148c91a56` | `88d51f230de844b6f2b728a24510478b55b98eae4a1627088327b5c7ee26da62` | `2b2b0f0ce494e1f7a3c7d4643ef7a0b6228329361b3b28e5aaa0898b61091616` |
