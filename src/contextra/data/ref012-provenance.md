# REF-012 Normalized Long Manual & Table Fixture Provenance

The packaged `ref012-long-table-v1` dataset is an original, self-contained Apache-2.0 synthetic technical manual and inventory table fixture created for Contextra Feature 016 (M13):

- `ref012-long-table-v1`: 4 normalized UTF-8 LF documents (`doc_manual_01` at 17,006 UTF-8 bytes plus 3 smaller distractor appendices), 3 rectangular tables (`tbl-valves`, `tbl-reg-primary`, `tbl-reg-aux`), 8 questions (`L01`–`L08`: 6 answerable, 2 unanswerable).
- Dual-budget verification (`utf8-bytes-div4-v1` + 256 reserved output tokens): Full Context prompt + reserve max `4,871` tokens (`> 2,048` and `<= 8,192`); `top_k=4` `paragraph-v1` lexical retrieval prompt + reserve max `710` tokens (`<= 2,048`).

## Authorship & Review Status

- **Authorship**: Original synthetic manual, rectangular table rows, and questions AI-authored for Contextra.
- **Review Status**: `provisional` — deterministic schema, hierarchical `(document, section, table, row, column)` identity, exact slice SHA-256, and dual-budget bounds verified; independent human scientific review remains pending.
- **License**: `Apache-2.0` across all files and manifests.
- **Scope Limitations**: Normalized UTF-8 LF manuals and simple rectangular row paragraphs only; native PDF, spreadsheet files/formulas, merged cells/headers, nested tables, OCR, and general table arithmetic remain out of scope.

## Snapshot Digests

| Dataset | Docs | Questions | Dataset Fingerprint | Reference Profile Fingerprint | Layout SHA-256 | Catalogue Profile Fingerprint |
|---|---|---|---|---|---|---|
| `ref012-long-table-v1` | 4 | 8 | `4bc8d332b7aed0392001f73d2cafa0809515cbb78b6f61d39cd24e2d2d6f1d75` | `874c4f6f88231c45149db5094b804dbe15306fc9892ce62e33ffaf688c9a624a` | `544b10b35c66ccf6c5448c619ff7d6042659a41f1db59a6847f7be090dc90ae1` | `c7a0809172bd4785c80535294ea4dbfb7e26f32a5b93fde99f0444f57305d0bc` |
