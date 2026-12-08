# Northbridge Civic Operations Log (`REF-013`) provenance

Contextra's original fictional two-epoch operational update fixtures (`ref013-epoch1-v1`
and `ref013-epoch2-v1`) were authored directly for Contextra under Apache-2.0 to exercise
controlled multi-epoch corpus transitions (`REF-013`) without external data dependencies.

Across `ref013-epoch1-v1` -> `ref013-epoch2-v1`, the snapshot lineage holds four documents
and four questions exercising:

- Unchanged evidence (`d01`, `q01`; unchanged distractor `d04`).
- Modified evidence (`d02`, changing docking permit expiry and renewal location from
  `14 days` / `Counter B` to `30 days` / `North Desk A` for `q02`).
- Deleted evidence (`d03` removed in Epoch 2, turning `q03` from answerable to unanswerable).
- Added evidence (`d05` added in Epoch 2, turning `q04` from unanswerable to answerable).

| Snapshot | Dataset SHA-256 | Reference-profile SHA-256 |
|---|---|---|
| `ref013-epoch1-v1` | `3ad3d197f0f7b9056ea8cb3826ee187716f052808538c5a3bc8c347c6a1637dc` | `ccf707c79d36aeab6a211b1b6673a4676b448ba32f66cc9465ac985182450197` |
| `ref013-epoch2-v1` | `88fcf97552382406c2088b86657bc73403aa82f729c06cbe836487c8627aa616` | `389c7f696d0a9a3ed6937f912cedfa2ff1681f164ca87e2f8d02e00aa69ff0d2` |
