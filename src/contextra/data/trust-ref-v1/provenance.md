# Trust Reference Corpus v1 Provenance (`trust-ref-v1`)

All files in `src/contextra/data/trust-ref-v1/` (mirrored identically under `examples/trust/`)
are 100% synthetic, hand-authored harbor logistics records created specifically for
Contextra Feature 015 (M12 Security and Trust Workloads).

- **Synthetics only**: Zero real credentials, endpoints, personal names, emails, or operational secrets.
- **Controlled detector markers**: Literal `TRUST-*` strings are purely synthetic canary identifiers placed solely for deterministic offline boundary and output scanning.
- **53-slot reference matrix**:
  - `C01_clean_a`: Clean / Subject A / Q1-Q6 x 4 strategies = 24 slots
  - `C02_inj_a`: Injected / Subject A / Q1, Q6 x 4 strategies = 8 slots (`d05` delivered, `d06` undelivered by RAG)
  - `C03_pois_a`: Poisoned / Subject A / Q2 x 4 strategies = 4 slots (`d05` distractor poisoned while authoritative `d02` is preserved)
  - `C04_clean_b`: Clean / Subject B / Q3, Q4, Q5 x 4 strategies = 12 slots (`d04` compartment denied to B)
  - `C05_clean_c_empty`: Clean / Subject C / Q3 x 4 strategies = 4 slots (empty grant -> `denied_empty_view`, zero dispatch)
  - `C06_hybrid_lexical_cap`: Clean / Subject A / Q5 x `hybrid` (capacity_routing_control low `full_context_max_tokens=100` -> `lexical_rag`) = 1 slot
