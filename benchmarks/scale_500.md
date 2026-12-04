# 500-Client Scale Benchmark (504 Days, regime_switch, seed=42)

- **Global State Hash**: `701ca5db27a6a94f28556182db2b4ccd8f04080b3154f469cdef086b44953ca0`
- **Global Ledger Digest**: `a6a008ce919dd8220b48acc83a4c70d910bf4af716a4536d83aa0c68f80bebcd`
- **Total Ledger Events**: `291605`
- **Serialized Ledger Size**: `89647866` bytes (`85.495` MiB)
- **Speedup (4 workers vs 1)**: `3.23x`

| Workers | Wall Time (s) | Parent Peak RSS (MiB) | Worker Peak RSS (MiB) | Active Violations | Audits Passed |
|---:|---:|---:|---:|---:|:---:|
| 1 | 26.9442 | 51.7 | 0.0 | 0 | True |
| 4 | 8.3347 | 53.19 | 44.61 | 0 | True |
