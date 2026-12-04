# PMS 3-Run Benchmark Median Table

## Environment & Run Parameters
- **Python**: `3.12.13`
- **Platform**: `macOS-27.0.1-arm64-arm-64bit` (`arm64`, `10` CPUs)
- **OMP_NUM_THREADS**: `1`
- **Simulation**: `seed=42`, `scenario=regime_switch`, `clients=50`, `days=504`
- **Global State Hash**: `29756a75d5ace14dd89ed9b048a961c53904736be7bd541684d3f101a03a8f75`
- **Active Violations**: `0` | **All Audits Passed**: `True`

## Worker Scaling (3 Runs & Median)
| Workers | Run 1 (s) | Run 2 (s) | Run 3 (s) | Median Wall Time (s) | Median Speedup vs 1 Worker |
|---:|---:|---:|---:|---:|---:|
| 1 | 3.1437 | 3.7752 | 2.9006 | 3.1437 | 1.00x |
| 2 | 1.7693 | 2.2407 | 1.5984 | 1.7693 | 1.78x |
| 4 | 1.1070 | 0.9273 | 0.9219 | 0.9273 | 3.15x |

## Gate Latency & Throughput (3 Runs & Median)
| Benchmark | Samples | Metric | Run 1 | Run 2 | Run 3 | Median |
|---|---:|---|---:|---:|---:|---:|
| In-Simulation Gate | 1310 | p50 (us) | 76.62 | 72.71 | 72.23 | 72.71 |
| In-Simulation Gate | 1310 | p95 (us) | 183.49 | 98.94 | 106.42 | 106.42 |
| In-Simulation Gate | 1310 | p99 (us) | 246.51 | 204.73 | 189.37 | 204.73 |
| In-Simulation Gate | 1310 | Throughput (orders/sec) | 11083.6 | 13100.9 | 13115.2 | 13100.9 |
| Isolated Microbench | 5000 | p50 (us) | 55.67 | 52.17 | 52.38 | 52.38 |
| Isolated Microbench | 5000 | p95 (us) | 159.05 | 61.04 | 58.83 | 61.04 |
| Isolated Microbench | 5000 | p99 (us) | 231.60 | 91.38 | 64.08 | 91.38 |
| Isolated Microbench | 5000 | Throughput (orders/sec) | 14114.8 | 18388.2 | 18763.0 | 18388.2 |
