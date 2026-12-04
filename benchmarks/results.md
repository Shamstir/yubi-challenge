# PMS Benchmark Results

## Environment & Run Parameters
- **Python**: `3.12.13`
- **Platform**: `macOS-27.0.1-arm64-arm-64bit` (`arm64`, `10` CPUs)
- **OMP_NUM_THREADS**: `1`
- **Simulation**: `seed=42`, `scenario=regime_switch`, `clients=50`, `days=504`
- **Global State Hash**: `29756a75d5ace14dd89ed9b048a961c53904736be7bd541684d3f101a03a8f75`
- **Active Violations**: `0` | **All Replay Audits Passed**: `True`

## Compliance Gate Latency & Throughput
| Benchmark | Samples | p50 (us) | p95 (us) | p99 (us) | Throughput (orders/sec) |
|---|---:|---:|---:|---:|---:|
| In-Simulation Gate | 1310 | 161.4 | 393.68 | 563.16 | 5214.3 |
| Isolated Microbench | 5000 | 124.71 | 225.25 | 415.04 | 7136.4 |

## Full-Run Wall Time & Parallel Scaling (50 Clients x 504 Days)
| Workers | Wall Time (s) | Speedup vs 1 Worker | Global State Hash Match |
|---:|---:|---:|:---:|
| 1 | 3.4979 | 1.0x | `29756a75d5ac...` |
| 2 | 1.9673 | 1.78x | `29756a75d5ac...` |
| 4 | 1.2628 | 2.77x | `29756a75d5ac...` |

## Per-Risk-Profile Performance vs. Baselines (`rf = 0.0`)
| Profile / Baseline | Count | Total Ret (%) | Ann Ret (%) | Ann Vol (%) | Max DD (%) | Sharpe | Turnover (%) | Fees (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **AGGRESSIVE (PMS)** | 12 | 2.928 | 1.453 | 12.101 | 17.113 | 0.178 | 14.882 | 0.016 |
| AGGRESSIVE (Buy & Hold) | 12 | 1.397 | 0.694 | 12.627 | 18.703 | 0.117 | 0.0 | 0.0 |
| AGGRESSIVE (Equal-Weight Eligible 1/N) | 12 | 6.52 | 3.213 | 7.7 | 10.778 | 0.448 | 167.356 | 0.167 |
| **BALANCED_GROWTH (PMS)** | 17 | 0.539 | 0.269 | 9.125 | 13.819 | 0.075 | 26.071 | 0.026 |
| BALANCED_GROWTH (Buy & Hold) | 17 | -0.118 | -0.059 | 9.194 | 14.053 | 0.04 | 0.0 | 0.0 |
| BALANCED_GROWTH (Equal-Weight Eligible 1/N) | 17 | 4.317 | 2.139 | 6.528 | 9.102 | 0.357 | 158.834 | 0.159 |
| **CONSERVATIVE (PMS)** | 11 | 6.266 | 3.092 | 2.43 | 3.168 | 1.266 | 22.769 | 0.023 |
| CONSERVATIVE (Buy & Hold) | 11 | 6.429 | 3.168 | 2.45 | 3.066 | 1.285 | 0.0 | 0.0 |
| CONSERVATIVE (Equal-Weight Eligible 1/N) | 11 | 6.215 | 3.067 | 3.176 | 4.123 | 0.967 | 118.084 | 0.118 |
| **MODERATE (PMS)** | 10 | 3.816 | 1.893 | 6.038 | 10.079 | 0.341 | 20.584 | 0.021 |
| MODERATE (Buy & Hold) | 10 | 3.338 | 1.659 | 6.153 | 10.664 | 0.298 | 0.0 | 0.0 |
| MODERATE (Equal-Weight Eligible 1/N) | 10 | 6.685 | 3.295 | 4.634 | 6.796 | 0.723 | 138.881 | 0.139 |
| **Global Equal-Weight (1/N, 25 instr)** | 1 | 6.76 | 3.33 | 7.96 | 11.07 | 0.452 | 170.8 | 0.171 |
