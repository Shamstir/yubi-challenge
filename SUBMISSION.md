**Submission Header:** Problem 5 – Autonomous Portfolio Management System  
**Candidate Name:** Vinit Yadav  
**Institution & Roll Identifier:** Vellore Institute of Technology, Chennai | 23BCE1767  
**GitHub Repository Link:** https://github.com/Shamstir/yubi-challenge  
**Target Commit Hash:** `ee00f7a44a956c107b83f0d5614f5d4a29af92d5`

## 1. Problem Definition
Manage 50 heterogeneous client portfolios over 504 trading days across calm, volatile, crash, and regime-switching markets with zero active compliance breaches and zero unsuitable trades. The core design principle is **agents propose, deterministic code disposes**: no proposed order executes without clearing a pure, fail-closed compliance gate.

## 2. Solution Approach
1. **Declarative Configuration**: Load 25 instruments (`config/universe.yaml`), 4 risk profiles (`config/profiles.yaml`), and integer basis-point rules (`config/rules.yaml`).
2. **Daily Lifecycle**: Mark holdings to market, log `PASSIVE_DRIFT` on market-induced breaches, run `RiskAgent` soft/cure rebalancing and `StrategyAgent` proposals through `evaluate_order()`, settle accepted orders at close via `compute_fill()`, and verify EOD cure (`DRIFT_CURED`).
3. **End-of-Run Audit**: `audit_account()` replays every account's SHA-256 hash-chained ledger fail-closed.
4. **Trade-off**: Cure orders remain bound by `max_daily_turnover_bps` so agents cannot bypass turnover risk controls via "cure" labels (`docs/DECISIONS.md`).

## 3. User Interface
CLI entrypoint `pms` (plus `make run`, `make demo`, `make test`, `make bench`) outputs a deterministic JSON audit summary to `stdout` and optional `--output-json`, with `--market-csv` and `--clients-file` support for custom inputs.

## 4. System Architecture
Code under `src/pms/` is split across `domain/`, `market/`, `compliance/`, `ledger/`, `agents/`, and `sim/`:
- **Exact Integer Domain**: Money is integer minor units (`int`), quantities are `int`, and `Portfolio` is a frozen dataclass storing sorted `tuple[tuple[str, Position], ...]` with exact `total_cost_minor` (`(total_cost_minor * sell_qty) // old_qty` on partial sells).
- **Market & Execution**: `SimulatorMarketDataSource` (`Cholesky` + `PCG64`) quantizes prices once via `ROUND_HALF_EVEN`; `compute_fill()` (slippage + fees) is shared identically by `evaluate_order()` and `execute_order_at_close()`.
- **Compliance & Ledger**: Rules cross-multiply integers (`val * 10_000 > nav * cap_bps`) with exact `Fraction` excess. Append-only SHA-256 ledgers track `ACCOUNT_INIT`, `MARK_TO_MARKET`, `PASSIVE_DRIFT`, `DRIFT_CURED`, `ORDER_*`, and `RULESET_CHANGED`.

## 5. Invariants
- **Zero Floats & Fail-Closed Gate**: `assert_no_floats()` rejects floats in configs/ledgers; `evaluate_order()` applies `compute_fill()` pre-acceptance so accepted orders never cause post-fill breaches.
- **Cure Monotonicity**: In `PASSIVE_DRIFT`, no unbreached rule may breach, no breached rule may worsen (`post_excess <= pre_excess`), and at least one improves.
- **Verification**: 83 pytest tests (`tests/`) cover Hypothesis state machines, 11 ledger tamper attacks, boundary mutations, and an independent `Fraction` oracle (`tests/oracle.py`): **0 accepted orders the oracle deems illegal; 32 adversarial sells were legal because the client held the shares**.

## 6. Benchmarks
3-run medians (`seed=42`, `regime_switch`, `50` clients × `504` days, `arm64`, `OMP_NUM_THREADS=1`, hash `29756a75d5ace14dd89ed9b048a961c53904736be7bd541684d3f101a03a8f75`, `0` active violations, `benchmarks/bench_median.md`):
- **Wall time**: `3.1437s` (1 worker), `1.7693s` (2 workers, `1.78x`), `0.9273s` (4 workers, `3.15x`).
- **Gate latency**: in-sim (`1310` samples) `p50=72.71 us`, `p95=106.42 us`, `p99=204.73 us` (`13100.9` orders/sec); microbench `p50=52.38 us`, `p99=91.38 us` (`18388.2` orders/sec).
- **Returns vs Buy & Hold (`benchmarks/results.md`)**: `AGGRESSIVE` `2.928%` (Sharpe `0.178`) vs `1.397%` (`0.117`); `BALANCED_GROWTH` `0.539%` vs `-0.118%`; `MODERATE` `3.816%` vs `3.338%`; `CONSERVATIVE` `6.266%` (Sharpe `1.266`) vs `6.429%` (`1.285`). All 25 sweeps cured in `0` days (`benchmarks/scenario_sweep.md`).

## 7. Trade-offs
- **Space vs Replay**: Retaining full hash-chained ledgers in memory trades ~52 MiB RSS for instant fail-closed `audit_account()` verification without disk I/O (`benchmarks/scale_500.md`).
- **Bottlenecks & 10x Scale**: `cProfile` (`docs/DECISIONS.md`) shows the bottleneck is the per-account-day `inspect_portfolio` sweep (about `41%` of profiled time) plus the recursive `assert_no_floats` guard (about `21%`), not the order gate. At 10x scale (`500` clients, `benchmarks/scale_500.md`), wall time is `26.9 s` (`26.9442s`) on 1 worker and `8.3 s` (`8.3347s`) on 4, with parent peak RSS about `52 MiB` (`51.7 MiB` on 1 worker, `53.19 MiB` on 4).
- **Remediation**: Cache rule evaluations across unchanged holdings/prices and restrict `assert_no_floats()` to config/IO boundaries.

## 8. AI Assistance Audit Log
<SECTION 8 - written by candidate>
