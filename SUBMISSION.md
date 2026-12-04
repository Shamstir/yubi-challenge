**Submission Header:** Problem 5 – Autonomous Portfolio Management System  
**Candidate Name:** Vinit Yadav  
**Institution & Roll Identifier:** Vellore Institute of Technology, Chennai | 23BCE1767  
**GitHub Repository Link:** https://github.com/Shamstir/yubi-challenge  
**Target Commit Hash:** `c1cccf8d07b87024d8ab3d22c55de2626232f151`

## 1. Problem Definition
Manage 50 heterogeneous client accounts over 504 trading days across calm, volatile, crash, and regime-switching markets with zero active compliance breaches and zero unsuitable trades. Core principle: **agents propose, deterministic code disposes**—no order executes without clearing a pure, fail-closed compliance gate.

## 2. Solution Approach
1. **Configuration**: Load 25 instruments (`config/universe.yaml`), 4 profiles (`config/profiles.yaml`), and integer basis-point rules (`config/rules.yaml`).
2. **Daily Cycle**: Mark holdings to market, log `PASSIVE_DRIFT` on market breaches, run `RiskAgent` soft/cure rebalancing and `StrategyAgent` proposals through `evaluate_order()`, settle at close via `compute_fill()`, and check EOD cure (`DRIFT_CURED`).
3. **Audit**: `audit_account()` replays each SHA-256 hash-chained ledger fail-closed.
4. **Trade-off**: Cure orders remain bound by `max_daily_turnover_bps` (`docs/DECISIONS.md`).

## 3. User Interface
CLI `pms` (and `make run`, `make demo`, `make test`, `make bench`) emits a deterministic JSON audit summary to `stdout` and optional `--output-json`, supporting `--market-csv` and `--clients-file`.

## 4. System Architecture
Modules under `src/pms/` (`domain/`, `market/`, `compliance/`, `ledger/`, `agents/`, `sim/`):
- **Domain**: Integer minor-unit money (`int`), integer shares, and frozen `Portfolio` storing sorted `tuple[tuple[str, Position], ...]` with exact `total_cost_minor`.
- **Market & Fill**: `SimulatorMarketDataSource` (`Cholesky` + `PCG64`) quantizes prices once via `ROUND_HALF_EVEN`; `compute_fill()` is shared identically by `evaluate_order()` and `execute_order_at_close()`.
- **Compliance & Ledger**: Rules cross-multiply integers (`val * 10_000 > nav * cap_bps`) with exact `Fraction` excess; SHA-256 ledgers log lifecycle and order events.

## 5. Invariants
- **Zero Floats & Fail-Closed Gate**: `assert_no_floats()` rejects floats in configs/ledgers; `evaluate_order()` checks post-fill state via `compute_fill()`, preventing post-fill breaches.
- **Cure Monotonicity**: Under `PASSIVE_DRIFT`, no unbreached rule may breach, no breached rule may worsen, and at least one improves.
- **Adversarial & Oracle Verification**: 83 tests cover Hypothesis state machines, 11 ledger tamper attacks, boundary mutations, and an independent `Fraction` oracle (`tests/oracle.py`): 0 accepted orders the oracle deems illegal; 32 adversarial sells were legal because the client held the shares.

## 6. Benchmarks
3-run medians (`seed=42`, `regime_switch`, `50` clients × `504` days, `arm64`, `OMP_NUM_THREADS=1`, hash `29756a75d5ace14dd89ed9b048a961c53904736be7bd541684d3f101a03a8f75`, `0` active violations, `benchmarks/bench_median.md`):
- **Wall time (median [min, max])**: `3.1437s` `[2.9006, 3.7752]` (1w), `1.7693s` `[1.5984, 2.2407]` (2w, `1.78x`), `0.9273s` `[0.9219, 1.1070]` (4w, `3.39x`); 500-client headline scaling is `3.23x` on 4 workers (`benchmarks/scale_500.md`).
- **Gate latency (median)**: in-sim (`1310` samples) `p50=72.71 us`, `p95=106.42 us`, `p99=204.73 us` (`13100.9` orders/sec); microbench `p50=52.38 us`, `p99=91.38 us` (`18388.2` orders/sec).
- **Returns vs Buy & Hold (`benchmarks/results.md`)**: `AGGRESSIVE` `2.928%` vs `1.397%`; `BALANCED_GROWTH` `0.539%` vs `-0.118%`; `MODERATE` `3.816%` vs `3.338%`; `CONSERVATIVE` `6.266%` (`Sharpe 1.266`) vs `6.429%` (`1.285`). All 25 sweeps cured in `0` days (`benchmarks/scenario_sweep.md`).

## 7. Trade-offs
- **Space vs Replay**: Keeping hash-chained ledgers in memory trades ~52 MiB parent RSS for fast fail-closed `audit_account()` verification without disk I/O (`benchmarks/scale_500.md`).
- **Bottlenecks & 10x Scale**: `cProfile` (`docs/DECISIONS.md`) shows the 10x bottleneck is the per-account-day `inspect_portfolio` sweep (about `41%` of profiled time) plus the recursive float guard (about `20%`), not the order gate; `500` clients take `26.9 s` (`26.9442 s`) on 1 worker and `8.3 s` (`8.3347 s`) on 4, and the parent peaks at about `52 MiB` (`51.7 MiB` 1w / `53.19 MiB` 4w).
- **Remediation**: Cache rule evaluations across unchanged holdings/prices and restrict `assert_no_floats()` to config/IO boundaries.

## 8. AI Assistance Audit Log

**Tools.** Antigravity (agentic IDE; model: gemini 4 Hydrogen) generated the code and tests. Claude (claude.ai chat) reviewed plans and results. Claude was wrong once: it said ledgers stay in memory; measurement showed they are discarded after audit (parent RSS ≈52 MiB, 257 MiB with `keep_events=True`).

**AI flaws found and fixed**
1. **Turnover denominator.** The gate checked daily turnover against pre-trade NAV, but post-fill inspection used post-trade NAV, which fees and slippage shrink. The boundary-hugging sweep (seed 2, CL_019, day 170) produced an accepted order 1,270 minor units over the cap after filling. Fix: evaluate against post-trade NAV everywhere. Restoring the old line reproduces the oracle flag.
2. **Gate/fill mismatch.** The initial plan's gate didn't use the fee/slippage model applied at fill time, so accepted orders could breach after filling (caught in plan review). Gate and execution now share `compute_fill`; mutant M5 (zero costs) fails the suite.
3. **False "equivalent" mutant.** Antigravity called mutant [033] equivalent; a test with a non-empty ruleset map killed it. An audit call to `inspect_portfolio()` discarded its result and was removed.
