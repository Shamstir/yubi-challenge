# Submission: Problem 5 – Autonomous Portfolio Management System

## 1. Candidate Information
- **Candidate Name**: Vinit Yadav
- **Institution & Roll Identifier**: Vellore Institute of Technology, Chennai | 23BCE1767
- **GitHub Repository Link**: https://github.com/Shamstir/yubi-challenge
- **Target Commit Hash**: `ee00f7a44a956c107b83f0d5614f5d4a29af92d5`

## 2. Problem & Core Invariant
This system manages 50 client accounts over a 504-trading-day (2-year) horizon across volatile and crash regimes with **zero active compliance breaches** and **zero unsuitable trades**. It enforces one core architectural invariant: **agents propose, deterministic code disposes**. No order reaches simulated execution without passing a single pure, fail-closed compliance gate (`evaluate_order`).

## 3. System Architecture
Code under `src/pms/` is organized into six decoupled modules:
- `domain/`: Immutable `Portfolio` (canonical sorted `tuple[tuple[str, Position], ...]` storing exact integer `total_cost_minor`), `ROUND_HALF_EVEN` boundary quantization (`quantize_price_minor`), `assert_no_floats()`, and a shared integer `compute_fill()` close execution model (`slippage_bps`, `fee_bps`, `min_fee_minor`).
- `market/`: `MarketDataSource` abstraction supporting seeded multi-asset `SimulatorMarketDataSource` (`Cholesky` + `PCG64` over 25 instruments across `calm`, `trending`, `high_vol`, `crash`, `regime_switch`, and `shock`), `CsvMarketDataSource` (`--market-csv`), and `--clients-file`.
- `compliance/`: Registered declarative rule classes loaded from `config/rules.yaml` and the pure fail-closed gate (`evaluate_order`, `evaluate_batch`, `inspect_portfolio`).
- `ledger/`: Append-only SHA-256 hash-chained `Ledger` (`ACCOUNT_INIT`, `CASH_FLOW`, `RULESET_CHANGED`, `MARK_TO_MARKET`, `PASSIVE_DRIFT`, `DRIFT_CURED`, `UNCURABLE_POSITION`, `ORDER_PROPOSED`, `ORDER_REJECTED`, `ORDER_ACCEPTED`, `ORDER_FILLED`) with fail-closed `audit_account()` verification.
- `agents/`: `RiskAgent` (proactive soft-trigger and cure proposer), `StrategyAgent`, test-only `AdversarialAgent` and `BoundaryHuggingAgent`, and disabled-by-default `AdvisorInterface` stub.
- `sim/`: Same-day close engine (`execute_order_at_close`), process-sharded orchestrator, and CLI (`pms`).

## 4. Compliance Gate & Exact Arithmetic
All compliance limits in `config/rules.yaml` are integer basis points (`bps`) or integers, validated at load time by `assert_no_floats()` and `_require_int_param`. Ratio rules cross-multiply integers (`value * 10_000 > nav * cap_bps`) and report normalized weight excess as exact `Fraction`. Effective limits resolve conservatively (`min` for upper caps, `max` for cash floors, tightest overlapping asset-class band, union of exclusions). Because `evaluate_order()` applies `compute_fill()` to build the hypothetical post-trade `Portfolio`, accepted orders cannot cause post-fill breaches.

## 5. Passive Drift & Per-Rule Monotonicity
Soft triggers at `90%` of each limit (`config/rules.yaml`) prompt `RiskAgent` rebalancing. If market moves or mid-run rule tightening cause hard breaches without a trade, `PASSIVE_DRIFT` is logged and the gate enters per-rule monotonicity cure mode: no unbreached rule may breach, no breached rule may worsen (`post_excess <= pre_excess` and no new `breached_items`), and at least one breached rule must strictly improve (`post_excess < pre_excess`). Cure orders remain subject to `DailyTurnoverRule` (`docs/DECISIONS.md`); measured time-to-cure is `0` days across all sweeps in `benchmarks/scenario_sweep.md` (`28` passive drift and `28` cured events in `high_vol` seed 1) and up to `10` days in targeted tests (`docs/DECISIONS.md`).

## 6. Ledger Integrity & Independent Oracle
Every `ORDER_ACCEPTED` records the active `ruleset_hash`, while `MARK_TO_MARKET` remains minimal (`nav_minor`, `cash_minor`). `audit_account()` fails closed (`compliance_replay_checked=False` implies `passed=False`), verifies hash chaining, state-hash parity, cash/share conservation, unknown/mismatched `ruleset_hash`, `ORDER_FILLED` prior acceptance, and fill parity. Separately, `tests/oracle.py` re-implements all rules with naive `Fraction` arithmetic for differential verification.

## 7. Determinism, Parallelism & Benchmark Results
Snapshots are computed once in the parent with `OMP_NUM_THREADS=1`, and global hashes sort per-account hashes by `client_id`. In `benchmarks/results.md` (`Python 3.12.13`, `arm64`, `seed=42`, `scenario=regime_switch`, `50` clients × `504` days, state hash `29756a75d5ac...`, `0` active violations):
- **Wall time**: `2.9419s` (1 worker), `1.5668s` (2 workers, `1.88x`), `0.9396s` (4 workers, `3.13x`).
- **Gate latency**: microbench `p50=52.0 us`, `p95=58.58 us`, `p99=64.34 us`, `18891.0 orders/sec`; in-simulation (`1310` samples) `p50=75.12 us`, `p95=97.8 us`, `p99=158.29 us`, `12971.4 orders/sec`.
- **Per-profile returns (`benchmarks/results.md`)**: PMS vs Buy & Hold — `AGGRESSIVE` `2.928%` (Sharpe `0.178`, DD `17.113%`) vs `1.397%` (`0.117`, `18.703%`); `BALANCED_GROWTH` `0.539%` (`0.075`) vs `-0.118%` (`0.04`); `MODERATE` `3.816%` (`0.341`) vs `3.338%` (`0.298`); `CONSERVATIVE` `6.266%` (`1.266`) vs `6.429%` (`1.285`); Global Equal-Weight (`1/N`, 25 instruments) `6.76%` (`0.452`).
- **500-client scale (`benchmarks/scale_500.md`)**: `26.9442s` (1 worker, `51.7` MiB parent RSS), `8.3347s` (4 workers, `3.23x`, `53.19` MiB parent / `44.61` MiB worker RSS), `291605` events (`85.495` MiB JSON), `0` active violations, hash `701ca5db27a6a94f28556182db2b4ccd8f04080b3154f469cdef086b44953ca0`.

## 8. Key Verification & Root-Cause Events (Bullet Skeleton)
- **Normalized weight excess (`docs/dev_log.md`, Entry 1)**: Switched weight-rule excess from unnormalized integer cross-product delta to exact `Fraction` deviation under fee shrinkage of post-trade NAV.
- **Universe capacity (`docs/dev_log.md`, Entry 2)**: Expanded investment-grade `AGENCY` bonds across the 25-instrument universe to satisfy `CONSERVATIVE` `4000` bps minimum bond band within `1200` bps single-position caps.
- **Cash-starved band cure (`docs/dev_log.md`, Entry 3)**: Added non-breached donor trimming in `RiskAgent` when `cash_minor` sits near `min_cash_bps` during a hard lower-band breach.
- **Focused cure trimming (`docs/dev_log.md`, Entry 4)**: Restricted hard `max_position_weight` cure trimming to breaching holdings rather than soft-trigger holdings.
- **Turnover NAV parity (`docs/dev_log.md`, Entry 5)**: Unified `DailyTurnoverRule` and `tests/oracle.py` to use post-trade `nav_minor` after `BoundaryHuggingAgent` caught `CL_019` day `170` under `pre_nav`.
- **Fail-closed audit & mutation hardening**: Deleted unused `Money` class and unused end-state `inspect_portfolio()` call; added `compliance_replay_checked`, 11 ledger tamper tests (`tests/test_ledger_tamper.py`), and parametrized `_require_int_param` / `__post_init__` bounds (`tests/test_mutation_boundaries.py`).
