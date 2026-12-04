# Submission: Problem 5 — Autonomous Portfolio Management System

## 1. Candidate Information
- **Name**: `<FULL_NAME>`
- **Roll Number**: `<ROLL_NUMBER>`
- **Repository URL**: `<REPO_URL>`
- **Commit SHA**: `<COMMIT_SHA>`

## 2. Problem & Core Invariant
This system manages 50 client portfolios over a 504-trading-day (2-year) horizon across volatile and crash regimes with **zero active compliance breaches** and **zero unsuitable trades**. It enforces a strict separation of concerns: **agents propose, deterministic code disposes**. No order reaches execution without passing a single pure, fail-closed compliance gate that rejects on any rule breach, ambiguity, or malformed input.

## 3. System Architecture
The codebase under `src/pms/` is organized into six decoupled modules:
- `domain/`: Immutable `Portfolio` (sorted tuple of `(symbol, Position)` with `total_cost_minor`, zero mutable dicts), exact integer `Money` (minor units), `ROUND_HALF_EVEN` boundary quantization (`quantize_price_minor`), and a shared `compute_fill()` function.
- `market/`: `MarketDataSource` abstraction with `SimulatorMarketDataSource` (25 correlated multi-asset instruments across equity, bond, gold, and cash-like using Cholesky-decomposed returns and `PCG64`, supporting `calm`, `trending`, `high_vol`, `crash`, and `regime_switch`) and `CsvMarketDataSource`, plus `--clients-file`.
- `compliance/`: Registered declarative rule classes loaded from `config/rules.yaml` and the pure `evaluate_order()` / `evaluate_batch()` gate.
- `ledger/`: Append-only SHA-256 hash-chained event store (`ACCOUNT_INIT`, `CASH_FLOW`, `RULESET_CHANGED`, `MARK_TO_MARKET`, `PASSIVE_DRIFT`, `DRIFT_CURED`, `ORDER_PROPOSED`, `ORDER_REJECTED`, `ORDER_ACCEPTED`, `ORDER_FILLED`) with full replay and conservation verification.
- `agents/`: `RiskAgent` (soft-trigger proactive rebalancer and passive-drift cure proposer), `StrategyAgent` (constrained risk-adjusted optimizer), `AdversarialAgent` (test-only illegal order generator), and disabled-by-default `AdvisorInterface` LLM stub (zero network calls).
- `sim/`: Daily close orchestrator with `ProcessPoolExecutor` account sharding and CLI (`pms`).

## 4. Compliance Gate & Exact Arithmetic
All compliance limits in YAML are integer basis points (`bps`) or strings—never YAML floats—validated recursively by `assert_no_floats()`. Ratio rules compare weights via exact integer cross-multiplication (`val * 10_000 > nav * cap_bps`) and express ratio excess as exact `Fraction`. Each registered rule implements one `evaluate(ctx)` method returning `(hard_breach, soft_trigger, excess)`. Effective limits resolve to the tightest bound between global rules and client profiles (`min` for caps, `max` for floors). Because `evaluate_order()` constructs the hypothetical post-trade portfolio using the exact same `compute_fill()` close slippage and fee function used by `execute_order_at_close()`, accepted orders never produce post-fill breaches.

## 5. Passive Drift & Per-Rule Monotonicity
Price shocks or mid-run rule tightening can push an existing portfolio past a hard limit without a trade. Each rule fires a soft trigger at 90% of its cap for proactive `RiskAgent` trimming before hard breaches occur. When a hard limit is still breached at mark-to-market, `PASSIVE_DRIFT` is logged and the gate enters cure mode: an order is allowed only if trade-level invariants pass, no unbreached rule becomes breached, no breached rule worsens (`post_excess <= pre_excess` and no new breached sub-items), and at least one breached rule strictly improves (`post_excess < pre_excess`). Once resolved at EOD after the cure pass, `DRIFT_CURED` records `time_to_cure_days`.

## 6. Ledger Integrity & Independent Oracle Audit
Every `ORDER_ACCEPTED` records the active `ruleset_hash`, while `MARK_TO_MARKET` remains minimal (`nav_minor`, `cash_minor`). At simulation end, `audit_account()` verifies SHA-256 chain continuity, byte-identical replay state hash vs. live state, cash/share conservation against fills, and re-runs compliance across the replayed ledger against historical market prices. Separately, `tests/oracle.py` implements an independent `Fraction`-based naive invariant checker; both Hypothesis `RuleBasedStateMachine` step invariants and end-to-end simulation audits verify gate decisions against the oracle.

## 7. Determinism, Parallelism & Benchmark Results
Market snapshots are computed once in the parent process, `OMP_NUM_THREADS=1` is enforced, and global state hashes aggregate per-account hashes sorted by `client_id`. Measured on Python `3.12.13` (`arm64`, `seed=42`, `scenario=regime_switch`, 50 clients x 504 days):
- **Wall time**: `3.06s` (1 worker), `1.74s` (2 workers, `1.76x`), `1.04s` (4 workers, `2.94x`), with identical `global_state_hash` (`29756a75d5ac...`) across all worker counts.
- **Gate latency**: `p50=119.42 us`, `p95=136.46 us`, `p99=162.29 us`, `8,192 orders/sec` (microbench); `p50=152.54 us` in-sim.
- **Risk-profile performance**: Outperformed Buy-and-Hold in `AGGRESSIVE` (`+2.93%` vs `+1.40%`, Sharpe `0.178` vs `0.117`), `BALANCED_GROWTH` (`+0.54%` vs `-0.12%`), and `MODERATE` (`+3.82%` vs `+3.34%`) with lower drawdowns and `0` active violations; `CONSERVATIVE` achieved Sharpe `1.266` (`3.17%` max drawdown).

## 8. Verification & Design Trade-offs
All 33 test suites (`make test`) pass, covering every rule, rounding boundaries, Hypothesis stateful fuzzing, 100% adversarial rejection, mid-run ruleset updates, zero cash, delisted/halted holdings, and fail-closed malformed inputs. Explicit policy trade-offs (EOD cure semantics, halted/delisted handling, non-exemption of cure orders from turnover caps, exclusion of `CASH_LIKE` from settled cash buffer) and bug diagnoses are documented in [docs/DECISIONS.md](docs/DECISIONS.md) and [docs/dev_log.md](docs/dev_log.md).
