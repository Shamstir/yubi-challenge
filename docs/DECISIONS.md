# Architecture & Policy Decisions

This document records explicit design choices and trade-offs for the Autonomous Portfolio Management System.

## 1. Compliance & Passive Drift Policy

### (a) What Counts as a Breach: Active vs. Passive, and End-of-Day After Cure
- **Active Violation**: Any accepted/executed order that causes a previously unbreached rule to become breached, or worsens an already-breached rule, or violates a trade-level invariant (shorting, negative cash, lot size, ADV participation, halted/delisted trading, disallowed exclusion/suitability buy). **Active violations must always be 0.**
- **Passive Drift**: Price movements (or mid-run rule tightening) can push an existing portfolio past a hard portfolio-level limit (e.g., `max_position_weight`, `max_sector_weight`, `asset_class_bands`, `min_cash_buffer`, or newly unsuitable/excluded holdings) without any trade occurring.
  - At the start-of-day / post-mark-to-market compliance sweep, any portfolio with one or more hard-rule breaches logs a `PASSIVE_DRIFT` event (one event per breach onset or state transition, tracking `breach_start_day`).
  - Once a portfolio is in passive drift, the gate switches to **per-rule monotonicity cure mode**: an order is allowed **only if** (1) all trade-level invariants pass, (2) no unbreached rule becomes breached, (3) no already-breached rule strictly worsens (`excess_post <= excess_pre`), and (4) at least one breached rule strictly improves (`excess_post < excess_pre`).
  - At **end-of-day after the cure pass**, if all hard breaches have resolved (`excess == 0` for all rules), a `DRIFT_CURED` event is logged with `time_to_cure_days = current_day - breach_start_day`. If a breach persists past EOD (for example, because ADV liquidity caps or halted instruments prevent immediate full liquidation in one day), it remains in `PASSIVE_DRIFT` (not an active violation) and continues curing on subsequent trading days.

### (b) Policy for Delisted / Halted Holdings
- **Halted (`HALTED`)**: Any `BUY` or `SELL` order on a `HALTED` instrument is unconditionally rejected (`REJECT: INSTRUMENT_HALTED`). Existing holdings remain valued at their last valid price in NAV and still count toward sector/asset-class weights, but cannot be traded until active again.
- **Delisted (`DELISTED`)**: Any `BUY` or `SELL` order on a `DELISTED` instrument is unconditionally rejected (`REJECT: INSTRUMENT_DELISTED`). Existing holdings remain frozen on the portfolio until an explicit corporate-action/cash settlement event (if any); they cannot be sold through normal market orders. If a delisted holding causes a passive breach, cure orders must adjust other active positions (e.g., cash or active assets) or await resumption/settlement, and no active violation is ever permitted.

### (c) Cure Orders and the Daily Turnover Cap
- **Decision**: **Cure orders are NOT exempt** from the daily turnover cap (`max_daily_turnover_bps`), **except** that `RiskAgent` prioritizes highest-impact cures within the daily turnover budget and spreads large liquidations across consecutive days if a single-day cure would exceed the turnover or ADV cap.
- **Rationale / Trade-off**: Keeping the turnover cap non-bypassable ensures no agent can ever label an oversized churn order as a "cure" to bypass turnover/liquidity risk controls. Measured time-to-cure is `0` days across all 25 standard scenario-seed sweeps and the 5-seed `shock` sweeps (resolved same-day during the cure pass), and up to `10` days in targeted tests constrained by severe ADV caps or multi-day halts (`tests/test_edge_cases.py`), with zero hard-limit violations in all sweeps.

### (d) Does `CASH_LIKE` Count Toward the Cash Buffer?
- **Decision**: **No.** Only settled ledger `cash_minor` counts toward `min_cash_buffer` (`cash_minor * 10000 >= nav_minor * min_cash_bps`). `CASH_LIKE` instruments (e.g., T-bill / money-market ETFs) belong to the `CASH_LIKE` asset class and are subject to `asset_class_bands`, lot sizes, and ADV limits, because they require market execution (and are subject to halt/settlement/slippage) rather than being immediately spendable settled cash.
- **Trade-off**: Slightly more conservative liquidity profile during crashes, but eliminates any ambiguity between settled cash (`cash_minor`) and tradeable instruments.

### (e) Effective Limit Resolution (`global` vs `client`)
- **Decision**: Effective limits are always the **tightest (most conservative)** bound between the global ruleset and the client profile:
  - Upper caps (`max_position_weight_bps`, `max_sector_weight_bps`, `max_daily_turnover_bps`, `max_adv_bps`, `max_risk_rating`): `effective = min(global_limit, client_limit)`.
  - Lower floors (`min_cash_bps`): `effective = max(global_min, client_min)`.
  - Asset-class bands `[min_bps, max_bps]`: `effective_min = max(global_min, client_min)`, `effective_max = min(global_max, client_max)` (if `effective_min > effective_max`, fail-closed).
  - Exclusions: union of global exclusions and client `excluded_sectors` / `excluded_symbols`.

### (f) Definition of Daily & Cumulative Turnover
- **Daily Turnover (`day_turnover_minor`)**: One-way gross executed notional (`exec_price_minor * quantity`) summed across all `BUY` and `SELL` fills on trading day `t`.
- **Gate Check (`DailyTurnoverRule`)**: Enforced against **post-trade** NAV (`day_turnover_minor * 10_000 <= post_nav_minor * eff_turnover_bps`) so gate evaluation and post-fill `inspect_portfolio()` use the identical denominator.
- **Benchmark Turnover (`turnover_pct`)**: Cumulative 504-day sum of one-way gross executed notional divided by `initial_capital_minor * 100`.

### (g) Definition of Time-to-Cure
- `breach_start_day` (`d_start`) is the trading day a rule first enters `bod_report.hard_breaches` (start-of-day post-mark-to-market sweep, prior to that day's cure pass).
- Resolution is evaluated at **EOD after the cure pass** on day `d_end`.
- `time_to_cure_days = d_end - d_start`: `0` indicates same-day cure on `d_start`; `k >= 1` indicates the breach persisted across `k` EOD checkpoints before resolving on `d_start + k`.

### (h) Cash Withdrawals (`CASH_FLOW` < 0) Breaching `min_cash_buffer`
- **Current behavior**: `run_simulation()` and the `pms` CLI do not emit `CASH_FLOW` events during normal runs. When exogenous `CASH_FLOW` events appear in a ledger (e.g., custody deposits/withdrawals), `replay_ledger()` and `audit_account()` apply `cash_minor += amount_minor` unconditionally because external cash movements are custody facts rather than proposed market orders gated by `evaluate_order()`.
- If a withdrawal reduces settled `cash_minor` below `min_cash_bps` of NAV while keeping `cash_minor >= 0`, the account enters `PASSIVE_DRIFT` on `min_cash_buffer` at the next mark-to-market compliance check; per-rule monotonicity (`cure mode`) allows only cure orders (`RiskAgent` selling holdings to restore settled cash without breaching/worsening other limits) until `min_cash_buffer` is satisfied (`DRIFT_CURED`). Any withdrawal leaving `cash_minor < 0` fails conservation in `audit_account()`.

---

## 2. Arithmetic, Quantization, and Execution Model

### Exact Arithmetic & Zero-Float Boundary
- All money amounts are integer minor units (`int`, e.g., paise/cents where `100` minor units = `1.00`).
- All quantities are integer shares (`int`).
- All compliance thresholds in YAML and domain models are integer basis points (`bps`, `10_000 = 100%`) or `Decimal`/`Fraction` / integer strings — **never YAML floats**.
- All ratio comparisons in compliance use exact **integer cross-multiplication** (e.g., `pos_value_minor * 10000 > nav_minor * cap_bps`), avoiding division rounding ambiguity and floating-point drift.
- Simulator prices (floats) are quantized once at the `MarketDataSource` boundary via `Decimal(str(price)).quantize(...)` using `ROUND_HALF_EVEN` (banker's rounding) to integer minor units.

### Gate vs. Execution Model Parity
- Execution happens **same-day at close** using one shared deterministic `compute_fill()` function in integer arithmetic (slippage in bps + fee in bps + optional min fee).
- The compliance gate uses `compute_fill()` directly to construct the hypothetical post-trade `Portfolio`. Because gate evaluation and actual fill execution share the identical pure function and close price, an accepted order **never** produces a post-fill breach.

---

## 3. Immutable Portfolio & Deterministic State

- `Portfolio` is a `@dataclass(frozen=True)` storing `positions` as a sorted `tuple[tuple[str, Position], ...]` rather than a mutable `dict` or unpicklable `MappingProxyType`. This guarantees true immutability, hashability, and `ProcessPoolExecutor` picklability.
- `Position` stores `total_cost_minor: int` (exact integer cost basis) rather than `avg_cost`, avoiding repeated division rounding drift across partial buys and sells. Partial sells reduce `total_cost_minor` proportionally using exact integer floor/round division (`sold_cost = (total_cost_minor * sell_qty) // old_qty`), and full exits drop the position cleanly.
- Market snapshots for the full horizon are generated once in the parent process and passed read-only to workers; `OMP_NUM_THREADS=1` is enforced, and global state hash is the SHA-256 of per-account state hashes sorted by `client_id`, guaranteeing identical hashes for `1` vs `N` workers.

---

## 4. cProfile Top 5 Hotspots (1-Worker Baseline)

Profiled via `cProfile` on `run_simulation(seed=42, scenario="regime_switch", num_clients=50, days=504, workers=1)` using `run_simulation`'s cumulative time (`7.998s`) as the denominator (the `cProfile` summary header's reported time is smaller than `run_simulation`'s cumulative time and is omitted here). Because cumulative times include nested callees (for example, `append` calls `canonical_json` and `assert_no_floats`), shares overlap and must not be summed.

Excluding the outer driver wrappers (`run_simulation`, `_worker_run_chunk`, `_simulate_single_account`), the top 5 functions by cumulative time are:

| Rank | Function | Calls | `tottime` (s) | `cumtime` (s) | Share of `run_simulation` cumtime |
|---:|---|---:|---:|---:|---:|
| 1 | `src/pms/compliance/gate.py:89(inspect_portfolio)` | 55,690 | 0.317 | 3.254 | about 41% |
| 2 | `src/pms/ledger/store.py:67(append)` | 29,180 | 0.053 | 1.596 | about 20% |
| 3 | `src/pms/domain/money.py:79(assert_no_floats)` | 1,711,290 / 149,902 | 0.852 | 1.569 | about 20% |
| 4 | `src/pms/ledger/events.py:32(canonical_json)` | 87,592 | 0.033 | 1.458 | about 18% |
| 5 | `src/pms/agents/strategy.py:235(propose)` | 21,038 | 0.062 | 1.315 | about 16% |

- **Key finding**: The bottleneck is the per-account-day `inspect_portfolio` sweep (about 41% of profiled time) plus the recursive `assert_no_floats` guard (about 20%), not the order gate (`evaluate_order`).
