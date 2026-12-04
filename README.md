# Autonomous Portfolio Management System (PMS)

Multi-agent portfolio management system managing 50 client accounts over a 2-year (504-trading-day) horizon with **zero active compliance breaches** and **zero unsuitable trades**.

> **Core Principle**: Agents **propose**, deterministic code **disposes**. No order reaches the simulated broker except through a single pure, fail-closed compliance gate.

---

## Quick Start

```bash
# Run full 50-account, 504-day simulation + final replay & compliance audit (< 2s)
make run

# Run shock scenario demo (overnight -35% equity gap, 10-day halt, 1 delisted instrument)
make demo

# Run pytest suite (83 tests: unit, ledger tamper, Hypothesis state machine, adversarial, e2e)
make test

# Run latency, scaling, and quantitative baseline benchmarks -> benchmarks/results.{md,json}
make bench

# Run 500-client memory/RSS/ledger scale benchmark -> benchmarks/scale_500.{md,json}
make bench-scale

# Run per-file mutation suite on a target file (default: src/pms/compliance/gate.py)
make mutation FILE=src/pms/ledger/store.py

# Build & run pinned Python 3.12 Docker image
docker build -t pms-yubi:latest .
docker run --rm pms-yubi:latest --seed 42 --scenario regime_switch --clients 50 --days 504 --workers 4
make docker-run
```

## Scenarios & Adversarial Testing

Supported scenarios: `calm`, `trending`, `high_vol`, `crash`, `regime_switch`, `shock`.

```bash
# Run shock scenario directly via CLI
OMP_NUM_THREADS=1 uv run --frozen pms --seed 42 --scenario shock --clients 50 --days 504 --workers 4

# Run AdversarialAgent programmatically against the gate & audit
OMP_NUM_THREADS=1 uv run --frozen python -c '
from pms.sim.orchestrator import run_simulation
res = run_simulation(seed=42, scenario="shock", num_clients=50, days=504, workers=4, adversarial_mode=True)
print(res.total_orders_proposed, res.total_adv_orders_accepted, res.total_active_violations, res.all_audits_passed)
'
```

## Custom Input Formats & Ledger Persistence

### `--market-csv` Format (`CsvMarketDataSource`)
CSV with header `day,date,symbol,close_price,adv_shares,status`:
- `day`: 0-based trading day integer (`0..days-1`)
- `date`: ISO date string (`YYYY-MM-DD`)
- `symbol`: instrument symbol matching `config/universe.yaml`
- `close_price`: positive decimal currency string/number (e.g. `240.50`), quantized to integer minor units via `ROUND_HALF_EVEN`
- `adv_shares`: positive integer average daily volume
- `status`: `ACTIVE`, `HALTED`, or `DELISTED`

### `--clients-file` Format (`load_clients`)
YAML or JSON containing a top-level list or `{"clients": [...]}`. Each entry defines:
- `client_id` (non-empty string), `risk_profile` (`CONSERVATIVE` | `MODERATE` | `BALANCED_GROWTH` | `AGGRESSIVE`), `initial_capital_minor` (positive integer)
- Optional: `excluded_sectors` (list of strings), `excluded_symbols` (list of strings), `overrides` (mapping of profile limits, e.g. `min_cash_bps`, `max_position_bps`, `asset_bands`)

### Where Ledgers Live
Per-account SHA-256 hash-chained `Ledger` instances live in memory during simulation, are audited at run end by `audit_account()`, and are discarded when `_simulate_single_account()` returns (`keep_events=False` by default; programmatic callers can pass `keep_events=True` to retain `AccountRunResult.events`). The CLI prints a JSON summary to `stdout` and, if `--output-json <path>` is passed, writes that aggregate summary JSON only (not raw per-account event logs).

Custom CLI options:
```bash
uv run --frozen pms --seed 42 --scenario crash --clients 50 --days 504 --workers 4 --output-json benchmarks/summary.json
uv run --frozen pms --clients-file path/to/clients.json --market-csv path/to/market.csv
```

---

## Repository Structure

```text
├── config/
│   ├── rules.yaml          # Declarative registered compliance rules (integer bps, zero floats)
│   ├── universe.yaml       # 25 instruments across EQUITY, BOND, GOLD, CASH_LIKE
│   └── profiles.yaml       # Client risk profile templates
├── docs/
│   ├── DECISIONS.md        # Architecture & compliance policy decisions
│   └── dev_log.md          # Chronological bug & root-cause audit log
├── src/pms/
│   ├── domain/             # Exact integer Money, quantization, immutable Portfolio & compute_fill()
│   ├── market/             # MarketDataSource interface: seeded Simulator & CSV loader
│   ├── compliance/         # Registered rule classes & pure fail-closed Compliance Gate
│   ├── ledger/             # Append-only SHA-256 hash-chained ledger, replay & conservation audit
│   ├── agents/             # RiskAgent, StrategyAgent, AdversarialAgent, disabled AdvisorInterface
│   ├── sim/                # Daily orchestrator, close execution engine, process sharding, CLI
│   └── bench/              # Gate latency, worker scaling & baseline benchmark runner
├── tests/
│   ├── oracle.py           # Independent naive Fraction-based invariant oracle
│   ├── test_money_and_models.py
│   ├── test_compliance_rules.py
│   ├── test_ledger.py
│   ├── test_property_state_machine.py
│   ├── test_adversarial_and_e2e.py
│   └── test_edge_cases.py
├── benchmarks/             # Generated results.md and results.json
├── Dockerfile              # Pinned python:3.12.13-slim@sha256 + pinned uv 0.11.7
├── Makefile
├── pyproject.toml
├── uv.lock
└── SUBMISSION.md
```

---

## Key Guarantees

- **Zero Floats in Accounting/Compliance/Ledger**: Money is stored in integer minor units (`int`), quantities as `int`, and rules in integer basis points (`bps`) compared via exact integer cross-multiplication. Market simulator floats are quantized once via `ROUND_HALF_EVEN` at `MarketDataSource`.
- **Gate-to-Fill Parity**: `compute_fill()` computes deterministic same-day close slippage and fees and is shared identically by the compliance gate and the execution engine.
- **Passive Drift & Per-Rule Monotonicity**: Soft triggers (`90%` of cap) fire proactive `RiskAgent` rebalancing. Any hard passive breach logs `PASSIVE_DRIFT`, enters per-rule monotonicity cure mode (no breached rule worsens, at least one strictly improves, no new breaches), and logs `DRIFT_CURED` with time-to-cure at EOD.
- **Deterministic & Parallel-Identical**: Market snapshots are generated once in the parent process; accounts are sharded across `1..N` workers with `OMP_NUM_THREADS=1`, producing byte-identical per-account ledgers and global state hashes.
