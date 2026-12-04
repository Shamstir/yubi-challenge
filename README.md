# Autonomous Portfolio Management System (PMS)

Multi-agent portfolio management system managing 50 client accounts over a 2-year (504-trading-day) horizon with **zero active compliance breaches** and **zero unsuitable trades**.

> **Core Principle**: Agents **propose**, deterministic code **disposes**. No order reaches the simulated broker except through a single pure, fail-closed compliance gate.

---

## Quick Start

```bash
# Run full 50-account, 504-day simulation + final replay & compliance audit (< 2s)
make run

# Run unit, Hypothesis RuleBasedStateMachine, adversarial, determinism & edge-case tests
make test

# Run latency, scaling, and quantitative baseline benchmarks -> benchmarks/results.{md,json}
make bench

# Build & run pinned Python 3.12 Docker image
make docker-run
```

Custom CLI options:
```bash
uv run --frozen pms --seed 42 --scenario crash --clients 50 --days 504 --workers 4
uv run --frozen pms --clients-file path/to/clients.json --market-csv path/to/market.csv
```

Supported scenarios: `calm`, `trending`, `high_vol`, `crash`, `regime_switch`.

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
