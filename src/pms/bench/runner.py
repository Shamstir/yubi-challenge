"""Benchmark runner for gate latency, worker scaling, and strategy vs baselines."""

from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from pms.agents.strategy import build_initial_portfolio
from pms.compliance.gate import evaluate_order
from pms.compliance.rules import RuleSet
from pms.domain.models import Order, Side
from pms.market.sources import (
    Scenario,
    SimulatorMarketDataSource,
    load_clients,
    load_universe_yaml,
)
from pms.sim.orchestrator import run_simulation


def _compute_series_metrics(
    nav_series: list[int] | tuple[int, ...],
    turnover_minor: int,
    fees_minor: int,
    initial_capital_minor: int,
) -> dict[str, float]:
    arr = np.array(nav_series, dtype=np.float64)
    rets = np.diff(arr) / arr[:-1]
    years = len(rets) / 252.0
    total_ret = float(arr[-1] / arr[0] - 1.0)
    ann_ret = float((1.0 + total_ret) ** (1.0 / years) - 1.0) if years > 0 else 0.0
    ann_vol = float(np.std(rets, ddof=1) * math.sqrt(252.0)) if len(rets) > 1 else 0.0
    sharpe = float((np.mean(rets) * 252.0) / ann_vol) if ann_vol > 1e-12 else 0.0
    peaks = np.maximum.accumulate(arr)
    dd = (peaks - arr) / peaks
    max_dd = float(np.max(dd))
    return {
        "total_return_pct": round(total_ret * 100.0, 2),
        "ann_return_pct": round(ann_ret * 100.0, 2),
        "ann_vol_pct": round(ann_vol * 100.0, 2),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "turnover_pct": round((turnover_minor / initial_capital_minor) * 100.0, 2),
        "fees_pct": round((fees_minor / initial_capital_minor) * 100.0, 3),
    }


def _equal_weight_baseline(
    snapshots,
    instruments,
    ruleset: RuleSet,
    symbols: list[str] | None = None,
    initial_capital_minor: int = 100_000_000,
    rebalance_interval: int = 10,
) -> dict[str, float]:
    """1/N equal-weight baseline across `symbols` (or all 25 instruments) with slippage+fees."""
    syms = sorted(symbols if symbols is not None else instruments.keys())
    n = len(syms)
    cash = float(initial_capital_minor)
    qty = {s: 0 for s in syms}
    navs: list[int] = []
    turnover = 0.0
    fees = 0.0
    slip = ruleset.execution.slippage_bps / 10_000.0
    fee_rate = ruleset.execution.fee_bps / 10_000.0
    min_fee = float(ruleset.execution.min_fee_minor)

    for day, snap in enumerate(snapshots):
        nav = cash + sum(qty[s] * snap.prices_minor[s] for s in syms)
        if day == 0 or (day % rebalance_interval == 0):
            target_val = nav / n
            # Sells first
            for s in syms:
                p = float(snap.prices_minor[s])
                cur_val = qty[s] * p
                if cur_val > target_val * 1.05:
                    lot = instruments[s].lot_size
                    sell_q = (int((cur_val - target_val) / p) // lot) * lot
                    sell_q = min(sell_q, qty[s])
                    if sell_q > 0:
                        exec_p = p * (1.0 - slip)
                        notional = sell_q * exec_p
                        fee = max(min_fee, notional * fee_rate)
                        qty[s] -= sell_q
                        cash += notional - fee
                        turnover += notional
                        fees += fee
            # Buys
            for s in syms:
                p = float(snap.prices_minor[s])
                cur_val = qty[s] * p
                if cur_val < target_val * 0.95:
                    lot = instruments[s].lot_size
                    buy_q = (int((target_val - cur_val) / (p * (1.0 + slip + fee_rate))) // lot) * lot
                    if buy_q > 0:
                        exec_p = p * (1.0 + slip)
                        notional = buy_q * exec_p
                        fee = max(min_fee, notional * fee_rate)
                        if cash >= notional + fee:
                            qty[s] += buy_q
                            cash -= notional + fee
                            turnover += notional
                            fees += fee
        nav_eod = int(round(cash + sum(qty[s] * snap.prices_minor[s] for s in syms)))
        navs.append(nav_eod)

    return _compute_series_metrics(
        navs, int(round(turnover)), int(round(fees)), initial_capital_minor
    )


def _buy_and_hold_for_mandate(
    mandate,
    snapshots,
    instruments,
    ruleset: RuleSet,
) -> dict[str, float]:
    """Hold Day-0 initial compliant portfolio untouched across the entire horizon."""
    init_port, _ = build_initial_portfolio(
        mandate.profile.client_id,
        mandate.initial_capital_minor,
        snapshots[0],
        mandate.profile,
        ruleset,
        instruments,
    )
    navs = [init_port.nav_minor(snap.prices_minor) for snap in snapshots]
    return _compute_series_metrics(navs, 0, 0, mandate.initial_capital_minor)


def _microbench_gate(
    ruleset: RuleSet,
    instruments,
    snapshots,
    mandates,
    iterations: int = 5000,
) -> dict[str, float]:
    """Measure isolated single-call gate latency over `iterations` evaluations."""
    m = mandates[1]  # MODERATE
    port, _ = build_initial_portfolio(
        m.profile.client_id, m.initial_capital_minor, snapshots[0], m.profile, ruleset, instruments
    )
    snap = snapshots[0]
    orders = [
        Order(f"mb_{i}", m.profile.client_id, "EQ_CONS_2", Side.SELL, 5)
        for i in range(iterations)
    ]
    lat_ns: list[int] = []
    t0_all = time.perf_counter()
    for ord_ in orders:
        t0 = time.perf_counter_ns()
        evaluate_order(port, ord_, snap, m.profile, ruleset, instruments)
        lat_ns.append(time.perf_counter_ns() - t0)
    total_sec = time.perf_counter() - t0_all
    arr = np.array(lat_ns, dtype=np.float64) / 1_000.0  # microseconds
    return {
        "iterations": iterations,
        "p50_us": round(float(np.percentile(arr, 50)), 2),
        "p95_us": round(float(np.percentile(arr, 95)), 2),
        "p99_us": round(float(np.percentile(arr, 99)), 2),
        "orders_per_sec": round(iterations / total_sec, 1),
    }


def run_benchmarks(
    seed: int = 42,
    scenario: str = Scenario.REGIME_SWITCH.value,
    num_clients: int = 50,
    days: int = 504,
    out_dir: Path = Path("benchmarks"),
) -> dict[str, Any]:
    """Run full benchmark suite and write benchmarks/results.json and results.md."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rules_path = Path("config/rules.yaml")
    universe_path = Path("config/universe.yaml")
    profiles_path = Path("config/profiles.yaml")

    instruments = load_universe_yaml(universe_path)
    ruleset = RuleSet.from_yaml(rules_path)
    mandates = load_clients(profiles_path, num_clients=num_clients, seed=seed)
    snapshots = SimulatorMarketDataSource(instruments, seed=seed, scenario=scenario).generate_snapshots(days)

    # 1. Worker scaling (1, 2, 4 workers) + parallel hash parity check
    worker_runs: list[dict[str, Any]] = []
    primary_res = None
    baseline_wall = None
    expected_hash = None
    for w in (1, 2, 4):
        res = run_simulation(
            seed=seed,
            scenario=scenario,
            num_clients=num_clients,
            days=days,
            workers=w,
            rules_path=rules_path,
            universe_path=universe_path,
            profiles_path=profiles_path,
        )
        if w == 1:
            baseline_wall = res.wall_time_sec
            expected_hash = res.global_state_hash
        assert res.global_state_hash == expected_hash, f"Parallel parity broken for w={w}"
        assert res.all_audits_passed and res.total_active_violations == 0
        speedup = (baseline_wall / res.wall_time_sec) if baseline_wall else 1.0
        worker_runs.append(
            {
                "workers": w,
                "wall_time_sec": round(res.wall_time_sec, 4),
                "speedup": round(speedup, 2),
                "global_state_hash": res.global_state_hash,
            }
        )
        if w == 4:
            primary_res = res

    assert primary_res is not None

    # 2. Gate latency (in-sim + isolated microbenchmark)
    sim_lat_us = (
        np.array([ns for r in primary_res.account_results for ns in r.gate_latencies_ns], dtype=np.float64)
        / 1_000.0
    )
    sim_gate_stats = {
        "samples": int(len(sim_lat_us)),
        "p50_us": round(float(np.percentile(sim_lat_us, 50)), 2) if len(sim_lat_us) else 0.0,
        "p95_us": round(float(np.percentile(sim_lat_us, 95)), 2) if len(sim_lat_us) else 0.0,
        "p99_us": round(float(np.percentile(sim_lat_us, 99)), 2) if len(sim_lat_us) else 0.0,
        "orders_per_sec": round(1_000_000.0 / float(np.mean(sim_lat_us)), 1) if len(sim_lat_us) else 0.0,
    }
    micro_gate_stats = _microbench_gate(ruleset, instruments, snapshots, mandates, iterations=5000)

    # 3. Per-risk-profile performance vs Buy-and-Hold & Equal-Weight
    mandate_by_id = {m.profile.client_id: m for m in mandates}
    by_profile: dict[str, list[dict[str, float]]] = {}
    bh_by_profile: dict[str, list[dict[str, float]]] = {}
    ew_by_profile: dict[str, list[dict[str, float]]] = {}
    ew_cache: dict[tuple[int, frozenset[str], int], dict[str, float]] = {}

    for acct in primary_res.account_results:
        m = mandate_by_id[acct.client_id]
        strat_m = _compute_series_metrics(
            acct.daily_nav_minor,
            acct.total_turnover_minor,
            acct.total_fees_minor,
            acct.initial_capital_minor,
        )
        bh_m = _buy_and_hold_for_mandate(m, snapshots, instruments, ruleset)
        cache_key = (m.profile.max_risk_rating, m.profile.excluded_sectors, m.initial_capital_minor)
        if cache_key not in ew_cache:
            elig_syms = [
                sym
                for sym, instr in instruments.items()
                if instr.risk_rating <= m.profile.max_risk_rating
                and instr.sector not in m.profile.excluded_sectors
                and sym not in m.profile.excluded_symbols
            ]
            ew_cache[cache_key] = _equal_weight_baseline(
                snapshots,
                instruments,
                ruleset,
                symbols=elig_syms,
                initial_capital_minor=m.initial_capital_minor,
            )
        ew_m = ew_cache[cache_key]
        by_profile.setdefault(acct.risk_profile, []).append(strat_m)
        bh_by_profile.setdefault(acct.risk_profile, []).append(bh_m)
        ew_by_profile.setdefault(acct.risk_profile, []).append(ew_m)

    def _avg_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
        keys = rows[0].keys()
        return {k: round(float(np.mean([r[k] for r in rows])), 3) for k in keys}

    profile_comparison: dict[str, Any] = {}
    for prof_name in sorted(by_profile):
        profile_comparison[prof_name] = {
            "count": len(by_profile[prof_name]),
            "pms_strategy": _avg_metrics(by_profile[prof_name]),
            "buy_and_hold": _avg_metrics(bh_by_profile[prof_name]),
            "equal_weight": _avg_metrics(ew_by_profile[prof_name]),
        }

    eq_weight = _equal_weight_baseline(snapshots, instruments, ruleset)

    results = {
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "1"),
            "seed": seed,
            "scenario": scenario,
            "clients": num_clients,
            "days": days,
        },
        "integrity": {
            "active_violations": primary_res.total_active_violations,
            "passive_drift_events": primary_res.total_passive_drift_events,
            "drift_cured_events": primary_res.total_drift_cured_events,
            "all_audits_passed": primary_res.all_audits_passed,
            "global_state_hash": primary_res.global_state_hash,
            "global_ledger_digest": primary_res.global_ledger_digest,
        },
        "gate_latency_in_sim": sim_gate_stats,
        "gate_latency_microbench": micro_gate_stats,
        "worker_scaling": worker_runs,
        "profile_performance": profile_comparison,
        "equal_weight_baseline": eq_weight,
    }

    (out_dir / "results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )

    md_lines = [
        "# PMS Benchmark Results",
        "",
        "## Environment & Run Parameters",
        f"- **Python**: `{results['environment']['python_version']}`",
        f"- **Platform**: `{results['environment']['platform']}` (`{results['environment']['machine']}`, `{results['environment']['cpu_count']}` CPUs)",
        f"- **OMP_NUM_THREADS**: `{results['environment']['omp_num_threads']}`",
        f"- **Simulation**: `seed={seed}`, `scenario={scenario}`, `clients={num_clients}`, `days={days}`",
        f"- **Global State Hash**: `{primary_res.global_state_hash}`",
        f"- **Active Violations**: `{primary_res.total_active_violations}` | **All Replay Audits Passed**: `{primary_res.all_audits_passed}`",
        "",
        "## Compliance Gate Latency & Throughput",
        "| Benchmark | Samples | p50 (us) | p95 (us) | p99 (us) | Throughput (orders/sec) |",
        "|---|---:|---:|---:|---:|---:|",
        f"| In-Simulation Gate | {sim_gate_stats['samples']} | {sim_gate_stats['p50_us']} | {sim_gate_stats['p95_us']} | {sim_gate_stats['p99_us']} | {sim_gate_stats['orders_per_sec']} |",
        f"| Isolated Microbench | {micro_gate_stats['iterations']} | {micro_gate_stats['p50_us']} | {micro_gate_stats['p95_us']} | {micro_gate_stats['p99_us']} | {micro_gate_stats['orders_per_sec']} |",
        "",
        "## Full-Run Wall Time & Parallel Scaling (50 Clients x 504 Days)",
        "| Workers | Wall Time (s) | Speedup vs 1 Worker | Global State Hash Match |",
        "|---:|---:|---:|:---:|",
    ]
    for wr in worker_runs:
        md_lines.append(
            f"| {wr['workers']} | {wr['wall_time_sec']} | {wr['speedup']}x | `{wr['global_state_hash'][:12]}...` |"
        )

    md_lines.extend(
        [
            "",
            "## Per-Risk-Profile Performance vs. Baselines (`rf = 0.0`)",
            "| Profile / Baseline | Count | Total Ret (%) | Ann Ret (%) | Ann Vol (%) | Max DD (%) | Sharpe | Turnover (%) | Fees (%) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for prof_name, data in profile_comparison.items():
        p = data["pms_strategy"]
        b = data["buy_and_hold"]
        e = data["equal_weight"]
        c = data["count"]
        md_lines.append(
            f"| **{prof_name} (PMS)** | {c} | {p['total_return_pct']} | {p['ann_return_pct']} | {p['ann_vol_pct']} | {p['max_drawdown_pct']} | {p['sharpe']} | {p['turnover_pct']} | {p['fees_pct']} |"
        )
        md_lines.append(
            f"| {prof_name} (Buy & Hold) | {c} | {b['total_return_pct']} | {b['ann_return_pct']} | {b['ann_vol_pct']} | {b['max_drawdown_pct']} | {b['sharpe']} | {b['turnover_pct']} | {b['fees_pct']} |"
        )
        md_lines.append(
            f"| {prof_name} (Equal-Weight Eligible 1/N) | {c} | {e['total_return_pct']} | {e['ann_return_pct']} | {e['ann_vol_pct']} | {e['max_drawdown_pct']} | {e['sharpe']} | {e['turnover_pct']} | {e['fees_pct']} |"
        )
    ew = eq_weight
    md_lines.append(
        f"| **Global Equal-Weight (1/N, 25 instr)** | 1 | {ew['total_return_pct']} | {ew['ann_return_pct']} | {ew['ann_vol_pct']} | {ew['max_drawdown_pct']} | {ew['sharpe']} | {ew['turnover_pct']} | {ew['fees_pct']} |"
    )

    (out_dir / "results.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return results


def _measure_scale_subprocess(
    workers: int,
    seed: int = 42,
    scenario: str = Scenario.REGIME_SWITCH.value,
    num_clients: int = 500,
    days: int = 504,
) -> dict[str, Any]:
    snippet = f"""
import json, resource, sys
from pms.sim.orchestrator import run_simulation

res = run_simulation(
    seed={seed},
    scenario={scenario!r},
    num_clients={num_clients},
    days={days},
    workers={workers},
    rules_path="config/rules.yaml",
    universe_path="config/universe.yaml",
    profiles_path="config/profiles.yaml",
)
assert res.all_audits_passed and res.total_active_violations == 0
assert res.all_compliance_replay_checked
div = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
parent_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / div
child_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / div
print(json.dumps({{
    "workers": {workers},
    "wall_time_sec": round(res.wall_time_sec, 4),
    "global_state_hash": res.global_state_hash,
    "global_ledger_digest": res.global_ledger_digest,
    "parent_peak_rss_mb": round(parent_rss, 2),
    "worker_peak_rss_mb": round(child_rss if {workers} > 1 else 0.0, 2),
    "total_events": sum(r.audit.event_count for r in res.account_results),
    "orders_proposed": res.total_orders_proposed,
    "orders_accepted": res.total_orders_accepted,
    "active_violations": res.total_active_violations,
    "all_audits_passed": res.all_audits_passed,
}}))
"""
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", snippet],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def run_scale_benchmark(
    seed: int = 42,
    scenario: str = Scenario.REGIME_SWITCH.value,
    num_clients: int = 500,
    days: int = 504,
    out_dir: Path = Path("benchmarks"),
) -> dict[str, Any]:
    """Run 500-client scale benchmark with workers=1 and 4, RSS, and serialized ledger size."""
    out_dir.mkdir(parents=True, exist_ok=True)
    run_w1 = _measure_scale_subprocess(1, seed=seed, scenario=scenario, num_clients=num_clients, days=days)
    run_w4 = _measure_scale_subprocess(4, seed=seed, scenario=scenario, num_clients=num_clients, days=days)
    assert run_w1["global_state_hash"] == run_w4["global_state_hash"]
    assert run_w1["global_ledger_digest"] == run_w4["global_ledger_digest"]

    # Measure serialized canonical ledger JSON byte size across all 500 accounts
    res_ev = run_simulation(
        seed=seed,
        scenario=scenario,
        num_clients=num_clients,
        days=days,
        workers=4,
        rules_path="config/rules.yaml",
        universe_path="config/universe.yaml",
        profiles_path="config/profiles.yaml",
        keep_events=True,
    )
    ledger_bytes = sum(
        len(json.dumps([ev.to_dict() for ev in r.events], sort_keys=True, separators=(",", ":")).encode("utf-8"))
        for r in res_ev.account_results
    )
    ledger_mb = round(ledger_bytes / (1024.0 * 1024.0), 3)
    speedup = round(run_w1["wall_time_sec"] / run_w4["wall_time_sec"], 2)

    scale_data: dict[str, Any] = {
        "seed": seed,
        "scenario": scenario,
        "clients": num_clients,
        "days": days,
        "global_state_hash": run_w4["global_state_hash"],
        "global_ledger_digest": run_w4["global_ledger_digest"],
        "total_events": run_w4["total_events"],
        "ledger_json_bytes": ledger_bytes,
        "ledger_json_mb": ledger_mb,
        "speedup_4w_vs_1w": speedup,
        "runs": [run_w1, run_w4],
    }

    (out_dir / "scale_500.json").write_text(
        json.dumps(scale_data, indent=2) + "\n", encoding="utf-8"
    )
    md = [
        "# 500-Client Scale Benchmark (504 Days, regime_switch, seed=42)",
        "",
        f"- **Global State Hash**: `{scale_data['global_state_hash']}`",
        f"- **Global Ledger Digest**: `{scale_data['global_ledger_digest']}`",
        f"- **Total Ledger Events**: `{scale_data['total_events']}`",
        f"- **Serialized Ledger Size**: `{ledger_bytes}` bytes (`{ledger_mb}` MiB)",
        f"- **Speedup (4 workers vs 1)**: `{speedup}x`",
        "",
        "| Workers | Wall Time (s) | Parent Peak RSS (MiB) | Worker Peak RSS (MiB) | Active Violations | Audits Passed |",
        "|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in (run_w1, run_w4):
        md.append(
            f"| {r['workers']} | {r['wall_time_sec']} | {r['parent_peak_rss_mb']} | {r['worker_peak_rss_mb']} | {r['active_violations']} | {r['all_audits_passed']} |"
        )
    (out_dir / "scale_500.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return scale_data


if __name__ == "__main__":
    summary = run_benchmarks()
    print(json.dumps(summary["worker_scaling"], indent=2))
    print(json.dumps(summary["gate_latency_microbench"], indent=2))
