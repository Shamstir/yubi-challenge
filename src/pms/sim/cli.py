"""Command-line interface for running the Autonomous Portfolio Management System."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pms.market.sources import Scenario
from pms.sim.orchestrator import run_simulation


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="pms",
        description="Autonomous Portfolio Management System simulator and invariant auditor",
    )
    parser.add_argument("--seed", type=int, default=42, help="Master deterministic RNG seed")
    parser.add_argument(
        "--scenario",
        type=str,
        default=Scenario.REGIME_SWITCH.value,
        choices=[s.value for s in Scenario],
        help="Market return/volatility scenario",
    )
    parser.add_argument("--clients", type=int, default=50, help="Number of client accounts")
    parser.add_argument("--days", type=int, default=504, help="Simulated trading days")
    parser.add_argument("--workers", type=int, default=4, help="Worker process count")
    parser.add_argument("--clients-file", type=str, default=None, help="Optional YAML/JSON clients file")
    parser.add_argument("--market-csv", type=str, default=None, help="Optional CSV market data path")
    parser.add_argument("--rules-file", type=str, default="config/rules.yaml", help="Compliance rules YAML")
    parser.add_argument("--universe-file", type=str, default="config/universe.yaml", help="Universe YAML")
    parser.add_argument("--profiles-file", type=str, default="config/profiles.yaml", help="Profiles YAML")
    parser.add_argument("--output-json", type=str, default=None, help="Optional JSON summary path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    res = run_simulation(
        seed=args.seed,
        scenario=args.scenario,
        num_clients=args.clients,
        days=args.days,
        workers=args.workers,
        rules_path=args.rules_file,
        universe_path=args.universe_file,
        profiles_path=args.profiles_file,
        clients_file=args.clients_file,
        market_csv=args.market_csv,
    )

    assert all(
        r.audit.compliance_replay_checked for r in res.account_results
    ), "All accounts must have compliance_replay_checked=True"

    summary = {
        "seed": res.seed,
        "scenario": res.scenario,
        "clients": res.num_clients,
        "days": res.days,
        "workers": res.workers,
        "wall_time_sec": round(res.wall_time_sec, 4),
        "global_state_hash": res.global_state_hash,
        "global_ledger_digest": res.global_ledger_digest,
        "active_violations": res.total_active_violations,
        "passive_drift_events": res.total_passive_drift_events,
        "drift_cured_events": res.total_drift_cured_events,
        "mean_time_to_cure_days": round(res.mean_time_to_cure_days, 2),
        "max_time_to_cure_days": res.max_time_to_cure_days,
        "orders_proposed": res.total_orders_proposed,
        "orders_accepted": res.total_orders_accepted,
        "orders_rejected": res.total_orders_rejected,
        "all_compliance_replay_checked": res.all_compliance_replay_checked,
        "all_audits_passed": res.all_audits_passed,
    }
    print(json.dumps(summary, indent=2))

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if not res.all_audits_passed or res.total_active_violations != 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
