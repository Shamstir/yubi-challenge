"""End-to-end adversarial, determinism, parallel parity, CSV, and CLI tests."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from pms.agents.base import AdvisorInterface
from pms.domain.models import Order, Portfolio, Position, Side, apply_fill
from pms.domain.money import assert_no_floats
from pms.ledger.events import EventType
from pms.market.sources import SimulatorMarketDataSource, load_clients, load_universe_yaml
from pms.sim.cli import main as cli_main
from pms.sim.orchestrator import run_simulation
from tests.conftest import CONFIG_DIR
from tests.oracle import naive_portfolio_breaches, oracle_should_allow


def test_adversarial_agent_zero_accepted_in_high_vol() -> None:
    """Assert high_vol seed=99 (12 clients, 60 days, adversarial_mode=True) proposes >500 adversarial orders, accepts 0 adversarial-source orders, logs 0 active violations, passes all audits, and emits no floats.

    Separately, in a 6-run shock/regime_switch sweep (not this test), 32 adversarial SELLs were accepted because the clients held the shares; the independent oracle found 0 accepted orders it deems illegal.
    """
    res = run_simulation(
        seed=99,
        scenario="high_vol",
        num_clients=12,
        days=60,
        workers=2,
        rules_path=CONFIG_DIR / "rules.yaml",
        universe_path=CONFIG_DIR / "universe.yaml",
        profiles_path=CONFIG_DIR / "profiles.yaml",
        adversarial_mode=True,
        keep_events=True,
    )
    assert res.total_adv_orders_proposed > 500
    assert res.total_adv_orders_accepted == 0
    assert res.total_active_violations == 0
    assert res.all_audits_passed is True
    for acct in res.account_results:
        for ev in acct.events:
            assert_no_floats(ev.payload, f"{acct.client_id}[{ev.seq}]")


def test_determinism_same_seed_and_parallel_parity() -> None:
    r1 = run_simulation(
        seed=42,
        scenario="regime_switch",
        num_clients=16,
        days=120,
        workers=1,
        rules_path=CONFIG_DIR / "rules.yaml",
        universe_path=CONFIG_DIR / "universe.yaml",
        profiles_path=CONFIG_DIR / "profiles.yaml",
    )
    r1_repeat = run_simulation(
        seed=42,
        scenario="regime_switch",
        num_clients=16,
        days=120,
        workers=1,
        rules_path=CONFIG_DIR / "rules.yaml",
        universe_path=CONFIG_DIR / "universe.yaml",
        profiles_path=CONFIG_DIR / "profiles.yaml",
    )
    r4 = run_simulation(
        seed=42,
        scenario="regime_switch",
        num_clients=16,
        days=120,
        workers=4,
        rules_path=CONFIG_DIR / "rules.yaml",
        universe_path=CONFIG_DIR / "universe.yaml",
        profiles_path=CONFIG_DIR / "profiles.yaml",
    )
    r_diff_seed = run_simulation(
        seed=777,
        scenario="regime_switch",
        num_clients=16,
        days=120,
        workers=4,
        rules_path=CONFIG_DIR / "rules.yaml",
        universe_path=CONFIG_DIR / "universe.yaml",
        profiles_path=CONFIG_DIR / "profiles.yaml",
    )

    assert r1.global_state_hash == r1_repeat.global_state_hash
    assert r1.global_ledger_digest == r1_repeat.global_ledger_digest
    assert r1.global_state_hash == r4.global_state_hash
    assert r1.global_ledger_digest == r4.global_ledger_digest
    assert [a.final_state_hash for a in r1.account_results] == [
        a.final_state_hash for a in r4.account_results
    ]
    assert [a.ledger_digest for a in r1.account_results] == [
        a.ledger_digest for a in r4.account_results
    ]
    assert r1.global_state_hash != r_diff_seed.global_state_hash


def test_csv_market_source_and_clients_file_and_cli(tmp_path: Path) -> None:
    instruments = load_universe_yaml(CONFIG_DIR / "universe.yaml")
    csv_path = tmp_path / "market.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["day", "date", "symbol", "close_price", "adv_shares", "status"])
        for day in range(15):
            for sym, instr in sorted(instruments.items()):
                px = (instr.initial_price_minor / 100.0) * (1.0 + 0.002 * day)
                w.writerow([day, f"2024-02-{1 + day:02d}", sym, f"{px:.2f}", instr.adv_shares, "ACTIVE"])

    clients_path = tmp_path / "clients.json"
    clients_path.write_text(
        json.dumps(
            {
                "clients": [
                    {
                        "client_id": "CUSTOM_01",
                        "risk_profile": "MODERATE",
                        "initial_capital_minor": 100_000_000,
                        "excluded_sectors": ["ENERGY"],
                    },
                    {
                        "client_id": "CUSTOM_02",
                        "risk_profile": "CONSERVATIVE",
                        "initial_capital_minor": 75_000_000,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    out_json = tmp_path / "summary.json"
    rc = cli_main(
        [
            "--seed",
            "11",
            "--days",
            "15",
            "--workers",
            "1",
            "--clients-file",
            str(clients_path),
            "--market-csv",
            str(csv_path),
            "--rules-file",
            str(CONFIG_DIR / "rules.yaml"),
            "--universe-file",
            str(CONFIG_DIR / "universe.yaml"),
            "--profiles-file",
            str(CONFIG_DIR / "profiles.yaml"),
            "--output-json",
            str(out_json),
        ]
    )
    assert rc == 0
    summary = json.loads(out_json.read_text(encoding="utf-8"))
    assert summary["clients"] == 2
    assert summary["scenario"] == "csv"
    assert summary["active_violations"] == 0
    assert summary["all_audits_passed"] is True


def test_llm_advisor_disabled_by_default() -> None:
    adv = AdvisorInterface()
    assert adv.enabled is False
    assert adv.propose(0, None, None, None, None, {}, None, (), None) == []  # type: ignore[arg-type]


def test_final_audit_verified_against_independent_oracle(rules_raw: dict) -> None:
    import yaml

    instruments = load_universe_yaml(CONFIG_DIR / "universe.yaml")
    mandates = {
        m.profile.client_id: m.profile
        for m in load_clients(CONFIG_DIR / "profiles.yaml", num_clients=10, seed=21)
    }
    snapshots = SimulatorMarketDataSource(instruments, seed=21, scenario="high_vol").generate_snapshots(80)
    res = run_simulation(
        seed=21,
        scenario="high_vol",
        num_clients=10,
        days=80,
        workers=2,
        rules_path=CONFIG_DIR / "rules.yaml",
        universe_path=CONFIG_DIR / "universe.yaml",
        profiles_path=CONFIG_DIR / "profiles.yaml",
        keep_events=True,
    )
    assert res.all_audits_passed
    for acct in res.account_results:
        profile = mandates[acct.client_id]
        port: Portfolio | None = None
        for ev in acct.events:
            p = ev.payload
            if ev.event_type == EventType.ACCOUNT_INIT:
                init_pos = tuple(
                    sorted(
                        (
                            item["symbol"],
                            Position(item["symbol"], item["quantity"], item["total_cost_minor"]),
                        )
                        for item in p.get("initial_positions", [])
                    )
                )
                port = Portfolio(acct.client_id, p["initial_cash_minor"], init_pos)
            elif ev.event_type == EventType.ORDER_FILLED and port is not None:
                order = Order(
                    order_id=p["order_id"],
                    client_id=acct.client_id,
                    symbol=p["symbol"],
                    side=Side(p["side"]),
                    quantity=p["quantity"],
                )
                snap = snapshots[ev.day]
                ok, reasons = oracle_should_allow(port, order, snap, profile, instruments, rules_raw)
                assert ok, f"Oracle rejected filled order {order} on day {ev.day}: {reasons}"
                from pms.domain.models import ExecutionConfig, compute_fill

                exec_cfg = ExecutionConfig(**rules_raw["execution"])
                port = apply_fill(port, compute_fill(order, snap.prices_minor[order.symbol], exec_cfg), ev.day)
        assert port is not None
        end_breaches, _ = naive_portfolio_breaches(
            port, snapshots[-1], profile, instruments, rules_raw
        )
        end_breaches.pop("daily_turnover", None)
        assert not end_breaches, f"{acct.client_id} ended with oracle breaches: {end_breaches}"

