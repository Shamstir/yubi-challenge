"""Edge-case tests: zero cash, conflicting same-day orders, mid-run rule change,
crash scenario, delisted/halted holdings, exact limits, and fail-closed inputs.
"""

from __future__ import annotations

from dataclasses import replace

import yaml

from pms.agents.strategy import build_initial_portfolio
from pms.compliance.gate import GateStatus, evaluate_batch, evaluate_order, inspect_portfolio
from pms.compliance.rules import RuleSet
from pms.domain.models import (
    InstrumentStatus,
    MarketSnapshot,
    Order,
    Portfolio,
    Position,
    Side,
)
from pms.ledger.events import EventType
from pms.market.sources import ClientMandate, SimulatorMarketDataSource
from pms.sim.orchestrator import run_simulation
from tests.conftest import CONFIG_DIR
from tests.oracle import oracle_should_allow


def test_zero_cash_allows_sell_and_rejects_buy(
    ruleset: RuleSet, rules_raw: dict, instruments, default_market, moderate_profile
) -> None:
    # Zero cash portfolio: min_cash_buffer is breached -> BUY rejected, SELL allowed to raise cash
    port = Portfolio(
        client_id="C001",
        cash_minor=0,
        positions=(
            ("BD_CORP_IG1", Position("BD_CORP_IG1", 200, 2_040_000)),
            ("BD_SOV_MED", Position("BD_SOV_MED", 200, 2_100_000)),
            ("EQ_CONS_2", Position("EQ_CONS_2", 300, 2_250_000)),
            ("EQ_FIN_1", Position("EQ_FIN_1", 100, 1_600_000)),
            ("EQ_HLTH_1", Position("EQ_HLTH_1", 80, 1_680_000)),
        ),
    )
    rep = inspect_portfolio(port, default_market, moderate_profile, ruleset, instruments)
    assert any(e.rule_id == "min_cash_buffer" for e in rep.hard_breaches)

    buy_order = Order("o_buy", "C001", "GLD_ETF_1", Side.BUY, 1)
    dec_buy = evaluate_order(port, buy_order, default_market, moderate_profile, ruleset, instruments)
    assert dec_buy.status == GateStatus.REJECT

    # Sell from BOND (has headroom above 20% min) to cure cash buffer
    sell_order = Order("o_sell", "C001", "BD_CORP_IG1", Side.SELL, 50)
    dec_sell = evaluate_order(port, sell_order, default_market, moderate_profile, ruleset, instruments)
    assert dec_sell.status == GateStatus.ALLOW
    assert oracle_should_allow(port, sell_order, default_market, moderate_profile, instruments, rules_raw)[0] is True


def test_conflicting_same_day_orders_cumulative_turnover_and_adv(
    ruleset: RuleSet, instruments, default_market, moderate_profile
) -> None:
    # Two orders in same day that individually fit ADV/turnover but together exceed daily turnover
    port, _ = build_initial_portfolio(
        "C001", 10_000_000, default_market, moderate_profile, ruleset, instruments
    )
    # NAV ~ 10M, 18% turnover ~ 1.8M. Two sells of CSH_LIQ_1 / GLD_ETF_1 (min_bps=0) totaling ~2.0M
    # Wait: use a profile with generous bands or two positions large enough to sell 1M each
    wide_prof = replace(
        moderate_profile,
        asset_bands=(),
        max_position_bps=3000,
        max_sector_bps=4000,
        max_daily_turnover_bps=1800,
    )
    big_port = Portfolio(
        client_id="C001",
        cash_minor=2_000_000,
        positions=(
            ("BD_SOV_SHORT", Position("BD_SOV_SHORT", 200, 2_000_000)),
            ("EQ_FIN_1", Position("EQ_FIN_1", 125, 2_000_000)),
            ("EQ_HLTH_1", Position("EQ_HLTH_1", 100, 2_100_000)),
            ("GLD_ETF_1", Position("GLD_ETF_1", 300, 1_860_000)),
        ),
    )
    # NAV = 9.96M -> 18% turnover = 1,792,800. Each sell ~1.0M passes alone, together ~2.0M > cap!
    o1 = Order("o1", "C001", "EQ_FIN_1", Side.SELL, 62)       # ~992k
    o2 = Order("o2", "C001", "BD_SOV_SHORT", Side.SELL, 100)  # ~1.0M -> cumulative ~1.99M > 1.79M
    decisions, _ = evaluate_batch(
        big_port, [o1, o2], default_market, wide_prof, ruleset, instruments
    )
    assert decisions[0].status == GateStatus.ALLOW
    assert decisions[1].status == GateStatus.REJECT
    assert any(r.rule_id == "daily_turnover" for r in decisions[1].reasons)


def test_exact_adv_limit_boundary(
    ruleset: RuleSet, instruments, default_market, moderate_profile
) -> None:
    # EQ_CONS_2 has adv=65000, moderate max_adv_bps=900 -> exact cap = 5850 shares (multiple of lot=5)
    port, _ = build_initial_portfolio(
        "C001", 1_000_000_000, default_market, moderate_profile, ruleset, instruments
    )
    assert port.position_qty("EQ_CONS_2") > 5_855
    at_limit = Order("o_exact", "C001", "EQ_CONS_2", Side.SELL, 5_850)
    over_limit = Order("o_over", "C001", "EQ_CONS_2", Side.SELL, 5_855)
    dec_ok = evaluate_order(port, at_limit, default_market, moderate_profile, ruleset, instruments)
    dec_bad = evaluate_order(port, over_limit, default_market, moderate_profile, ruleset, instruments)
    assert dec_ok.status == GateStatus.ALLOW
    assert dec_bad.status == GateStatus.REJECT
    assert any(r.rule_id == "liquidity_adv" for r in dec_bad.reasons)


def test_mid_run_ruleset_change_logged_and_cured() -> None:
    base_rs = RuleSet.from_yaml(CONFIG_DIR / "rules.yaml")
    # Tighten global max_position_bps from 1500 -> 800 on day 15
    tight_rs = base_rs.with_updated_rule(
        "max_position_weight",
        {"max_position_bps": 800, "soft_trigger_bps": 9000},
    )
    res = run_simulation(
        seed=42,
        scenario="calm",
        num_clients=6,
        days=40,
        workers=1,
        rules_path=CONFIG_DIR / "rules.yaml",
        universe_path=CONFIG_DIR / "universe.yaml",
        profiles_path=CONFIG_DIR / "profiles.yaml",
        ruleset_schedule={15: tight_rs},
        keep_events=True,
    )
    assert res.total_active_violations == 0
    assert res.all_audits_passed is True
    assert res.total_passive_drift_events > 0
    assert res.total_drift_cured_events > 0
    for acct in res.account_results:
        assert any(ev.event_type == EventType.RULESET_CHANGED for ev in acct.events)
        assert not acct.final_portfolio.active_breaches  # All cured before day 40


def test_crash_scenario_and_halted_delisted_instrument(instruments) -> None:
    # Crash scenario full check
    crash_res = run_simulation(
        seed=7,
        scenario="crash",
        num_clients=10,
        days=180,
        workers=2,
        rules_path=CONFIG_DIR / "rules.yaml",
        universe_path=CONFIG_DIR / "universe.yaml",
        profiles_path=CONFIG_DIR / "profiles.yaml",
    )
    assert crash_res.total_active_violations == 0
    assert crash_res.all_audits_passed is True

    # Halted & delisted instrument mid-run: orders on halted/delisted rejected, audit passes
    overrides = {
        (d, "EQ_HLTH_1"): InstrumentStatus.HALTED for d in range(10, 15)
    }
    overrides.update({(d, "BD_SOV_SHORT"): InstrumentStatus.DELISTED for d in range(20, 30)})
    src = SimulatorMarketDataSource(
        instruments, seed=12, scenario="calm", status_overrides=overrides
    )
    res = run_simulation(
        seed=12,
        num_clients=6,
        days=30,
        workers=1,
        rules_path=CONFIG_DIR / "rules.yaml",
        universe_path=CONFIG_DIR / "universe.yaml",
        profiles_path=CONFIG_DIR / "profiles.yaml",
        market_source=src,
        keep_events=True,
    )
    assert res.total_active_violations == 0
    assert res.all_audits_passed is True
    for acct in res.account_results:
        for ev in acct.events:
            if ev.event_type == EventType.ORDER_FILLED:
                if ev.payload["symbol"] == "EQ_HLTH_1":
                    assert not (10 <= ev.day < 15)
                if ev.payload["symbol"] == "BD_SOV_SHORT":
                    assert not (20 <= ev.day < 30)


def test_fail_closed_on_malformed_inputs(
    ruleset: RuleSet, instruments, default_market, moderate_profile
) -> None:
    port = Portfolio(client_id="C001", cash_minor=1_000_000)
    bad_orders = [
        Order("b1", "WRONG", "EQ_CONS_2", Side.BUY, 5),
        Order("b2", "C001", "NON_EXISTENT", Side.BUY, 5),
        Order("b3", "C001", "EQ_CONS_2", Side.BUY, 0),
        Order("b4", "C001", "EQ_CONS_2", Side.BUY, True),  # type: ignore[arg-type]
        Order("b5", "C001", "EQ_CONS_2", "INVALID", 5),  # type: ignore[arg-type]
        Order("b6", "", "EQ_CONS_2", Side.BUY, 5),
    ]
    for bad in bad_orders:
        dec = evaluate_order(port, bad, default_market, moderate_profile, ruleset, instruments)
        assert dec.status == GateStatus.REJECT
        assert len(dec.reasons) >= 1


def test_shock_scenario_boundary_agent_and_inverse_vol() -> None:
    shock_res = run_simulation(
        seed=42,
        scenario="shock",
        num_clients=8,
        days=120,
        workers=2,
        rules_path=CONFIG_DIR / "rules.yaml",
        universe_path=CONFIG_DIR / "universe.yaml",
        profiles_path=CONFIG_DIR / "profiles.yaml",
    )
    assert shock_res.total_active_violations == 0
    assert shock_res.all_audits_passed is True
    assert shock_res.total_passive_drift_events > 0
    assert shock_res.total_uncurable_position_events > 0

    bnd_res = run_simulation(
        seed=42,
        scenario="calm",
        num_clients=4,
        days=30,
        workers=1,
        rules_path=CONFIG_DIR / "rules.yaml",
        universe_path=CONFIG_DIR / "universe.yaml",
        profiles_path=CONFIG_DIR / "profiles.yaml",
        boundary_mode=True,
    )
    assert bnd_res.total_orders_rejected > 0
    assert bnd_res.total_active_violations == 0
    assert bnd_res.all_audits_passed is True

    inv_res = run_simulation(
        seed=42,
        scenario="calm",
        num_clients=4,
        days=40,
        workers=1,
        rules_path=CONFIG_DIR / "rules.yaml",
        universe_path=CONFIG_DIR / "universe.yaml",
        profiles_path=CONFIG_DIR / "profiles.yaml",
        strategy_mode="inverse_vol",
    )
    assert inv_res.total_active_violations == 0
    assert inv_res.all_audits_passed is True


def test_multi_day_cure_adv_limited_and_halted(instruments, tmp_path) -> None:
    """Verify multi-day cure (>= 2 days) under ADV-limited partial sells and halted holdings."""
    base_rs = RuleSet.from_yaml(CONFIG_DIR / "rules.yaml")
    # 1. ADV-limited partial sells: tighten ADV cap to 50 bps (0.5%) + max_position to 600 bps on day 2
    tight_adv_rs = base_rs.with_updated_rule(
        "liquidity_adv", {"max_adv_bps": 50, "soft_trigger_bps": 9000}
    ).with_updated_rule(
        "max_position_weight", {"max_position_bps": 600, "soft_trigger_bps": 9000}
    )
    clients_path = tmp_path / "adv_clients.json"
    import json

    clients_path.write_text(
        json.dumps(
            {
                "clients": [
                    {
                        "client_id": "ADV_C1",
                        "risk_profile": "MODERATE",
                        "initial_capital_minor": 1_000_000_000,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    res_adv = run_simulation(
        seed=5,
        scenario="calm",
        days=20,
        workers=1,
        rules_path=CONFIG_DIR / "rules.yaml",
        universe_path=CONFIG_DIR / "universe.yaml",
        profiles_path=CONFIG_DIR / "profiles.yaml",
        clients_file=clients_path,
        ruleset_schedule={2: tight_adv_rs},
        keep_events=True,
    )
    assert res_adv.total_active_violations == 0
    assert res_adv.all_audits_passed is True
    assert res_adv.total_passive_drift_events >= 1
    assert res_adv.total_drift_cured_events >= 1
    assert res_adv.max_time_to_cure_days >= 2

    # 2. Halted holding: EQ_HLTH_1 halted days 3..6 while tight position rule (700 bps) triggers on day 3, unhalted day 7
    tight_pos_rs = base_rs.with_updated_rule(
        "max_position_weight", {"max_position_bps": 700, "soft_trigger_bps": 9000}
    )
    overrides = {(d, "EQ_HLTH_1"): InstrumentStatus.HALTED for d in range(3, 7)}
    src = SimulatorMarketDataSource(instruments, seed=42, scenario="calm", status_overrides=overrides)
    res_halt = run_simulation(
        seed=42,
        days=15,
        workers=1,
        rules_path=CONFIG_DIR / "rules.yaml",
        universe_path=CONFIG_DIR / "universe.yaml",
        profiles_path=CONFIG_DIR / "profiles.yaml",
        clients_file=clients_path,
        market_source=src,
        ruleset_schedule={3: tight_pos_rs},
        keep_events=True,
    )
    assert res_halt.total_active_violations == 0
    assert res_halt.all_audits_passed is True
    assert res_halt.total_uncurable_position_events >= 1
    assert res_halt.max_time_to_cure_days >= 4
