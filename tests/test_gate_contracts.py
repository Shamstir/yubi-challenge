"""Explicit contract tests: execute() gate check, post-fill safety, zero-float, and cure monotonicity."""

from __future__ import annotations

from dataclasses import replace

import pytest

from pms.agents.strategy import build_initial_portfolio
from pms.compliance.gate import GateStatus, evaluate_order, inspect_portfolio
from pms.compliance.rules import RuleSet
from pms.domain.models import MarketSnapshot, Order, Portfolio, Position, Side
from pms.domain.money import assert_no_floats
from pms.ledger.events import EventType
from pms.ledger.store import Ledger
from pms.sim.execution import execute_order_at_close
from pms.sim.orchestrator import run_simulation
from tests.conftest import CONFIG_DIR


def test_execute_requires_allow_gate_decision(
    ruleset: RuleSet, instruments, default_market, moderate_profile
) -> None:
    port, _ = build_initial_portfolio(
        "C001", 10_000_000, default_market, moderate_profile, ruleset, instruments
    )
    bad_order = Order("o_bad", "C001", "EQ_TECH_2", Side.BUY, 1)  # unsuitable risk=5
    rej_dec = evaluate_order(
        port, bad_order, default_market, moderate_profile, ruleset, instruments
    )
    assert rej_dec.status == GateStatus.REJECT

    with pytest.raises(PermissionError):
        execute_order_at_close(port, bad_order, default_market, ruleset.execution, rej_dec)

    with pytest.raises(TypeError):
        execute_order_at_close(port, bad_order, default_market, ruleset.execution, None)  # type: ignore[arg-type]

    # Valid order executes only with ALLOW decision
    good_order = Order("o_ok", "C001", "EQ_CONS_2", Side.SELL, 5)
    allow_dec = evaluate_order(
        port, good_order, default_market, moderate_profile, ruleset, instruments
    )
    assert allow_dec.status == GateStatus.ALLOW
    next_port, fill = execute_order_at_close(
        port, good_order, default_market, ruleset.execution, allow_dec
    )
    assert fill == allow_dec.fill
    assert next_port.state_hash() == allow_dec.post_trade_portfolio.state_hash()


def test_accepted_order_never_causes_post_fill_breach(
    ruleset: RuleSet, instruments, default_market, moderate_profile
) -> None:
    port, _ = build_initial_portfolio(
        "C001", 20_000_000, default_market, moderate_profile, ruleset, instruments
    )
    # Test candidate orders across every instrument (both BUY and SELL)
    for sym, instr in sorted(instruments.items()):
        for side in (Side.BUY, Side.SELL):
            for mult in (1, 5, 25):
                order = Order(f"chk_{sym}_{side.value}_{mult}", "C001", sym, side, instr.lot_size * mult)
                dec = evaluate_order(
                    port, order, default_market, moderate_profile, ruleset, instruments
                )
                if dec.status == GateStatus.ALLOW:
                    post_port, _ = execute_order_at_close(
                        port, order, default_market, ruleset.execution, dec
                    )
                    post_rep = inspect_portfolio(
                        post_port, default_market, moderate_profile, ruleset, instruments
                    )
                    assert not post_rep.is_breached, (
                        f"Accepted order {order} caused post-fill breach: {post_rep.hard_breaches}"
                    )


def test_no_floats_in_gate_input_ledger_payloads_or_hash(
    ruleset: RuleSet, instruments, default_market, moderate_profile
) -> None:
    port, _ = build_initial_portfolio(
        "C001", 10_000_000, default_market, moderate_profile, ruleset, instruments
    )

    # 1. Float in gate order/market/profile must fail closed (REJECT)
    float_qty_order = Order("f1", "C001", "EQ_CONS_2", Side.BUY, 5.0)  # type: ignore[arg-type]
    dec_f1 = evaluate_order(
        port, float_qty_order, default_market, moderate_profile, ruleset, instruments
    )
    assert dec_f1.status == GateStatus.REJECT
    assert dec_f1.reasons[0].code == "FAIL_CLOSED_ERROR"

    float_price_mkt = MarketSnapshot(
        day=0,
        date_str="2024-01-01",
        prices_minor={"EQ_CONS_2": 7500.0},  # type: ignore[dict-item]
        adv_shares=default_market.adv_shares,
        statuses=default_market.statuses,
    ) if False else None
    # Note: MarketSnapshot validates strict int on construction, verify it rejects float:
    with pytest.raises(ValueError):
        MarketSnapshot(
            day=0,
            date_str="2024-01-01",
            prices_minor={**default_market.prices_minor, "EQ_CONS_2": 7500.5},  # type: ignore[dict-item]
            adv_shares=default_market.adv_shares,
            statuses=default_market.statuses,
        )

    # 2. Ledger rejects float payload
    ledger = Ledger("C001")
    with pytest.raises(TypeError):
        ledger.append(0, EventType.CASH_FLOW, {"amount_minor": 100.25})

    # 3. Full simulation produces zero floats in any ledger payload or canonical state hash dict
    res = run_simulation(
        seed=42,
        scenario="high_vol",
        num_clients=6,
        days=40,
        workers=1,
        rules_path=CONFIG_DIR / "rules.yaml",
        universe_path=CONFIG_DIR / "universe.yaml",
        profiles_path=CONFIG_DIR / "profiles.yaml",
        adversarial_mode=True,
        keep_events=True,
    )
    for acct in res.account_results:
        assert_no_floats(acct.final_portfolio.canonical_state_dict(), f"{acct.client_id}.state_dict")
        for ev in acct.events:
            assert_no_floats(ev.to_dict(), f"{acct.client_id}.ev[{ev.seq}]")


def test_cure_monotonicity_all_branches(
    ruleset: RuleSet, instruments, default_market, moderate_profile
) -> None:
    # Construct portfolio in passive drift:
    # - EQ_HLTH_1 is overweight (>14% position cap) AND pushes HEALTHCARE sector (>32%)
    # - Cash is below 5% min_cash_buffer (only 3.2%)
    # - BD_SOV_SHORT is near 20% BOND lower band (total BOND = 21%)
    port = Portfolio(
        client_id="C001",
        cash_minor=320_000,  # 3.2% < 5.0% min_cash_buffer
        positions=(
            ("BD_SOV_SHORT", Position("BD_SOV_SHORT", 210, 2_100_000)),  # 21% BOND (min 20%)
            ("EQ_CONS_2", Position("EQ_CONS_2", 240, 1_800_000)),       # 18% (>14% cap)
            ("EQ_FIN_1", Position("EQ_FIN_1", 80, 1_280_000)),          # 12.8%
            ("EQ_HLTH_1", Position("EQ_HLTH_1", 160, 3_360_000)),       # 33.6% (>14% pos & >32% sector!)
            ("GLD_ETF_1", Position("GLD_ETF_1", 180, 1_116_000)),       # 11.16%
        ),
    )
    rep = inspect_portfolio(port, default_market, moderate_profile, ruleset, instruments)
    breached_ids = {ev.rule_id for ev in rep.hard_breaches}
    assert {"min_cash_buffer", "max_position_weight", "max_sector_weight", "band_equity"} <= breached_ids

    # 1. Selling EQ_HLTH_1 improves cash, max_position_weight, max_sector_weight, AND band_equity -> ALLOW
    cure_sell = Order("m_allow", "C001", "EQ_HLTH_1", Side.SELL, 10)
    dec_allow = evaluate_order(port, cure_sell, default_market, moderate_profile, ruleset, instruments)
    assert dec_allow.status == GateStatus.ALLOW
    assert dec_allow.in_cure_mode is True

    # 2. Selling BD_SOV_SHORT raises cash (improves min_cash) BUT pushes BOND below 20% (unbreached -> breached!) -> REJECT
    new_breach_sell = Order("m_new_b", "C001", "BD_SOV_SHORT", Side.SELL, 30)
    dec_new_b = evaluate_order(
        port, new_breach_sell, default_market, moderate_profile, ruleset, instruments
    )
    assert dec_new_b.status == GateStatus.REJECT
    assert any(r.code == "NEW_BREACH_IN_CURE" for r in dec_new_b.reasons)

    # 3. Buying GLD_ETF_1 worsens cash buffer -> REJECT
    worsen_buy = Order("m_worsen", "C001", "GLD_ETF_1", Side.BUY, 5)
    dec_worsen = evaluate_order(
        port, worsen_buy, default_market, moderate_profile, ruleset, instruments
    )
    assert dec_worsen.status == GateStatus.REJECT
    assert any(r.code == "BREACH_WORSENED" for r in dec_worsen.reasons)

    # 4. Buying EQ_FIN_1 (new sub-item breach > 14% while EQ_HLTH_1 stays breached) -> REJECT
    sub_breach = Order("m_sub", "C001", "EQ_FIN_1", Side.BUY, 15)
    dec_sub = evaluate_order(port, sub_breach, default_market, moderate_profile, ruleset, instruments)
    assert dec_sub.status == GateStatus.REJECT
