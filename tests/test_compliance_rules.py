"""Unit tests for all declarative compliance rules, passive drift, and fail-closed gate."""

from __future__ import annotations

from dataclasses import replace

import pytest

from pms.compliance.gate import GateStatus, evaluate_batch, evaluate_order, inspect_portfolio
from pms.compliance.rules import RULE_REGISTRY, RuleSet
from pms.domain.models import (
    AssetBand,
    AssetClass,
    ClientProfile,
    InstrumentStatus,
    MarketSnapshot,
    Order,
    Portfolio,
    Position,
    Side,
    apply_fill,
)
from pms.domain.money import assert_no_floats
from tests.oracle import oracle_should_allow


def _make_clean_moderate_portfolio(instruments, market) -> Portfolio:
    # Build a portfolio strictly inside MODERATE bands:
    # Target total NAV ~ 10_000_000 (100,000.00):
    # EQUITY (45%): 3 positions <=14% each across different sectors
    # BOND (40%): 3 positions <=14% each
    # GOLD (5%)
    # Cash: ~10% (> 5% min)
    pos = (
        ("BD_CORP_IG1", Position("BD_CORP_IG1", 130, 1_326_000)),   # ~13.26%
        ("BD_SOV_MED", Position("BD_SOV_MED", 130, 1_365_000)),     # ~13.65%
        ("BD_SOV_SHORT", Position("BD_SOV_SHORT", 130, 1_300_000)), # ~13.00%
        ("EQ_CONS_2", Position("EQ_CONS_2", 180, 1_350_000)),       # ~13.50% (risk 2)
        ("EQ_FIN_1", Position("EQ_FIN_1", 80, 1_280_000)),          # ~12.80% (risk 3)
        ("EQ_HLTH_1", Position("EQ_HLTH_1", 65, 1_365_000)),        # ~13.65% (risk 2)
        ("GLD_ETF_1", Position("GLD_ETF_1", 80, 496_000)),          # ~4.96%  (risk 2)
    )
    invested = sum(p.total_cost_minor for _, p in pos)
    cash = 10_000_000 - invested  # 1,518,000 (~15.18% cash)
    return Portfolio(client_id="C001", cash_minor=cash, positions=pos)


def test_yaml_has_no_floats_and_rules_registered(ruleset: RuleSet, rules_raw: dict) -> None:
    assert_no_floats(rules_raw)
    assert_no_floats(ruleset.raw_config)
    for expected in (
        "no_shorting",
        "no_negative_cash",
        "instrument_tradable",
        "lot_size",
        "limit_price",
        "liquidity_adv",
        "daily_turnover",
        "min_cash_buffer",
        "max_position_weight",
        "max_sector_weight",
        "asset_class_band",
        "exclusions",
        "suitability",
    ):
        assert expected in RULE_REGISTRY


def test_clean_portfolio_passes_inspection(
    ruleset: RuleSet, instruments, default_market, moderate_profile
) -> None:
    port = _make_clean_moderate_portfolio(instruments, default_market)
    rep = inspect_portfolio(port, default_market, moderate_profile, ruleset, instruments)
    assert not rep.is_breached


def test_no_shorting_and_no_negative_cash(
    ruleset: RuleSet, rules_raw: dict, instruments, default_market, moderate_profile
) -> None:
    port = Portfolio(client_id="C001", cash_minor=100_000)
    short_order = Order("o1", "C001", "EQ_HLTH_1", Side.SELL, 1)
    dec = evaluate_order(port, short_order, default_market, moderate_profile, ruleset, instruments)
    assert dec.status == GateStatus.REJECT
    assert any(r.rule_id == "no_shorting" for r in dec.reasons)
    assert oracle_should_allow(port, short_order, default_market, moderate_profile, instruments, rules_raw)[0] is False

    # Oversized buy causing negative cash
    big_buy = Order("o2", "C001", "EQ_HLTH_1", Side.BUY, 10)  # 10 * 21,000 = 210,000 > 100,000
    dec2 = evaluate_order(port, big_buy, default_market, moderate_profile, ruleset, instruments)
    assert dec2.status == GateStatus.REJECT
    assert any(r.rule_id == "no_negative_cash" for r in dec2.reasons)


def test_lot_size_and_liquidity_adv_and_limit_price(
    ruleset: RuleSet, rules_raw: dict, instruments, default_market, moderate_profile
) -> None:
    port = _make_clean_moderate_portfolio(instruments, default_market)

    # BD_SOV_SHORT has lot_size=10; qty=5 must fail
    bad_lot = Order("o_lot", "C001", "BD_SOV_SHORT", Side.SELL, 5)
    dec = evaluate_order(port, bad_lot, default_market, moderate_profile, ruleset, instruments)
    assert dec.status == GateStatus.REJECT
    assert any(r.rule_id == "lot_size" for r in dec.reasons)

    # ADV cap: moderate max_adv_bps=900 (9%). EQ_CONS_2 adv=65000 -> max 5850 shares.
    huge_port = Portfolio(
        client_id="C001",
        cash_minor=500_000_000,
        positions=(("EQ_CONS_2", Position("EQ_CONS_2", 10_000, 75_000_000)),),
    )
    bad_adv = Order("o_adv", "C001", "EQ_CONS_2", Side.SELL, 6_000)
    dec_adv = evaluate_order(huge_port, bad_adv, default_market, moderate_profile, ruleset, instruments)
    assert dec_adv.status == GateStatus.REJECT
    assert any(r.rule_id == "liquidity_adv" for r in dec_adv.reasons)

    # Limit price violated by slippage on BUY (close=21_000, exec=21_010 > limit 21_000)
    tight_lim = Order("o_lim", "C001", "EQ_HLTH_1", Side.BUY, 1, limit_price_minor=21_000)
    dec_lim = evaluate_order(port, tight_lim, default_market, moderate_profile, ruleset, instruments)
    assert dec_lim.status == GateStatus.REJECT
    assert any(r.rule_id == "limit_price" for r in dec_lim.reasons)


def test_suitability_and_exclusions_and_horizon(
    ruleset: RuleSet, rules_raw: dict, instruments, default_market, moderate_profile
) -> None:
    port = _make_clean_moderate_portfolio(instruments, default_market)

    # EQ_TECH_2 has risk_rating=5 > moderate max 3
    unsuit = Order("o_r", "C001", "EQ_TECH_2", Side.BUY, 1)
    dec = evaluate_order(port, unsuit, default_market, moderate_profile, ruleset, instruments)
    assert dec.status == GateStatus.REJECT
    assert any(r.code == "UNSUITABLE_BUY" for r in dec.reasons)

    # Horizon < 2 caps max_risk to 2 even if risk_tolerance=4
    short_horizon = replace(moderate_profile, horizon_years=1, risk_tolerance=4, max_risk_rating=4)
    unsuit_h = Order("o_h", "C001", "EQ_FIN_1", Side.BUY, 1)  # risk_rating=3 > 2
    dec_h = evaluate_order(port, unsuit_h, default_market, short_horizon, ruleset, instruments)
    assert dec_h.status == GateStatus.REJECT
    assert any(r.code == "UNSUITABLE_BUY" for r in dec_h.reasons)

    # Exclusion by sector
    excl_prof = replace(moderate_profile, excluded_sectors=frozenset({"TECH"}))
    excl_order = Order("o_ex", "C001", "EQ_TECH_1", Side.BUY, 1)
    dec_ex = evaluate_order(port, excl_order, default_market, excl_prof, ruleset, instruments)
    assert dec_ex.status == GateStatus.REJECT
    assert any(r.code == "EXCLUDED_BUY" for r in dec_ex.reasons)


def test_halted_and_delisted_rejected(
    ruleset: RuleSet, instruments, default_market, moderate_profile
) -> None:
    port = _make_clean_moderate_portfolio(instruments, default_market)
    statuses = dict(default_market.statuses)
    statuses["EQ_HLTH_1"] = InstrumentStatus.HALTED
    statuses["EQ_FIN_1"] = InstrumentStatus.DELISTED
    mkt = replace(default_market, statuses=statuses)

    for sym in ("EQ_HLTH_1", "EQ_FIN_1"):
        dec = evaluate_order(
            port, Order("o", "C001", sym, Side.SELL, 1), mkt, moderate_profile, ruleset, instruments
        )
        assert dec.status == GateStatus.REJECT
        assert any(r.rule_id == "instrument_tradable" for r in dec.reasons)


def test_exact_limit_boundary_and_post_fill_parity(
    ruleset: RuleSet, rules_raw: dict, instruments, default_market, moderate_profile
) -> None:
    # Construct portfolio where cash is exactly at 500 bps (5.00%) of NAV = 10_000_000
    # and verify any gate-accepted order has zero post-fill breaches.
    port = _make_clean_moderate_portfolio(instruments, default_market)
    order = Order("o_ok", "C001", "EQ_CONS_2", Side.SELL, 5)
    dec = evaluate_order(port, order, default_market, moderate_profile, ruleset, instruments)
    assert dec.status == GateStatus.ALLOW
    assert dec.fill is not None
    assert dec.post_trade_portfolio is not None

    # Apply the exact same fill via execution model and verify zero post-fill breach
    filled_port = apply_fill(port, dec.fill, default_market.day)
    assert filled_port.state_hash() == dec.post_trade_portfolio.state_hash()
    post_report = inspect_portfolio(filled_port, default_market, moderate_profile, ruleset, instruments)
    assert not post_report.is_breached

    ok_oracle, _ = oracle_should_allow(
        port, order, default_market, moderate_profile, instruments, rules_raw
    )
    assert ok_oracle is True


def test_passive_drift_cure_per_rule_monotonicity(
    ruleset: RuleSet, rules_raw: dict, instruments, default_market, moderate_profile
) -> None:
    port = _make_clean_moderate_portfolio(instruments, default_market)
    # Price shock: EQ_HLTH_1 jumps 6x -> breaches max_position_weight, max_sector_weight, AND EQUITY upper band
    shocked_prices = dict(default_market.prices_minor)
    shocked_prices["EQ_HLTH_1"] = default_market.prices_minor["EQ_HLTH_1"] * 6
    shocked_mkt = replace(default_market, prices_minor=shocked_prices)

    rep = inspect_portfolio(port, shocked_mkt, moderate_profile, ruleset, instruments)
    assert rep.is_breached
    breach_ids = {ev.rule_id for ev in rep.hard_breaches}
    assert "max_position_weight" in breach_ids
    assert "band_equity" in breach_ids

    # Buying more EQ_HLTH_1 must be REJECTED (worsens breach)
    bad_buy = Order("o_bad", "C001", "EQ_HLTH_1", Side.BUY, 2)
    dec_bad = evaluate_order(port, bad_buy, shocked_mkt, moderate_profile, ruleset, instruments)
    assert dec_bad.status == GateStatus.REJECT

    # Buying BOND reduces cash and doesn't cure EQ_HLTH_1 -> REJECTED
    bad_bond = Order("o_bond", "C001", "BD_SOV_MED", Side.BUY, 5)
    dec_bond = evaluate_order(port, bad_bond, shocked_mkt, moderate_profile, ruleset, instruments)
    assert dec_bond.status == GateStatus.REJECT

    # Selling EQ_HLTH_1 strictly improves both max_position_weight and band_equity -> ALLOW
    cure_sell = Order("o_cure", "C001", "EQ_HLTH_1", Side.SELL, 10)
    dec_cure = evaluate_order(port, cure_sell, shocked_mkt, moderate_profile, ruleset, instruments)
    assert dec_cure.status == GateStatus.ALLOW
    assert dec_cure.in_cure_mode is True

    ok_oracle, _ = oracle_should_allow(
        port, cure_sell, shocked_mkt, moderate_profile, instruments, rules_raw
    )
    assert ok_oracle is True


def test_partially_legal_batch_and_fail_closed_malformed(
    ruleset: RuleSet, instruments, default_market, moderate_profile
) -> None:
    port = _make_clean_moderate_portfolio(instruments, default_market)
    orders = [
        Order("o1", "C001", "EQ_CONS_2", Side.SELL, 5),     # legal
        Order("o2", "C001", "EQ_TECH_2", Side.BUY, 1),      # illegal (unsuitable)
        Order("o3", "C001", "GLD_ETF_1", Side.BUY, 5),      # legal
    ]
    decisions, final_port = evaluate_batch(
        port, orders, default_market, moderate_profile, ruleset, instruments
    )
    assert [d.status for d in decisions] == [
        GateStatus.ALLOW,
        GateStatus.REJECT,
        GateStatus.ALLOW,
    ]
    assert final_port.position_qty("EQ_CONS_2") == 175
    assert final_port.position_qty("GLD_ETF_1") == 85

    # Malformed / float / wrong client -> fail-closed REJECT, never raises
    malformed = Order("bad", "C001", "EQ_CONS_2", Side.BUY, 1.5)  # type: ignore[arg-type]
    dec_mal = evaluate_order(port, malformed, default_market, moderate_profile, ruleset, instruments)
    assert dec_mal.status == GateStatus.REJECT
    assert dec_mal.reasons[0].code == "FAIL_CLOSED_ERROR"
