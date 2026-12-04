"""Boundary and branch tests killing operator mutants in rules.py and gate.py."""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

import pytest

from pms.compliance.gate import GateStatus, evaluate_order, inspect_portfolio
from pms.compliance.rules import (
    AssetClassBandRule,
    DailyTurnoverRule,
    ExclusionsRule,
    InstrumentTradableRule,
    LimitPriceRule,
    LiquidityAdvRule,
    LotSizeRule,
    MaxPositionWeightRule,
    MaxSectorWeightRule,
    MinCashBufferRule,
    RuleContext,
    RuleEvaluation,
    RuleSet,
    SuitabilityRule,
    _require_int_param,
)
from pms.domain.models import (
    AssetBand,
    AssetClass,
    FillEstimate,
    InstrumentStatus,
    MarketSnapshot,
    Order,
    Portfolio,
    Position,
    Side,
)


def test_validation_mutants_in_rules_and_gate(
    ruleset: RuleSet, instruments, default_market, moderate_profile
) -> None:
    # [007] NoNegativeCashRule: cash_minor == 0 is NOT a breach, cash_minor == -1 IS a breach
    from pms.compliance.rules import NoNegativeCashRule, SuitabilityRule

    nc_rule = NoNegativeCashRule("no_neg_cash", {})
    assert not nc_rule.evaluate(RuleContext(Portfolio("C001", 0), default_market, moderate_profile, instruments)).hard_breach
    ev_nc = nc_rule.evaluate(RuleContext(Portfolio("C001", -1), default_market, moderate_profile, instruments))
    assert ev_nc.hard_breach and ev_nc.excess == 1

    # [059] AssetClassBandRule: min_bps == max_bps is valid; min_bps > max_bps raises
    pt_band = AssetClassBandRule("b_pt", {"asset_class": "EQUITY", "min_bps": 5000, "max_bps": 5000, "soft_trigger_bps": 9000})
    assert pt_band.min_bps == 5000 and pt_band.max_bps == 5000
    with pytest.raises(ValueError):
        AssetClassBandRule("b_inv", {"asset_class": "EQUITY", "min_bps": 5001, "max_bps": 5000, "soft_trigger_bps": 9000})

    # [082] SuitabilityRule horizon_years == max_horizon_exclusive (2 == 2 -> uses next tier max_risk=3, not 2)
    suit_rule = SuitabilityRule(
        "suit",
        {
            "horizon_caps": [
                {"max_horizon_exclusive": 2, "max_risk": 2},
                {"max_horizon_exclusive": 4, "max_risk": 3},
            ],
            "default_max_risk": 5,
        },
    )
    prof_h2 = replace(moderate_profile, horizon_years=2, risk_tolerance=5, max_risk_rating=5)
    assert suit_rule.effective_max_risk(prof_h2) == 3

    # [088] ComplianceReport.has_soft_trigger is False when zero soft triggers exist
    from pms.agents.strategy import build_initial_portfolio

    p_clean, _ = build_initial_portfolio(
        "C001", 10_000_000, default_market, moderate_profile, ruleset, instruments
    )
    rep_clean = inspect_portfolio(p_clean, default_market, moderate_profile, ruleset, instruments)
    assert rep_clean.has_soft_trigger is False
    assert rep_clean.is_breached is False

    # [001] RuleEvaluation rejects bool excess
    with pytest.raises(TypeError):
        RuleEvaluation("r", True, True, True)  # type: ignore[arg-type]

    # [003] _require_int_param rejects non-strict int (bool/float) when >= minimum
    with pytest.raises(ValueError):
        _require_int_param({"k": True}, "k", 0)
    with pytest.raises(ValueError):
        _require_int_param({"k": 1.5}, "k", 0)

    port = Portfolio("C001", cash_minor=1_000_000)

    # [009, 010] LotSizeRule direct evaluation on bool/zero qty
    lot_rule = LotSizeRule("lot_size", {})
    for bad_qty in (True, 0, -2):
        ev = lot_rule.evaluate(
            RuleContext(
                port,
                default_market,
                moderate_profile,
                instruments,
                order=Order("o", "C001", "EQ_CONS_2", Side.BUY, bad_qty),  # type: ignore[arg-type]
            )
        )
        assert ev.hard_breach is True

    # [015, 016] LimitPriceRule direct evaluation on bool/zero/negative limit (including SELL with lim=0)
    lim_rule = LimitPriceRule("limit_price", {})
    dummy_fill = FillEstimate("EQ_CONS_2", Side.BUY, 5, 7500, 7504, 37520, 100, -37620)
    dummy_sell = FillEstimate("EQ_CONS_2", Side.SELL, 5, 7500, 7496, 37480, 100, 37380)
    for bad_lim in (True, 0, -10):
        for side_ord, f_use in (
            (Order("o", "C001", "EQ_CONS_2", Side.BUY, 5, limit_price_minor=bad_lim), dummy_fill),  # type: ignore[arg-type]
            (Order("o", "C001", "EQ_CONS_2", Side.SELL, 5, limit_price_minor=bad_lim), dummy_sell),  # type: ignore[arg-type]
        ):
            ev = lim_rule.evaluate(
                RuleContext(port, default_market, moderate_profile, instruments, order=side_ord, fill=f_use)
            )
            assert ev.hard_breach is True

    # [025, 026] LiquidityAdvRule missing/zero ADV
    adv_rule = LiquidityAdvRule("liquidity_adv", {"max_adv_bps": 1000, "soft_trigger_bps": 9000})
    for adv_map in ({}, {**default_market.adv_shares, "EQ_CONS_2": 0}):
        bad_mkt = MarketSnapshot(
            day=0,
            date_str="2024-01-01",
            prices_minor=default_market.prices_minor,
            adv_shares=adv_map if adv_map == {} else default_market.adv_shares,
            statuses=default_market.statuses,
        )
        if adv_map:
            # Bypass MarketSnapshot.__post_init__ check to test LiquidityAdvRule's defensive adv <= 0 guard directly
            object.__setattr__(bad_mkt, "adv_shares", adv_map)
        ev_adv = adv_rule.evaluate(
            RuleContext(
                port,
                bad_mkt,
                moderate_profile,
                instruments,
                order=Order("o", "C001", "EQ_CONS_2", Side.BUY, 5),
            )
        )
        assert ev_adv.hard_breach is True

    # [090, 092, 093, 094, 095, 096] Gate input validation branches
    diff_prof = replace(moderate_profile, client_id="OTHER")
    dec_cid = evaluate_order(
        port, Order("o", "C001", "EQ_CONS_2", Side.BUY, 5), default_market, diff_prof, ruleset, instruments
    )
    assert dec_cid.status == GateStatus.REJECT and dec_cid.reasons[0].code == "FAIL_CLOSED_ERROR"

    dec_oid = evaluate_order(
        port, Order("", "C001", "EQ_CONS_2", Side.BUY, 5), default_market, moderate_profile, ruleset, instruments
    )
    assert dec_oid.status == GateStatus.REJECT and dec_oid.reasons[0].code == "FAIL_CLOSED_ERROR"

    for bad_q in (1.5, 0):
        dec_q = evaluate_order(
            port, Order("o", "C001", "EQ_CONS_2", Side.BUY, bad_q), default_market, moderate_profile, ruleset, instruments  # type: ignore[arg-type]
        )
        assert dec_q.status == GateStatus.REJECT and dec_q.reasons[0].code == "FAIL_CLOSED_ERROR"
        if bad_q == 0:
            assert "positive strict int" in dec_q.reasons[0].detail

    # [099] BUY instrument with risk_rating == effective max_risk (3 == 3) must be ALLOWED by suitability
    p_clean = Portfolio(
        "C001",
        cash_minor=1_500_000,
        positions=(
            ("BD_CORP_IG1", Position("BD_CORP_IG1", 130, 1_326_000)),
            ("BD_SOV_MED", Position("BD_SOV_MED", 130, 1_365_000)),
            ("BD_SOV_SHORT", Position("BD_SOV_SHORT", 130, 1_300_000)),
            ("EQ_CONS_2", Position("EQ_CONS_2", 180, 1_350_000)),
            ("EQ_FIN_1", Position("EQ_FIN_1", 70, 1_120_000)),
            ("EQ_HLTH_1", Position("EQ_HLTH_1", 65, 1_365_000)),
            ("GLD_ETF_1", Position("GLD_ETF_1", 100, 620_000)),
        ),
    )
    dec_eq_risk = evaluate_order(
        p_clean, Order("ok_r3", "C001", "EQ_FIN_1", Side.BUY, 1), default_market, moderate_profile, ruleset, instruments
    )
    assert dec_eq_risk.status == GateStatus.ALLOW

    for bad_l in (100.5, 0):
        dec_l = evaluate_order(
            port,
            Order("o", "C001", "EQ_CONS_2", Side.BUY, 5, limit_price_minor=bad_l),  # type: ignore[arg-type]
            default_market,
            moderate_profile,
            ruleset,
            instruments,
        )
        assert dec_l.status == GateStatus.REJECT and dec_l.reasons[0].code == "FAIL_CLOSED_ERROR"


def test_zero_nav_boundaries(
    ruleset: RuleSet, instruments, default_market, moderate_profile
) -> None:
    # [032, 040, 046, 052, 062, 100] nav == 0 must breach / fail closed
    zero_port = Portfolio("C001", cash_minor=0)
    dec = evaluate_order(
        zero_port, Order("o", "C001", "EQ_CONS_2", Side.BUY, 5), default_market, moderate_profile, ruleset, instruments
    )
    assert dec.status == GateStatus.REJECT
    assert dec.reasons[0].code == "NON_POSITIVE_NAV"

    for rule in (
        InstrumentTradableRule("it", {}),
        LotSizeRule("ls", {}),
        LiquidityAdvRule("la", {"max_adv_bps": 1000, "soft_trigger_bps": 9000}),
        DailyTurnoverRule("t", {"max_daily_turnover_bps": 1000, "soft_trigger_bps": 9000}),
        MinCashBufferRule("c", {"min_cash_bps": 500, "soft_trigger_bps": 9000}),
        MaxPositionWeightRule("p", {"max_position_bps": 1000, "soft_trigger_bps": 9000}),
        MaxSectorWeightRule("s", {"max_sector_bps": 2000, "soft_trigger_bps": 9000}),
        AssetClassBandRule("b", {"asset_class": "EQUITY", "min_bps": 1000, "max_bps": 5000, "soft_trigger_bps": 9000}),
    ):
        if rule.is_trade_only:
            ev_clean = rule.evaluate(RuleContext(Portfolio("C001", 100_000), default_market, moderate_profile, instruments))
            assert ev_clean == RuleEvaluation(rule.rule_id, False, False, 0)
        if not rule.is_trade_only:
            ev = rule.evaluate(RuleContext(zero_port, default_market, moderate_profile, instruments))
            assert ev.hard_breach is True


def test_rules_killable_boundary_mutants(
    ruleset: RuleSet, instruments, default_market, moderate_profile
) -> None:
    from pms.compliance.rules import InstrumentTradableRule, SuitabilityRule

    # [003] RuleEvaluation negative excess with hard_breach=False still raises ValueError
    with pytest.raises(ValueError):
        RuleEvaluation("r", False, False, -1)

    # [009, 010] _require_int_param default minimum=0
    assert _require_int_param({"x": 0}, "x") == 0
    with pytest.raises(ValueError):
        _require_int_param({"x": -1}, "x")

    # [032, 041] InstrumentTradableRule and LotSizeRule on unknown symbol directly
    p_cash = Portfolio("C001", cash_minor=100_000)
    unk_ord = Order("u1", "C001", "UNKNOWN_XYZ", Side.BUY, 5)
    ev_it_unk = InstrumentTradableRule("it", {}).evaluate(RuleContext(p_cash, default_market, moderate_profile, instruments, order=unk_ord))
    assert ev_it_unk.hard_breach and ev_it_unk.excess == 1
    ev_ls_unk = LotSizeRule("ls", {}).evaluate(RuleContext(p_cash, default_market, moderate_profile, instruments, order=unk_ord))
    assert ev_ls_unk.hard_breach and ev_ls_unk.excess == 1

    # [062] LimitPriceRule accepts exact positive boundary limit_price_minor == 1
    lim_sell = Order("lim1", "C001", "EQ_CONS_2", Side.SELL, 5, limit_price_minor=1)
    sell_fill = FillEstimate("EQ_CONS_2", Side.SELL, 5, 7500, 7496, 37480, 100, 37380)
    assert not LimitPriceRule("lp", {}).evaluate(RuleContext(p_cash, default_market, moderate_profile, instruments, lim_sell, sell_fill)).hard_breach

    # [084] LiquidityAdvRule allows adv == 1 when 1 share is within max_adv_bps=10000
    mkt_adv1 = replace(default_market, adv_shares={**default_market.adv_shares, "EQ_CONS_2": 1})
    p_adv1 = Portfolio("C001", 100_000, day_turnover_minor=0, last_trade_day=0, day_symbol_shares=(("EQ_CONS_2", 1),))
    prof_adv100 = replace(moderate_profile, max_adv_bps=10_000)
    ev_adv1 = LiquidityAdvRule("la", {"max_adv_bps": 10_000, "soft_trigger_bps": 9000}).evaluate(
        RuleContext(p_adv1, mkt_adv1, prof_adv100, instruments, order=Order("o", "C001", "EQ_CONS_2", Side.BUY, 1))
    )
    assert not ev_adv1.hard_breach

    # [093, 111, 115, 131, 210, 215] Soft triggers at minimal boundary eff_bps == 1 and turnover == 1
    mkt_adv10k = replace(default_market, adv_shares={**default_market.adv_shares, "EQ_CONS_2": 10_000})
    p_adv_s1 = Portfolio("C001", 100_000, day_turnover_minor=0, last_trade_day=0, day_symbol_shares=(("EQ_CONS_2", 1),))
    assert LiquidityAdvRule("la1", {"max_adv_bps": 1, "soft_trigger_bps": 9000}).evaluate(
        RuleContext(p_adv_s1, mkt_adv10k, replace(moderate_profile, max_adv_bps=1), instruments, order=Order("o", "C001", "EQ_CONS_2", Side.BUY, 1))
    ).soft_trigger is True

    p_to_s1 = Portfolio("C001", 1_000_000, day_turnover_minor=90, last_trade_day=0)
    assert DailyTurnoverRule("dt1", {"max_daily_turnover_bps": 1, "soft_trigger_bps": 9000}).evaluate(
        RuleContext(p_to_s1, default_market, replace(moderate_profile, max_daily_turnover_bps=1), instruments)
    ).soft_trigger is True
    p_to_one = Portfolio("C001", 1, day_turnover_minor=1, last_trade_day=0)
    assert DailyTurnoverRule("dt_1", {"max_daily_turnover_bps": 10_000, "soft_trigger_bps": 9000}).evaluate(
        RuleContext(p_to_one, default_market, replace(moderate_profile, max_daily_turnover_bps=10_000), instruments)
    ).soft_trigger is True

    # [131] MinCashBufferRule soft trigger when eff_bps == 1
    p_cash_s1 = Portfolio("C001", cash_minor=1, positions=(("EQ_CONS_2", Position("EQ_CONS_2", 1, 7500)),))
    # NAV = 7501 -> eff_bps=1 -> cash=1 >= 0.7501, 1*9000=9000 > 7501 -> use cash=1, nav=10_000 -> 1*9000 <= 10_000*1 -> soft True!
    mkt_p10k = replace(default_market, prices_minor={**default_market.prices_minor, "EQ_CONS_2": 9_999})
    assert MinCashBufferRule("mc1", {"min_cash_bps": 1, "soft_trigger_bps": 9000}).evaluate(
        RuleContext(p_cash_s1, mkt_p10k, replace(moderate_profile, min_cash_bps=1), instruments)
    ).soft_trigger is True

    # [210, 215] AssetClassBandRule soft_upper when max_bps == 1 and soft_lower when min_bps == 1
    mkt_1m = replace(default_market, prices_minor={**default_market.prices_minor, "GLD_ETF_1": 100})
    p_band_s1 = Portfolio("C001", cash_minor=999_900, positions=(("GLD_ETF_1", Position("GLD_ETF_1", 1, 100)),))
    prof_noband = replace(moderate_profile, asset_bands=())
    assert AssetClassBandRule("bu1", {"asset_class": "GOLD", "min_bps": 0, "max_bps": 1, "soft_trigger_bps": 9000}).evaluate(
        RuleContext(p_band_s1, mkt_1m, prof_noband, instruments)
    ).soft_trigger is True
    assert AssetClassBandRule("bl1", {"asset_class": "GOLD", "min_bps": 1, "max_bps": 100, "soft_trigger_bps": 9000}).evaluate(
        RuleContext(p_band_s1, mkt_1m, prof_noband, instruments)
    ).soft_trigger is True

    # [102, 124, 142, 164, 192] nav == 1 minor unit is valid positive NAV
    p_nav1 = Portfolio("C001", cash_minor=1)
    assert not DailyTurnoverRule("t1", {"max_daily_turnover_bps": 1000, "soft_trigger_bps": 9000}).evaluate(RuleContext(p_nav1, default_market, moderate_profile, instruments)).hard_breach
    assert not MinCashBufferRule("c1", {"min_cash_bps": 0, "soft_trigger_bps": 9000}).evaluate(RuleContext(p_nav1, default_market, replace(moderate_profile, min_cash_bps=0), instruments)).hard_breach
    assert not MaxPositionWeightRule("p1", {"max_position_bps": 1000, "soft_trigger_bps": 9000}).evaluate(RuleContext(p_nav1, default_market, moderate_profile, instruments)).hard_breach
    assert not MaxSectorWeightRule("s1", {"max_sector_bps": 1000, "soft_trigger_bps": 9000}).evaluate(RuleContext(p_nav1, default_market, moderate_profile, instruments)).hard_breach
    assert not AssetClassBandRule("b1", {"asset_class": "EQUITY", "min_bps": 0, "max_bps": 10000, "soft_trigger_bps": 9000}).evaluate(RuleContext(p_nav1, default_market, prof_noband, instruments)).hard_breach

    # [149, 155, 169, 180, 201] 1-share position triggers MaxPositionWeight, MaxSectorWeight, AssetClassBand, plus exact total_excess == 1
    mkt_1minor = replace(default_market, prices_minor={**default_market.prices_minor, "EQ_CONS_2": 100, "EQ_TECH_1": 1})
    p_1sh = Portfolio("C001", cash_minor=0, positions=(("EQ_CONS_2", Position("EQ_CONS_2", 1, 100)),))
    assert MaxPositionWeightRule("p_1sh", {"max_position_bps": 5000, "soft_trigger_bps": 9000}).evaluate(RuleContext(p_1sh, mkt_1minor, replace(moderate_profile, max_position_bps=5000), instruments)).hard_breach is True
    assert MaxSectorWeightRule("s_1sh", {"max_sector_bps": 5000, "soft_trigger_bps": 9000}).evaluate(RuleContext(p_1sh, mkt_1minor, replace(moderate_profile, max_sector_bps=5000), instruments)).hard_breach is True
    assert not AssetClassBandRule("b_1sh", {"asset_class": "EQUITY", "min_bps": 5000, "max_bps": 10000, "soft_trigger_bps": 9000}).evaluate(RuleContext(p_1sh, mkt_1minor, prof_noband, instruments)).hard_breach

    p_ex1 = Portfolio("C001", cash_minor=9_998, positions=(("EQ_TECH_1", Position("EQ_TECH_1", 1, 1)),))
    assert MaxPositionWeightRule("p_ex1", {"max_position_bps": 1, "soft_trigger_bps": 9000}).evaluate(RuleContext(p_ex1, mkt_1minor, replace(moderate_profile, max_position_bps=1), instruments)).excess == Fraction(1, 9_999 * 10_000)
    assert MaxSectorWeightRule("s_ex1", {"max_sector_bps": 1, "soft_trigger_bps": 9000}).evaluate(RuleContext(p_ex1, mkt_1minor, replace(moderate_profile, max_sector_bps=1), instruments)).excess == Fraction(1, 9_999 * 10_000)

    # [195] AssetClassBandRule invalid effective band returns hard_breach=True, excess=1
    prof_badband = replace(moderate_profile, asset_bands=((AssetClass.EQUITY, AssetBand(0, 1000)),))
    ev_badband = AssetClassBandRule("b_bad", {"asset_class": "EQUITY", "min_bps": 2000, "max_bps": 5000, "soft_trigger_bps": 9000}).evaluate(
        RuleContext(p_1sh, mkt_1minor, prof_badband, instruments)
    )
    assert ev_badband.hard_breach and ev_badband.excess == 1

    # [224, 226..228, 231, 247, 249..251, 255] 1-share/1-minor excluded & unsuitable + 0-qty skipped in breached_items
    p_excl_1 = Portfolio(
        "C001",
        cash_minor=10_000,
        positions=(
            ("EQ_CONS_2", Position("EQ_CONS_2", 0, 0)),
            ("EQ_TECH_1", Position("EQ_TECH_1", 1, 1)),
        ),
    )
    ev_ex1 = ExclusionsRule("ex", {"excluded_symbols": ["EQ_CONS_2", "EQ_TECH_1"]}).evaluate(
        RuleContext(p_excl_1, mkt_1minor, moderate_profile, instruments)
    )
    assert ev_ex1.hard_breach and ev_ex1.excess == 1 and ev_ex1.breached_items == frozenset({"EQ_TECH_1"})

    ev_su1 = SuitabilityRule("su", {"default_max_risk": 1, "horizon_caps": []}).evaluate(
        RuleContext(p_excl_1, mkt_1minor, moderate_profile, instruments)
    )
    assert ev_su1.hard_breach and ev_su1.excess == 1 and ev_su1.breached_items == frozenset({"EQ_TECH_1"})

    # [244, 245] Non-monotonic horizon_caps sorts by pair[0] (max_horizon_exclusive), NOT pair[1]
    suit_nonmono = SuitabilityRule(
        "su_nm",
        {
            "default_max_risk": 5,
            "horizon_caps": [
                {"max_horizon_exclusive": 4, "max_risk": 2},
                {"max_horizon_exclusive": 2, "max_risk": 4},
            ],
        },
    )
    assert suit_nonmono.effective_max_risk(replace(moderate_profile, horizon_years=1, risk_tolerance=5, max_risk_rating=5)) == 4
    assert suit_nonmono.effective_max_risk(replace(moderate_profile, horizon_years=3, risk_tolerance=5, max_risk_rating=5)) == 2


def test_exact_limit_and_excess_boundaries_for_every_rule(
    instruments, default_market, moderate_profile
) -> None:
    # [019, 020, 023, 024] LimitPriceRule exact BUY/SELL boundaries & exact excess
    lim_rule = LimitPriceRule("limit_price", {})
    buy_ord = Order("b", "C001", "EQ_CONS_2", Side.BUY, 5, limit_price_minor=7504)
    buy_fill = FillEstimate("EQ_CONS_2", Side.BUY, 5, 7500, 7504, 37520, 100, -37620)
    assert not lim_rule.evaluate(RuleContext(Portfolio("C001", 100_000), default_market, moderate_profile, instruments, buy_ord, buy_fill)).hard_breach
    ev_b = lim_rule.evaluate(RuleContext(Portfolio("C001", 100_000), default_market, moderate_profile, instruments, replace(buy_ord, limit_price_minor=7503), buy_fill))
    assert ev_b.hard_breach and ev_b.excess == 1

    sell_ord = Order("s", "C001", "EQ_CONS_2", Side.SELL, 5, limit_price_minor=7496)
    sell_fill = FillEstimate("EQ_CONS_2", Side.SELL, 5, 7500, 7496, 37480, 100, 37380)
    assert not lim_rule.evaluate(RuleContext(Portfolio("C001", 100_000), default_market, moderate_profile, instruments, sell_ord, sell_fill)).hard_breach
    ev_s = lim_rule.evaluate(RuleContext(Portfolio("C001", 100_000), default_market, moderate_profile, instruments, replace(sell_ord, limit_price_minor=7497), sell_fill))
    assert ev_s.hard_breach and ev_s.excess == 1

    # [028, 029, 030, 031] LiquidityAdvRule exact excess & soft triggers (at 90%, below, and eff_bps==0)
    adv_rule = LiquidityAdvRule("adv", {"max_adv_bps": 1000, "soft_trigger_bps": 9000})
    # EQ_CONS_2 adv=65000, moderate max_adv_bps=900 -> cap=5850, 90% soft=5265
    p_adv_soft = Portfolio("C001", 1_000_000, day_turnover_minor=0, last_trade_day=0, day_symbol_shares=(("EQ_CONS_2", 5265),))
    ev_adv_s = adv_rule.evaluate(RuleContext(p_adv_soft, default_market, moderate_profile, instruments, order=Order("o", "C001", "EQ_CONS_2", Side.BUY, 5)))
    assert not ev_adv_s.hard_breach and ev_adv_s.soft_trigger is True

    p_adv_below = Portfolio("C001", 1_000_000, day_turnover_minor=0, last_trade_day=0, day_symbol_shares=(("EQ_CONS_2", 5264),))
    ev_adv_b = adv_rule.evaluate(RuleContext(p_adv_below, default_market, moderate_profile, instruments, order=Order("o", "C001", "EQ_CONS_2", Side.BUY, 5)))
    assert not ev_adv_b.hard_breach and ev_adv_b.soft_trigger is False

    zero_adv_prof = replace(moderate_profile, max_adv_bps=0)
    p_zero = Portfolio("C001", 1_000_000, day_turnover_minor=0, last_trade_day=0, day_symbol_shares=(("EQ_CONS_2", 0),))
    ev_adv_z = adv_rule.evaluate(RuleContext(p_zero, default_market, zero_adv_prof, instruments, order=Order("o", "C001", "EQ_CONS_2", Side.BUY, 5)))
    assert not ev_adv_z.hard_breach and ev_adv_z.soft_trigger is False

    p_adv_over = Portfolio("C001", 1_000_000, day_turnover_minor=0, last_trade_day=0, day_symbol_shares=(("EQ_CONS_2", 5851),))
    ev_adv_o = adv_rule.evaluate(RuleContext(p_adv_over, default_market, moderate_profile, instruments, order=Order("o", "C001", "EQ_CONS_2", Side.BUY, 5)))
    assert ev_adv_o.hard_breach and ev_adv_o.excess == 5851 * 10_000 - 65_000 * 900

    # [033..039] DailyTurnoverRule exact limit, +1 minor, soft trigger, zero turnover, zero cap
    turn_rule = DailyTurnoverRule("turn", {"max_daily_turnover_bps": 2000, "soft_trigger_bps": 9000})
    # NAV = 100_000, eff_bps=1800 -> exact cap=18_000, soft=16_200
    ev_t_at = turn_rule.evaluate(RuleContext(Portfolio("C001", 100_000, day_turnover_minor=18_000, last_trade_day=0), default_market, moderate_profile, instruments))
    assert not ev_t_at.hard_breach and ev_t_at.soft_trigger is True
    ev_t_over = turn_rule.evaluate(RuleContext(Portfolio("C001", 100_000, day_turnover_minor=18_001, last_trade_day=0), default_market, moderate_profile, instruments))
    assert ev_t_over.hard_breach and ev_t_over.excess == 10_000
    ev_t_soft_at = turn_rule.evaluate(RuleContext(Portfolio("C001", 100_000, day_turnover_minor=16_200, last_trade_day=0), default_market, moderate_profile, instruments))
    assert not ev_t_soft_at.hard_breach and ev_t_soft_at.soft_trigger is True
    ev_t_soft_below = turn_rule.evaluate(RuleContext(Portfolio("C001", 100_000, day_turnover_minor=16_199, last_trade_day=0), default_market, moderate_profile, instruments))
    assert not ev_t_soft_below.hard_breach and ev_t_soft_below.soft_trigger is False
    ev_t_zero_to = turn_rule.evaluate(RuleContext(Portfolio("C001", 100_000, day_turnover_minor=0, last_trade_day=0), default_market, replace(moderate_profile, max_daily_turnover_bps=0), instruments))
    assert not ev_t_zero_to.hard_breach and ev_t_zero_to.soft_trigger is False
    # [037] eff_bps == 0 with turnover > 0 must hard_breach (and when checked directly, soft_trigger False if not breached)
    turn_zero_rule = DailyTurnoverRule("tz", {"max_daily_turnover_bps": 0, "soft_trigger_bps": 9000})
    ev_t_zcap = turn_zero_rule.evaluate(RuleContext(Portfolio("C001", 100_000, day_turnover_minor=0, last_trade_day=0), default_market, replace(moderate_profile, max_daily_turnover_bps=0), instruments))
    assert not ev_t_zcap.hard_breach and ev_t_zcap.soft_trigger is False
    # Specifically test eff_bps == 0 with turnover > 0 when max_daily_turnover_bps=0 -> hard_breach True (not soft-only):
    ev_t_zcap_pos = turn_zero_rule.evaluate(RuleContext(Portfolio("C001", 100_000, day_turnover_minor=1, last_trade_day=0), default_market, replace(moderate_profile, max_daily_turnover_bps=0), instruments))
    assert ev_t_zcap_pos.hard_breach is True
    #Wait: to kill eff_bps > 0 -> eff_bps >= 0 in line 301 directly, call when hard_breach is False? No, if eff_bps==0 and turnover>0, lhs>rhs always!
    # Wait: rhs=0, lhs=turnover*10000 > 0 always returns at line 293! So when line 301 is reached with eff_bps == 0, turnover MUST be 0!
    ev_t_zero_cap = turn_rule.evaluate(RuleContext(Portfolio("C001", 100_000, day_turnover_minor=0, last_trade_day=0), default_market, moderate_profile, instruments))
    assert not ev_t_zero_cap.hard_breach and ev_t_zero_cap.soft_trigger is False

    # [041, 043, 044, 045] MinCashBufferRule exact floor, -1 minor, soft boundary, zero floor
    cash_rule = MinCashBufferRule("cash", {"min_cash_bps": 300, "soft_trigger_bps": 9000})
    # NAV = 900_000 (use cash=45_000 + BD_SOV_SHORT 855_000? Use 100% cash=900_000 -> 100% cash)
    # Use NAV = 900_000 with cash = 45_000 (5.00% = 500 bps) -> BD_SOV_SHORT=85 qty (850_000) + EQ_CONS_2=0? 85*10000=850k + 50k? Wait: 900_000 nav:
    # 5% of 900_000 = 45_000; soft trigger at cash * 9000 <= 900_000 * 500 -> cash <= 50_000
    p_cash_at = Portfolio("C001", 45_000, positions=(("BD_SOV_SHORT", Position("BD_SOV_SHORT", 85, 850_000)), ("GLD_ETF_1", Position("GLD_ETF_1", 1, 5_000))))
    # NAV = 45000 + 850000 + 6200 = 901200 -> adjust cash to 45060? Use GLD_ETF_1 price 6200: 100*6200=620k, BD_SOV_SHORT 33*10000=330k -> 950k + 50k cash = 1_000_000!
    p_1m_at = Portfolio("C001", 50_000, positions=(("BD_SOV_SHORT", Position("BD_SOV_SHORT", 33, 330_000)), ("GLD_ETF_1", Position("GLD_ETF_1", 100, 620_000))))
    assert p_1m_at.nav_minor(default_market.prices_minor) == 1_000_000
    assert not cash_rule.evaluate(RuleContext(p_1m_at, default_market, moderate_profile, instruments)).hard_breach
    p_1m_under = Portfolio("C001", 49_999, positions=p_1m_at.positions)
    assert cash_rule.evaluate(RuleContext(p_1m_under, default_market, moderate_profile, instruments)).hard_breach
    # Soft boundary: 500/0.9% on NAV=900_000 -> cash=50_000 (50_000 * 9000 == 900_000 * 500)
    # Build NAV=900_000: cash=50_000 + BD_SOV_SHORT 85 qty (850_000) -> 900_000!
    p_900k_soft = Portfolio("C001", 50_000, positions=(("BD_SOV_SHORT", Position("BD_SOV_SHORT", 85, 850_000)),))
    assert p_900k_soft.nav_minor(default_market.prices_minor) == 900_000
    assert cash_rule.evaluate(RuleContext(p_900k_soft, default_market, moderate_profile, instruments)).soft_trigger is True
    # One more cash + price adjusted? NAV=900_000 is fixed if cash=50_001 -> nav=900_001 -> 50001*9000 = 450_009_000 > 900_001*500 = 450_000_500 -> False!
    p_900k_above = Portfolio("C001", 50_001, positions=p_900k_soft.positions)
    assert cash_rule.evaluate(RuleContext(p_900k_above, default_market, moderate_profile, instruments)).soft_trigger is False
    # Zero floor: eff_bps == 0 -> soft_trigger False even if cash=0
    zero_cash_rule = MinCashBufferRule("cz", {"min_cash_bps": 0, "soft_trigger_bps": 9000})
    assert zero_cash_rule.evaluate(RuleContext(Portfolio("C001", 0, positions=p_900k_soft.positions), default_market, replace(moderate_profile, min_cash_bps=0), instruments)).soft_trigger is False

    # [048, 049, 050] MaxPositionWeightRule exact cap, +1 unit, exact soft, exact excess
    pos_rule = MaxPositionWeightRule("pos", {"max_position_bps": 1400, "soft_trigger_bps": 9000})
    # NAV=1_000_000, cap=140_000 (14 * BD_SOV_SHORT=140_000), soft=126_000 (EQ_TECH_1=24_000? Use price=10_000, 14 shares=140_000)
    # Wait: soft 90% of 14% = 12.6%. With NAV=1_000_000 and GLD_ETF_1=6200: 14 shares BD_SOV_SHORT = 140_000 (exact 14.00%)!
    p_pos_at = Portfolio("C001", 860_000, positions=(("BD_SOV_SHORT", Position("BD_SOV_SHORT", 14, 140_000)),))
    ev_pa = pos_rule.evaluate(RuleContext(p_pos_at, default_market, moderate_profile, instruments))
    assert not ev_pa.hard_breach and ev_pa.soft_trigger is True
    p_pos_over = Portfolio("C001", 850_000, positions=(("BD_SOV_SHORT", Position("BD_SOV_SHORT", 15, 150_000)),))
    ev_po = pos_rule.evaluate(RuleContext(p_pos_over, default_market, moderate_profile, instruments))
    assert ev_po.hard_breach and ev_po.excess == Fraction(150_000 * 10_000 - 1_000_000 * 1400, 1_000_000 * 10_000)
    # Exact soft 90%: cash=874_000 + 126_000 -> price=6300*20=126_000? Use custom market price 126_000 for BD_SOV_SHORT:
    mkt_126 = replace(default_market, prices_minor={**default_market.prices_minor, "BD_SOV_SHORT": 12_600})
    p_pos_soft = Portfolio("C001", 874_000, positions=(("BD_SOV_SHORT", Position("BD_SOV_SHORT", 10, 126_000)),))
    assert pos_rule.evaluate(RuleContext(p_pos_soft, mkt_126, moderate_profile, instruments)).soft_trigger is True
    p_pos_below = Portfolio("C001", 874_001, positions=p_pos_soft.positions)  # 126k / 1_000_001 < 12.6%
    assert pos_rule.evaluate(RuleContext(p_pos_below, mkt_126, moderate_profile, instruments)).soft_trigger is False

    # [055, 056, 057] MaxSectorWeightRule exact cap, over cap exact excess, exact soft
    sec_rule = MaxSectorWeightRule("sec", {"max_sector_bps": 3200, "soft_trigger_bps": 9000})
    # NAV=1_000_000, cap=320_000 (32%), soft=288_000 (28.8%)
    p_sec_at = Portfolio("C001", 680_000, positions=(("BD_SOV_SHORT", Position("BD_SOV_SHORT", 32, 320_000)),))
    ev_sa = sec_rule.evaluate(RuleContext(p_sec_at, default_market, moderate_profile, instruments))
    assert not ev_sa.hard_breach and ev_sa.soft_trigger is True
    p_sec_over = Portfolio("C001", 670_000, positions=(("BD_SOV_SHORT", Position("BD_SOV_SHORT", 33, 330_000)),))
    ev_so = sec_rule.evaluate(RuleContext(p_sec_over, default_market, moderate_profile, instruments))
    assert ev_so.hard_breach and ev_so.excess == Fraction(100, 10_000)
    mkt_144 = replace(default_market, prices_minor={**default_market.prices_minor, "BD_SOV_SHORT": 14_400})
    p_sec_soft = Portfolio("C001", 712_000, positions=(("BD_SOV_SHORT", Position("BD_SOV_SHORT", 20, 288_000)),))
    assert sec_rule.evaluate(RuleContext(p_sec_soft, mkt_144, moderate_profile, instruments)).soft_trigger is True
    p_sec_below = Portfolio("C001", 712_001, positions=p_sec_soft.positions)
    assert sec_rule.evaluate(RuleContext(p_sec_below, mkt_144, moderate_profile, instruments)).soft_trigger is False

    # [067..076] AssetClassBandRule exact min/max, exact excess, upper/lower soft boundaries, zero max/min
    band_rule = AssetClassBandRule("b_eq", {"asset_class": "EQUITY", "min_bps": 0, "max_bps": 8500, "soft_trigger_bps": 9000})
    # moderate EQUITY band [3500, 6000]. NAV=1_000_000 -> min=350k, max=600k, soft_upper=540k, soft_lower=350k/0.9
    mkt_10k = replace(default_market, prices_minor={**default_market.prices_minor, "EQ_CONS_2": 10_000})
    p_eq_max = Portfolio("C001", 400_000, positions=(("EQ_CONS_2", Position("EQ_CONS_2", 60, 600_000)),))
    assert not band_rule.evaluate(RuleContext(p_eq_max, mkt_10k, moderate_profile, instruments)).hard_breach
    p_eq_over = Portfolio("C001", 390_000, positions=(("EQ_CONS_2", Position("EQ_CONS_2", 61, 610_000)),))
    ev_eo = band_rule.evaluate(RuleContext(p_eq_over, mkt_10k, moderate_profile, instruments))
    assert ev_eo.hard_breach and ev_eo.excess == Fraction(100, 10_000)
    p_eq_under = Portfolio("C001", 660_000, positions=(("EQ_CONS_2", Position("EQ_CONS_2", 34, 340_000)),))
    ev_eu = band_rule.evaluate(RuleContext(p_eq_under, mkt_10k, moderate_profile, instruments))
    assert ev_eu.hard_breach and ev_eu.excess == Fraction(100, 10_000)

    # Upper soft exact 540_000 / 1_000_000 vs 540_000 / 1_000_001
    p_eq_su = Portfolio("C001", 460_000, positions=(("EQ_CONS_2", Position("EQ_CONS_2", 54, 540_000)),))
    assert band_rule.evaluate(RuleContext(p_eq_su, mkt_10k, moderate_profile, instruments)).soft_trigger is True
    p_eq_mid = Portfolio("C001", 550_000, positions=(("EQ_CONS_2", Position("EQ_CONS_2", 45, 450_000)),))
    assert band_rule.evaluate(RuleContext(p_eq_mid, mkt_10k, moderate_profile, instruments)).soft_trigger is False
    # Lower soft exact: val=350_000, nav=900_000 -> 350k * 9000 == 900k * 3500
    p_eq_sl = Portfolio("C001", 550_000, positions=(("EQ_CONS_2", Position("EQ_CONS_2", 35, 350_000)),))
    assert band_rule.evaluate(RuleContext(p_eq_sl, mkt_10k, moderate_profile, instruments)).soft_trigger is True
    p_eq_sl_above = Portfolio("C001", 549_999, positions=p_eq_sl.positions)  # 350000 / 899999 > 3500/9000 -> False
    assert band_rule.evaluate(RuleContext(p_eq_sl_above, mkt_10k, moderate_profile, instruments)).soft_trigger is False
    # Zero max band -> soft_upper False; zero min band -> soft_lower False; [061] max_bps == 10_000 allowed, 10_001 rejected
    full_band = AssetClassBandRule("b_full", {"asset_class": "EQUITY", "min_bps": 0, "max_bps": 10_000, "soft_trigger_bps": 9000})
    assert full_band.max_bps == 10_000
    with pytest.raises(ValueError):
        AssetClassBandRule("b_bad", {"asset_class": "EQUITY", "min_bps": 0, "max_bps": 10_001, "soft_trigger_bps": 9000})
    zero_band_prof = replace(moderate_profile, asset_bands=((AssetClass.EQUITY, AssetBand(0, 0)),))
    assert band_rule.evaluate(RuleContext(Portfolio("C001", 100_000), mkt_10k, zero_band_prof, instruments)).soft_trigger is False

    # [077, 078] ExclusionsRule independent branches (global symbol, client symbol, global sector, client sector)
    ex_sym_global = ExclusionsRule("ex", {"excluded_symbols": ["EQ_FIN_1"], "excluded_sectors": []})
    assert ex_sym_global.is_excluded(instruments["EQ_FIN_1"], moderate_profile) is True
    ex_sec_global = ExclusionsRule("ex", {"excluded_symbols": [], "excluded_sectors": ["TECH"]})
    assert ex_sec_global.is_excluded(instruments["EQ_TECH_1"], moderate_profile) is True
    prof_sym = replace(moderate_profile, excluded_symbols=frozenset({"GLD_ETF_1"}))
    assert ExclusionsRule("ex", {}).is_excluded(instruments["GLD_ETF_1"], prof_sym) is True


def test_cure_monotonicity_exact_tie_mutants(
    ruleset: RuleSet, instruments, default_market, moderate_profile
) -> None:
    # [107] Two breached rules: selling EQ_HLTH_1 cures max_position_weight while leaving exclusions excess UNCHANGED (post == pre)
    # Wait: exclusions excess is qty * price of excluded holding (BD_SOV_SHORT excluded below), independent of NAV!
    prof_excl = replace(moderate_profile, excluded_symbols=frozenset({"BD_SOV_SHORT"}))
    # Portfolio: BD_SOV_SHORT (excluded, qty=10 -> 100k), EQ_HLTH_1 overweight (160 -> 3.36M), EQ_CONS_2 (180 -> 1.35M),
    # EQ_FIN_1 (80 -> 1.28M), BD_SOV_MED (200 -> 2.1M), cash=1.81M -> NAV=10.0M
    port = Portfolio(
        "C001",
        cash_minor=1_810_000,
        positions=(
            ("BD_SOV_MED", Position("BD_SOV_MED", 200, 2_100_000)),
            ("BD_SOV_SHORT", Position("BD_SOV_SHORT", 10, 100_000)),
            ("EQ_CONS_2", Position("EQ_CONS_2", 180, 1_350_000)),
            ("EQ_FIN_1", Position("EQ_FIN_1", 80, 1_280_000)),
            ("EQ_HLTH_1", Position("EQ_HLTH_1", 160, 3_360_000)),
        ),
    )
    # Selling 10 EQ_HLTH_1 improves max_position_weight & leaves exclusions excess identical (100_000 == 100_000) -> ALLOW!
    dec_tie_allow = evaluate_order(
        port, Order("tie_ok", "C001", "EQ_HLTH_1", Side.SELL, 10), default_market, prof_excl, ruleset, instruments
    )
    assert dec_tie_allow.status == GateStatus.ALLOW

    # [108] Only exclusions breached (all other rules clean): selling a NON-excluded asset leaves exclusions unchanged (no improvement) -> REJECT!
    port_only_ex = Portfolio(
        "C001",
        cash_minor=1_000_000,
        positions=(
            ("BD_CORP_IG1", Position("BD_CORP_IG1", 120, 1_224_000)),
            ("BD_SOV_MED", Position("BD_SOV_MED", 120, 1_260_000)),
            ("BD_SOV_SHORT", Position("BD_SOV_SHORT", 100, 1_000_000)),  # excluded
            ("EQ_CONS_2", Position("EQ_CONS_2", 180, 1_350_000)),
            ("EQ_FIN_1", Position("EQ_FIN_1", 80, 1_280_000)),
            ("EQ_HLTH_1", Position("EQ_HLTH_1", 60, 1_260_000)),
            ("GLD_ETF_1", Position("GLD_ETF_1", 100, 620_000)),
        ),
    )
    dec_no_imp = evaluate_order(
        port_only_ex, Order("no_imp", "C001", "GLD_ETF_1", Side.SELL, 10), default_market, prof_excl, ruleset, instruments
    )
    assert not dec_no_imp.status == GateStatus.ALLOW
    assert any(r.code == "NO_CURE_IMPROVEMENT" for r in dec_no_imp.reasons)


def test_registry_invariant_exact_detail_texts_and_zero_qty_positions(
    ruleset: RuleSet, instruments, default_market, moderate_profile
) -> None:
    from pms.agents.strategy import build_initial_portfolio
    from pms.compliance.rules import RULE_REGISTRY

    # (c) Registry invariant relied on by gate.py:275 & inspect_portfolio
    assert len(RULE_REGISTRY) > 0
    for name, cls in RULE_REGISTRY.items():
        if cls.is_trade_only:
            assert cls.allows_cure_trade is False, f"{name} violates is_trade_only => not allows_cure_trade"

    # (a) Exact rejection detail text across all 3 gate branches:
    # Branch 1 (gate.py:253, allows_cure_trade=False): no_shorting & no_negative_cash
    p_clean, _ = build_initial_portfolio(
        "C001", 10_000_000, default_market, moderate_profile, ruleset, instruments
    )
    dec_short = evaluate_order(
        p_clean, Order("det_s", "C001", "EQ_TECH_1", Side.SELL, 1), default_market, moderate_profile, ruleset, instruments
    )
    assert dec_short.status == GateStatus.REJECT
    r_short = next(r for r in dec_short.reasons if r.rule_id == "no_shorting")
    assert r_short.detail == "Short positions detected: EQ_TECH_1"

    dec_neg = evaluate_order(
        p_clean, Order("det_n", "C001", "EQ_CONS_2", Side.BUY, 500), default_market, moderate_profile, ruleset, instruments
    )
    assert dec_neg.status == GateStatus.REJECT
    r_neg = next(r for r in dec_neg.reasons if r.rule_id == "no_negative_cash")
    assert r_neg.detail.startswith("Negative cash balance: ")

    # Branch 2 (gate.py:268, normal mode allows_cure_trade=True): min_cash_buffer
    r_cash = next(r for r in dec_neg.reasons if r.rule_id == "min_cash_buffer")
    assert "below 500 bps of NAV" in r_cash.detail

    # Branch 3 (gate.py:287, cure mode NEW_BREACH_IN_CURE): band_bond
    p_drift = Portfolio(
        client_id="C001",
        cash_minor=320_000,
        positions=(
            ("BD_SOV_SHORT", Position("BD_SOV_SHORT", 210, 2_100_000)),
            ("EQ_CONS_2", Position("EQ_CONS_2", 240, 1_800_000)),
            ("EQ_FIN_1", Position("EQ_FIN_1", 80, 1_280_000)),
            ("EQ_HLTH_1", Position("EQ_HLTH_1", 160, 3_360_000)),
            ("GLD_ETF_1", Position("GLD_ETF_1", 180, 1_116_000)),
        ),
    )
    dec_cure_new = evaluate_order(
        p_drift, Order("det_cb", "C001", "BD_SOV_SHORT", Side.SELL, 30), default_market, moderate_profile, ruleset, instruments
    )
    assert dec_cure_new.status == GateStatus.REJECT
    r_bond = next(r for r in dec_cure_new.reasons if r.code == "NEW_BREACH_IN_CURE")
    assert r_bond.detail == "BOND weight below min 2000 bps"

    # Zero-quantity Position explicitly constructed produces zero breaches/excess
    p_zero_qty = Portfolio(
        client_id="C001",
        cash_minor=p_clean.cash_minor,
        positions=p_clean.positions + (("EQ_TECH_2", Position("EQ_TECH_2", 0, 0)),),
    )
    rep_z = inspect_portfolio(p_zero_qty, default_market, moderate_profile, ruleset, instruments)
    assert not rep_z.is_breached


@pytest.mark.parametrize(
    "factory,key,min_val,max_val",
    [
        (lambda p: _require_int_param(p, "x", 0, 100), "x", 0, 100),
        (lambda p: _require_int_param(p, "x", 1, 5), "x", 1, 5),
        (lambda p: _require_int_param(p, "x", 0), "x", 0, None),
        (
            lambda p: LiquidityAdvRule("r", {"max_adv_bps": p["v"], "soft_trigger_bps": 9000}),
            "v",
            0,
            10_000,
        ),
        (
            lambda p: LiquidityAdvRule("r", {"max_adv_bps": 1000, "soft_trigger_bps": p["v"]}),
            "v",
            1,
            10_000,
        ),
        (
            lambda p: DailyTurnoverRule("r", {"max_daily_turnover_bps": p["v"], "soft_trigger_bps": 9000}),
            "v",
            0,
            10_000,
        ),
        (
            lambda p: DailyTurnoverRule("r", {"max_daily_turnover_bps": 2000, "soft_trigger_bps": p["v"]}),
            "v",
            1,
            10_000,
        ),
        (
            lambda p: MinCashBufferRule("r", {"min_cash_bps": p["v"], "soft_trigger_bps": 9000}),
            "v",
            0,
            10_000,
        ),
        (
            lambda p: MinCashBufferRule("r", {"min_cash_bps": 300, "soft_trigger_bps": p["v"]}),
            "v",
            1,
            10_000,
        ),
        (
            lambda p: MaxPositionWeightRule("r", {"max_position_bps": p["v"], "soft_trigger_bps": 9000}),
            "v",
            1,
            10_000,
        ),
        (
            lambda p: MaxPositionWeightRule("r", {"max_position_bps": 1500, "soft_trigger_bps": p["v"]}),
            "v",
            1,
            10_000,
        ),
        (
            lambda p: MaxSectorWeightRule("r", {"max_sector_bps": p["v"], "soft_trigger_bps": 9000}),
            "v",
            1,
            10_000,
        ),
        (
            lambda p: MaxSectorWeightRule("r", {"max_sector_bps": 3500, "soft_trigger_bps": p["v"]}),
            "v",
            1,
            10_000,
        ),
        (
            lambda p: AssetClassBandRule("r", {"asset_class": "EQUITY", "min_bps": p["v"], "max_bps": 10_000, "soft_trigger_bps": 9000}),
            "v",
            0,
            10_000,
        ),
        (
            lambda p: AssetClassBandRule("r", {"asset_class": "EQUITY", "min_bps": 0, "max_bps": p["v"], "soft_trigger_bps": 9000}),
            "v",
            0,
            10_000,
        ),
        (
            lambda p: AssetClassBandRule("r", {"asset_class": "EQUITY", "min_bps": 0, "max_bps": 8500, "soft_trigger_bps": p["v"]}),
            "v",
            1,
            10_000,
        ),
        (
            lambda p: __import__("pms.compliance.rules", fromlist=["SuitabilityRule"]).SuitabilityRule(
                "r", {"default_max_risk": p["v"], "horizon_caps": []}
            ),
            "v",
            1,
            5,
        ),
        (
            lambda p: __import__("pms.compliance.rules", fromlist=["SuitabilityRule"]).SuitabilityRule(
                "r", {"default_max_risk": 5, "horizon_caps": [{"max_horizon_exclusive": p["v"], "max_risk": 3}]}
            ),
            "v",
            1,
            None,
        ),
        (
            lambda p: __import__("pms.compliance.rules", fromlist=["SuitabilityRule"]).SuitabilityRule(
                "r", {"default_max_risk": 5, "horizon_caps": [{"max_horizon_exclusive": 2, "max_risk": p["v"]}]}
            ),
            "v",
            1,
            5,
        ),
        (
            lambda p: RuleSet.from_dict(
                {"version": p["v"], "execution": {"slippage_bps": 5, "fee_bps": 10, "min_fee_minor": 100}, "rules": []}
            ),
            "v",
            1,
            None,
        ),
        (
            lambda p: RuleSet.from_dict(
                {"version": 1, "execution": {"slippage_bps": p["v"], "fee_bps": 10, "min_fee_minor": 100}, "rules": []}
            ),
            "v",
            0,
            10_000,
        ),
        (
            lambda p: RuleSet.from_dict(
                {"version": 1, "execution": {"slippage_bps": 5, "fee_bps": p["v"], "min_fee_minor": 100}, "rules": []}
            ),
            "v",
            0,
            10_000,
        ),
        (
            lambda p: RuleSet.from_dict(
                {"version": 1, "execution": {"slippage_bps": 5, "fee_bps": 10, "min_fee_minor": p["v"]}, "rules": []}
            ),
            "v",
            0,
            None,
        ),
    ],
)
def test_require_int_param_all_call_sites_parametrized(factory, key: str, min_val: int, max_val: int | None) -> None:
    # Valid min boundary
    factory({key: min_val})
    # Invalid min - 1
    with pytest.raises(ValueError):
        factory({key: min_val - 1})
    # Valid/invalid max boundary if bounded
    if max_val is not None:
        factory({key: max_val})
        with pytest.raises(ValueError):
            factory({key: max_val + 1})
    # Invalid types: float, bool, str, None (float rejected by assert_no_floats TypeError or ValueError)
    with pytest.raises((ValueError, TypeError)):
        factory({key: 1.5})
    for bad in (True, "2", None):
        with pytest.raises(ValueError):
            factory({key: bad})


def test_shuffled_horizon_caps_identical_decisions(
    ruleset: RuleSet, instruments, default_market, moderate_profile
) -> None:
    import random

    base_caps = [
        {"max_horizon_exclusive": 2, "max_risk": 2},
        {"max_horizon_exclusive": 4, "max_risk": 3},
        {"max_horizon_exclusive": 7, "max_risk": 4},
    ]
    shuffled = list(base_caps)
    random.Random(123).shuffle(shuffled)
    if shuffled == base_caps:
        shuffled.reverse()

    rs_ordered = ruleset.with_updated_rule(
        "suitability", {"horizon_caps": base_caps, "default_max_risk": 5}
    )
    rs_shuffled = ruleset.with_updated_rule(
        "suitability", {"horizon_caps": shuffled, "default_max_risk": 5}
    )

    port = Portfolio("C001", cash_minor=10_000_000)
    orders = [
        Order("o1", "C001", "EQ_TECH_1", Side.BUY, 10),
        Order("o2", "C001", "EQ_CONS_2", Side.BUY, 20),
        Order("o3", "C001", "BD_SOV_SHORT", Side.BUY, 20),
    ]
    for horizon in (1, 3, 5, 10):
        prof = replace(moderate_profile, horizon_years=horizon, risk_tolerance=5, max_risk_rating=5)
        for order in orders:
            d1 = evaluate_order(port, order, default_market, prof, rs_ordered, instruments)
            d2 = evaluate_order(port, order, default_market, prof, rs_shuffled, instruments)
            assert d1.status == d2.status
            assert d1.reasons == d2.reasons
            assert d1.post_trade_portfolio == d2.post_trade_portfolio
            assert d1.fill == d2.fill


def test_rule_evaluation_and_gate_decision_post_init_invariants() -> None:
    from pms.compliance.gate import GateDecision, GateReason

    # RuleEvaluation: hard_breach <=> excess > 0
    with pytest.raises(ValueError):
        RuleEvaluation("r", True, True, 0)
    with pytest.raises(ValueError):
        RuleEvaluation("r", False, False, 1)
    with pytest.raises(ValueError):
        RuleEvaluation("r", False, False, Fraction(1, 2))

    p = Portfolio("C001", cash_minor=1_000_000)
    fill = FillEstimate("EQ_TECH_1", Side.BUY, 1, 10_000, 10_005, 10_005, 100, -10_105)

    # Valid ALLOW and REJECT
    GateDecision(GateStatus.ALLOW, (), p, fill, "h", False)
    GateDecision(GateStatus.REJECT, (GateReason("C", "r", "d"),), None, None, "h", False)

    # Invalid half-populated or mismatched ALLOW / REJECT
    with pytest.raises(ValueError):
        GateDecision(GateStatus.ALLOW, (), None, fill, "h", False)
    with pytest.raises(ValueError):
        GateDecision(GateStatus.ALLOW, (), p, None, "h", False)
    with pytest.raises(ValueError):
        GateDecision(GateStatus.ALLOW, (), None, None, "h", False)
    with pytest.raises(ValueError):
        GateDecision(GateStatus.REJECT, (GateReason("C", "r", "d"),), p, None, "h", False)
    with pytest.raises(ValueError):
        GateDecision(GateStatus.REJECT, (GateReason("C", "r", "d"),), None, fill, "h", False)
    with pytest.raises(ValueError):
        GateDecision(GateStatus.REJECT, (GateReason("C", "r", "d"),), p, fill, "h", False)


def test_add_14th_rule_via_yaml_and_run_through_gate(
    tmp_path, instruments, default_market, moderate_profile
) -> None:
    from typing import ClassVar
    from pms.compliance.rules import RULE_REGISTRY, ComplianceRule, register_rule

    rule_key = "test_max_order_notional"
    try:
        @register_rule(rule_key)
        class MaxOrderNotionalRule(ComplianceRule):
            is_trade_only: ClassVar[bool] = True
            allows_cure_trade: ClassVar[bool] = False

            def __init__(self, rule_id: str, params: dict) -> None:
                super().__init__(rule_id, params)
                self.max_notional_minor = _require_int_param(params, "max_notional_minor", 1)

            def evaluate(self, ctx: RuleContext) -> RuleEvaluation:
                if ctx.fill is not None and ctx.fill.notional_minor > self.max_notional_minor:
                    excess = ctx.fill.notional_minor - self.max_notional_minor
                    return RuleEvaluation(
                        self.rule_id, True, True, excess, "Order notional exceeds 14th rule cap"
                    )
                return RuleEvaluation(self.rule_id, False, False, 0)

        yaml_text = f"""
version: 1
execution:
  slippage_bps: 5
  fee_bps: 10
  min_fee_minor: 100
rules:
  - id: no_shorting
    type: no_shorting
    params: {{}}
  - id: no_negative_cash
    type: no_negative_cash
    params: {{}}
  - id: max_notional_14th
    type: {rule_key}
    params:
      max_notional_minor: 500000
"""
        yaml_path = tmp_path / "rules_with_14th.yaml"
        yaml_path.write_text(yaml_text, encoding="utf-8")
        rs_14 = RuleSet.from_yaml(yaml_path)

        port = Portfolio("C001", cash_minor=2_000_000)
        # EQ_TECH_1 price = 24_000 + 5bps = 24_012; 10 shares = 240_120 <= 500_000 -> ALLOW
        dec_ok = evaluate_order(
            port, Order("ok14", "C001", "EQ_TECH_1", Side.BUY, 10), default_market, moderate_profile, rs_14, instruments
        )
        assert dec_ok.status == GateStatus.ALLOW
        # 25 shares = 600_300 > 500_000 -> REJECT by 14th rule
        dec_rej = evaluate_order(
            port, Order("rej14", "C001", "EQ_TECH_1", Side.BUY, 25), default_market, moderate_profile, rs_14, instruments
        )
        assert dec_rej.status == GateStatus.REJECT
        assert any(r.rule_id == "max_notional_14th" for r in dec_rej.reasons)
    finally:
        RULE_REGISTRY.pop(rule_key, None)
