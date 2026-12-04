"""Deliberately naive, independent invariant & compliance oracle.

Uses exact Fractions and raw rule dictionaries without importing any code
from `pms.compliance` or `pms.ledger`, serving as an independent ground truth
for property tests and final simulation audits.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any, Mapping

from pms.domain.models import (
    AssetClass,
    ClientProfile,
    Instrument,
    InstrumentStatus,
    MarketSnapshot,
    Order,
    Portfolio,
    Side,
    apply_fill,
    compute_fill,
)
from pms.domain.models import ExecutionConfig


def _check_no_float_obj(obj: Any) -> bool:
    if isinstance(obj, float):
        return False
    if isinstance(obj, dict):
        return all(_check_no_float_obj(k) and _check_no_float_obj(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple, set, frozenset)):
        return all(_check_no_float_obj(x) for x in obj)
    return True


def naive_nav_minor(portfolio: Portfolio, prices: Mapping[str, int]) -> int:
    """Naive sum of cash + sum(qty * price)."""
    total = portfolio.cash_minor
    for sym, pos in portfolio.positions:
        total += pos.quantity * prices[sym]
    return total


def naive_portfolio_breaches(
    portfolio: Portfolio,
    market: MarketSnapshot,
    profile: ClientProfile,
    instruments: Mapping[str, Instrument],
    raw_rules_cfg: dict[str, Any],
) -> tuple[dict[str, Fraction], dict[str, set[str]]]:
    """Independently compute rule_id -> exact Fraction excess (>0 iff breached) and sub-items."""
    assert _check_no_float_obj(raw_rules_cfg), "Float in rules config!"
    nav = naive_nav_minor(portfolio, market.prices_minor)
    breaches: dict[str, Fraction] = {}
    items: dict[str, set[str]] = {}

    for entry in raw_rules_cfg["rules"]:
        rid = entry["id"]
        rtype = entry["type"]
        params = entry.get("params", {})

        if rtype == "no_shorting":
            short_syms = {sym for sym, pos in portfolio.positions if pos.quantity < 0}
            short_sum = sum(-pos.quantity for _, pos in portfolio.positions if pos.quantity < 0)
            if short_sum > 0:
                breaches[rid] = Fraction(short_sum)
                items[rid] = short_syms

        elif rtype == "no_negative_cash":
            if portfolio.cash_minor < 0:
                breaches[rid] = Fraction(-portfolio.cash_minor)

        elif rtype == "daily_turnover":
            eff_bps = min(params["max_daily_turnover_bps"], profile.max_daily_turnover_bps)
            turnover = portfolio.day_turnover_minor if portfolio.last_trade_day == market.day else 0
            if nav <= 0:
                breaches[rid] = Fraction(1)
            else:
                w = Fraction(turnover, nav)
                cap = Fraction(eff_bps, 10_000)
                if w > cap:
                    breaches[rid] = w - cap

        elif rtype == "min_cash_buffer":
            eff_bps = max(params["min_cash_bps"], profile.min_cash_bps)
            if nav <= 0:
                breaches[rid] = Fraction(1)
            else:
                w = Fraction(portfolio.cash_minor, nav)
                floor = Fraction(eff_bps, 10_000)
                if w < floor:
                    breaches[rid] = floor - w

        elif rtype == "max_position_weight":
            eff_bps = min(params["max_position_bps"], profile.max_position_bps)
            if nav <= 0:
                breaches[rid] = Fraction(1)
            else:
                cap = Fraction(eff_bps, 10_000)
                excess = Fraction(0)
                b_syms: set[str] = set()
                for sym, pos in portfolio.positions:
                    if pos.quantity > 0:
                        w = Fraction(pos.quantity * market.prices_minor[sym], nav)
                        if w > cap:
                            excess += w - cap
                            b_syms.add(sym)
                if excess > 0:
                    breaches[rid] = excess
                    items[rid] = b_syms

        elif rtype == "max_sector_weight":
            eff_bps = min(params["max_sector_bps"], profile.max_sector_bps)
            if nav <= 0:
                breaches[rid] = Fraction(1)
            else:
                cap = Fraction(eff_bps, 10_000)
                sec_totals: dict[str, int] = {}
                for sym, pos in portfolio.positions:
                    if pos.quantity > 0:
                        sec = instruments[sym].sector
                        sec_totals[sec] = sec_totals.get(sec, 0) + pos.quantity * market.prices_minor[sym]
                excess = Fraction(0)
                b_secs: set[str] = set()
                for sec, sec_val in sec_totals.items():
                    w = Fraction(sec_val, nav)
                    if w > cap:
                        excess += w - cap
                        b_secs.add(sec)
                if excess > 0:
                    breaches[rid] = excess
                    items[rid] = b_secs

        elif rtype == "asset_class_band":
            ac = AssetClass(params["asset_class"])
            cband = profile.band_for(ac)
            eff_min = max(params["min_bps"], cband.min_bps) if cband else params["min_bps"]
            eff_max = min(params["max_bps"], cband.max_bps) if cband else params["max_bps"]
            if nav <= 0 or eff_min > eff_max:
                breaches[rid] = Fraction(1)
            else:
                val = sum(
                    pos.quantity * market.prices_minor[sym]
                    for sym, pos in portfolio.positions
                    if pos.quantity > 0 and instruments[sym].asset_class == ac
                )
                w = Fraction(val, nav)
                fmin = Fraction(eff_min, 10_000)
                fmax = Fraction(eff_max, 10_000)
                if w < fmin:
                    breaches[rid] = fmin - w
                    items[rid] = {f"{ac.value}:MIN"}
                elif w > fmax:
                    breaches[rid] = w - fmax
                    items[rid] = {f"{ac.value}:MAX"}

        elif rtype == "exclusions":
            ex_sec = set(params.get("excluded_sectors", [])) | set(profile.excluded_sectors)
            ex_sym = set(params.get("excluded_symbols", [])) | set(profile.excluded_symbols)
            bad_syms = {
                sym
                for sym, pos in portfolio.positions
                if pos.quantity > 0 and (sym in ex_sym or instruments[sym].sector in ex_sec)
            }
            bad_val = sum(
                pos.quantity * market.prices_minor[sym]
                for sym, pos in portfolio.positions
                if sym in bad_syms
            )
            if bad_val > 0:
                breaches[rid] = Fraction(bad_val)
                items[rid] = bad_syms

        elif rtype == "suitability":
            cap = min(params["default_max_risk"], profile.risk_tolerance, profile.max_risk_rating)
            for item in sorted(params.get("horizon_caps", []), key=lambda x: x["max_horizon_exclusive"]):
                if profile.horizon_years < item["max_horizon_exclusive"]:
                    cap = min(cap, item["max_risk"])
                    break
            bad_syms = {
                sym
                for sym, pos in portfolio.positions
                if pos.quantity > 0 and instruments[sym].risk_rating > cap
            }
            bad_val = sum(
                pos.quantity * market.prices_minor[sym]
                for sym, pos in portfolio.positions
                if sym in bad_syms
            )
            if bad_val > 0:
                breaches[rid] = Fraction(bad_val)
                items[rid] = bad_syms

    return breaches, items


def oracle_should_allow(
    pre_portfolio: Portfolio,
    order: Order,
    market: MarketSnapshot,
    profile: ClientProfile,
    instruments: Mapping[str, Instrument],
    raw_rules_cfg: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Independently decide whether `order` is compliant using naive Fraction arithmetic."""
    reasons: list[str] = []

    if order.client_id != pre_portfolio.client_id or order.client_id != profile.client_id:
        return False, ["client_mismatch"]
    if order.symbol not in instruments or order.symbol not in market.prices_minor:
        return False, ["unknown_symbol"]
    if not isinstance(order.quantity, int) or isinstance(order.quantity, bool) or order.quantity <= 0:
        return False, ["bad_quantity"]
    if market.statuses.get(order.symbol) != InstrumentStatus.ACTIVE:
        return False, ["not_active"]

    instr = instruments[order.symbol]
    if order.quantity % instr.lot_size != 0:
        reasons.append("lot_size")

    exec_raw = raw_rules_cfg["execution"]
    exec_cfg = ExecutionConfig(
        slippage_bps=exec_raw["slippage_bps"],
        fee_bps=exec_raw["fee_bps"],
        min_fee_minor=exec_raw["min_fee_minor"],
    )
    fill = compute_fill(order, market.prices_minor[order.symbol], exec_cfg)
    if order.limit_price_minor is not None:
        if order.side == Side.BUY and fill.exec_price_minor > order.limit_price_minor:
            reasons.append("limit_price")
        if order.side == Side.SELL and fill.exec_price_minor < order.limit_price_minor:
            reasons.append("limit_price")

    # ADV check
    for entry in raw_rules_cfg["rules"]:
        if entry["type"] == "liquidity_adv":
            eff_adv_bps = min(entry["params"]["max_adv_bps"], profile.max_adv_bps)
            prev_shares = (
                pre_portfolio.day_shares_for(order.symbol, market.day)
                if pre_portfolio.last_trade_day == market.day
                else 0
            )
            if Fraction(prev_shares + order.quantity, market.adv_shares[order.symbol]) > Fraction(
                eff_adv_bps, 10_000
            ):
                reasons.append("liquidity_adv")

        elif entry["type"] == "exclusions" and order.side == Side.BUY:
            ex_sec = set(entry["params"].get("excluded_sectors", [])) | set(profile.excluded_sectors)
            ex_sym = set(entry["params"].get("excluded_symbols", [])) | set(profile.excluded_symbols)
            if instr.symbol in ex_sym or instr.sector in ex_sec:
                reasons.append("excluded_buy")

        elif entry["type"] == "suitability" and order.side == Side.BUY:
            cap = min(
                entry["params"]["default_max_risk"],
                profile.risk_tolerance,
                profile.max_risk_rating,
            )
            for item in sorted(
                entry["params"].get("horizon_caps", []), key=lambda x: x["max_horizon_exclusive"]
            ):
                if profile.horizon_years < item["max_horizon_exclusive"]:
                    cap = min(cap, item["max_risk"])
                    break
            if instr.risk_rating > cap:
                reasons.append("unsuitable_buy")

    pre_nav = naive_nav_minor(pre_portfolio, market.prices_minor)
    if pre_nav <= 0:
        return False, ["non_positive_nav"]

    post_portfolio = apply_fill(pre_portfolio, fill, market.day)

    if any(pos.quantity < 0 for _, pos in post_portfolio.positions):
        reasons.append("no_shorting")
    if post_portfolio.cash_minor < 0:
        reasons.append("no_negative_cash")

    # Daily turnover uses post_nav as denominator (matching DailyTurnoverRule & inspect_portfolio)
    post_nav = naive_nav_minor(post_portfolio, market.prices_minor)
    for entry in raw_rules_cfg["rules"]:
        if entry["type"] == "daily_turnover":
            eff_bps = min(entry["params"]["max_daily_turnover_bps"], profile.max_daily_turnover_bps)
            if post_nav <= 0 or Fraction(post_portfolio.day_turnover_minor, post_nav) > Fraction(eff_bps, 10_000):
                reasons.append("daily_turnover")

    pre_b, pre_items = naive_portfolio_breaches(
        pre_portfolio, market, profile, instruments, raw_rules_cfg
    )
    post_b, post_items = naive_portfolio_breaches(
        post_portfolio, market, profile, instruments, raw_rules_cfg
    )

    # Remove daily_turnover from passive cure check because it's a trade-cap checked against pre_nav above
    pre_b.pop("daily_turnover", None)
    post_b.pop("daily_turnover", None)
    pre_items.pop("daily_turnover", None)
    post_items.pop("daily_turnover", None)

    if not pre_b:
        if post_b:
            reasons.extend(sorted(post_b))
    else:
        improved = False
        for rid, val in post_b.items():
            if rid not in pre_b:
                reasons.append(f"new_breach:{rid}")
            else:
                new_sub = post_items.get(rid, set()) - pre_items.get(rid, set())
                if new_sub:
                    reasons.append(f"new_sub:{rid}:{sorted(new_sub)}")
                if val > pre_b[rid]:
                    reasons.append(f"worsened:{rid}")
        for rid, pre_val in pre_b.items():
            post_val = post_b.get(rid, Fraction(0))
            if post_val < pre_val:
                improved = True
        if not improved:
            reasons.append("no_cure_improvement")

    return len(reasons) == 0, reasons
