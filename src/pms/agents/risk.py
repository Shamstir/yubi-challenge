"""RiskAgent: soft-trigger proactive rebalancer and passive-drift cure proposer."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from pms.agents.base import Agent
from pms.compliance.gate import ComplianceReport
from pms.compliance.rules import (
    AssetClassBandRule,
    DailyTurnoverRule,
    ExclusionsRule,
    LiquidityAdvRule,
    MaxPositionWeightRule,
    MaxSectorWeightRule,
    MinCashBufferRule,
    RuleSet,
    SuitabilityRule,
)
from pms.domain.models import (
    AssetClass,
    ClientProfile,
    Instrument,
    InstrumentStatus,
    MarketSnapshot,
    Order,
    Portfolio,
    Side,
)
from pms.domain.money import BPS_SCALE


def _effective_limits(profile: ClientProfile, ruleset: RuleSet) -> dict[str, int]:
    """Compute effective integer limits across global ruleset and client profile."""
    eff = {
        "min_cash_bps": profile.min_cash_bps,
        "max_position_bps": profile.max_position_bps,
        "max_sector_bps": profile.max_sector_bps,
        "max_turnover_bps": profile.max_daily_turnover_bps,
        "max_adv_bps": profile.max_adv_bps,
        "max_risk": min(profile.risk_tolerance, profile.max_risk_rating),
    }
    for rule in ruleset.rules:
        if isinstance(rule, MinCashBufferRule):
            eff["min_cash_bps"] = max(eff["min_cash_bps"], rule.min_cash_bps)
        elif isinstance(rule, MaxPositionWeightRule):
            eff["max_position_bps"] = min(eff["max_position_bps"], rule.max_position_bps)
        elif isinstance(rule, MaxSectorWeightRule):
            eff["max_sector_bps"] = min(eff["max_sector_bps"], rule.max_sector_bps)
        elif isinstance(rule, DailyTurnoverRule):
            eff["max_turnover_bps"] = min(eff["max_turnover_bps"], rule.max_daily_turnover_bps)
        elif isinstance(rule, LiquidityAdvRule):
            eff["max_adv_bps"] = min(eff["max_adv_bps"], rule.max_adv_bps)
        elif isinstance(rule, SuitabilityRule):
            eff["max_risk"] = min(eff["max_risk"], rule.effective_max_risk(profile))
    return eff


def _effective_band(
    ac: AssetClass, profile: ClientProfile, ruleset: RuleSet
) -> tuple[int, int]:
    cband = profile.band_for(ac)
    lo = cband.min_bps if cband else 0
    hi = cband.max_bps if cband else BPS_SCALE
    for rule in ruleset.rules:
        if isinstance(rule, AssetClassBandRule) and rule.asset_class == ac:
            lo = max(lo, rule.min_bps)
            hi = min(hi, rule.max_bps)
    return lo, hi


def _is_buy_eligible(
    instr: Instrument,
    market: MarketSnapshot,
    profile: ClientProfile,
    ruleset: RuleSet,
    max_risk: int,
) -> bool:
    if market.statuses.get(instr.symbol) != InstrumentStatus.ACTIVE:
        return False
    if instr.risk_rating > max_risk:
        return False
    for rule in ruleset.rules:
        if isinstance(rule, ExclusionsRule) and rule.is_excluded(instr, profile):
            return False
    return True


class RiskAgent(Agent):
    """Monitors soft triggers (90% of cap) and proposes passive-drift cure orders."""

    name = "risk_agent"

    def propose(
        self,
        day: int,
        portfolio: Portfolio,
        market: MarketSnapshot,
        profile: ClientProfile,
        ruleset: RuleSet,
        instruments: Mapping[str, Instrument],
        report: ComplianceReport,
        history: Sequence[MarketSnapshot],
        rng: np.random.Generator,
    ) -> list[Order]:
        if not report.is_breached and not report.has_soft_trigger:
            return []

        nav = report.nav_minor
        if nav <= 0:
            return []

        eff = _effective_limits(profile, ruleset)
        max_turnover_minor = (nav * eff["max_turnover_bps"]) // BPS_SCALE
        used_turnover = portfolio.effective_day_turnover(day)
        rem_turnover = max(0, max_turnover_minor - used_turnover)
        if rem_turnover <= 0:
            return []

        orders: list[Order] = []
        seq = 0

        # Track working quantities/cash across proposed cure orders
        held_qty = {sym: pos.quantity for sym, pos in portfolio.positions}
        day_shares = {sym: portfolio.day_shares_for(sym, day) for sym in instruments}
        cash_avail = portfolio.cash_minor

        def _cap_sell_qty(sym: str, desired_qty: int) -> int:
            nonlocal rem_turnover, cash_avail
            if desired_qty <= 0 or market.statuses.get(sym) != InstrumentStatus.ACTIVE:
                return 0
            instr = instruments[sym]
            price = market.prices_minor[sym]
            adv_cap = (market.adv_shares[sym] * eff["max_adv_bps"]) // BPS_SCALE
            rem_adv = max(0, adv_cap - day_shares.get(sym, 0))
            max_by_turn = rem_turnover // max(1, price)
            avail = min(held_qty.get(sym, 0), rem_adv, max_by_turn, desired_qty)
            qty = (avail // instr.lot_size) * instr.lot_size
            # Avoid selling tiny amounts whose fee exceeds notional
            if qty <= 0 or qty * price <= ruleset.execution.min_fee_minor * 2:
                return 0
            held_qty[sym] -= qty
            day_shares[sym] = day_shares.get(sym, 0) + qty
            notional = qty * price
            rem_turnover = max(0, rem_turnover - notional)
            cash_avail += notional - max(
                ruleset.execution.min_fee_minor,
                (notional * ruleset.execution.fee_bps) // BPS_SCALE,
            )
            return qty

        def _emit(sym: str, side: Side, qty: int, reason: str) -> None:
            nonlocal seq
            seq += 1
            orders.append(
                Order(
                    order_id=f"{profile.client_id}_d{day}_risk_{seq}",
                    client_id=profile.client_id,
                    symbol=sym,
                    side=side,
                    quantity=qty,
                    reason=reason,
                    source_agent=self.name,
                )
            )

        breach_map = {ev.rule_id: ev for ev in report.hard_breaches}
        soft_ids = {ev.rule_id for ev in report.soft_triggers}

        # 1. Exit excluded / unsuitable holdings first
        for rid in ("exclusions", "suitability"):
            if rid in breach_map:
                for sym in sorted(breach_map[rid].breached_items):
                    q = _cap_sell_qty(sym, held_qty.get(sym, 0))
                    if q > 0:
                        _emit(sym, Side.SELL, q, f"cure_{rid}")

        # 2. Trim overweight positions (hard or soft trigger)
        if "max_position_weight" in breach_map or "max_position_weight" in soft_ids:
            is_hard_pos = "max_position_weight" in breach_map
            hard_cap_val = (nav * eff["max_position_bps"]) // BPS_SCALE
            if is_hard_pos:
                thresh = hard_cap_val
                target_val = (nav * eff["max_position_bps"] * 94) // (BPS_SCALE * 100)
            else:
                thresh = (nav * eff["max_position_bps"] * 89) // (BPS_SCALE * 100)
                target_val = (nav * eff["max_position_bps"] * 85) // (BPS_SCALE * 100)
            for sym in sorted(held_qty):
                if held_qty[sym] <= 0:
                    continue
                price = market.prices_minor[sym]
                val = held_qty[sym] * price
                if val > thresh:
                    excess_val = val - target_val
                    want = (excess_val + price - 1) // price
                    q = _cap_sell_qty(sym, want)
                    if q > 0:
                        _emit(sym, Side.SELL, q, "trim_position_weight")

        # 3. Trim overweight sectors
        if "max_sector_weight" in breach_map or "max_sector_weight" in soft_ids:
            sec_cap_val = (nav * eff["max_sector_bps"] * 86) // (BPS_SCALE * 100)
            sec_soft = (nav * eff["max_sector_bps"] * 89) // (BPS_SCALE * 100)
            sec_vals: dict[str, int] = {}
            for sym, q_h in held_qty.items():
                if q_h > 0:
                    sec = instruments[sym].sector
                    sec_vals[sec] = sec_vals.get(sec, 0) + q_h * market.prices_minor[sym]
            for sec, sval in sorted(sec_vals.items()):
                if sval > sec_soft:
                    need_cut = sval - sec_cap_val
                    cands = [
                        sym
                        for sym, q_h in held_qty.items()
                        if q_h > 0 and instruments[sym].sector == sec
                    ]
                    cands.sort(key=lambda s: held_qty[s] * market.prices_minor[s], reverse=True)
                    for sym in cands:
                        if need_cut <= 0:
                            break
                        price = market.prices_minor[sym]
                        want = (need_cut + price - 1) // price
                        q = _cap_sell_qty(sym, want)
                        if q > 0:
                            need_cut -= q * price
                            _emit(sym, Side.SELL, q, f"trim_sector_{sec}")

        # 4. Trim asset class above max band
        for ac in AssetClass:
            rid = f"band_{ac.value.lower()}"
            if rid in breach_map or rid in soft_ids:
                lo_bps, hi_bps = _effective_band(ac, profile, ruleset)
                ac_val = sum(
                    held_qty[s] * market.prices_minor[s]
                    for s in held_qty
                    if held_qty[s] > 0 and instruments[s].asset_class == ac
                )
                hi_soft = (nav * hi_bps * 90) // (BPS_SCALE * 100)
                if hi_bps > 0 and ac_val > hi_soft:
                    target_val = (nav * hi_bps * 85) // (BPS_SCALE * 100)
                    need_cut = ac_val - target_val
                    cands = [
                        s
                        for s in held_qty
                        if held_qty[s] > 0 and instruments[s].asset_class == ac
                    ]
                    cands.sort(key=lambda s: held_qty[s] * market.prices_minor[s], reverse=True)
                    for sym in cands:
                        if need_cut <= 0:
                            break
                        price = market.prices_minor[sym]
                        want = (need_cut + price - 1) // price
                        q = _cap_sell_qty(sym, want)
                        if q > 0:
                            need_cut -= q * price
                            _emit(sym, Side.SELL, q, f"trim_band_{ac.value}")

        # 5. Raise cash if min_cash_buffer breached or soft-triggered
        if "min_cash_buffer" in breach_map or "min_cash_buffer" in soft_ids:
            target_cash = (nav * (eff["min_cash_bps"] + 150)) // BPS_SCALE
            if cash_avail < target_cash:
                need_cash = target_cash - cash_avail
                # Sell from asset classes with largest headroom above their min_bps
                ac_vals = {
                    ac: sum(
                        held_qty[s] * market.prices_minor[s]
                        for s in held_qty
                        if held_qty[s] > 0 and instruments[s].asset_class == ac
                    )
                    for ac in AssetClass
                }
                cands = [s for s in held_qty if held_qty[s] > 0]
                def _headroom(s: str) -> int:
                    ac = instruments[s].asset_class
                    lo_b, _ = _effective_band(ac, profile, ruleset)
                    min_val = (nav * (lo_b + 150)) // BPS_SCALE
                    return ac_vals[ac] - min_val

                cands.sort(key=lambda s: (_headroom(s), held_qty[s] * market.prices_minor[s]), reverse=True)
                for sym in cands:
                    if need_cash <= 0:
                        break
                    ac = instruments[sym].asset_class
                    lo_b, _ = _effective_band(ac, profile, ruleset)
                    min_ac_val = (nav * (lo_b + 50)) // BPS_SCALE
                    room_val = max(0, ac_vals[ac] - min_ac_val)
                    if room_val <= 0 and "min_cash_buffer" not in breach_map:
                        continue
                    sell_val = min(need_cash, room_val) if room_val > 0 else need_cash
                    price = market.prices_minor[sym]
                    want = (sell_val + price - 1) // price
                    q = _cap_sell_qty(sym, want)
                    if q > 0:
                        need_cash -= q * price
                        ac_vals[ac] -= q * price
                        _emit(sym, Side.SELL, q, "raise_cash_buffer")

        # 6. Top up asset class below min band (raising cash from excess classes if needed on hard breach)
        for ac in AssetClass:
            rid = f"band_{ac.value.lower()}"
            if rid not in breach_map and rid not in soft_ids:
                continue
            is_hard_min = rid in breach_map
            lo_bps, hi_bps = _effective_band(ac, profile, ruleset)
            ac_val = sum(
                held_qty[s] * market.prices_minor[s]
                for s in held_qty
                if held_qty[s] > 0 and instruments[s].asset_class == ac
            )
            lo_soft = (nav * lo_bps * 108) // (BPS_SCALE * 100)
            if lo_bps <= 0 or ac_val >= lo_soft:
                continue

            cash_floor = (
                (nav * (eff["min_cash_bps"] + 15)) // BPS_SCALE
                if is_hard_min
                else (nav * (eff["min_cash_bps"] + 100)) // BPS_SCALE
            )
            target_val = min(
                (nav * (lo_bps + 250)) // BPS_SCALE,
                (nav * hi_bps * 90) // (BPS_SCALE * 100),
            )
            need_buy = max(0, target_val - ac_val)

            # If hard min breach and spare cash is insufficient, trim asset classes with headroom
            if is_hard_min and cash_avail - cash_floor < need_buy and rem_turnover > 0:
                shortfall = need_buy - max(0, cash_avail - cash_floor)
                other_vals = {
                    oac: sum(
                        held_qty[s] * market.prices_minor[s]
                        for s in held_qty
                        if held_qty[s] > 0 and instruments[s].asset_class == oac
                    )
                    for oac in AssetClass
                    if oac != ac
                }
                donors = [
                    s
                    for s in held_qty
                    if held_qty[s] > 0 and instruments[s].asset_class != ac
                ]
                donors.sort(
                    key=lambda s: (
                        other_vals[instruments[s].asset_class]
                        - (nav * (_effective_band(instruments[s].asset_class, profile, ruleset)[0] + 100)) // BPS_SCALE,
                        held_qty[s] * market.prices_minor[s],
                    ),
                    reverse=True,
                )
                for d_sym in donors:
                    if shortfall <= 0 or rem_turnover <= 0:
                        break
                    d_ac = instruments[d_sym].asset_class
                    d_lo, _ = _effective_band(d_ac, profile, ruleset)
                    d_min_val = (nav * (d_lo + 100)) // BPS_SCALE
                    d_room = max(0, other_vals[d_ac] - d_min_val)
                    if d_room <= 0:
                        continue
                    d_price = market.prices_minor[d_sym]
                    want = (min(shortfall, d_room) + d_price - 1) // d_price
                    q_sell = _cap_sell_qty(d_sym, want)
                    if q_sell > 0:
                        raised = q_sell * d_price
                        shortfall -= raised
                        other_vals[d_ac] -= raised
                        _emit(d_sym, Side.SELL, q_sell, f"fund_min_band_{ac.value}")

            if cash_avail <= cash_floor:
                continue
            spendable = min(need_buy, cash_avail - cash_floor, rem_turnover)
            if spendable <= 0:
                continue
            elig = [
                instr
                for instr in instruments.values()
                if instr.asset_class == ac
                and _is_buy_eligible(instr, market, profile, ruleset, eff["max_risk"])
            ]
            elig.sort(key=lambda i: (held_qty.get(i.symbol, 0) * market.prices_minor[i.symbol], i.symbol))
            pos_cap_val = (nav * eff["max_position_bps"] * 85) // (BPS_SCALE * 100)
            sec_cap_val = (nav * eff["max_sector_bps"] * 85) // (BPS_SCALE * 100)
            for instr in elig:
                if spendable <= 0:
                    break
                sym = instr.symbol
                price = market.prices_minor[sym]
                cur_pos_val = held_qty.get(sym, 0) * price
                cur_sec_val = sum(
                    held_qty.get(s, 0) * market.prices_minor[s]
                    for s in instruments
                    if instruments[s].sector == instr.sector
                )
                room = min(
                    spendable,
                    max(0, pos_cap_val - cur_pos_val),
                    max(0, sec_cap_val - cur_sec_val),
                )
                adv_cap = (market.adv_shares[sym] * eff["max_adv_bps"]) // BPS_SCALE
                rem_adv = max(0, adv_cap - day_shares.get(sym, 0))
                max_shares = (room * 9950) // (max(1, price) * 10_000)
                avail = min(max_shares, rem_adv)
                q = (avail // instr.lot_size) * instr.lot_size
                if q > 0 and q * price > ruleset.execution.min_fee_minor * 2:
                    cost_est = q * price + max(
                        ruleset.execution.min_fee_minor,
                        (q * price * (ruleset.execution.fee_bps + ruleset.execution.slippage_bps)) // BPS_SCALE,
                    )
                    if cost_est <= cash_avail - cash_floor and q * price <= rem_turnover:
                        held_qty[sym] = held_qty.get(sym, 0) + q
                        day_shares[sym] = day_shares.get(sym, 0) + q
                        cash_avail -= cost_est
                        rem_turnover -= q * price
                        spendable -= q * price
                        _emit(sym, Side.BUY, q, f"cure_min_band_{ac.value}")

        return orders
