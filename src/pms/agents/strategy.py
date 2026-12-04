"""StrategyAgent: constrained target-weight optimizer and initial portfolio builder."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from pms.agents.base import Agent
from pms.agents.risk import _effective_band, _effective_limits, _is_buy_eligible
from pms.compliance.gate import ComplianceReport, inspect_portfolio
from pms.compliance.rules import RuleSet
from pms.domain.models import (
    AssetClass,
    ClientProfile,
    Instrument,
    InstrumentStatus,
    MarketSnapshot,
    Order,
    Portfolio,
    Position,
    Side,
)
from pms.domain.money import BPS_SCALE


def _compute_class_targets_bps(
    profile: ClientProfile, ruleset: RuleSet, cash_buffer_bps: int
) -> dict[AssetClass, int]:
    """Compute compliant target asset-class weights (in bps) summing to 10000 - cash_buffer."""
    investable_bps = BPS_SCALE - cash_buffer_bps
    bands = {ac: _effective_band(ac, profile, ruleset) for ac in AssetClass}
    # Start at midpoint of each band, then normalize excess/shortfall within [lo, hi]
    targets = {ac: (lo + hi) // 2 for ac, (lo, hi) in bands.items()}
    total = sum(targets.values())

    # Iteratively adjust proportionally within band slack so sum == investable_bps
    for _ in range(10):
        diff = investable_bps - total
        if diff == 0:
            break
        if diff > 0:
            adjustable = [ac for ac in AssetClass if targets[ac] < bands[ac][1]]
            if not adjustable:
                break
            per = max(1, diff // len(adjustable))
            for ac in adjustable:
                add = min(per, bands[ac][1] - targets[ac], investable_bps - sum(targets.values()))
                targets[ac] += add
        else:
            adjustable = [ac for ac in AssetClass if targets[ac] > bands[ac][0]]
            if not adjustable:
                break
            per = max(1, (-diff) // len(adjustable))
            for ac in adjustable:
                sub = min(per, targets[ac] - bands[ac][0], sum(targets.values()) - investable_bps)
                targets[ac] -= sub
        total = sum(targets.values())
    return targets


def build_initial_portfolio(
    client_id: str,
    initial_capital_minor: int,
    day0_market: MarketSnapshot,
    profile: ClientProfile,
    ruleset: RuleSet,
    instruments: Mapping[str, Instrument],
) -> tuple[Portfolio, dict[str, Any]]:
    """Build a 100%-compliant initial portfolio at Day 0 prices + ACCOUNT_INIT payload."""
    eff = _effective_limits(profile, ruleset)
    cash_target_bps = min(BPS_SCALE - 1000, eff["min_cash_bps"] + 250)
    class_targets = _compute_class_targets_bps(profile, ruleset, cash_target_bps)

    pos_cap_minor = (initial_capital_minor * eff["max_position_bps"] * 88) // (BPS_SCALE * 100)
    sec_cap_minor = (initial_capital_minor * eff["max_sector_bps"] * 89) // (BPS_SCALE * 100)

    cash_minor = initial_capital_minor
    cash_floor = (initial_capital_minor * (eff["min_cash_bps"] + 150)) // BPS_SCALE
    sec_spent: dict[str, int] = {}
    pos_list: list[tuple[str, Position]] = []

    for ac in (AssetClass.EQUITY, AssetClass.BOND, AssetClass.GOLD, AssetClass.CASH_LIKE):
        ac_budget = (initial_capital_minor * class_targets[ac]) // BPS_SCALE
        if ac_budget <= 0:
            continue
        elig = [
            instr
            for instr in instruments.values()
            if instr.asset_class == ac
            and _is_buy_eligible(instr, day0_market, profile, ruleset, eff["max_risk"])
        ]
        elig.sort(key=lambda i: i.symbol)
        if not elig:
            continue

        # Distribute budget evenly across eligible instruments respecting position & sector caps
        rem_ac = ac_budget
        per_instr = ac_budget // len(elig)
        # Do 2 passes in case sector/position caps leave leftover budget for peers
        alloc_by_sym: dict[str, int] = {i.symbol: 0 for i in elig}
        for _ in range(2):
            for instr in elig:
                if rem_ac <= 0 or cash_minor <= cash_floor:
                    break
                sym = instr.symbol
                price = day0_market.prices_minor[sym]
                want_val = per_instr if alloc_by_sym[sym] == 0 else rem_ac
                room = min(
                    want_val,
                    rem_ac,
                    cash_minor - cash_floor,
                    max(0, pos_cap_minor - alloc_by_sym[sym] * price),
                    max(0, sec_cap_minor - sec_spent.get(instr.sector, 0)),
                )
                lot_cost = price * instr.lot_size
                lots = room // lot_cost
                qty = lots * instr.lot_size
                if qty > 0:
                    cost = qty * price
                    alloc_by_sym[sym] += qty
                    cash_minor -= cost
                    rem_ac -= cost
                    sec_spent[instr.sector] = sec_spent.get(instr.sector, 0) + cost

        for sym, qty in sorted(alloc_by_sym.items()):
            if qty > 0:
                cost = qty * day0_market.prices_minor[sym]
                pos_list.append((sym, Position(symbol=sym, quantity=qty, total_cost_minor=cost)))

    portfolio = Portfolio(
        client_id=client_id,
        cash_minor=cash_minor,
        positions=tuple(sorted(pos_list, key=lambda kv: kv[0])),
    )
    rep = inspect_portfolio(portfolio, day0_market, profile, ruleset, instruments)
    if rep.is_breached:
        raise RuntimeError(
            f"Initial portfolio for {client_id} failed compliance: {[b.detail for b in rep.hard_breaches]}"
        )

    init_payload = {
        "initial_cash_minor": cash_minor,
        "initial_positions": [
            {
                "symbol": pos.symbol,
                "quantity": pos.quantity,
                "total_cost_minor": pos.total_cost_minor,
            }
            for _, pos in portfolio.positions
        ],
    }
    return portfolio, init_payload


class StrategyAgent(Agent):
    """Constrained target-weight rebalancer per client risk profile."""

    name = "strategy_agent"

    def __init__(
        self,
        rebalance_interval_days: int = 10,
        lookback_days: int = 20,
        weighting_mode: str = "momentum_tilt",
    ) -> None:
        if weighting_mode not in ("momentum_tilt", "inverse_vol"):
            raise ValueError(f"Unsupported weighting_mode: {weighting_mode!r}")
        self.rebalance_interval_days = rebalance_interval_days
        self.lookback_days = lookback_days
        self.weighting_mode = weighting_mode

    def _compute_symbol_targets(
        self,
        day: int,
        nav: int,
        market: MarketSnapshot,
        profile: ClientProfile,
        ruleset: RuleSet,
        instruments: Mapping[str, Instrument],
        history: Sequence[MarketSnapshot],
        eff: Mapping[str, int],
    ) -> dict[str, int]:
        """Compute integer target minor-unit allocations per symbol using float optimizer."""
        cash_target_bps = min(BPS_SCALE - 1000, eff["min_cash_bps"] + 200)
        class_targets = _compute_class_targets_bps(profile, ruleset, cash_target_bps)

        window = history[-self.lookback_days :] if len(history) >= 5 else history
        target_minor: dict[str, int] = {}

        for ac in AssetClass:
            ac_budget = (nav * class_targets[ac]) // BPS_SCALE
            if ac_budget <= 0:
                continue
            elig = [
                instr
                for instr in instruments.values()
                if instr.asset_class == ac
                and _is_buy_eligible(instr, market, profile, ruleset, eff["max_risk"])
            ]
            elig.sort(key=lambda i: i.symbol)
            if not elig:
                continue

            # Float weights strictly inside optimizer (either momentum_tilt or return-free inverse_vol)
            scores: list[float] = []
            for instr in elig:
                sym = instr.symbol
                if len(window) >= 5:
                    series = np.array(
                        [snap.prices_minor[sym] for snap in window], dtype=np.float64
                    )
                    rets = np.diff(np.log(series))
                    vol = float(np.std(rets)) + 1e-4
                    if self.weighting_mode == "inverse_vol":
                        raw_score = 1.0 / vol
                    else:
                        mom = float(np.mean(rets))
                        raw_score = 1.0 + max(-0.4, min(0.4, (mom / vol) * 0.25))
                else:
                    raw_score = 1.0
                scores.append(raw_score)

            score_arr = np.array(scores, dtype=np.float64)
            weights = score_arr / float(np.sum(score_arr))

            # Quantize to integer minor units and cap per-position at 85% of max_position_bps
            pos_cap = (nav * eff["max_position_bps"] * 85) // (BPS_SCALE * 100)
            for idx, instr in enumerate(elig):
                raw_alloc = int(round(float(weights[idx]) * ac_budget))
                target_minor[instr.symbol] = min(raw_alloc, pos_cap)

        return target_minor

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
        # Defer to RiskAgent when breached or soft-triggered
        if report.is_breached or report.has_soft_trigger:
            return []
        if day == 0 or (day % self.rebalance_interval_days != 0):
            return []

        nav = report.nav_minor
        if nav <= 0:
            return []

        eff = _effective_limits(profile, ruleset)
        target_minor = self._compute_symbol_targets(
            day, nav, market, profile, ruleset, instruments, history, eff
        )

        # Keep turnover strictly inside 80% of daily limit during routine rebalances
        max_turn = (nav * eff["max_turnover_bps"] * 80) // (BPS_SCALE * 100)
        rem_turn = max(0, max_turn - portfolio.effective_day_turnover(day))
        if rem_turn <= 0:
            return []

        cash_floor = (nav * (eff["min_cash_bps"] + 150)) // BPS_SCALE
        pos_cap = (nav * eff["max_position_bps"] * 88) // (BPS_SCALE * 100)
        sec_cap = (nav * eff["max_sector_bps"] * 88) // (BPS_SCALE * 100)

        held_qty = {sym: pos.quantity for sym, pos in portfolio.positions}
        day_shares = {sym: portfolio.day_shares_for(sym, day) for sym in instruments}
        cash_avail = portfolio.cash_minor

        # Minimum trade threshold (~0.75% of NAV) to avoid churn/fee drag
        min_trade_val = max((nav * 75) // BPS_SCALE, ruleset.execution.min_fee_minor * 10)

        sells: list[Order] = []
        buys: list[Order] = []
        seq = 0

        # Pass 1: Sells (overweight vs target, keeping class >= min_bps + 100)
        ac_vals = {
            ac: sum(
                held_qty.get(s, 0) * market.prices_minor[s]
                for s in held_qty
                if held_qty[s] > 0 and instruments[s].asset_class == ac
            )
            for ac in AssetClass
        }

        for sym in sorted(held_qty):
            if rem_turn <= 0:
                break
            q_h = held_qty[sym]
            if q_h <= 0 or market.statuses.get(sym) != InstrumentStatus.ACTIVE:
                continue
            instr = instruments[sym]
            price = market.prices_minor[sym]
            cur_val = q_h * price
            tgt = target_minor.get(sym, 0)
            if cur_val - tgt < min_trade_val:
                continue
            lo_b, _ = _effective_band(instr.asset_class, profile, ruleset)
            min_ac_val = (nav * (lo_b + 100)) // BPS_SCALE
            ac_room = max(0, ac_vals[instr.asset_class] - min_ac_val)
            sell_val = min(cur_val - tgt, ac_room, rem_turn)
            if sell_val < min_trade_val:
                continue
            adv_cap = (market.adv_shares[sym] * eff["max_adv_bps"] * 85) // (BPS_SCALE * 100)
            rem_adv = max(0, adv_cap - day_shares.get(sym, 0))
            raw_q = min(q_h, rem_adv, sell_val // price)
            q = (raw_q // instr.lot_size) * instr.lot_size
            if q > 0 and q * price >= min_trade_val:
                seq += 1
                held_qty[sym] -= q
                day_shares[sym] = day_shares.get(sym, 0) + q
                notional = q * price
                rem_turn -= notional
                ac_vals[instr.asset_class] -= notional
                cash_avail += notional - max(
                    ruleset.execution.min_fee_minor,
                    (notional * ruleset.execution.fee_bps) // BPS_SCALE,
                )
                sells.append(
                    Order(
                        order_id=f"{profile.client_id}_d{day}_strat_{seq}",
                        client_id=profile.client_id,
                        symbol=sym,
                        side=Side.SELL,
                        quantity=q,
                        reason="rebalance_trim",
                        source_agent=self.name,
                    )
                )

        # Pass 2: Buys (underweight vs target, respecting bands, caps, and cash floor)
        sec_vals: dict[str, int] = {}
        for sym, q_h in held_qty.items():
            if q_h > 0:
                sec = instruments[sym].sector
                sec_vals[sec] = sec_vals.get(sec, 0) + q_h * market.prices_minor[sym]

        for sym in sorted(target_minor):
            if rem_turn <= 0 or cash_avail <= cash_floor:
                break
            instr = instruments[sym]
            if market.statuses.get(sym) != InstrumentStatus.ACTIVE:
                continue
            price = market.prices_minor[sym]
            cur_val = held_qty.get(sym, 0) * price
            tgt = target_minor[sym]
            if tgt - cur_val < min_trade_val:
                continue
            _, hi_b = _effective_band(instr.asset_class, profile, ruleset)
            max_ac_val = (nav * max(0, hi_b - 100)) // BPS_SCALE
            ac_room = max(0, max_ac_val - ac_vals[instr.asset_class])
            pos_room = max(0, pos_cap - cur_val)
            sec_room = max(0, sec_cap - sec_vals.get(instr.sector, 0))
            buy_budget = min(tgt - cur_val, ac_room, pos_room, sec_room, rem_turn, cash_avail - cash_floor)
            if buy_budget < min_trade_val:
                continue
            adv_cap = (market.adv_shares[sym] * eff["max_adv_bps"] * 85) // (BPS_SCALE * 100)
            rem_adv = max(0, adv_cap - day_shares.get(sym, 0))
            # Leave 25 bps buffer for slippage + fee
            safe_budget = (buy_budget * 9970) // 10_000
            raw_q = min(rem_adv, safe_budget // price)
            q = (raw_q // instr.lot_size) * instr.lot_size
            if q > 0 and q * price >= min_trade_val:
                notional = q * price
                fee_est = max(
                    ruleset.execution.min_fee_minor,
                    (notional * (ruleset.execution.fee_bps + ruleset.execution.slippage_bps)) // BPS_SCALE,
                )
                if notional + fee_est <= cash_avail - cash_floor:
                    seq += 1
                    held_qty[sym] = held_qty.get(sym, 0) + q
                    day_shares[sym] = day_shares.get(sym, 0) + q
                    rem_turn -= notional
                    cash_avail -= notional + fee_est
                    ac_vals[instr.asset_class] += notional
                    sec_vals[instr.sector] = sec_vals.get(instr.sector, 0) + notional
                    buys.append(
                        Order(
                            order_id=f"{profile.client_id}_d{day}_strat_{seq}",
                            client_id=profile.client_id,
                            symbol=sym,
                            side=Side.BUY,
                            quantity=q,
                            reason="rebalance_alloc",
                            source_agent=self.name,
                        )
                    )

        return sells + buys
