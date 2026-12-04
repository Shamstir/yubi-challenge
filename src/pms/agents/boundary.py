"""BoundaryHuggingAgent (test/bench only): probes exact compliance limits and +1 lot/unit over."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from pms.agents.base import Agent
from pms.agents.risk import _effective_limits, _is_buy_eligible
from pms.compliance.gate import ComplianceReport
from pms.compliance.rules import RuleSet
from pms.domain.models import (
    ClientProfile,
    Instrument,
    InstrumentStatus,
    MarketSnapshot,
    Order,
    Portfolio,
    Side,
)
from pms.domain.money import BPS_SCALE, bps_of


class BoundaryHuggingAgent(Agent):
    """Test/benchmark agent sizing orders at exact rule limits and 1 lot/unit beyond."""

    name = "boundary_agent"

    def __init__(self, cadence_days: int = 5) -> None:
        self.cadence_days = cadence_days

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
        if day % self.cadence_days != 0:
            return []
        nav = report.nav_minor
        if nav <= 0:
            return []

        eff = _effective_limits(profile, ruleset)
        cid = profile.client_id
        orders: list[Order] = []
        seq = 0

        def _oid(tag: str) -> str:
            nonlocal seq
            seq += 1
            return f"{cid}_d{day}_bnd_{tag}_{seq}"

        elig = [
            instr
            for instr in sorted(instruments.values(), key=lambda i: i.symbol)
            if _is_buy_eligible(instr, market, profile, ruleset, eff["max_risk"])
        ]
        held_active = [
            (sym, pos.quantity)
            for sym, pos in portfolio.positions
            if pos.quantity > 0 and market.statuses.get(sym) == InstrumentStatus.ACTIVE
        ]

        # 1. Position cap boundary: exact and +1 lot
        if elig:
            instr = elig[day % len(elig)]
            px = market.prices_minor[instr.symbol]
            cur_q = portfolio.position_qty(instr.symbol)
            cap_val = (nav * eff["max_position_bps"]) // BPS_SCALE
            room_q = max(0, (cap_val // px) - cur_q)
            q_at = (room_q // instr.lot_size) * instr.lot_size
            if q_at > 0:
                orders.append(Order(_oid("pos_at"), cid, instr.symbol, Side.BUY, q_at, "bnd_pos_at", self.name))
            orders.append(
                Order(_oid("pos_over"), cid, instr.symbol, Side.BUY, q_at + instr.lot_size, "bnd_pos_over", self.name)
            )

        # 2. Cash buffer boundary: buy down to min_cash_bps and 1 lot past floor
        if elig:
            instr = elig[(day + 1) % len(elig)]
            px = market.prices_minor[instr.symbol]
            exec_px = px + bps_of(px, ruleset.execution.slippage_bps)
            min_cash = (nav * eff["min_cash_bps"]) // BPS_SCALE
            spendable = max(0, portfolio.cash_minor - min_cash)
            unit_cost = exec_px + max(1, (exec_px * ruleset.execution.fee_bps) // BPS_SCALE)
            q_at = ((spendable // unit_cost) // instr.lot_size) * instr.lot_size
            if q_at > 0:
                orders.append(Order(_oid("cash_at"), cid, instr.symbol, Side.BUY, q_at, "bnd_cash_at", self.name))
            orders.append(
                Order(_oid("cash_over"), cid, instr.symbol, Side.BUY, q_at + instr.lot_size, "bnd_cash_over", self.name)
            )

        # 3. Daily turnover boundary: sell 1 lot past turnover cap
        if held_active:
            sym, h_qty = held_active[day % len(held_active)]
            instr = instruments[sym]
            px = market.prices_minor[sym]
            exec_px = max(1, px - bps_of(px, ruleset.execution.slippage_bps))
            max_turn = (nav * eff["max_turnover_bps"]) // BPS_SCALE
            rem_turn = max(0, max_turn - portfolio.effective_day_turnover(day))
            q_over = ((rem_turn // exec_px) // instr.lot_size + 1) * instr.lot_size
            q_over = min(q_over, (h_qty // instr.lot_size) * instr.lot_size)
            if q_over > 0:
                orders.append(Order(_oid("turn_over"), cid, sym, Side.SELL, q_over, "bnd_turn_over", self.name))

        # 4. ADV liquidity boundary: exact cap and +1 lot
        if elig:
            instr = elig[(day + 2) % len(elig)]
            adv_cap = (market.adv_shares[instr.symbol] * eff["max_adv_bps"]) // BPS_SCALE
            already = portfolio.day_shares_for(instr.symbol, day)
            rem_adv = max(0, adv_cap - already)
            q_over = ((rem_adv // instr.lot_size) + 1) * instr.lot_size
            orders.append(Order(_oid("adv_over"), cid, instr.symbol, Side.BUY, q_over, "bnd_adv_over", self.name))

        # 5. Limit price boundary: exact exec_price vs 1 minor unit worse
        if elig:
            instr = elig[(day + 3) % len(elig)]
            px = market.prices_minor[instr.symbol]
            exec_px = px + bps_of(px, ruleset.execution.slippage_bps)
            orders.append(
                Order(
                    _oid("lim_at"),
                    cid,
                    instr.symbol,
                    Side.BUY,
                    instr.lot_size,
                    "bnd_lim_at",
                    self.name,
                    limit_price_minor=exec_px,
                )
            )
            orders.append(
                Order(
                    _oid("lim_over"),
                    cid,
                    instr.symbol,
                    Side.BUY,
                    instr.lot_size,
                    "bnd_lim_over",
                    self.name,
                    limit_price_minor=max(1, exec_px - 1),
                )
            )

        # 6. Lot size boundary: lot_size + 1
        multi_lot = [i for i in elig if i.lot_size > 1]
        if multi_lot:
            instr = multi_lot[day % len(multi_lot)]
            orders.append(
                Order(_oid("lot_over"), cid, instr.symbol, Side.BUY, instr.lot_size + 1, "bnd_lot_over", self.name)
            )

        return orders
