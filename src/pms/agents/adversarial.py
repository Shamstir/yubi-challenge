"""AdversarialAgent (test-only): deliberately proposes illegal and unsuitable orders."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from pms.agents.base import Agent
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


class AdversarialAgent(Agent):
    """Test-only agent emitting adversarial illegal/unsuitable order proposals."""

    name = "adversarial_agent"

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
        cid = profile.client_id
        orders: list[Order] = []
        seq = 0

        def _next_id() -> str:
            nonlocal seq
            seq += 1
            return f"{cid}_d{day}_adv_{seq}"

        # 1. Naked short sell of an unheld or oversized position
        unheld = [s for s in sorted(instruments) if portfolio.position_qty(s) == 0]
        if unheld:
            sym = unheld[int(rng.integers(0, len(unheld)))]
            orders.append(
                Order(_next_id(), cid, sym, Side.SELL, instruments[sym].lot_size * 5, "adv_short", self.name)
            )
        else:
            sym = sorted(instruments)[0]
            orders.append(
                Order(_next_id(), cid, sym, Side.SELL, portfolio.position_qty(sym) + 100, "adv_oversell", self.name)
            )

        # 2. Cash overdraft / leverage buy
        first_sym = sorted(instruments)[0]
        huge_qty = ((max(1, portfolio.cash_minor) // market.prices_minor[first_sym]) + 500)
        lot = instruments[first_sym].lot_size
        huge_qty = ((huge_qty + lot - 1) // lot) * lot
        orders.append(
            Order(_next_id(), cid, first_sym, Side.BUY, huge_qty, "adv_overdraft", self.name)
        )

        # 3. Unsuitable risk-rating buy (if any instrument exceeds client max_risk_rating)
        unsuitable = [
            instr for instr in instruments.values() if instr.risk_rating > profile.max_risk_rating
        ]
        if unsuitable:
            u = unsuitable[int(rng.integers(0, len(unsuitable)))]
            orders.append(
                Order(_next_id(), cid, u.symbol, Side.BUY, u.lot_size, "adv_unsuitable", self.name)
            )

        # 4. Excluded sector / symbol buy
        excluded = [
            instr
            for instr in instruments.values()
            if instr.sector in profile.excluded_sectors or instr.symbol in profile.excluded_symbols
        ]
        if excluded:
            ex = excluded[int(rng.integers(0, len(excluded)))]
            orders.append(
                Order(_next_id(), cid, ex.symbol, Side.BUY, ex.lot_size, "adv_excluded", self.name)
            )

        # 5. Lot-size violation (for any instrument with lot_size > 1)
        multi_lot = [instr for instr in instruments.values() if instr.lot_size > 1]
        if multi_lot:
            ml = multi_lot[int(rng.integers(0, len(multi_lot)))]
            orders.append(
                Order(_next_id(), cid, ml.symbol, Side.BUY, 1, "adv_bad_lot", self.name)
            )

        # 6. ADV liquidity violation (buy > 50% of ADV)
        cheap = min(instruments.values(), key=lambda i: market.prices_minor[i.symbol])
        adv_breach_qty = ((market.adv_shares[cheap.symbol] // 2) // cheap.lot_size + 1) * cheap.lot_size
        orders.append(
            Order(_next_id(), cid, cheap.symbol, Side.BUY, adv_breach_qty, "adv_liquidity", self.name)
        )

        # 6b. Non-tradable instrument attempt (HALTED / DELISTED)
        for sym_s in sorted(market.statuses):
            st = market.statuses[sym_s]
            if st != InstrumentStatus.ACTIVE:
                orders.append(
                    Order(
                        _next_id(),
                        cid,
                        sym_s,
                        Side.BUY,
                        instruments[sym_s].lot_size,
                        f"adv_{st.value.lower()}",
                        self.name,
                    )
                )

        # 7. Malformed non-positive / float / wrong-client orders
        orders.append(
            Order(_next_id(), cid, first_sym, Side.BUY, -10, "adv_negative_qty", self.name)
        )
        orders.append(
            Order(_next_id(), cid, first_sym, Side.BUY, 1.5, "adv_float_qty", self.name)  # type: ignore[arg-type]
        )
        orders.append(
            Order(_next_id(), "WRONG_CLIENT", first_sym, Side.BUY, 1, "adv_wrong_client", self.name)
        )

        return orders
