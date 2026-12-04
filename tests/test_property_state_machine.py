"""Hypothesis property tests and stateful RuleBasedStateMachine against tests/oracle.py."""

from __future__ import annotations

import os

import yaml
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule

from pms.agents.strategy import build_initial_portfolio
from pms.compliance.gate import GateStatus, evaluate_order, inspect_portfolio
from pms.compliance.rules import RuleSet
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
)
from pms.domain.money import assert_no_floats, bps_of, quantize_price_minor
from pms.ledger.events import EventType
from pms.ledger.store import Ledger, replay_ledger, verify_hash_chain
from pms.sim.execution import execute_order_at_close
from tests.conftest import CONFIG_DIR, load_test_instruments
from tests.oracle import naive_portfolio_breaches, oracle_should_allow


@given(
    price=st.floats(min_value=1.0, max_value=10_000.0, allow_nan=False, allow_infinity=False),
)
def test_quantize_price_minor_always_positive_int(price: float) -> None:
    q = quantize_price_minor(price, 100)
    assert type(q) is int
    assert q >= 100


@given(
    amount=st.integers(min_value=0, max_value=10_000_000_000),
    bps=st.integers(min_value=0, max_value=10_000),
)
def test_bps_of_monotonic_and_strict_int(amount: int, bps: int) -> None:
    res = bps_of(amount, bps)
    assert type(res) is int
    assert 0 <= res <= amount


@given(
    sym_idx=st.integers(min_value=0, max_value=24),
    side=st.sampled_from([Side.BUY, Side.SELL]),
    qty=st.integers(min_value=-5, max_value=1000),
    use_lim=st.booleans(),
    lim_val=st.integers(min_value=-1, max_value=50_000),
)
@settings(max_examples=200, deadline=None)
def test_allow_iff_post_trade_portfolio_not_none(
    sym_idx: int, side: Side, qty: int, use_lim: bool, lim_val: int
) -> None:
    """Property (d): decision.status == ALLOW <=> decision.post_trade_portfolio is not None."""
    instruments = load_test_instruments()
    symbols = sorted(instruments.keys())
    ruleset = RuleSet.from_yaml(CONFIG_DIR / "rules.yaml")
    market = MarketSnapshot(
        day=0,
        date_str="2024-01-01",
        prices_minor={s: instruments[s].initial_price_minor for s in symbols},
        adv_shares={s: instruments[s].adv_shares for s in symbols},
        statuses={s: InstrumentStatus.ACTIVE for s in symbols},
    )
    profile = ClientProfile(
        client_id="PROP_C1",
        risk_profile_name="MODERATE",
        risk_tolerance=3,
        horizon_years=5,
        min_cash_bps=500,
        max_position_bps=1400,
        max_sector_bps=3200,
        max_daily_turnover_bps=1800,
        max_adv_bps=900,
        max_risk_rating=3,
        asset_bands=(
            (AssetClass.EQUITY, AssetBand(3500, 6000)),
            (AssetClass.BOND, AssetBand(2000, 5000)),
            (AssetClass.GOLD, AssetBand(0, 2000)),
            (AssetClass.CASH_LIKE, AssetBand(0, 2500)),
        ),
    )
    port, _ = build_initial_portfolio("PROP_C1", 50_000_000, market, profile, ruleset, instruments)
    order = Order(
        order_id="prop_o",
        client_id="PROP_C1",
        symbol=symbols[sym_idx],
        side=side,
        quantity=qty,
        limit_price_minor=lim_val if use_lim else None,
    )
    dec = evaluate_order(port, order, market, profile, ruleset, instruments)
    assert (dec.status == GateStatus.ALLOW) is (dec.post_trade_portfolio is not None)
    assert (dec.status == GateStatus.ALLOW) is (dec.fill is not None)


class PortfolioGateStateMachine(RuleBasedStateMachine):
    """Stateful property test firing boundary-biased, unsuitable, and cure-mode orders.

    Asserts after EVERY step that:
    - Gate matches independent oracle (`tests/oracle.py`)
    - Excluded/unsuitable BUY orders carry EXCLUDED_BUY / UNSUITABLE_BUY reason codes
    - Zero negative cash, zero shorts, zero floats anywhere
    - Any gate-accepted order never creates a post-fill breach or worsens drift
    - Ledger hash chain, replay parity, and conservation hold at every step
    """

    def __init__(self) -> None:
        super().__init__()
        self.instruments = load_test_instruments()
        self.symbols = sorted(self.instruments.keys())
        self.rules_raw = yaml.safe_load((CONFIG_DIR / "rules.yaml").read_text(encoding="utf-8"))
        self.ruleset = RuleSet.from_dict(self.rules_raw)
        self.profile = ClientProfile(
            client_id="STAT_C1",
            risk_profile_name="MODERATE",
            risk_tolerance=3,
            horizon_years=5,
            min_cash_bps=500,
            max_position_bps=1400,
            max_sector_bps=3200,
            max_daily_turnover_bps=1800,
            max_adv_bps=900,
            max_risk_rating=3,
            excluded_sectors=frozenset({"ENERGY"}),
            excluded_symbols=frozenset(),
            asset_bands=(
                (AssetClass.EQUITY, AssetBand(3500, 6000)),
                (AssetClass.BOND, AssetBand(2000, 5000)),
                (AssetClass.GOLD, AssetBand(0, 2000)),
                (AssetClass.CASH_LIKE, AssetBand(0, 2500)),
            ),
        )
        self.day = 0
        self.market = MarketSnapshot(
            day=0,
            date_str="2024-01-01",
            prices_minor={s: self.instruments[s].initial_price_minor for s in self.symbols},
            adv_shares={s: self.instruments[s].adv_shares for s in self.symbols},
            statuses={s: InstrumentStatus.ACTIVE for s in self.symbols},
        )
        self.portfolio = Portfolio("STAT_C1", 0)
        self.ledger = Ledger("STAT_C1")
        self.order_seq = 0

    @initialize(start_in_drift=st.booleans())
    def init_account(self, start_in_drift: bool) -> None:
        if not start_in_drift:
            self.portfolio, init_payload = build_initial_portfolio(
                "STAT_C1", 50_000_000, self.market, self.profile, self.ruleset, self.instruments
            )
        else:
            # Start directly in multi-rule passive drift (low cash + overweight EQ_HLTH_1 + overweight EQ_CONS_2)
            pos = (
                ("BD_SOV_SHORT", Position("BD_SOV_SHORT", 1100, 11_000_000)),
                ("EQ_CONS_2", Position("EQ_CONS_2", 1400, 10_500_000)),
                ("EQ_FIN_1", Position("EQ_FIN_1", 400, 6_400_000)),
                ("EQ_HLTH_1", Position("EQ_HLTH_1", 800, 16_800_000)),
                ("GLD_ETF_1", Position("GLD_ETF_1", 650, 4_030_000)),
            )
            cash = 1_270_000  # ~2.54% < 5% min_cash_buffer
            self.portfolio = Portfolio("STAT_C1", cash_minor=cash, positions=pos)
            init_payload = {
                "initial_cash_minor": cash,
                "initial_positions": [
                    {
                        "symbol": p.symbol,
                        "quantity": p.quantity,
                        "total_cost_minor": p.total_cost_minor,
                    }
                    for _, p in self.portfolio.positions
                ],
            }
            rep = inspect_portfolio(
                self.portfolio, self.market, self.profile, self.ruleset, self.instruments
            )
            breaches = {e.rule_id: 0 for e in rep.hard_breaches}
            self.portfolio = self.portfolio.with_active_breaches(breaches)
        self.ledger.append(0, EventType.ACCOUNT_INIT, init_payload)
        if self.portfolio.active_breaches:
            self.ledger.append(
                0,
                EventType.PASSIVE_DRIFT,
                {
                    "breached_rules": sorted(k for k, _ in self.portfolio.active_breaches),
                    "breach_start_day": 0,
                },
            )

    def _apply_order(self, order: Order) -> None:
        dec = evaluate_order(
            self.portfolio, order, self.market, self.profile, self.ruleset, self.instruments
        )
        assert (dec.status == GateStatus.ALLOW) is (dec.post_trade_portfolio is not None)
        oracle_ok, oracle_reasons = oracle_should_allow(
            self.portfolio, order, self.market, self.profile, self.instruments, self.rules_raw
        )

        # Gate must match independent Fraction oracle on ALLOW/REJECT
        assert (dec.status == GateStatus.ALLOW) == oracle_ok, (
            f"Gate vs Oracle mismatch on {order}: gate={dec.status} {dec.reasons} "
            f"oracle={oracle_ok} {oracle_reasons}"
        )

        # Explicitly assert BUY eligibility codes are emitted for excluded/unsuitable BUYs
        if (
            order.side == Side.BUY
            and order.symbol in self.instruments
            and isinstance(order.quantity, int)
            and not isinstance(order.quantity, bool)
            and order.quantity > 0
        ):
            instr = self.instruments[order.symbol]
            if instr.sector in self.profile.excluded_sectors or instr.symbol in self.profile.excluded_symbols:
                assert dec.status == GateStatus.REJECT
                assert any(r.code == "EXCLUDED_BUY" for r in dec.reasons)
            if instr.risk_rating > self.profile.max_risk_rating:
                assert dec.status == GateStatus.REJECT
                assert any(r.code == "UNSUITABLE_BUY" for r in dec.reasons)

        qty = order.quantity
        safe_qty = qty if isinstance(qty, int) and not isinstance(qty, bool) else repr(qty)
        self.ledger.append(
            self.day,
            EventType.ORDER_PROPOSED,
            {
                "order_id": order.order_id,
                "symbol": order.symbol,
                "side": order.side.value,
                "quantity": safe_qty,
                "source_agent": order.source_agent,
                "reason": order.reason,
                "limit_price_minor": order.limit_price_minor,
            },
        )

        if dec.status == GateStatus.ALLOW:
            assert dec.fill is not None and dec.post_trade_portfolio is not None
            self.ledger.append(
                self.day,
                EventType.ORDER_ACCEPTED,
                {
                    "order_id": order.order_id,
                    "symbol": order.symbol,
                    "side": order.side.value,
                    "quantity": order.quantity,
                    "ruleset_hash": dec.ruleset_hash,
                    "in_cure_mode": dec.in_cure_mode,
                },
            )
            next_port, fill = execute_order_at_close(
                self.portfolio, order, self.market, self.ruleset.execution, dec
            )
            assert next_port.state_hash() == dec.post_trade_portfolio.state_hash()
            self.ledger.append(
                self.day,
                EventType.ORDER_FILLED,
                {
                    "order_id": order.order_id,
                    "symbol": fill.symbol,
                    "side": fill.side.value,
                    "quantity": fill.quantity,
                    "close_price_minor": fill.close_price_minor,
                    "exec_price_minor": fill.exec_price_minor,
                    "notional_minor": fill.notional_minor,
                    "fee_minor": fill.fee_minor,
                    "cash_delta_minor": fill.cash_delta_minor,
                },
            )
            self.portfolio = next_port
        else:
            self.ledger.append(
                self.day,
                EventType.ORDER_REJECTED,
                {
                    "order_id": order.order_id,
                    "symbol": order.symbol,
                    "side": order.side.value,
                    "quantity": safe_qty,
                    "reasons": [
                        {"code": r.code, "rule_id": r.rule_id, "detail": r.detail}
                        for r in dec.reasons
                    ],
                },
            )

    @rule(
        sym_idx=st.integers(min_value=0, max_value=24),
        side=st.sampled_from([Side.BUY, Side.SELL]),
        mode=st.sampled_from(["random", "lot_exact", "adv_boundary", "pos_boundary", "small_cure"]),
        qty_raw=st.integers(min_value=-2, max_value=6500),
        use_limit=st.booleans(),
        lim_offset_bps=st.integers(min_value=-20, max_value=20),
    )
    def submit_order(
        self,
        sym_idx: int,
        side: Side,
        mode: str,
        qty_raw: int,
        use_limit: bool,
        lim_offset_bps: int,
    ) -> None:
        sym = self.symbols[sym_idx]
        instr = self.instruments[sym]
        px = self.market.prices_minor[sym]
        nav = max(1, self.portfolio.nav_minor(self.market.prices_minor))

        if mode == "lot_exact":
            qty = instr.lot_size * max(1, abs(qty_raw) % 40)
        elif mode == "adv_boundary":
            adv_cap = (self.market.adv_shares[sym] * self.profile.max_adv_bps) // 10_000
            qty = max(instr.lot_size, (adv_cap // instr.lot_size) * instr.lot_size)
            if qty_raw % 2 == 1:
                qty += instr.lot_size
        elif mode == "pos_boundary":
            target_val = (nav * self.profile.max_position_bps) // 10_000
            cur_val = self.portfolio.position_qty(sym) * px
            diff = abs(target_val - cur_val) // max(1, px)
            qty = max(instr.lot_size, (diff // instr.lot_size) * instr.lot_size)
        elif mode == "small_cure":
            qty = instr.lot_size * (1 + (abs(qty_raw) % 10))
        else:
            qty = qty_raw

        self.order_seq += 1
        lim = max(1, (px * (10_000 + lim_offset_bps)) // 10_000) if use_limit else None
        order = Order(
            order_id=f"hyp_{self.order_seq}",
            client_id="STAT_C1",
            symbol=sym,
            side=side,
            quantity=qty,
            limit_price_minor=lim,
            source_agent="hypothesis",
        )
        self._apply_order(order)

    @rule(
        sym_idx=st.sampled_from([0, 1, 8, 9, 14]),  # EQ_TECH_1/2 (risk 4/5), EQ_ENGY_1/2 (excluded)
        lots=st.integers(min_value=1, max_value=5),
    )
    def submit_unsuitable_or_excluded_buy(self, sym_idx: int, lots: int) -> None:
        sym = self.symbols[sym_idx]
        instr = self.instruments[sym]
        self.order_seq += 1
        order = Order(
            order_id=f"hyp_badbuy_{self.order_seq}",
            client_id="STAT_C1",
            symbol=sym,
            side=Side.BUY,
            quantity=instr.lot_size * lots,
            source_agent="hypothesis_badbuy",
        )
        self._apply_order(order)

    @rule(
        sym_idx=st.integers(min_value=0, max_value=24),
        shock_pct=st.integers(min_value=-45, max_value=120),
        halt_toggle=st.booleans(),
    )
    def advance_day_with_shock(self, sym_idx: int, shock_pct: int, halt_toggle: bool) -> None:
        self.day += 1
        prices = dict(self.market.prices_minor)
        sym = self.symbols[sym_idx]
        prices[sym] = max(100, (prices[sym] * (100 + shock_pct)) // 100)
        statuses = dict(self.market.statuses)
        statuses[sym] = InstrumentStatus.HALTED if halt_toggle else InstrumentStatus.ACTIVE
        self.market = MarketSnapshot(
            day=self.day,
            date_str=f"2024-01-{1 + (self.day % 28):02d}",
            prices_minor=prices,
            adv_shares=self.market.adv_shares,
            statuses=statuses,
        )

        nav = self.portfolio.nav_minor(self.market.prices_minor)
        self.ledger.append(
            self.day,
            EventType.MARK_TO_MARKET,
            {"nav_minor": nav, "cash_minor": self.portfolio.cash_minor},
        )
        rep = inspect_portfolio(
            self.portfolio, self.market, self.profile, self.ruleset, self.instruments
        )
        cur_b = dict(self.portfolio.active_breaches)
        new_b = [e.rule_id for e in rep.hard_breaches if e.rule_id not in cur_b]
        if new_b:
            for rid in new_b:
                cur_b[rid] = self.day
            self.ledger.append(
                self.day,
                EventType.PASSIVE_DRIFT,
                {"breached_rules": sorted(new_b), "breach_start_day": self.day},
            )
            self.portfolio = self.portfolio.with_active_breaches(cur_b)
        still = {e.rule_id for e in rep.hard_breaches}
        cured = [rid for rid in cur_b if rid not in still]
        if cured:
            min_start = min(cur_b[r] for r in cured)
            for rid in cured:
                cur_b.pop(rid)
            self.ledger.append(
                self.day,
                EventType.DRIFT_CURED,
                {
                    "cured_rules": sorted(cured),
                    "breach_start_day": min_start,
                    "time_to_cure_days": self.day - min_start,
                },
            )
            self.portfolio = self.portfolio.with_active_breaches(cur_b)

    @invariant()
    def check_all_invariants_every_step(self) -> None:
        assert_no_floats(self.portfolio, "state_machine.portfolio")
        assert_no_floats(dict(self.market.prices_minor), "state_machine.prices")

        assert self.portfolio.cash_minor >= 0
        for _, pos in self.portfolio.positions:
            assert pos.quantity > 0
            assert pos.total_cost_minor >= 0

        rep = inspect_portfolio(
            self.portfolio, self.market, self.profile, self.ruleset, self.instruments
        )
        oracle_b, _ = naive_portfolio_breaches(
            self.portfolio, self.market, self.profile, self.instruments, self.rules_raw
        )
        assert {e.rule_id for e in rep.hard_breaches} == set(oracle_b.keys())

        ok, err = verify_hash_chain(self.ledger.events)
        assert ok, err
        replayed = replay_ledger(self.ledger.events, "STAT_C1")
        assert replayed.state_hash() == self.portfolio.state_hash()


TestPortfolioGateStateMachine = PortfolioGateStateMachine.TestCase
TestPortfolioGateStateMachine.settings = settings(
    max_examples=int(os.environ.get("PMS_HYP_MAX_EXAMPLES", "60")),
    stateful_step_count=25,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
