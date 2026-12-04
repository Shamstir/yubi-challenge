"""Deterministic same-day close execution engine."""

from __future__ import annotations

from pms.compliance.gate import GateDecision, GateStatus
from pms.domain.models import (
    ExecutionConfig,
    FillEstimate,
    MarketSnapshot,
    Order,
    Portfolio,
    apply_fill,
    compute_fill,
)
from pms.domain.money import assert_no_floats


def execute_order_at_close(
    portfolio: Portfolio,
    order: Order,
    market: MarketSnapshot,
    exec_cfg: ExecutionConfig,
    decision: GateDecision,
) -> tuple[Portfolio, FillEstimate]:
    """Execute a gate-approved order at same-day close.

    Requires an explicit ALLOW GateDecision from the compliance gate.
    """
    if not isinstance(decision, GateDecision):
        raise TypeError("execute_order_at_close requires a GateDecision")
    if decision.status != GateStatus.ALLOW or decision.fill is None:
        raise PermissionError(
            f"Refusing to execute non-ALLOW order {order.order_id!r}: {decision.reasons}"
        )
    close_price = market.prices_minor[order.symbol]
    fill = compute_fill(order, close_price, exec_cfg)
    assert_no_floats(fill, "fill")
    if fill != decision.fill:
        raise ValueError("Execution fill diverged from gate-evaluated fill")
    next_portfolio = apply_fill(portfolio, fill, market.day)
    return next_portfolio, fill


execute = execute_order_at_close
