"""Pure, fail-closed Compliance Gate (single source of truth)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Sequence

from pms.compliance.rules import (
    ExclusionsRule,
    RuleContext,
    RuleEvaluation,
    RuleSet,
    SuitabilityRule,
)
from pms.domain.models import (
    ClientProfile,
    FillEstimate,
    Instrument,
    MarketSnapshot,
    Order,
    Portfolio,
    Side,
    apply_fill,
    compute_fill,
)
from pms.domain.money import assert_no_floats, is_strict_int


class GateStatus(str, Enum):
    """Gate decision status."""

    ALLOW = "ALLOW"
    REJECT = "REJECT"


@dataclass(frozen=True, slots=True)
class GateReason:
    """Machine-readable rejection or approval reason."""

    code: str
    rule_id: str
    detail: str


@dataclass(frozen=True, slots=True)
class ComplianceReport:
    """Portfolio compliance inspection summary (no order applied)."""

    day: int
    nav_minor: int
    evaluations: tuple[RuleEvaluation, ...]
    hard_breaches: tuple[RuleEvaluation, ...]
    soft_triggers: tuple[RuleEvaluation, ...]

    @property
    def is_breached(self) -> bool:
        return len(self.hard_breaches) > 0

    @property
    def has_soft_trigger(self) -> bool:
        return len(self.soft_triggers) > 0

    def by_rule(self) -> dict[str, RuleEvaluation]:
        return {ev.rule_id: ev for ev in self.evaluations}


@dataclass(frozen=True, slots=True)
class GateDecision:
    """Pure output of the compliance gate."""

    status: GateStatus
    reasons: tuple[GateReason, ...]
    post_trade_portfolio: Portfolio | None
    fill: FillEstimate | None
    ruleset_hash: str
    in_cure_mode: bool

    def __post_init__(self) -> None:
        is_allow = self.status == GateStatus.ALLOW
        has_both = self.post_trade_portfolio is not None and self.fill is not None
        has_any = self.post_trade_portfolio is not None or self.fill is not None
        if is_allow and not has_both:
            raise ValueError("GateDecision ALLOW requires both post_trade_portfolio and fill")
        if not is_allow and has_any:
            raise ValueError("GateDecision non-ALLOW forbids post_trade_portfolio and fill")


def inspect_portfolio(
    portfolio: Portfolio,
    market: MarketSnapshot,
    profile: ClientProfile,
    ruleset: RuleSet,
    instruments: Mapping[str, Instrument],
) -> ComplianceReport:
    """Evaluate all portfolio-state rules on `portfolio` at `market`."""
    day_portfolio = portfolio.for_day(market.day)
    nav = day_portfolio.nav_minor(market.prices_minor)
    ctx = RuleContext(
        portfolio=day_portfolio,
        market=market,
        profile=profile,
        instruments=instruments,
        pre_nav_minor=nav,
        precomputed_nav_minor=nav,
    )
    evals: list[RuleEvaluation] = []
    hard: list[RuleEvaluation] = []
    soft: list[RuleEvaluation] = []
    for rule in ruleset.rules:
        if rule.is_trade_only:
            continue
        ev = rule.evaluate(ctx)
        evals.append(ev)
        if ev.hard_breach:
            hard.append(ev)
        if ev.soft_trigger:
            soft.append(ev)
    return ComplianceReport(
        day=market.day,
        nav_minor=nav,
        evaluations=tuple(evals),
        hard_breaches=tuple(hard),
        soft_triggers=tuple(soft),
    )


def _validate_inputs(
    portfolio: Portfolio,
    order: Order,
    market: MarketSnapshot,
    profile: ClientProfile,
    ruleset: RuleSet,
    instruments: Mapping[str, Instrument],
) -> None:
    """Strict structural and float-free input validation (fail closed on error)."""
    if not isinstance(portfolio, Portfolio):
        raise TypeError("portfolio must be Portfolio")
    if not isinstance(order, Order):
        raise TypeError("order must be Order")
    if not isinstance(market, MarketSnapshot):
        raise TypeError("market must be MarketSnapshot")
    if not isinstance(profile, ClientProfile):
        raise TypeError("profile must be ClientProfile")
    if not isinstance(ruleset, RuleSet):
        raise TypeError("ruleset must be RuleSet")

    assert_no_floats(order, "order")

    if order.client_id != portfolio.client_id or order.client_id != profile.client_id:
        raise ValueError("client_id mismatch between order, portfolio, and profile")
    if not order.order_id or not isinstance(order.order_id, str):
        raise ValueError("order_id must be non-empty string")
    if not isinstance(order.side, Side):
        raise TypeError("order.side must be Side")
    if not is_strict_int(order.quantity) or order.quantity <= 0:
        raise ValueError(f"order.quantity must be positive strict int, got {order.quantity!r}")
    if order.limit_price_minor is not None:
        if not is_strict_int(order.limit_price_minor) or order.limit_price_minor <= 0:
            raise ValueError("limit_price_minor must be positive strict int")
    if order.symbol not in instruments:
        raise KeyError(f"Unknown instrument {order.symbol!r}")
    if order.symbol not in market.prices_minor:
        raise KeyError(f"Missing market price for {order.symbol!r}")


def _check_buy_eligibility(
    order: Order,
    profile: ClientProfile,
    ruleset: RuleSet,
    instruments: Mapping[str, Instrument],
) -> list[GateReason]:
    """Ensure BUY orders never acquire excluded or unsuitable instruments."""
    if order.side != Side.BUY:
        return []
    instr = instruments[order.symbol]
    reasons: list[GateReason] = []
    for rule in ruleset.rules:
        if isinstance(rule, ExclusionsRule) and rule.is_excluded(instr, profile):
            reasons.append(
                GateReason(
                    code="EXCLUDED_BUY",
                    rule_id=rule.rule_id,
                    detail=f"Cannot buy excluded instrument {instr.symbol} ({instr.sector})",
                )
            )
        elif isinstance(rule, SuitabilityRule):
            max_r = rule.effective_max_risk(profile)
            if instr.risk_rating > max_r:
                reasons.append(
                    GateReason(
                        code="UNSUITABLE_BUY",
                        rule_id=rule.rule_id,
                        detail=f"Instrument risk {instr.risk_rating} exceeds client limit {max_r}",
                    )
                )
    return reasons


def evaluate_order(
    portfolio: Portfolio,
    order: Order,
    market: MarketSnapshot,
    profile: ClientProfile,
    ruleset: RuleSet,
    instruments: Mapping[str, Instrument],
) -> GateDecision:
    """Pure, fail-closed compliance gate evaluating hypothetical post-fill state."""
    ruleset_hash = getattr(ruleset, "ruleset_hash", "INVALID_RULESET")
    try:
        _validate_inputs(portfolio, order, market, profile, ruleset, instruments)

        pre_portfolio = portfolio.for_day(market.day)
        pre_nav = pre_portfolio.nav_minor(market.prices_minor)
        if pre_nav <= 0:
            return GateDecision(
                status=GateStatus.REJECT,
                reasons=(
                    GateReason("NON_POSITIVE_NAV", "portfolio", f"Pre-trade NAV={pre_nav} <= 0"),
                ),
                post_trade_portfolio=None,
                fill=None,
                ruleset_hash=ruleset_hash,
                in_cure_mode=True,
            )

        pre_report = inspect_portfolio(pre_portfolio, market, profile, ruleset, instruments)
        pre_by_rule = pre_report.by_rule()
        in_cure_mode = pre_report.is_breached

        close_price = market.prices_minor[order.symbol]
        fill = compute_fill(order, close_price, ruleset.execution)
        post_portfolio = apply_fill(pre_portfolio, fill, market.day)
        post_nav = post_portfolio.nav_minor(market.prices_minor)

        post_ctx = RuleContext(
            portfolio=post_portfolio,
            market=market,
            profile=profile,
            instruments=instruments,
            order=order,
            fill=fill,
            pre_nav_minor=pre_nav,
            precomputed_nav_minor=post_nav,
        )

        reasons: list[GateReason] = _check_buy_eligibility(
            order, profile, ruleset, instruments
        )

        post_evals: dict[str, RuleEvaluation] = {}
        for rule in ruleset.rules:
            ev = rule.evaluate(post_ctx)
            post_evals[rule.rule_id] = ev

            # Rules that can never be violated even in cure mode (trade-level & core safety)
            if not rule.allows_cure_trade and ev.hard_breach:
                reasons.append(
                    GateReason(
                        code="HARD_RULE_VIOLATION",
                        rule_id=rule.rule_id,
                        detail=ev.detail or f"Rule {rule.rule_id} violated",
                    )
                )

        if not in_cure_mode:
            # Normal mode: zero post-trade breaches permitted
            for rule in ruleset.rules:
                if not rule.allows_cure_trade:
                    continue
                ev = post_evals[rule.rule_id]
                if ev.hard_breach:
                    reasons.append(
                        GateReason(
                            code="HARD_RULE_VIOLATION",
                            rule_id=rule.rule_id,
                            detail=ev.detail or f"Post-trade breach on {rule.rule_id}",
                        )
                    )
        else:
            # Passive-drift cure mode: per-rule monotonicity
            strictly_improved = False
            for rule in ruleset.rules:
                if not rule.allows_cure_trade:
                    continue
                pre_ev = pre_by_rule[rule.rule_id]
                post_ev = post_evals[rule.rule_id]

                if not pre_ev.hard_breach:
                    if post_ev.hard_breach:
                        reasons.append(
                            GateReason(
                                code="NEW_BREACH_IN_CURE",
                                rule_id=rule.rule_id,
                                detail=post_ev.detail
                                or f"Unbreached rule {rule.rule_id} became breached",
                            )
                        )
                else:
                    new_sub = post_ev.breached_items - pre_ev.breached_items
                    if new_sub:
                        reasons.append(
                            GateReason(
                                code="NEW_SUB_BREACH_IN_CURE",
                                rule_id=rule.rule_id,
                                detail=f"New breached items {sorted(new_sub)} in {rule.rule_id}",
                            )
                        )
                    if post_ev.excess > pre_ev.excess:
                        reasons.append(
                            GateReason(
                                code="BREACH_WORSENED",
                                rule_id=rule.rule_id,
                                detail=f"Rule {rule.rule_id} excess worsened: {pre_ev.excess} -> {post_ev.excess}",
                            )
                        )
                    elif post_ev.excess < pre_ev.excess:
                        strictly_improved = True

            if not strictly_improved:
                reasons.append(
                    GateReason(
                        code="NO_CURE_IMPROVEMENT",
                        rule_id="cure_monotonicity",
                        detail="Order did not strictly improve any breached rule during passive drift",
                    )
                )

        if reasons:
            return GateDecision(
                status=GateStatus.REJECT,
                reasons=tuple(reasons),
                post_trade_portfolio=None,
                fill=None,
                ruleset_hash=ruleset_hash,
                in_cure_mode=in_cure_mode,
            )

        return GateDecision(
            status=GateStatus.ALLOW,
            reasons=(),
            post_trade_portfolio=post_portfolio,
            fill=fill,
            ruleset_hash=ruleset_hash,
            in_cure_mode=in_cure_mode,
        )

    except Exception as exc:  # Fail closed on any ambiguity or malformed input
        return GateDecision(
            status=GateStatus.REJECT,
            reasons=(
                GateReason(
                    code="FAIL_CLOSED_ERROR",
                    rule_id="gate",
                    detail=f"{type(exc).__name__}: {exc}",
                ),
            ),
            post_trade_portfolio=None,
            fill=None,
            ruleset_hash=ruleset_hash,
            in_cure_mode=False,
        )


def evaluate_batch(
    portfolio: Portfolio,
    orders: Sequence[Order],
    market: MarketSnapshot,
    profile: ClientProfile,
    ruleset: RuleSet,
    instruments: Mapping[str, Instrument],
) -> tuple[list[GateDecision], Portfolio]:
    """Sequentially evaluate a batch of orders against evolving post-trade state."""
    current = portfolio
    decisions: list[GateDecision] = []
    for order in orders:
        decision = evaluate_order(current, order, market, profile, ruleset, instruments)
        decisions.append(decision)
        if decision.status == GateStatus.ALLOW:
            assert decision.post_trade_portfolio is not None
            current = decision.post_trade_portfolio
    return decisions, current
