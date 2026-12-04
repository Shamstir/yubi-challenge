"""Declarative compliance rules loaded from YAML without floats."""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, ClassVar, Mapping

import yaml

from pms.domain.models import (
    AssetBand,
    AssetClass,
    ClientProfile,
    ExecutionConfig,
    FillEstimate,
    Instrument,
    InstrumentStatus,
    MarketSnapshot,
    Order,
    Portfolio,
    Side,
)
from pms.domain.money import BPS_SCALE, assert_no_floats, is_strict_int


@dataclass(frozen=True, slots=True)
class RuleEvaluation:
    """Result of evaluating one registered compliance rule."""

    rule_id: str
    hard_breach: bool
    soft_trigger: bool
    excess: int | Fraction
    detail: str = ""
    breached_items: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if isinstance(self.excess, bool) or not isinstance(self.excess, (int, Fraction)):
            raise TypeError(f"RuleEvaluation.excess must be int or Fraction, got {type(self.excess).__name__}")
        if self.excess < 0:
            raise ValueError(f"RuleEvaluation.excess must be non-negative, got {self.excess!r}")
        if self.hard_breach != (self.excess > 0):
            raise ValueError(
                f"RuleEvaluation invariant violated: hard_breach={self.hard_breach} with excess={self.excess!r}"
            )


@dataclass(frozen=True, slots=True)
class RuleContext:
    """Immutable context passed to each rule's evaluate() method."""

    portfolio: Portfolio
    market: MarketSnapshot
    profile: ClientProfile
    instruments: Mapping[str, Instrument]
    order: Order | None = None
    fill: FillEstimate | None = None
    pre_nav_minor: int | None = None
    precomputed_nav_minor: int | None = None

    def nav_minor(self) -> int:
        if self.precomputed_nav_minor is not None:
            return self.precomputed_nav_minor
        return self.portfolio.nav_minor(self.market.prices_minor)


class ComplianceRule(ABC):
    """Base class for all registered declarative compliance rules."""

    rule_type: ClassVar[str]
    is_trade_only: ClassVar[bool] = False
    allows_cure_trade: ClassVar[bool] = True

    def __init__(self, rule_id: str, params: Mapping[str, Any]) -> None:
        assert_no_floats(dict(params), f"rule[{rule_id}].params")
        self.rule_id = rule_id
        self.params = dict(params)

    @abstractmethod
    def evaluate(self, ctx: RuleContext) -> RuleEvaluation:
        """Evaluate rule and return (hard_breach, soft_trigger, exact excess)."""


RULE_REGISTRY: dict[str, type[ComplianceRule]] = {}


def register_rule(rule_type: str):
    """Class decorator registering a ComplianceRule subclass by YAML type name."""

    def decorator(cls: type[ComplianceRule]) -> type[ComplianceRule]:
        if rule_type in RULE_REGISTRY:
            raise ValueError(f"Duplicate rule type registration: {rule_type!r}")
        cls.rule_type = rule_type
        RULE_REGISTRY[rule_type] = cls
        return cls

    return decorator


def _require_int_param(
    params: Mapping[str, Any],
    key: str,
    minimum: int = 0,
    maximum: int | None = None,
) -> int:
    if key not in params:
        raise ValueError(f"Missing required integer parameter {key!r}")
    val = params[key]
    if not is_strict_int(val) or val < minimum:
        raise ValueError(f"Parameter {key!r} must be int >= {minimum}, got {val!r}")
    if maximum is not None and val > maximum:
        raise ValueError(f"Parameter {key!r} must be int <= {maximum}, got {val!r}")
    return val


@register_rule("no_shorting")
class NoShortingRule(ComplianceRule):
    """Forbids negative share quantities in any position."""

    allows_cure_trade: ClassVar[bool] = False

    def evaluate(self, ctx: RuleContext) -> RuleEvaluation:
        short_qty = 0
        items: list[str] = []
        for sym, pos in ctx.portfolio.positions:
            if pos.quantity < 0:
                short_qty += -pos.quantity
                items.append(sym)
        if short_qty > 0:
            return RuleEvaluation(
                rule_id=self.rule_id,
                hard_breach=True,
                soft_trigger=True,
                excess=short_qty,
                detail=f"Short positions detected: {','.join(items)}",
                breached_items=frozenset(items),
            )
        return RuleEvaluation(self.rule_id, False, False, 0)


@register_rule("no_negative_cash")
class NoNegativeCashRule(ComplianceRule):
    """Forbids leverage / negative settled cash balance."""

    allows_cure_trade: ClassVar[bool] = False

    def evaluate(self, ctx: RuleContext) -> RuleEvaluation:
        if ctx.portfolio.cash_minor < 0:
            deficit = -ctx.portfolio.cash_minor
            return RuleEvaluation(
                rule_id=self.rule_id,
                hard_breach=True,
                soft_trigger=True,
                excess=deficit,
                detail=f"Negative cash balance: {ctx.portfolio.cash_minor} minor units",
            )
        return RuleEvaluation(self.rule_id, False, False, 0)


@register_rule("instrument_tradable")
class InstrumentTradableRule(ComplianceRule):
    """Rejects orders on unknown, HALTED, or DELISTED instruments."""

    is_trade_only: ClassVar[bool] = True
    allows_cure_trade: ClassVar[bool] = False

    def evaluate(self, ctx: RuleContext) -> RuleEvaluation:
        if ctx.order is None:
            return RuleEvaluation(self.rule_id, False, False, 0)
        sym = ctx.order.symbol
        if sym not in ctx.instruments:
            return RuleEvaluation(
                self.rule_id, True, True, 1, f"Unknown instrument {sym!r}"
            )
        status = ctx.market.statuses.get(sym, InstrumentStatus.DELISTED)
        if status != InstrumentStatus.ACTIVE:
            return RuleEvaluation(
                self.rule_id,
                True,
                True,
                1,
                f"Instrument {sym!r} is {status.value}",
            )
        return RuleEvaluation(self.rule_id, False, False, 0)


@register_rule("lot_size")
class LotSizeRule(ComplianceRule):
    """Requires order quantity to be a positive multiple of instrument lot_size."""

    is_trade_only: ClassVar[bool] = True
    allows_cure_trade: ClassVar[bool] = False

    def evaluate(self, ctx: RuleContext) -> RuleEvaluation:
        if ctx.order is None:
            return RuleEvaluation(self.rule_id, False, False, 0)
        instr = ctx.instruments.get(ctx.order.symbol)
        if instr is None:
            return RuleEvaluation(self.rule_id, True, True, 1, "Unknown instrument")
        qty = ctx.order.quantity
        if not is_strict_int(qty) or qty <= 0 or qty % instr.lot_size != 0:
            return RuleEvaluation(
                self.rule_id,
                True,
                True,
                1,
                f"Quantity {qty} is not a positive multiple of lot_size {instr.lot_size}",
            )
        return RuleEvaluation(self.rule_id, False, False, 0)


@register_rule("limit_price")
class LimitPriceRule(ComplianceRule):
    """Checks fill execution price against optional order limit_price_minor."""

    is_trade_only: ClassVar[bool] = True
    allows_cure_trade: ClassVar[bool] = False

    def evaluate(self, ctx: RuleContext) -> RuleEvaluation:
        if ctx.order is None or ctx.order.limit_price_minor is None or ctx.fill is None:
            return RuleEvaluation(self.rule_id, False, False, 0)
        lim = ctx.order.limit_price_minor
        if not is_strict_int(lim) or lim <= 0:
            return RuleEvaluation(self.rule_id, True, True, 1, "Invalid limit price")
        if ctx.order.side == Side.BUY and ctx.fill.exec_price_minor > lim:
            return RuleEvaluation(
                self.rule_id,
                True,
                True,
                ctx.fill.exec_price_minor - lim,
                f"BUY exec price {ctx.fill.exec_price_minor} > limit {lim}",
            )
        if ctx.order.side == Side.SELL and ctx.fill.exec_price_minor < lim:
            return RuleEvaluation(
                self.rule_id,
                True,
                True,
                lim - ctx.fill.exec_price_minor,
                f"SELL exec price {ctx.fill.exec_price_minor} < limit {lim}",
            )
        return RuleEvaluation(self.rule_id, False, False, 0)


@register_rule("liquidity_adv")
class LiquidityAdvRule(ComplianceRule):
    """Caps same-day traded shares in an instrument as bps of ADV."""

    is_trade_only: ClassVar[bool] = True
    allows_cure_trade: ClassVar[bool] = False

    def __init__(self, rule_id: str, params: Mapping[str, Any]) -> None:
        super().__init__(rule_id, params)
        self.max_adv_bps = _require_int_param(params, "max_adv_bps", 0, BPS_SCALE)
        self.soft_trigger_bps = _require_int_param(params, "soft_trigger_bps", 1, BPS_SCALE)

    def evaluate(self, ctx: RuleContext) -> RuleEvaluation:
        if ctx.order is None:
            return RuleEvaluation(self.rule_id, False, False, 0)
        sym = ctx.order.symbol
        adv = ctx.market.adv_shares.get(sym)
        if adv is None or adv <= 0:
            return RuleEvaluation(self.rule_id, True, True, 1, f"Missing ADV for {sym!r}")
        eff_bps = min(self.max_adv_bps, ctx.profile.max_adv_bps)
        traded_shares = ctx.portfolio.day_shares_for(sym, ctx.market.day)
        lhs = traded_shares * BPS_SCALE
        rhs = adv * eff_bps
        if lhs > rhs:
            return RuleEvaluation(
                self.rule_id,
                True,
                True,
                lhs - rhs,
                f"Daily traded {traded_shares} shares exceeds {eff_bps} bps of ADV {adv}",
                frozenset({sym}),
            )
        soft = (lhs * BPS_SCALE) >= (rhs * self.soft_trigger_bps) and eff_bps > 0
        return RuleEvaluation(self.rule_id, False, soft, 0)


@register_rule("daily_turnover")
class DailyTurnoverRule(ComplianceRule):
    """Caps daily traded notional as bps of post-trade NAV."""

    allows_cure_trade: ClassVar[bool] = False

    def __init__(self, rule_id: str, params: Mapping[str, Any]) -> None:
        super().__init__(rule_id, params)
        self.max_daily_turnover_bps = _require_int_param(
            params, "max_daily_turnover_bps", 0, BPS_SCALE
        )
        self.soft_trigger_bps = _require_int_param(params, "soft_trigger_bps", 1, BPS_SCALE)

    def evaluate(self, ctx: RuleContext) -> RuleEvaluation:
        nav = ctx.nav_minor()
        if nav <= 0:
            return RuleEvaluation(self.rule_id, True, True, 1, "Non-positive NAV")
        eff_bps = min(self.max_daily_turnover_bps, ctx.profile.max_daily_turnover_bps)
        turnover = ctx.portfolio.effective_day_turnover(ctx.market.day)
        lhs = turnover * BPS_SCALE
        rhs = nav * eff_bps
        if lhs > rhs:
            return RuleEvaluation(
                self.rule_id,
                True,
                True,
                lhs - rhs,
                f"Daily turnover {turnover} exceeds {eff_bps} bps of NAV {nav}",
            )
        soft = (lhs * BPS_SCALE) >= (rhs * self.soft_trigger_bps) and eff_bps > 0 and turnover > 0
        return RuleEvaluation(self.rule_id, False, soft, 0)


@register_rule("min_cash_buffer")
class MinCashBufferRule(ComplianceRule):
    """Requires settled cash_minor >= effective_min_cash_bps of NAV."""

    def __init__(self, rule_id: str, params: Mapping[str, Any]) -> None:
        super().__init__(rule_id, params)
        self.min_cash_bps = _require_int_param(params, "min_cash_bps", 0, BPS_SCALE)
        self.soft_trigger_bps = _require_int_param(params, "soft_trigger_bps", 1, BPS_SCALE)

    def evaluate(self, ctx: RuleContext) -> RuleEvaluation:
        nav = ctx.nav_minor()
        if nav <= 0:
            return RuleEvaluation(self.rule_id, True, True, max(1, -nav), "Non-positive NAV")
        eff_bps = max(self.min_cash_bps, ctx.profile.min_cash_bps)
        lhs = ctx.portfolio.cash_minor * BPS_SCALE
        rhs = nav * eff_bps
        if lhs < rhs:
            return RuleEvaluation(
                self.rule_id,
                True,
                True,
                Fraction(rhs - lhs, nav * BPS_SCALE),
                f"Cash {ctx.portfolio.cash_minor} below {eff_bps} bps of NAV {nav}",
            )
        # Soft trigger when cash <= floor / (soft_trigger_bps / 10000), i.e., cash * soft <= nav * eff_bps
        soft = eff_bps > 0 and (ctx.portfolio.cash_minor * self.soft_trigger_bps) <= (nav * eff_bps)
        return RuleEvaluation(self.rule_id, False, soft, 0)


@register_rule("max_position_weight")
class MaxPositionWeightRule(ComplianceRule):
    """Caps single-instrument market value as bps of NAV."""

    def __init__(self, rule_id: str, params: Mapping[str, Any]) -> None:
        super().__init__(rule_id, params)
        self.max_position_bps = _require_int_param(params, "max_position_bps", 1, BPS_SCALE)
        self.soft_trigger_bps = _require_int_param(params, "soft_trigger_bps", 1, BPS_SCALE)

    def evaluate(self, ctx: RuleContext) -> RuleEvaluation:
        nav = ctx.nav_minor()
        if nav <= 0:
            return RuleEvaluation(self.rule_id, True, True, 1, "Non-positive NAV")
        eff_bps = min(self.max_position_bps, ctx.profile.max_position_bps)
        rhs = nav * eff_bps
        total_excess = 0
        soft = False
        breached: list[str] = []
        for sym, pos in ctx.portfolio.positions:
            if pos.quantity <= 0:
                continue
            val = pos.quantity * ctx.market.prices_minor[sym]
            lhs = val * BPS_SCALE
            if lhs > rhs:
                total_excess += lhs - rhs
                breached.append(sym)
            elif (lhs * BPS_SCALE) >= (rhs * self.soft_trigger_bps):
                soft = True
        if total_excess > 0:
            return RuleEvaluation(
                self.rule_id,
                True,
                True,
                Fraction(total_excess, nav * BPS_SCALE),
                f"Position cap {eff_bps} bps exceeded by {','.join(breached)}",
                frozenset(breached),
            )
        return RuleEvaluation(self.rule_id, False, soft, 0)


@register_rule("max_sector_weight")
class MaxSectorWeightRule(ComplianceRule):
    """Caps aggregate sector market value as bps of NAV."""

    def __init__(self, rule_id: str, params: Mapping[str, Any]) -> None:
        super().__init__(rule_id, params)
        self.max_sector_bps = _require_int_param(params, "max_sector_bps", 1, BPS_SCALE)
        self.soft_trigger_bps = _require_int_param(params, "soft_trigger_bps", 1, BPS_SCALE)

    def evaluate(self, ctx: RuleContext) -> RuleEvaluation:
        nav = ctx.nav_minor()
        if nav <= 0:
            return RuleEvaluation(self.rule_id, True, True, 1, "Non-positive NAV")
        eff_bps = min(self.max_sector_bps, ctx.profile.max_sector_bps)
        rhs = nav * eff_bps
        sector_vals: dict[str, int] = {}
        for sym, pos in ctx.portfolio.positions:
            if pos.quantity <= 0:
                continue
            instr = ctx.instruments[sym]
            sector_vals[instr.sector] = (
                sector_vals.get(instr.sector, 0)
                + pos.quantity * ctx.market.prices_minor[sym]
            )
        total_excess = 0
        soft = False
        breached: list[str] = []
        for sector in sorted(sector_vals):
            lhs = sector_vals[sector] * BPS_SCALE
            if lhs > rhs:
                total_excess += lhs - rhs
                breached.append(sector)
            elif (lhs * BPS_SCALE) >= (rhs * self.soft_trigger_bps):
                soft = True
        if total_excess > 0:
            return RuleEvaluation(
                self.rule_id,
                True,
                True,
                Fraction(total_excess, nav * BPS_SCALE),
                f"Sector cap {eff_bps} bps exceeded by {','.join(breached)}",
                frozenset(breached),
            )
        return RuleEvaluation(self.rule_id, False, soft, 0)


@register_rule("asset_class_band")
class AssetClassBandRule(ComplianceRule):
    """Enforces min/max allocation band for one AssetClass."""

    def __init__(self, rule_id: str, params: Mapping[str, Any]) -> None:
        super().__init__(rule_id, params)
        ac_raw = params.get("asset_class")
        if not isinstance(ac_raw, str):
            raise ValueError("asset_class_band requires string asset_class")
        self.asset_class = AssetClass(ac_raw)
        self.min_bps = _require_int_param(params, "min_bps", 0, BPS_SCALE)
        self.max_bps = _require_int_param(params, "max_bps", 0, BPS_SCALE)
        self.soft_trigger_bps = _require_int_param(params, "soft_trigger_bps", 1, BPS_SCALE)
        if self.min_bps > self.max_bps:
            raise ValueError(f"Invalid asset_class_band [{self.min_bps}, {self.max_bps}]")

    def effective_band(self, profile: ClientProfile) -> AssetBand:
        cband = profile.band_for(self.asset_class)
        if cband is None:
            return AssetBand(self.min_bps, self.max_bps)
        eff_min = max(self.min_bps, cband.min_bps)
        eff_max = min(self.max_bps, cband.max_bps)
        return AssetBand(eff_min, eff_max)

    def evaluate(self, ctx: RuleContext) -> RuleEvaluation:
        nav = ctx.nav_minor()
        if nav <= 0:
            return RuleEvaluation(self.rule_id, True, True, 1, "Non-positive NAV")
        try:
            band = self.effective_band(ctx.profile)
        except ValueError as exc:
            return RuleEvaluation(self.rule_id, True, True, 1, str(exc))

        class_val = 0
        for sym, pos in ctx.portfolio.positions:
            if pos.quantity > 0 and ctx.instruments[sym].asset_class == self.asset_class:
                class_val += pos.quantity * ctx.market.prices_minor[sym]

        lhs = class_val * BPS_SCALE
        min_rhs = nav * band.min_bps
        max_rhs = nav * band.max_bps
        if lhs < min_rhs:
            return RuleEvaluation(
                self.rule_id,
                True,
                True,
                Fraction(min_rhs - lhs, nav * BPS_SCALE),
                f"{self.asset_class.value} weight below min {band.min_bps} bps",
                frozenset({f"{self.asset_class.value}:MIN"}),
            )
        if lhs > max_rhs:
            return RuleEvaluation(
                self.rule_id,
                True,
                True,
                Fraction(lhs - max_rhs, nav * BPS_SCALE),
                f"{self.asset_class.value} weight above max {band.max_bps} bps",
                frozenset({f"{self.asset_class.value}:MAX"}),
            )
        soft_upper = band.max_bps > 0 and (lhs * BPS_SCALE) >= (max_rhs * self.soft_trigger_bps)
        soft_lower = band.min_bps > 0 and (class_val * self.soft_trigger_bps) <= (nav * band.min_bps)
        return RuleEvaluation(self.rule_id, False, soft_upper or soft_lower, 0)


@register_rule("exclusions")
class ExclusionsRule(ComplianceRule):
    """Forbids holding (and buying) excluded sectors or symbols."""

    def __init__(self, rule_id: str, params: Mapping[str, Any]) -> None:
        super().__init__(rule_id, params)
        self.excluded_sectors = frozenset(params.get("excluded_sectors", []))
        self.excluded_symbols = frozenset(params.get("excluded_symbols", []))

    def is_excluded(self, instr: Instrument, profile: ClientProfile) -> bool:
        return (
            instr.symbol in self.excluded_symbols
            or instr.symbol in profile.excluded_symbols
            or instr.sector in self.excluded_sectors
            or instr.sector in profile.excluded_sectors
        )

    def evaluate(self, ctx: RuleContext) -> RuleEvaluation:
        excess = 0
        breached: list[str] = []
        for sym, pos in ctx.portfolio.positions:
            if pos.quantity <= 0:
                continue
            instr = ctx.instruments[sym]
            if self.is_excluded(instr, ctx.profile):
                excess += pos.quantity * ctx.market.prices_minor[sym]
                breached.append(sym)
        if excess > 0:
            return RuleEvaluation(
                self.rule_id,
                True,
                True,
                excess,
                f"Excluded instrument(s) held: {','.join(breached)}",
                frozenset(breached),
            )
        return RuleEvaluation(self.rule_id, False, False, 0)


@register_rule("suitability")
class SuitabilityRule(ComplianceRule):
    """Ensures held instruments satisfy client risk tolerance and horizon limits."""

    def __init__(self, rule_id: str, params: Mapping[str, Any]) -> None:
        super().__init__(rule_id, params)
        self.default_max_risk = _require_int_param(params, "default_max_risk", 1, 5)
        raw_caps = params.get("horizon_caps", [])
        caps: list[tuple[int, int]] = []
        for item in raw_caps:
            h = _require_int_param(item, "max_horizon_exclusive", 1)
            r = _require_int_param(item, "max_risk", 1, 5)
            caps.append((h, r))
        caps.sort(key=lambda pair: pair[0])
        self.horizon_caps = tuple(caps)

    def effective_max_risk(self, profile: ClientProfile) -> int:
        cap = min(self.default_max_risk, profile.risk_tolerance, profile.max_risk_rating)
        for horizon_excl, max_r in self.horizon_caps:
            if profile.horizon_years < horizon_excl:
                cap = min(cap, max_r)
                break
        return cap

    def evaluate(self, ctx: RuleContext) -> RuleEvaluation:
        max_risk = self.effective_max_risk(ctx.profile)
        excess = 0
        breached: list[str] = []
        for sym, pos in ctx.portfolio.positions:
            if pos.quantity <= 0:
                continue
            instr = ctx.instruments[sym]
            if instr.risk_rating > max_risk:
                excess += pos.quantity * ctx.market.prices_minor[sym]
                breached.append(sym)
        if excess > 0:
            return RuleEvaluation(
                self.rule_id,
                True,
                True,
                excess,
                f"Unsuitable risk rating (> {max_risk}) held: {','.join(breached)}",
                frozenset(breached),
            )
        return RuleEvaluation(self.rule_id, False, False, 0)


@dataclass(frozen=True)
class RuleSet:
    """Declarative collection of registered rules + execution config."""

    version: int
    execution: ExecutionConfig
    rules: tuple[ComplianceRule, ...]
    raw_config: dict[str, Any] = field(repr=False)
    ruleset_hash: str = field(init=False)

    def __post_init__(self) -> None:
        assert_no_floats(self.raw_config, "RuleSet.raw_config")
        seen_ids: set[str] = set()
        for rule in self.rules:
            if rule.rule_id in seen_ids:
                raise ValueError(f"Duplicate rule_id in RuleSet: {rule.rule_id!r}")
            if rule.is_trade_only and rule.allows_cure_trade:
                raise ValueError(
                    f"Rule {rule.rule_id!r} cannot be both is_trade_only and allows_cure_trade"
                )
            seen_ids.add(rule.rule_id)
        canonical = json.dumps(self.raw_config, sort_keys=True, separators=(",", ":")).encode("utf-8")
        object.__setattr__(self, "ruleset_hash", hashlib.sha256(canonical).hexdigest())

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RuleSet:
        assert_no_floats(data, "rules_yaml")
        version = _require_int_param(data, "version", 1)
        exec_raw = data.get("execution", {})
        exec_cfg = ExecutionConfig(
            slippage_bps=_require_int_param(exec_raw, "slippage_bps", 0, BPS_SCALE),
            fee_bps=_require_int_param(exec_raw, "fee_bps", 0, BPS_SCALE),
            min_fee_minor=_require_int_param(exec_raw, "min_fee_minor", 0),
        )
        rules_list: list[ComplianceRule] = []
        for entry in data.get("rules", []):
            rule_id = entry["id"]
            rule_type = entry["type"]
            params = entry.get("params", {})
            if rule_type not in RULE_REGISTRY:
                raise ValueError(f"Unregistered rule type: {rule_type!r}")
            rule_cls = RULE_REGISTRY[rule_type]
            rules_list.append(rule_cls(rule_id=rule_id, params=params))
        return cls(
            version=version,
            execution=exec_cfg,
            rules=tuple(rules_list),
            raw_config=data,
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> RuleSet:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("RuleSet YAML root must be a mapping")
        return cls.from_dict(raw)

    def with_updated_rule(self, rule_id: str, new_params: Mapping[str, Any]) -> RuleSet:
        """Return a new RuleSet with updated parameters for one rule_id."""
        assert_no_floats(dict(new_params), f"updated_rule[{rule_id}]")
        updated_raw = json.loads(json.dumps(self.raw_config))
        found = False
        for entry in updated_raw.get("rules", []):
            if entry.get("id") == rule_id:
                entry["params"] = dict(new_params)
                found = True
                break
        if not found:
            raise KeyError(f"Rule id {rule_id!r} not found in RuleSet")
        return RuleSet.from_dict(updated_raw)
