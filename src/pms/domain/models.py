"""Immutable domain models for instruments, clients, orders, portfolios, and fills."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from typing import Mapping

from pms.domain.money import bps_of, is_strict_int


class AssetClass(str, Enum):
    """Supported asset classes."""

    EQUITY = "EQUITY"
    BOND = "BOND"
    GOLD = "GOLD"
    CASH_LIKE = "CASH_LIKE"


class Side(str, Enum):
    """Order side."""

    BUY = "BUY"
    SELL = "SELL"


class InstrumentStatus(str, Enum):
    """Market tradability status of an instrument."""

    ACTIVE = "ACTIVE"
    HALTED = "HALTED"
    DELISTED = "DELISTED"


@dataclass(frozen=True, slots=True)
class Instrument:
    """Static and baseline liquidity metadata for a tradable instrument."""

    symbol: str
    asset_class: AssetClass
    sector: str
    risk_rating: int
    lot_size: int
    adv_shares: int
    initial_price_minor: int = 10_000

    def __post_init__(self) -> None:
        if not self.symbol or not isinstance(self.symbol, str):
            raise ValueError("symbol must be a non-empty string")
        if not isinstance(self.asset_class, AssetClass):
            raise TypeError("asset_class must be AssetClass")
        if not self.sector or not isinstance(self.sector, str):
            raise ValueError("sector must be a non-empty string")
        if not is_strict_int(self.risk_rating) or not (1 <= self.risk_rating <= 5):
            raise ValueError("risk_rating must be integer in [1, 5]")
        if not is_strict_int(self.lot_size) or self.lot_size <= 0:
            raise ValueError("lot_size must be a positive integer")
        if not is_strict_int(self.adv_shares) or self.adv_shares <= 0:
            raise ValueError("adv_shares must be a positive integer")
        if not is_strict_int(self.initial_price_minor) or self.initial_price_minor <= 0:
            raise ValueError("initial_price_minor must be a positive integer")


@dataclass(frozen=True, slots=True)
class AssetBand:
    """Min/max allocation band for an asset class in integer basis points."""

    min_bps: int
    max_bps: int

    def __post_init__(self) -> None:
        if not is_strict_int(self.min_bps) or not is_strict_int(self.max_bps):
            raise TypeError("AssetBand limits must be strict integers")
        if not (0 <= self.min_bps <= self.max_bps <= 10_000):
            raise ValueError(f"Invalid AssetBand [{self.min_bps}, {self.max_bps}]")


@dataclass(frozen=True, slots=True)
class ClientProfile:
    """Client mandate, risk tolerance, liquidity needs, exclusions, and limits."""

    client_id: str
    risk_profile_name: str
    risk_tolerance: int
    horizon_years: int
    min_cash_bps: int
    max_position_bps: int
    max_sector_bps: int
    max_daily_turnover_bps: int
    max_adv_bps: int
    max_risk_rating: int
    excluded_sectors: frozenset[str] = frozenset()
    excluded_symbols: frozenset[str] = frozenset()
    asset_bands: tuple[tuple[AssetClass, AssetBand], ...] = ()

    def __post_init__(self) -> None:
        if not self.client_id:
            raise ValueError("client_id must be non-empty")
        for attr in (
            "risk_tolerance",
            "horizon_years",
            "min_cash_bps",
            "max_position_bps",
            "max_sector_bps",
            "max_daily_turnover_bps",
            "max_adv_bps",
            "max_risk_rating",
        ):
            if not is_strict_int(getattr(self, attr)):
                raise TypeError(f"ClientProfile.{attr} must be strict int")
        if not (1 <= self.risk_tolerance <= 5):
            raise ValueError("risk_tolerance must be in [1, 5]")
        if not (1 <= self.max_risk_rating <= 5):
            raise ValueError("max_risk_rating must be in [1, 5]")
        if self.horizon_years < 1:
            raise ValueError("horizon_years must be >= 1")
        for bps_attr in (
            "min_cash_bps",
            "max_position_bps",
            "max_sector_bps",
            "max_adv_bps",
        ):
            val = getattr(self, bps_attr)
            if not (0 <= val <= 10_000):
                raise ValueError(f"{bps_attr} must be in [0, 10000], got {val}")
        if self.max_daily_turnover_bps < 0:
            raise ValueError("max_daily_turnover_bps must be >= 0")

        # Normalize asset_bands sorted by asset class name for canonical immutability
        sorted_bands = tuple(sorted(self.asset_bands, key=lambda kv: kv[0].value))
        object.__setattr__(self, "asset_bands", sorted_bands)

    def band_for(self, asset_class: AssetClass) -> AssetBand | None:
        """Return client-specific band for an asset class, if configured."""
        for ac, band in self.asset_bands:
            if ac == asset_class:
                return band
        return None


@dataclass(frozen=True, slots=True)
class Order:
    """Immutable proposed trade order."""

    order_id: str
    client_id: str
    symbol: str
    side: Side
    quantity: int
    reason: str = ""
    source_agent: str = ""
    limit_price_minor: int | None = None


@dataclass(frozen=True, slots=True)
class Position:
    """Immutable holding with exact integer quantity and total cost basis."""

    symbol: str
    quantity: int
    total_cost_minor: int

    def __post_init__(self) -> None:
        if not self.symbol:
            raise ValueError("Position.symbol must be non-empty")
        if not is_strict_int(self.quantity):
            raise TypeError("Position.quantity must be strict int")
        if not is_strict_int(self.total_cost_minor):
            raise TypeError("Position.total_cost_minor must be strict int")


@dataclass(frozen=True, slots=True)
class Portfolio:
    """Truly immutable portfolio snapshot with no mutable container fields."""

    client_id: str
    cash_minor: int
    positions: tuple[tuple[str, Position], ...] = ()
    day_turnover_minor: int = 0
    last_trade_day: int = -1
    day_symbol_shares: tuple[tuple[str, int], ...] = ()
    active_breaches: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        if not self.client_id:
            raise ValueError("Portfolio.client_id must be non-empty")
        for attr in ("cash_minor", "day_turnover_minor", "last_trade_day"):
            if not is_strict_int(getattr(self, attr)):
                raise TypeError(f"Portfolio.{attr} must be strict int")

        # Ensure tuples are sorted canonically and validated
        pos_sorted = tuple(sorted(self.positions, key=lambda kv: kv[0]))
        for sym, pos in pos_sorted:
            if not isinstance(pos, Position) or pos.symbol != sym:
                raise ValueError(f"Inconsistent position entry for {sym!r}")
        object.__setattr__(self, "positions", pos_sorted)

        shares_sorted = tuple(sorted(self.day_symbol_shares, key=lambda kv: kv[0]))
        for sym, qty in shares_sorted:
            if not is_strict_int(qty) or qty < 0:
                raise ValueError(f"Invalid day_symbol_shares for {sym!r}: {qty!r}")
        object.__setattr__(self, "day_symbol_shares", shares_sorted)

        breaches_sorted = tuple(sorted(self.active_breaches, key=lambda kv: kv[0]))
        for rule_id, start_day in breaches_sorted:
            if not is_strict_int(start_day):
                raise ValueError(f"Invalid breach start day for {rule_id!r}")
        object.__setattr__(self, "active_breaches", breaches_sorted)

    def get_position(self, symbol: str) -> Position | None:
        """Return Position for symbol or None."""
        for sym, pos in self.positions:
            if sym == symbol:
                return pos
        return None

    def position_qty(self, symbol: str) -> int:
        """Return held share quantity for symbol (0 if absent)."""
        pos = self.get_position(symbol)
        return pos.quantity if pos is not None else 0

    def day_shares_for(self, symbol: str, day: int) -> int:
        """Return shares already traded today for symbol."""
        if day != self.last_trade_day:
            return 0
        for sym, qty in self.day_symbol_shares:
            if sym == symbol:
                return qty
        return 0

    def effective_day_turnover(self, day: int) -> int:
        """Return turnover accumulated on `day`."""
        return self.day_turnover_minor if day == self.last_trade_day else 0

    def nav_minor(self, prices_minor: Mapping[str, int]) -> int:
        """Compute Net Asset Value in integer minor units."""
        total = self.cash_minor
        for sym, pos in self.positions:
            if sym not in prices_minor:
                raise KeyError(f"Missing market price for held symbol {sym!r}")
            total += pos.quantity * prices_minor[sym]
        return total

    def for_day(self, day: int) -> Portfolio:
        """Return portfolio with daily counters reset if `day` != `last_trade_day`."""
        if day == self.last_trade_day:
            return self
        return Portfolio(
            client_id=self.client_id,
            cash_minor=self.cash_minor,
            positions=self.positions,
            day_turnover_minor=0,
            last_trade_day=day,
            day_symbol_shares=(),
            active_breaches=self.active_breaches,
        )

    def with_active_breaches(self, breaches: Mapping[str, int]) -> Portfolio:
        """Return new Portfolio with updated immutable active_breaches map."""
        return Portfolio(
            client_id=self.client_id,
            cash_minor=self.cash_minor,
            positions=self.positions,
            day_turnover_minor=self.day_turnover_minor,
            last_trade_day=self.last_trade_day,
            day_symbol_shares=self.day_symbol_shares,
            active_breaches=tuple(sorted(breaches.items())),
        )

    def canonical_state_dict(self) -> dict[str, object]:
        """Return float-free canonical state dictionary for hashing."""
        return {
            "client_id": self.client_id,
            "cash_minor": self.cash_minor,
            "positions": [
                {
                    "symbol": pos.symbol,
                    "quantity": pos.quantity,
                    "total_cost_minor": pos.total_cost_minor,
                }
                for _, pos in self.positions
            ],
            "day_turnover_minor": self.day_turnover_minor,
            "last_trade_day": self.last_trade_day,
            "day_symbol_shares": [
                [sym, qty] for sym, qty in self.day_symbol_shares
            ],
            "active_breaches": [
                [rule_id, day] for rule_id, day in self.active_breaches
            ],
        }

    def state_hash(self) -> str:
        """Compute canonical SHA-256 hash of portfolio state."""
        encoded = json.dumps(
            self.canonical_state_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class MarketSnapshot:
    """Immutable quantized single-day market snapshot (zero floats)."""

    day: int
    date_str: str
    prices_minor: Mapping[str, int]
    adv_shares: Mapping[str, int]
    statuses: Mapping[str, InstrumentStatus]

    def __post_init__(self) -> None:
        if not is_strict_int(self.day) or self.day < 0:
            raise ValueError("MarketSnapshot.day must be non-negative int")
        for sym, price in self.prices_minor.items():
            if not is_strict_int(price) or price <= 0:
                raise ValueError(f"Invalid price for {sym!r}: {price!r}")
        for sym, adv in self.adv_shares.items():
            if not is_strict_int(adv) or adv <= 0:
                raise ValueError(f"Invalid adv for {sym!r}: {adv!r}")


@dataclass(frozen=True, slots=True)
class ExecutionConfig:
    """Deterministic integer execution model configuration."""

    slippage_bps: int = 5
    fee_bps: int = 10
    min_fee_minor: int = 100

    def __post_init__(self) -> None:
        for attr in ("slippage_bps", "fee_bps", "min_fee_minor"):
            val = getattr(self, attr)
            if not is_strict_int(val) or val < 0:
                raise ValueError(f"ExecutionConfig.{attr} must be non-negative int")


@dataclass(frozen=True, slots=True)
class FillEstimate:
    """Exact integer fill result shared by gate and execution engine."""

    symbol: str
    side: Side
    quantity: int
    close_price_minor: int
    exec_price_minor: int
    notional_minor: int
    fee_minor: int
    cash_delta_minor: int


def compute_fill(
    order: Order,
    close_price_minor: int,
    exec_cfg: ExecutionConfig,
) -> FillEstimate:
    """Compute deterministic same-day close fill with slippage and fees.

    Used identically by BOTH the compliance gate (to construct post-trade state)
    and the execution engine, guaranteeing zero gate-to-fill divergence.
    """
    if not is_strict_int(close_price_minor) or close_price_minor <= 0:
        raise ValueError(f"Invalid close_price_minor: {close_price_minor!r}")
    if not is_strict_int(order.quantity) or order.quantity <= 0:
        raise ValueError(f"Invalid order.quantity: {order.quantity!r}")

    slip = bps_of(close_price_minor, exec_cfg.slippage_bps)
    if order.side == Side.BUY:
        exec_price_minor = close_price_minor + slip
    elif order.side == Side.SELL:
        exec_price_minor = max(1, close_price_minor - slip)
    else:
        raise ValueError(f"Unsupported side: {order.side!r}")

    notional_minor = exec_price_minor * order.quantity
    fee_minor = (
        max(exec_cfg.min_fee_minor, bps_of(notional_minor, exec_cfg.fee_bps))
        if notional_minor > 0
        else 0
    )
    cash_delta_minor = (
        -(notional_minor + fee_minor)
        if order.side == Side.BUY
        else (notional_minor - fee_minor)
    )
    return FillEstimate(
        symbol=order.symbol,
        side=order.side,
        quantity=order.quantity,
        close_price_minor=close_price_minor,
        exec_price_minor=exec_price_minor,
        notional_minor=notional_minor,
        fee_minor=fee_minor,
        cash_delta_minor=cash_delta_minor,
    )


def apply_fill(portfolio: Portfolio, fill: FillEstimate, day: int) -> Portfolio:
    """Apply a FillEstimate to an immutable Portfolio, returning a new Portfolio."""
    base = portfolio.for_day(day)
    pos_map = dict(base.positions)
    existing = pos_map.get(fill.symbol)
    old_qty = existing.quantity if existing is not None else 0
    old_cost = existing.total_cost_minor if existing is not None else 0

    if fill.side == Side.BUY:
        new_qty = old_qty + fill.quantity
        new_cost = old_cost + fill.notional_minor + fill.fee_minor
        pos_map[fill.symbol] = Position(
            symbol=fill.symbol,
            quantity=new_qty,
            total_cost_minor=new_cost,
        )
    elif fill.side == Side.SELL:
        new_qty = old_qty - fill.quantity
        if new_qty == 0:
            pos_map.pop(fill.symbol, None)
        elif new_qty < 0:
            # Allow temporary negative qty so NoShortingRule detects and rejects it
            pos_map[fill.symbol] = Position(
                symbol=fill.symbol,
                quantity=new_qty,
                total_cost_minor=0,
            )
        else:
            sold_cost = (old_cost * fill.quantity) // old_qty
            pos_map[fill.symbol] = Position(
                symbol=fill.symbol,
                quantity=new_qty,
                total_cost_minor=old_cost - sold_cost,
            )
    else:
        raise ValueError(f"Unsupported side: {fill.side!r}")

    shares_map = dict(base.day_symbol_shares)
    shares_map[fill.symbol] = shares_map.get(fill.symbol, 0) + fill.quantity

    return Portfolio(
        client_id=base.client_id,
        cash_minor=base.cash_minor + fill.cash_delta_minor,
        positions=tuple(sorted(pos_map.items())),
        day_turnover_minor=base.day_turnover_minor + fill.notional_minor,
        last_trade_day=day,
        day_symbol_shares=tuple(sorted(shares_map.items())),
        active_breaches=base.active_breaches,
    )
