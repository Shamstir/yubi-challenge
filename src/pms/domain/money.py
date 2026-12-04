"""Exact integer money arithmetic and float-boundary quantization."""

from __future__ import annotations

import dataclasses
import math
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN
from typing import Any

BPS_SCALE: int = 10_000


def is_strict_int(value: Any) -> bool:
    """Return True if value is an int and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def round_div_half_even(numerator: int, denominator: int) -> int:
    """Divide numerator by positive denominator with exact ROUND_HALF_EVEN."""
    if not is_strict_int(numerator) or not is_strict_int(denominator):
        raise TypeError("numerator and denominator must be strict integers")
    if denominator <= 0:
        raise ValueError("denominator must be positive")
    if numerator < 0:
        return -round_div_half_even(-numerator, denominator)
    quotient, remainder = divmod(numerator, denominator)
    doubled = remainder * 2
    if doubled > denominator or (doubled == denominator and (quotient & 1) == 1):
        quotient += 1
    return quotient


def bps_of(amount_minor: int, bps: int) -> int:
    """Compute round_half_even(amount_minor * bps / 10_000) in integer minor units."""
    if not is_strict_int(amount_minor) or not is_strict_int(bps):
        raise TypeError("amount_minor and bps must be strict integers")
    return round_div_half_even(amount_minor * bps, BPS_SCALE)


def quantize_price_minor(
    raw_price: float | int | Decimal | str,
    minor_units_per_unit: int = 100,
) -> int:
    """Quantize a simulator/CSV price into positive integer minor units.

    This is the single sanctioned boundary where floats from market data may be
    converted into exact integer minor units using ROUND_HALF_EVEN.
    """
    if isinstance(raw_price, bool) or not is_strict_int(minor_units_per_unit):
        raise TypeError("Invalid type for price quantization")
    if minor_units_per_unit <= 0:
        raise ValueError("minor_units_per_unit must be positive")

    if isinstance(raw_price, float):
        if not math.isfinite(raw_price):
            raise ValueError(f"Non-finite price rejected: {raw_price!r}")
        dec = Decimal(str(raw_price))
    elif isinstance(raw_price, int):
        dec = Decimal(raw_price)
    elif isinstance(raw_price, (Decimal, str)):
        try:
            dec = Decimal(raw_price) if isinstance(raw_price, str) else raw_price
        except InvalidOperation as exc:
            raise ValueError(f"Invalid decimal price: {raw_price!r}") from exc
        if not dec.is_finite():
            raise ValueError(f"Non-finite decimal price rejected: {raw_price!r}")
    else:
        raise TypeError(f"Unsupported price type: {type(raw_price).__name__}")

    scaled = (dec * Decimal(minor_units_per_unit)).quantize(
        Decimal("1"), rounding=ROUND_HALF_EVEN
    )
    minor = int(scaled)
    if minor <= 0:
        raise ValueError(f"Quantized price must be positive, got {minor}")
    return minor


def assert_no_floats(obj: Any, path: str = "root") -> None:
    """Recursively verify that an object tree contains zero float values."""
    if isinstance(obj, float):
        raise TypeError(f"Float detected at {path}: {obj!r}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_floats(k, f"{path}.<key:{k!r}>")
            assert_no_floats(v, f"{path}[{k!r}]")
        return
    if isinstance(obj, (list, tuple, set, frozenset)):
        for idx, item in enumerate(obj):
            assert_no_floats(item, f"{path}[{idx}]")
        return
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            assert_no_floats(getattr(obj, f.name), f"{path}.{f.name}")
        return


__all__ = [
    "BPS_SCALE",
    "assert_no_floats",
    "bps_of",
    "is_strict_int",
    "quantize_price_minor",
    "round_div_half_even",
]
