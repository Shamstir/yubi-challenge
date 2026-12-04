"""Unit tests for integer Money math, quantization, and immutable domain models."""

from __future__ import annotations

import math
import pickle
from decimal import Decimal
from fractions import Fraction

import pytest

from pms.domain.models import (
    ExecutionConfig,
    Order,
    Portfolio,
    Position,
    Side,
    apply_fill,
    compute_fill,
)
from pms.domain.money import (
    assert_no_floats,
    bps_of,
    quantize_price_minor,
    round_div_half_even,
)


def test_round_div_half_even_boundaries() -> None:
    # Exact .5 ties round to nearest even integer
    assert round_div_half_even(5, 10) == 0
    assert round_div_half_even(15, 10) == 2
    assert round_div_half_even(25, 10) == 2
    assert round_div_half_even(35, 10) == 4
    assert round_div_half_even(-5, 10) == 0
    assert round_div_half_even(-15, 10) == -2
    assert round_div_half_even(6, 10) == 1
    assert round_div_half_even(4, 10) == 0


def test_bps_of_exactness() -> None:
    # 10_000 * 5 bps = 5; 10_000 * 10 bps = 10
    assert bps_of(10_000, 5) == 5
    # 1000 * 5 / 10000 = 0.5 -> rounds to even 0
    assert bps_of(1_000, 5) == 0
    # 3000 * 5 / 10000 = 1.5 -> rounds to even 2
    assert bps_of(3_000, 5) == 2


def test_quantize_price_minor_boundaries() -> None:
    assert quantize_price_minor(100.005) == 10_000  # 10000.5 -> even 10000
    assert quantize_price_minor(100.015) == 10_002  # 10001.5 -> even 10002
    assert quantize_price_minor("123.45") == 12_345
    assert quantize_price_minor(Decimal("99.99")) == 9_999
    with pytest.raises(ValueError):
        quantize_price_minor(math.nan)
    with pytest.raises(ValueError):
        quantize_price_minor(math.inf)
    with pytest.raises(ValueError):
        quantize_price_minor(0.0)
    with pytest.raises(ValueError):
        quantize_price_minor(-10.0)


def test_portfolio_truly_immutable_and_picklable() -> None:
    pos = Position(symbol="EQ_TECH_1", quantity=10, total_cost_minor=240_000)
    p = Portfolio(client_id="C001", cash_minor=500_000, positions=(("EQ_TECH_1", pos),))
    with pytest.raises(AttributeError):
        p.cash_minor = 0  # type: ignore[misc]
    with pytest.raises(AttributeError):
        p.positions = ()  # type: ignore[misc]
    assert isinstance(p.positions, tuple)
    assert not hasattr(pos, "avg_cost")
    assert pos.total_cost_minor == 240_000

    restored = pickle.loads(pickle.dumps(p))
    assert restored == p
    assert restored.state_hash() == p.state_hash()


def test_total_cost_basis_updates_on_partial_sell() -> None:
    cfg = ExecutionConfig(slippage_bps=0, fee_bps=0, min_fee_minor=0)
    p0 = Portfolio(client_id="C001", cash_minor=1_000_000)
    buy_fill = compute_fill(Order("o1", "C001", "EQ_TECH_1", Side.BUY, 10), 10_000, cfg)
    p1 = apply_fill(p0, buy_fill, day=0)
    assert p1.get_position("EQ_TECH_1") == Position("EQ_TECH_1", 10, 100_000)

    sell_fill = compute_fill(Order("o2", "C001", "EQ_TECH_1", Side.SELL, 3), 12_000, cfg)
    p2 = apply_fill(p1, sell_fill, day=1)
    assert p2.get_position("EQ_TECH_1") == Position("EQ_TECH_1", 7, 70_000)
    assert p2.cash_minor == 1_000_000 - 100_000 + 36_000


def test_assert_no_floats_detects_nested_float() -> None:
    assert_no_floats({"a": [1, 2, {"b": "ok"}], "frac": Fraction(1, 2)})
    with pytest.raises(TypeError):
        assert_no_floats({"a": [{"x": 1.25}]})
