"""Shared test fixtures for PMS test suite."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from pms.compliance.rules import RuleSet
from pms.domain.models import (
    AssetBand,
    AssetClass,
    ClientProfile,
    Instrument,
    InstrumentStatus,
    MarketSnapshot,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT_DIR / "config"


def load_test_instruments() -> dict[str, Instrument]:
    raw = yaml.safe_load((CONFIG_DIR / "universe.yaml").read_text(encoding="utf-8"))
    result: dict[str, Instrument] = {}
    for item in raw["instruments"]:
        instr = Instrument(
            symbol=item["symbol"],
            asset_class=AssetClass(item["asset_class"]),
            sector=item["sector"],
            risk_rating=item["risk_rating"],
            lot_size=item["lot_size"],
            adv_shares=item["adv_shares"],
            initial_price_minor=item["initial_price_minor"],
        )
        result[instr.symbol] = instr
    return result


@pytest.fixture
def rules_raw() -> dict:
    return yaml.safe_load((CONFIG_DIR / "rules.yaml").read_text(encoding="utf-8"))


@pytest.fixture
def ruleset() -> RuleSet:
    return RuleSet.from_yaml(CONFIG_DIR / "rules.yaml")


@pytest.fixture
def instruments() -> dict[str, Instrument]:
    return load_test_instruments()


@pytest.fixture
def default_market(instruments: dict[str, Instrument]) -> MarketSnapshot:
    return MarketSnapshot(
        day=0,
        date_str="2024-01-01",
        prices_minor={sym: instr.initial_price_minor for sym, instr in instruments.items()},
        adv_shares={sym: instr.adv_shares for sym, instr in instruments.items()},
        statuses={sym: InstrumentStatus.ACTIVE for sym in instruments},
    )


@pytest.fixture
def moderate_profile() -> ClientProfile:
    return ClientProfile(
        client_id="C001",
        risk_profile_name="MODERATE",
        risk_tolerance=3,
        horizon_years=5,
        min_cash_bps=500,
        max_position_bps=1400,
        max_sector_bps=3200,
        max_daily_turnover_bps=1800,
        max_adv_bps=900,
        max_risk_rating=3,
        excluded_sectors=frozenset(),
        excluded_symbols=frozenset(),
        asset_bands=(
            (AssetClass.EQUITY, AssetBand(3500, 6000)),
            (AssetClass.BOND, AssetBand(2000, 5000)),
            (AssetClass.GOLD, AssetBand(0, 2000)),
            (AssetClass.CASH_LIKE, AssetBand(0, 2500)),
        ),
    )
