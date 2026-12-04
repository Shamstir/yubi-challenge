"""Seeded market simulator, CSV market source, universe & client loaders."""

from __future__ import annotations

import csv
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

from pms.domain.models import (
    AssetBand,
    AssetClass,
    ClientProfile,
    Instrument,
    InstrumentStatus,
    MarketSnapshot,
)
from pms.domain.money import assert_no_floats, is_strict_int, quantize_price_minor


class Scenario(str, Enum):
    """Selectable market simulation scenarios."""

    CALM = "calm"
    TRENDING = "trending"
    HIGH_VOL = "high_vol"
    CRASH = "crash"
    REGIME_SWITCH = "regime_switch"
    SHOCK = "shock"


def load_universe_yaml(path: str | Path) -> dict[str, Instrument]:
    """Load instrument universe from YAML (rejecting any float fields)."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    assert_no_floats(raw, "universe_yaml")
    instruments: dict[str, Instrument] = {}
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
        instruments[instr.symbol] = instr
    return instruments


def _trading_dates(start: date, days: int) -> list[str]:
    """Generate `days` weekday ISO date strings starting from `start`."""
    out: list[str] = []
    cur = start
    while len(out) < days:
        if cur.weekday() < 5:
            out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


class MarketDataSource(ABC):
    """Abstract interface for quantized market data providers."""

    def __init__(self, instruments: Mapping[str, Instrument]) -> None:
        self.instruments = dict(instruments)

    @abstractmethod
    def generate_snapshots(self, days: int) -> tuple[MarketSnapshot, ...]:
        """Return `days` immutable quantized MarketSnapshots (day 0..days-1)."""


class SimulatorMarketDataSource(MarketDataSource):
    """Correlated multi-asset Geometric Brownian Motion / regime simulator.

    All float computations stay strictly internal to the simulator and are
    quantized into integer minor units at MarketSnapshot construction.
    """

    def __init__(
        self,
        instruments: Mapping[str, Instrument],
        seed: int = 42,
        scenario: Scenario | str = Scenario.CALM,
        status_overrides: Mapping[tuple[int, str], InstrumentStatus] | None = None,
        start_date: date = date(2024, 1, 1),
    ) -> None:
        super().__init__(instruments)
        if not is_strict_int(seed):
            raise TypeError("seed must be strict int")
        self.seed = seed
        self.scenario = Scenario(scenario) if isinstance(scenario, str) else scenario
        self.status_overrides = dict(status_overrides or {})
        self.start_date = start_date
        self._symbols = sorted(self.instruments.keys())

    def _base_ann_params(self, instr: Instrument) -> tuple[float, float]:
        """Return baseline (annualized_drift, annualized_vol) for an instrument."""
        if instr.asset_class == AssetClass.EQUITY:
            vol_by_risk = {1: 0.11, 2: 0.13, 3: 0.17, 4: 0.22, 5: 0.29}
            drift_by_risk = {1: 0.07, 2: 0.08, 3: 0.095, 4: 0.11, 5: 0.125}
            return drift_by_risk[instr.risk_rating], vol_by_risk[instr.risk_rating]
        if instr.asset_class == AssetClass.BOND:
            vol_by_risk = {1: 0.025, 2: 0.045, 3: 0.065, 4: 0.095, 5: 0.12}
            drift_by_risk = {1: 0.052, 2: 0.058, 3: 0.062, 4: 0.072, 5: 0.08}
            return drift_by_risk[instr.risk_rating], vol_by_risk[instr.risk_rating]
        if instr.asset_class == AssetClass.GOLD:
            return 0.06, 0.145
        return 0.05, 0.004  # CASH_LIKE

    def _build_correlation_matrix(self) -> np.ndarray:
        n = len(self._symbols)
        corr = np.eye(n, dtype=np.float64)
        for i in range(n):
            a = self.instruments[self._symbols[i]]
            for j in range(i + 1, n):
                b = self.instruments[self._symbols[j]]
                if a.asset_class == b.asset_class:
                    if a.asset_class == AssetClass.EQUITY:
                        rho = 0.68 if a.sector == b.sector else 0.42
                    elif a.asset_class == AssetClass.BOND:
                        rho = 0.72 if a.sector == b.sector else 0.52
                    elif a.asset_class == AssetClass.GOLD:
                        rho = 0.85
                    else:
                        rho = 0.90
                else:
                    pair = {a.asset_class, b.asset_class}
                    if pair == {AssetClass.EQUITY, AssetClass.BOND}:
                        rho = -0.15
                    elif pair == {AssetClass.EQUITY, AssetClass.GOLD}:
                        rho = -0.05
                    elif pair == {AssetClass.BOND, AssetClass.GOLD}:
                        rho = 0.18
                    else:
                        rho = 0.0
                corr[i, j] = rho
                corr[j, i] = rho
        # Ensure positive-definiteness numerically
        eigvals = np.linalg.eigvalsh(corr)
        if np.min(eigvals) <= 1e-8:
            corr += np.eye(n) * (1e-6 - np.min(eigvals))
        return corr

    def _regime_for_day(self, day: int, total_days: int) -> tuple[float, float, float, float]:
        """Return (eq_drift_add, eq_vol_mult, bond_drift_add, crash_corr_boost)."""
        sc = self.scenario
        if sc == Scenario.REGIME_SWITCH:
            phase = (day * 5) // max(1, total_days)
            sc = [
                Scenario.CALM,
                Scenario.TRENDING,
                Scenario.CRASH,
                Scenario.HIGH_VOL,
                Scenario.CALM,
            ][min(phase, 4)]

        if sc == Scenario.CALM:
            return 0.0, 0.85, 0.0, 0.0
        if sc == Scenario.TRENDING:
            return 0.14, 1.05, -0.01, 0.0
        if sc == Scenario.HIGH_VOL:
            return -0.02, 2.0, 0.0, 0.15
        if sc == Scenario.CRASH:
            # Crash window in middle third or days 80..125 (scaled for short sims)
            c_start = min(80, max(10, total_days // 4))
            c_end = min(c_start + max(15, total_days // 10), total_days)
            if c_start <= day < c_end:
                return -0.65, 2.6, 0.08, 0.35
            if day >= c_end:
                return 0.08, 1.25, 0.0, 0.05
            return 0.02, 0.95, 0.0, 0.0
        if sc == Scenario.SHOCK:
            shock_day = min(60, max(5, total_days // 4))
            if day >= shock_day:
                return -0.05, 1.8, 0.03, 0.25
            return 0.02, 0.95, 0.0, 0.0
        return 0.0, 1.0, 0.0, 0.0

    def generate_snapshots(self, days: int) -> tuple[MarketSnapshot, ...]:
        if not is_strict_int(days) or days <= 0:
            raise ValueError("days must be positive strict int")

        rng = np.random.Generator(np.random.PCG64(self.seed))
        n = len(self._symbols)
        dt = 1.0 / 252.0
        sqrt_dt = float(np.sqrt(dt))

        base_corr = self._build_correlation_matrix()
        chol_base = np.linalg.cholesky(base_corr)

        # Higher-correlation crash Cholesky
        crash_corr = base_corr.copy()
        for i in range(n):
            for j in range(i + 1, n):
                if (
                    self.instruments[self._symbols[i]].asset_class == AssetClass.EQUITY
                    and self.instruments[self._symbols[j]].asset_class == AssetClass.EQUITY
                ):
                    crash_corr[i, j] = min(0.92, crash_corr[i, j] + 0.30)
                    crash_corr[j, i] = crash_corr[i, j]
        chol_crash = np.linalg.cholesky(crash_corr)

        base_drifts = np.array(
            [self._base_ann_params(self.instruments[s])[0] for s in self._symbols],
            dtype=np.float64,
        )
        base_vols = np.array(
            [self._base_ann_params(self.instruments[s])[1] for s in self._symbols],
            dtype=np.float64,
        )
        is_eq = np.array(
            [self.instruments[s].asset_class == AssetClass.EQUITY for s in self._symbols],
            dtype=bool,
        )
        is_bond = np.array(
            [self.instruments[s].asset_class == AssetClass.BOND for s in self._symbols],
            dtype=bool,
        )
        is_gold = np.array(
            [self.instruments[s].asset_class == AssetClass.GOLD for s in self._symbols],
            dtype=bool,
        )

        # Prices evolved in float currency units, quantized to minor units at each step
        prices = np.array(
            [self.instruments[s].initial_price_minor / 100.0 for s in self._symbols],
            dtype=np.float64,
        )
        dates = _trading_dates(self.start_date, days)
        snapshots: list[MarketSnapshot] = []

        # Pre-draw standard normals for full horizon for speed and determinism
        z_all = rng.standard_normal((days, n))
        adv_noise = rng.uniform(0.85, 1.15, size=(days, n))

        shock_day = min(60, max(5, days // 4))
        for day in range(days):
            if day > 0:
                if self.scenario == Scenario.SHOCK and day == shock_day:
                    # Overnight -35% equity gap
                    prices[is_eq] = np.maximum(0.50, prices[is_eq] * 0.65)
                else:
                    eq_d_add, eq_v_mult, bd_d_add, boost = self._regime_for_day(day, days)
                    chol = chol_crash if boost >= 0.25 else chol_base
                    drifts = base_drifts.copy()
                    vols = base_vols.copy()
                    drifts[is_eq] += eq_d_add
                    vols[is_eq] *= eq_v_mult
                    drifts[is_bond] += bd_d_add
                    vols[is_gold] *= 1.0 + (eq_v_mult - 1.0) * 0.35

                    corr_z = chol @ z_all[day]
                    log_ret = (drifts - 0.5 * vols * vols) * dt + vols * sqrt_dt * corr_z
                    prices = np.maximum(0.50, prices * np.exp(log_ret))

            prices_minor: dict[str, int] = {}
            adv_shares: dict[str, int] = {}
            statuses: dict[str, InstrumentStatus] = {}
            for idx, sym in enumerate(self._symbols):
                prices_minor[sym] = quantize_price_minor(float(prices[idx]), 100)
                base_adv = self.instruments[sym].adv_shares
                adv_shares[sym] = max(100, int(round(base_adv * float(adv_noise[day, idx]))))
                st = InstrumentStatus.ACTIVE
                if self.scenario == Scenario.SHOCK:
                    if sym == "EQ_HLTH_1" and shock_day <= day < shock_day + 10:
                        st = InstrumentStatus.HALTED
                    elif sym == "EQ_CONS_2" and day >= shock_day:
                        st = InstrumentStatus.DELISTED
                statuses[sym] = self.status_overrides.get((day, sym), st)

            snapshots.append(
                MarketSnapshot(
                    day=day,
                    date_str=dates[day],
                    prices_minor=prices_minor,
                    adv_shares=adv_shares,
                    statuses=statuses,
                )
            )

        return tuple(snapshots)


class CsvMarketDataSource(MarketDataSource):
    """MarketDataSource reading historical/custom bars from a CSV file.

    Expected CSV columns: day,date,symbol,close_price,adv_shares,status
    where close_price is decimal currency units (e.g. '240.50') quantized to minor units.
    """

    def __init__(self, csv_path: str | Path, instruments: Mapping[str, Instrument]) -> None:
        super().__init__(instruments)
        self.csv_path = Path(csv_path)

    def generate_snapshots(self, days: int) -> tuple[MarketSnapshot, ...]:
        by_day: dict[int, dict[str, Any]] = {}
        with self.csv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                day = int(row["day"])
                if day >= days:
                    continue
                bucket = by_day.setdefault(
                    day,
                    {
                        "date_str": row["date"],
                        "prices": {},
                        "adv": {},
                        "statuses": {},
                    },
                )
                sym = row["symbol"]
                bucket["prices"][sym] = quantize_price_minor(row["close_price"], 100)
                bucket["adv"][sym] = int(row["adv_shares"])
                bucket["statuses"][sym] = InstrumentStatus(row.get("status", "ACTIVE"))

        snapshots: list[MarketSnapshot] = []
        for day in range(days):
            if day not in by_day:
                raise ValueError(f"CSV market data missing day {day}")
            b = by_day[day]
            for sym in self.instruments:
                if sym not in b["prices"]:
                    raise ValueError(f"CSV market data missing symbol {sym} on day {day}")
            snapshots.append(
                MarketSnapshot(
                    day=day,
                    date_str=b["date_str"],
                    prices_minor=b["prices"],
                    adv_shares=b["adv"],
                    statuses=b["statuses"],
                )
            )
        return tuple(snapshots)


@dataclass(frozen=True, slots=True)
class ClientMandate:
    """Client profile coupled with initial funding in minor units."""

    profile: ClientProfile
    initial_capital_minor: int


def _parse_profile_template(
    client_id: str,
    template_name: str,
    tpl: Mapping[str, Any],
    excluded_sectors: frozenset[str] = frozenset(),
    excluded_symbols: frozenset[str] = frozenset(),
    overrides: Mapping[str, Any] | None = None,
) -> ClientProfile:
    merged = dict(tpl)
    if overrides:
        merged.update(overrides)
    bands = tuple(
        (
            AssetClass(ac_name),
            AssetBand(band["min_bps"], band["max_bps"]),
        )
        for ac_name, band in merged.get("asset_bands", {}).items()
    )
    return ClientProfile(
        client_id=client_id,
        risk_profile_name=template_name,
        risk_tolerance=merged["risk_tolerance"],
        horizon_years=merged["horizon_years"],
        min_cash_bps=merged["min_cash_bps"],
        max_position_bps=merged["max_position_bps"],
        max_sector_bps=merged["max_sector_bps"],
        max_daily_turnover_bps=merged["max_daily_turnover_bps"],
        max_adv_bps=merged["max_adv_bps"],
        max_risk_rating=merged["max_risk_rating"],
        excluded_sectors=excluded_sectors,
        excluded_symbols=excluded_symbols,
        asset_bands=bands,
    )


def load_clients(
    profiles_yaml: str | Path,
    clients_file: str | Path | None = None,
    num_clients: int = 50,
    seed: int = 42,
) -> list[ClientMandate]:
    """Load clients from `--clients-file` (YAML/JSON) or deterministically generate N clients."""
    raw_profiles = yaml.safe_load(Path(profiles_yaml).read_text(encoding="utf-8"))
    assert_no_floats(raw_profiles, "profiles_yaml")
    templates: dict[str, dict[str, Any]] = raw_profiles["profiles"]

    if clients_file is not None:
        cpath = Path(clients_file)
        text = cpath.read_text(encoding="utf-8")
        if cpath.suffix.lower() == ".json":
            raw_clients = json.loads(text)
        else:
            raw_clients = yaml.safe_load(text)
        assert_no_floats(raw_clients, "clients_file")
        items = raw_clients["clients"] if isinstance(raw_clients, dict) else raw_clients
        mandates: list[ClientMandate] = []
        for item in items:
            tpl_name = item["risk_profile"]
            if tpl_name not in templates:
                raise ValueError(f"Unknown risk_profile {tpl_name!r}")
            prof = _parse_profile_template(
                client_id=item["client_id"],
                template_name=tpl_name,
                tpl=templates[tpl_name],
                excluded_sectors=frozenset(item.get("excluded_sectors", [])),
                excluded_symbols=frozenset(item.get("excluded_symbols", [])),
                overrides=item.get("overrides"),
            )
            cap = item["initial_capital_minor"]
            if not is_strict_int(cap) or cap <= 0:
                raise ValueError(f"Invalid initial_capital_minor for {item['client_id']}")
            mandates.append(ClientMandate(profile=prof, initial_capital_minor=cap))
        return mandates

    if not is_strict_int(num_clients) or num_clients <= 0:
        raise ValueError("num_clients must be positive strict int")

    rng = np.random.Generator(np.random.PCG64(seed + 10_000))
    tpl_names = ["CONSERVATIVE", "MODERATE", "BALANCED_GROWTH", "AGGRESSIVE"]
    tpl_weights = [0.24, 0.30, 0.26, 0.20]
    optional_exclusions = ["ENERGY", "TECH", "UTILITIES", None, None, None, None]
    cap_choices = [50_000_000, 75_000_000, 100_000_000, 150_000_000, 200_000_000]

    generated: list[ClientMandate] = []
    for idx in range(num_clients):
        cid = f"CL_{idx + 1:03d}"
        # Balanced deterministic assignment across templates + seeded variation
        if idx < len(tpl_names):
            tpl_name = tpl_names[idx]
        else:
            tpl_name = str(rng.choice(tpl_names, p=tpl_weights))
        ex_sec_choice = rng.choice(optional_exclusions)
        ex_sectors = frozenset({str(ex_sec_choice)}) if ex_sec_choice is not None else frozenset()
        cap = int(rng.choice(cap_choices))
        prof = _parse_profile_template(
            client_id=cid,
            template_name=tpl_name,
            tpl=templates[tpl_name],
            excluded_sectors=ex_sectors,
        )
        generated.append(ClientMandate(profile=prof, initial_capital_minor=cap))
    return generated
