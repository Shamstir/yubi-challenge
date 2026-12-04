"""Daily multi-agent simulation orchestrator with deterministic account sharding."""

from __future__ import annotations

import os

# Enforce single-threaded BLAS/OMP for deterministic cross-worker execution
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import hashlib
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from pms.agents.adversarial import AdversarialAgent
from pms.agents.base import AdvisorInterface
from pms.agents.boundary import BoundaryHuggingAgent
from pms.agents.risk import RiskAgent
from pms.agents.strategy import StrategyAgent, build_initial_portfolio
from pms.compliance.gate import GateStatus, evaluate_order, inspect_portfolio
from pms.compliance.rules import RuleSet
from pms.domain.models import (
    ClientProfile,
    Instrument,
    InstrumentStatus,
    MarketSnapshot,
    Order,
    Portfolio,
)
from pms.domain.money import is_strict_int
from pms.ledger.events import EventType, LedgerEvent, canonical_json
from pms.ledger.store import AuditResult, Ledger, audit_account
from pms.market.sources import (
    ClientMandate,
    CsvMarketDataSource,
    MarketDataSource,
    Scenario,
    SimulatorMarketDataSource,
    load_clients,
    load_universe_yaml,
)
from pms.sim.execution import execute_order_at_close


@dataclass(frozen=True)
class AccountRunResult:
    """Complete simulation and audit output for one client account."""

    client_id: str
    risk_profile: str
    initial_capital_minor: int
    final_nav_minor: int
    final_cash_minor: int
    final_state_hash: str
    ledger_digest: str
    active_violations: int
    passive_drift_events: int
    drift_cured_events: int
    cure_durations_days: tuple[int, ...]
    orders_proposed: int
    orders_accepted: int
    orders_rejected: int
    adv_orders_proposed: int
    adv_orders_accepted: int
    total_turnover_minor: int
    total_fees_minor: int
    daily_nav_minor: tuple[int, ...]
    gate_latencies_ns: tuple[int, ...]
    audit: AuditResult
    cure_turnover_minor: int = 0
    uncurable_position_events: int = 0
    rejection_counts: tuple[tuple[str, int], ...] = ()
    events: tuple[LedgerEvent, ...] = ()
    final_portfolio: Portfolio | None = None


@dataclass(frozen=True)
class SimulationResult:
    """Aggregated multi-account simulation result."""

    seed: int
    scenario: str
    days: int
    num_clients: int
    workers: int
    wall_time_sec: float
    global_state_hash: str
    global_ledger_digest: str
    total_active_violations: int
    total_passive_drift_events: int
    total_drift_cured_events: int
    mean_time_to_cure_days: float
    max_time_to_cure_days: int
    total_orders_proposed: int
    total_orders_accepted: int
    total_orders_rejected: int
    total_adv_orders_proposed: int
    total_adv_orders_accepted: int
    all_audits_passed: bool
    account_results: tuple[AccountRunResult, ...]
    total_cure_turnover_minor: int = 0
    total_uncurable_position_events: int = 0
    rejection_counts_by_code: tuple[tuple[str, int], ...] = ()
    all_compliance_replay_checked: bool = True


def _safe_qty_repr(qty: Any) -> int | str:
    return qty if is_strict_int(qty) else repr(qty)


def _simulate_single_account(
    mandate: ClientMandate,
    snapshots: tuple[MarketSnapshot, ...],
    instruments: dict[str, Instrument],
    initial_ruleset: RuleSet,
    master_seed: int,
    client_index: int,
    adversarial_mode: bool,
    llm_enabled: bool,
    ruleset_schedule: Mapping[int, RuleSet] | None,
    keep_events: bool,
    boundary_mode: bool = False,
    strategy_mode: str = "momentum_tilt",
) -> AccountRunResult:
    """Run full horizon simulation and replay audit for a single account."""
    profile = mandate.profile
    cid = profile.client_id
    rng = np.random.Generator(np.random.PCG64([master_seed, client_index]))

    day0 = snapshots[0]
    portfolio, init_payload = build_initial_portfolio(
        client_id=cid,
        initial_capital_minor=mandate.initial_capital_minor,
        day0_market=day0,
        profile=profile,
        ruleset=initial_ruleset,
        instruments=instruments,
    )

    ledger = Ledger(cid)
    ledger.append(0, EventType.ACCOUNT_INIT, init_payload)

    risk_agent = RiskAgent()
    strategy_agent = StrategyAgent(weighting_mode=strategy_mode)
    llm_advisor = AdvisorInterface(enabled=llm_enabled)
    adv_agent = AdversarialAgent() if adversarial_mode else None
    boundary_agent = BoundaryHuggingAgent() if boundary_mode else None

    active_ruleset = initial_ruleset
    rulesets_by_hash: dict[str, RuleSet] = {initial_ruleset.ruleset_hash: initial_ruleset}

    active_violations = 0
    passive_drift_events = 0
    drift_cured_events = 0
    uncurable_events = 0
    logged_uncurable: set[tuple[str, str]] = set()
    cure_durations: list[int] = []
    orders_proposed = 0
    orders_accepted = 0
    orders_rejected = 0
    adv_proposed = 0
    adv_accepted = 0
    total_turnover = 0
    cure_turnover = 0
    total_fees = 0
    rej_counts: dict[str, int] = {}
    daily_navs: list[int] = []
    latencies_ns: list[int] = []

    for day, snap in enumerate(snapshots):
        # Optional scheduled mid-run ruleset change
        if ruleset_schedule and day in ruleset_schedule:
            next_rs = ruleset_schedule[day]
            if next_rs.ruleset_hash != active_ruleset.ruleset_hash:
                ledger.append(
                    day,
                    EventType.RULESET_CHANGED,
                    {
                        "old_ruleset_hash": active_ruleset.ruleset_hash,
                        "new_ruleset_hash": next_rs.ruleset_hash,
                        "reason": "scheduled_rule_update",
                    },
                )
                active_ruleset = next_rs
                rulesets_by_hash[next_rs.ruleset_hash] = next_rs

        # 1. Mark-to-market (minimal payload)
        bod_nav = portfolio.nav_minor(snap.prices_minor)
        ledger.append(
            day,
            EventType.MARK_TO_MARKET,
            {"nav_minor": bod_nav, "cash_minor": portfolio.cash_minor},
        )

        # 2. BOD compliance sweep -> detect passive drift onset
        bod_report = inspect_portfolio(portfolio, snap, profile, active_ruleset, instruments)
        cur_breaches = dict(portfolio.active_breaches)
        new_breach_rules: list[str] = []
        for ev in bod_report.hard_breaches:
            if ev.rule_id not in cur_breaches:
                cur_breaches[ev.rule_id] = day
                new_breach_rules.append(ev.rule_id)
        if new_breach_rules:
            passive_drift_events += 1
            ledger.append(
                day,
                EventType.PASSIVE_DRIFT,
                {
                    "breached_rules": sorted(new_breach_rules),
                    "breach_start_day": day,
                },
            )
            portfolio = portfolio.with_active_breaches(cur_breaches)

        # 3. Agents propose orders (RiskAgent has priority on breaches/soft triggers)
        history = snapshots[max(0, day - 30) : day + 1]
        proposals: list[Order] = []
        proposals.extend(
            risk_agent.propose(
                day, portfolio, snap, profile, active_ruleset, instruments, bod_report, history, rng
            )
        )
        if not bod_report.is_breached and not bod_report.has_soft_trigger:
            proposals.extend(
                strategy_agent.propose(
                    day, portfolio, snap, profile, active_ruleset, instruments, bod_report, history, rng
                )
            )
        proposals.extend(
            llm_advisor.propose(
                day, portfolio, snap, profile, active_ruleset, instruments, bod_report, history, rng
            )
        )
        if adv_agent is not None:
            proposals.extend(
                adv_agent.propose(
                    day, portfolio, snap, profile, active_ruleset, instruments, bod_report, history, rng
                )
            )
        if boundary_agent is not None:
            proposals.extend(
                boundary_agent.propose(
                    day, portfolio, snap, profile, active_ruleset, instruments, bod_report, history, rng
                )
            )

        # 4. Gate -> Execute fills at close -> Append ledger events
        for order in proposals:
            orders_proposed += 1
            is_adv = getattr(order, "source_agent", "") == AdversarialAgent.name
            if is_adv:
                adv_proposed += 1

            ledger.append(
                day,
                EventType.ORDER_PROPOSED,
                {
                    "order_id": str(order.order_id),
                    "symbol": str(order.symbol),
                    "side": order.side.value if hasattr(order.side, "value") else str(order.side),
                    "quantity": _safe_qty_repr(order.quantity),
                    "source_agent": str(order.source_agent),
                    "reason": str(order.reason),
                    "limit_price_minor": _safe_qty_repr(order.limit_price_minor)
                    if order.limit_price_minor is not None
                    else None,
                },
            )

            pre_report = inspect_portfolio(portfolio, snap, profile, active_ruleset, instruments)
            t0 = time.perf_counter_ns()
            decision = evaluate_order(
                portfolio, order, snap, profile, active_ruleset, instruments
            )
            latencies_ns.append(time.perf_counter_ns() - t0)

            if decision.status == GateStatus.ALLOW:
                orders_accepted += 1
                if is_adv:
                    adv_accepted += 1
                ledger.append(
                    day,
                    EventType.ORDER_ACCEPTED,
                    {
                        "order_id": order.order_id,
                        "symbol": order.symbol,
                        "side": order.side.value,
                        "quantity": order.quantity,
                        "ruleset_hash": decision.ruleset_hash,
                        "in_cure_mode": decision.in_cure_mode,
                    },
                )
                next_port, fill = execute_order_at_close(
                    portfolio, order, snap, active_ruleset.execution, decision
                )
                ledger.append(
                    day,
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
                total_turnover += fill.notional_minor
                if decision.in_cure_mode or order.source_agent == risk_agent.name:
                    cure_turnover += fill.notional_minor
                total_fees += fill.fee_minor

                # Verify zero active violations after fill
                post_report = inspect_portfolio(
                    next_port, snap, profile, active_ruleset, instruments
                )
                if not pre_report.is_breached and post_report.is_breached:
                    active_violations += 1
                elif pre_report.is_breached:
                    pre_ex = {e.rule_id: e.excess for e in pre_report.hard_breaches}
                    for post_ev in post_report.hard_breaches:
                        if post_ev.rule_id not in pre_ex or post_ev.excess > pre_ex[post_ev.rule_id]:
                            active_violations += 1
                            break

                portfolio = next_port
            else:
                orders_rejected += 1
                for r in decision.reasons:
                    key = f"{r.code}:{r.rule_id}"
                    rej_counts[key] = rej_counts.get(key, 0) + 1
                ledger.append(
                    day,
                    EventType.ORDER_REJECTED,
                    {
                        "order_id": str(order.order_id),
                        "symbol": str(order.symbol),
                        "side": order.side.value if hasattr(order.side, "value") else str(order.side),
                        "quantity": _safe_qty_repr(order.quantity),
                        "reasons": [
                            {"code": r.code, "rule_id": r.rule_id, "detail": r.detail}
                            for r in decision.reasons
                        ],
                    },
                )

        # 5. EOD compliance sweep after cure pass
        eod_report = inspect_portfolio(portfolio, snap, profile, active_ruleset, instruments)
        still_breached = {ev.rule_id for ev in eod_report.hard_breaches}
        if portfolio.active_breaches:
            cured: list[str] = []
            max_dur = 0
            min_start = day
            new_active: dict[str, int] = {}
            for rule_id, start_day in portfolio.active_breaches:
                if rule_id not in still_breached:
                    cured.append(rule_id)
                    dur = day - start_day
                    if dur > max_dur:
                        max_dur = dur
                    if start_day < min_start:
                        min_start = start_day
                else:
                    new_active[rule_id] = start_day
            if cured:
                drift_cured_events += 1
                cure_durations.append(max_dur)
                ledger.append(
                    day,
                    EventType.DRIFT_CURED,
                    {
                        "cured_rules": sorted(cured),
                        "breach_start_day": min_start,
                        "time_to_cure_days": max_dur,
                    },
                )
                portfolio = portfolio.with_active_breaches(new_active)

        # Log explicit UNCURABLE_POSITION exception for any DELISTED holding, or HALTED holding during unresolved EOD breach
        for sym, pos in portfolio.positions:
            if pos.quantity <= 0:
                continue
            st = snap.statuses.get(sym, InstrumentStatus.ACTIVE)
            if st == InstrumentStatus.DELISTED or (eod_report.is_breached and st == InstrumentStatus.HALTED):
                key = (sym, st.value)
                if key not in logged_uncurable:
                    logged_uncurable.add(key)
                    uncurable_events += 1
                    ledger.append(
                        day,
                        EventType.UNCURABLE_POSITION,
                        {
                            "symbol": sym,
                            "status": st.value,
                            "quantity": pos.quantity,
                            "blocked_rules": sorted(still_breached),
                        },
                    )
        if not eod_report.is_breached:
            # Keep DELISTED keys once-per-delisting; allow HALTED to re-clear once cured
            logged_uncurable = {k for k in logged_uncurable if k[1] == InstrumentStatus.DELISTED.value}

        daily_navs.append(portfolio.nav_minor(snap.prices_minor))

    markets_by_day = {s.day: s for s in snapshots}
    audit = audit_account(
        events=ledger.events,
        live_portfolio=portfolio,
        profile=profile,
        instruments=instruments,
        markets_by_day=markets_by_day,
        rulesets_by_hash=rulesets_by_hash,
        initial_ruleset=initial_ruleset,
    )

    return AccountRunResult(
        client_id=cid,
        risk_profile=profile.risk_profile_name,
        initial_capital_minor=mandate.initial_capital_minor,
        final_nav_minor=daily_navs[-1],
        final_cash_minor=portfolio.cash_minor,
        final_state_hash=portfolio.state_hash(),
        ledger_digest=ledger.ledger_digest(),
        active_violations=active_violations,
        passive_drift_events=passive_drift_events,
        drift_cured_events=drift_cured_events,
        cure_durations_days=tuple(cure_durations),
        orders_proposed=orders_proposed,
        orders_accepted=orders_accepted,
        orders_rejected=orders_rejected,
        adv_orders_proposed=adv_proposed,
        adv_orders_accepted=adv_accepted,
        total_turnover_minor=total_turnover,
        total_fees_minor=total_fees,
        daily_nav_minor=tuple(daily_navs),
        gate_latencies_ns=tuple(latencies_ns),
        audit=audit,
        cure_turnover_minor=cure_turnover,
        uncurable_position_events=uncurable_events,
        rejection_counts=tuple(sorted(rej_counts.items())),
        events=ledger.events if keep_events else (),
        final_portfolio=portfolio if keep_events else None,
    )


def _worker_run_chunk(args: tuple) -> list[AccountRunResult]:
    (
        indexed_mandates,
        snapshots,
        instruments,
        initial_ruleset,
        master_seed,
        adversarial_mode,
        llm_enabled,
        ruleset_schedule,
        keep_events,
        boundary_mode,
        strategy_mode,
    ) = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    return [
        _simulate_single_account(
            mandate=mandate,
            snapshots=snapshots,
            instruments=instruments,
            initial_ruleset=initial_ruleset,
            master_seed=master_seed,
            client_index=idx,
            adversarial_mode=adversarial_mode,
            llm_enabled=llm_enabled,
            ruleset_schedule=ruleset_schedule,
            keep_events=keep_events,
            boundary_mode=boundary_mode,
            strategy_mode=strategy_mode,
        )
        for idx, mandate in indexed_mandates
    ]


def run_simulation(
    seed: int = 42,
    scenario: Scenario | str = Scenario.CALM,
    num_clients: int = 50,
    days: int = 504,
    workers: int = 1,
    rules_path: str | Path = Path("config/rules.yaml"),
    universe_path: str | Path = Path("config/universe.yaml"),
    profiles_path: str | Path = Path("config/profiles.yaml"),
    clients_file: str | Path | None = None,
    market_csv: str | Path | None = None,
    market_source: MarketDataSource | None = None,
    adversarial_mode: bool = False,
    llm_enabled: bool = False,
    ruleset_schedule: Mapping[int, RuleSet] | None = None,
    keep_events: bool = False,
    boundary_mode: bool = False,
    strategy_mode: str = "momentum_tilt",
) -> SimulationResult:
    """Run end-to-end multi-account simulation and final invariant audit."""
    if not is_strict_int(workers) or workers < 1:
        raise ValueError("workers must be >= 1")

    t_start = time.perf_counter()
    instruments = load_universe_yaml(universe_path)
    initial_ruleset = RuleSet.from_yaml(rules_path)
    mandates = load_clients(
        profiles_yaml=profiles_path,
        clients_file=clients_file,
        num_clients=num_clients,
        seed=seed,
    )

    if market_source is not None:
        source = market_source
        sc_label = getattr(market_source, "scenario", Scenario.CALM)
        sc_name = sc_label.value if isinstance(sc_label, Scenario) else "custom"
    elif market_csv is not None:
        source = CsvMarketDataSource(market_csv, instruments)
        sc_name = "csv"
    else:
        sc_enum = Scenario(scenario) if isinstance(scenario, str) else scenario
        source = SimulatorMarketDataSource(instruments, seed=seed, scenario=sc_enum)
        sc_name = sc_enum.value

    # Compute quantized market snapshots ONCE in parent process for determinism
    snapshots = source.generate_snapshots(days)

    indexed = list(enumerate(mandates))
    if workers == 1 or len(indexed) <= 1:
        results = _worker_run_chunk(
            (
                indexed,
                snapshots,
                instruments,
                initial_ruleset,
                seed,
                adversarial_mode,
                llm_enabled,
                ruleset_schedule,
                keep_events,
                boundary_mode,
                strategy_mode,
            )
        )
    else:
        n_workers = min(workers, len(indexed))
        chunks: list[list[tuple[int, ClientMandate]]] = [[] for _ in range(n_workers)]
        for pos, item in enumerate(indexed):
            chunks[pos % n_workers].append(item)
        tasks = [
            (
                chunk,
                snapshots,
                instruments,
                initial_ruleset,
                seed,
                adversarial_mode,
                llm_enabled,
                ruleset_schedule,
                keep_events,
                boundary_mode,
                strategy_mode,
            )
            for chunk in chunks
            if chunk
        ]
        results = []
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for part in pool.map(_worker_run_chunk, tasks):
                results.extend(part)

    # Sort canonically by client_id so global hashes are worker-count invariant
    results.sort(key=lambda r: r.client_id)

    state_hash_map = {r.client_id: r.final_state_hash for r in results}
    ledger_hash_map = {r.client_id: r.ledger_digest for r in results}
    global_state_hash = hashlib.sha256(
        canonical_json(state_hash_map).encode("utf-8")
    ).hexdigest()
    global_ledger_digest = hashlib.sha256(
        canonical_json(ledger_hash_map).encode("utf-8")
    ).hexdigest()

    all_cures = [d for r in results for d in r.cure_durations_days]
    merged_rej: dict[str, int] = {}
    for r in results:
        for k, v in r.rejection_counts:
            merged_rej[k] = merged_rej.get(k, 0) + v
    wall_sec = time.perf_counter() - t_start

    all_checked = all(r.audit.compliance_replay_checked for r in results)
    assert all_checked, "Every account audit must run compliance_replay_checked=True"

    return SimulationResult(
        seed=seed,
        scenario=sc_name,
        days=days,
        num_clients=len(results),
        workers=workers,
        wall_time_sec=wall_sec,
        global_state_hash=global_state_hash,
        global_ledger_digest=global_ledger_digest,
        total_active_violations=sum(r.active_violations for r in results),
        total_passive_drift_events=sum(r.passive_drift_events for r in results),
        total_drift_cured_events=sum(r.drift_cured_events for r in results),
        mean_time_to_cure_days=(sum(all_cures) / len(all_cures)) if all_cures else 0.0,
        max_time_to_cure_days=max(all_cures) if all_cures else 0,
        total_orders_proposed=sum(r.orders_proposed for r in results),
        total_orders_accepted=sum(r.orders_accepted for r in results),
        total_orders_rejected=sum(r.orders_rejected for r in results),
        total_adv_orders_proposed=sum(r.adv_orders_proposed for r in results),
        total_adv_orders_accepted=sum(r.adv_orders_accepted for r in results),
        all_audits_passed=all(r.audit.passed for r in results),
        account_results=tuple(results),
        total_cure_turnover_minor=sum(r.cure_turnover_minor for r in results),
        total_uncurable_position_events=sum(r.uncurable_position_events for r in results),
        rejection_counts_by_code=tuple(sorted(merged_rej.items())),
        all_compliance_replay_checked=all_checked,
    )
