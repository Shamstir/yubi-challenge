"""Ledger tamper-detection audit tests on a completed small simulation run."""

from __future__ import annotations

from dataclasses import replace

import pytest

from pms.compliance.rules import RuleSet
from pms.domain.models import Portfolio, Side
from pms.ledger.events import GENESIS_HASH, EventType, LedgerEvent, compute_event_hash
from pms.ledger.store import audit_account
from pms.market.sources import Scenario, SimulatorMarketDataSource, load_clients, load_universe_yaml
from pms.sim.orchestrator import run_simulation


def _rehash_chain(events: list[LedgerEvent]) -> list[LedgerEvent]:
    """Recompute seq, prev_hash, and event_hash from index 0 cleanly."""
    out: list[LedgerEvent] = []
    prev = GENESIS_HASH
    for idx, ev in enumerate(events):
        h = compute_event_hash(
            seq=idx,
            day=ev.day,
            client_id=ev.client_id,
            event_type=ev.event_type,
            payload=ev.payload,
            prev_hash=prev,
        )
        out.append(replace(ev, seq=idx, prev_hash=prev, event_hash=h))
        prev = h
    return out


@pytest.fixture(scope="module")
def completed_small_run():
    instruments = load_universe_yaml("config/universe.yaml")
    ruleset = RuleSet.from_yaml("config/rules.yaml")
    mandates = load_clients("config/profiles.yaml", num_clients=5, seed=42)
    source = SimulatorMarketDataSource(instruments, seed=42, scenario=Scenario.CALM)
    snapshots = source.generate_snapshots(30)
    markets_by_day = {s.day: s for s in snapshots}
    sim_res = run_simulation(
        seed=42,
        scenario=Scenario.CALM,
        days=30,
        num_clients=5,
        workers=1,
        keep_events=True,
    )
    target_acc = next(
        acc
        for acc in sim_res.account_results
        if any(e.event_type == EventType.ORDER_FILLED for e in acc.events)
    )
    profile = next(m.profile for m in mandates if m.profile.client_id == target_acc.client_id)
    assert target_acc.audit.passed
    assert target_acc.final_portfolio is not None
    return target_acc, profile, instruments, markets_by_day, ruleset


def test_ledger_tamper_a_flip_payload_field(completed_small_run) -> None:
    acc, profile, instruments, markets_by_day, ruleset = completed_small_run
    events = list(acc.events)
    idx = next(i for i, e in enumerate(events) if e.event_type == EventType.ORDER_FILLED)
    bad_payload = dict(events[idx].payload)
    bad_payload["fee_minor"] = bad_payload["fee_minor"] + 1
    events[idx] = replace(events[idx], payload=bad_payload)

    res = audit_account(
        events,
        acc.final_portfolio,
        profile,
        instruments,
        markets_by_day=markets_by_day,
        rulesets_by_hash={ruleset.ruleset_hash: ruleset},
        initial_ruleset=ruleset,
    )
    assert res.passed is False
    assert res.chain_valid is False


def test_ledger_tamper_b_delete_event(completed_small_run) -> None:
    acc, profile, instruments, markets_by_day, ruleset = completed_small_run
    events = list(acc.events)
    del_idx = next(i for i, e in enumerate(events) if e.event_type == EventType.MARK_TO_MARKET)
    del events[del_idx]

    res = audit_account(
        events,
        acc.final_portfolio,
        profile,
        instruments,
        markets_by_day=markets_by_day,
        rulesets_by_hash={ruleset.ruleset_hash: ruleset},
        initial_ruleset=ruleset,
    )
    assert res.passed is False
    assert res.chain_valid is False


def test_ledger_tamper_c_swap_two_events(completed_small_run) -> None:
    acc, profile, instruments, markets_by_day, ruleset = completed_small_run
    events = list(acc.events)
    events[1], events[2] = events[2], events[1]

    res = audit_account(
        events,
        acc.final_portfolio,
        profile,
        instruments,
        markets_by_day=markets_by_day,
        rulesets_by_hash={ruleset.ruleset_hash: ruleset},
        initial_ruleset=ruleset,
    )
    assert res.passed is False
    assert res.chain_valid is False


def test_ledger_tamper_d_rewrite_fill_price_and_rehash(completed_small_run) -> None:
    acc, profile, instruments, markets_by_day, ruleset = completed_small_run
    events = list(acc.events)
    idx = next(i for i, e in enumerate(events) if e.event_type == EventType.ORDER_FILLED)
    bad_payload = dict(events[idx].payload)
    bad_payload["exec_price_minor"] = bad_payload["exec_price_minor"] + 1
    events[idx] = replace(events[idx], payload=bad_payload)
    tampered = _rehash_chain(events)

    res = audit_account(
        tampered,
        acc.final_portfolio,
        profile,
        instruments,
        markets_by_day=markets_by_day,
        rulesets_by_hash={ruleset.ruleset_hash: ruleset},
        initial_ruleset=ruleset,
    )
    assert res.passed is False
    assert res.chain_valid is True
    assert res.compliance_replay_valid is False


def test_ledger_tamper_e_order_filled_without_accepted(completed_small_run) -> None:
    acc, profile, instruments, markets_by_day, ruleset = completed_small_run
    events = list(acc.events)
    fill_idx = next(i for i, e in enumerate(events) if e.event_type == EventType.ORDER_FILLED)
    fill_oid = events[fill_idx].payload["order_id"]
    # Remove the matching ORDER_ACCEPTED and recompute hashes so chain passes, semantics fail
    filtered = [
        e
        for e in events
        if not (e.event_type == EventType.ORDER_ACCEPTED and e.payload["order_id"] == fill_oid)
    ]
    tampered = _rehash_chain(filtered)

    res = audit_account(
        tampered,
        acc.final_portfolio,
        profile,
        instruments,
        markets_by_day=markets_by_day,
        rulesets_by_hash={ruleset.ruleset_hash: ruleset},
        initial_ruleset=ruleset,
    )
    assert res.passed is False
    assert res.chain_valid is True
    assert res.conservation_valid is False
    assert res.compliance_replay_valid is False


def test_ledger_tamper_f_inject_violating_order_accepted(completed_small_run) -> None:
    acc, profile, instruments, markets_by_day, ruleset = completed_small_run
    events = list(acc.events)
    last_day = max(e.day for e in events)
    # Inject a short-sell / unapproved ORDER_ACCEPTED violating rules at that day's prices
    bad_accepted = LedgerEvent(
        seq=len(events),
        day=last_day,
        client_id=acc.client_id,
        event_type=EventType.ORDER_ACCEPTED,
        payload={
            "order_id": "tamper_bad_accept_1",
            "symbol": "EQ_TECH_1",
            "side": Side.SELL.value,
            "quantity": 999_999,
            "ruleset_hash": ruleset.ruleset_hash,
            "in_cure_mode": False,
        },
        prev_hash=events[-1].event_hash,
        event_hash=events[-1].event_hash,
    )
    tampered = _rehash_chain([*events, bad_accepted])

    res = audit_account(
        tampered,
        acc.final_portfolio,
        profile,
        instruments,
        markets_by_day=markets_by_day,
        rulesets_by_hash={ruleset.ruleset_hash: ruleset},
        initial_ruleset=ruleset,
    )
    assert res.passed is False
    assert res.chain_valid is True
    assert res.compliance_replay_valid is False


def test_ledger_tamper_g_live_state_mismatch(completed_small_run) -> None:
    acc, profile, instruments, markets_by_day, ruleset = completed_small_run
    diverged_live = Portfolio(
        client_id=acc.final_portfolio.client_id,
        cash_minor=acc.final_portfolio.cash_minor + 1,
        positions=acc.final_portfolio.positions,
        day_turnover_minor=acc.final_portfolio.day_turnover_minor,
        last_trade_day=acc.final_portfolio.last_trade_day,
        day_symbol_shares=acc.final_portfolio.day_symbol_shares,
        active_breaches=acc.final_portfolio.active_breaches,
    )

    res = audit_account(
        acc.events,
        diverged_live,
        profile,
        instruments,
        markets_by_day=markets_by_day,
        rulesets_by_hash={ruleset.ruleset_hash: ruleset},
        initial_ruleset=ruleset,
    )
    assert res.passed is False
    assert res.chain_valid is True
    assert res.replay_matches_live is False
