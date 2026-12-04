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


def test_ledger_audit_fail_closed_when_markets_or_ruleset_missing(completed_small_run) -> None:
    acc, profile, instruments, markets_by_day, ruleset = completed_small_run

    res_no_mkt = audit_account(
        acc.events,
        acc.final_portfolio,
        profile,
        instruments,
        markets_by_day=None,
        rulesets_by_hash={ruleset.ruleset_hash: ruleset},
        initial_ruleset=ruleset,
    )
    assert res_no_mkt.compliance_replay_checked is False
    assert res_no_mkt.passed is False

    res_no_rs = audit_account(
        acc.events,
        acc.final_portfolio,
        profile,
        instruments,
        markets_by_day=markets_by_day,
        rulesets_by_hash=None,
        initial_ruleset=None,
    )
    assert res_no_rs.compliance_replay_checked is False
    assert res_no_rs.passed is False


def test_ledger_tamper_h_unknown_or_mismatched_ruleset_hash(completed_small_run) -> None:
    acc, profile, instruments, markets_by_day, ruleset = completed_small_run
    events = list(acc.events)
    idx = next(i for i, e in enumerate(events) if e.event_type == EventType.ORDER_ACCEPTED)
    bad_payload = dict(events[idx].payload)
    bad_payload["ruleset_hash"] = "deadbeef" * 8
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
    assert res.compliance_replay_checked is True
    assert res.compliance_replay_valid is False


def test_ledger_tamper_i_cash_flow_deposit_and_withdrawal_sign(completed_small_run) -> None:
    _, profile, instruments, markets_by_day, base_rs = completed_small_run
    from pms.compliance.gate import evaluate_order
    from pms.domain.models import Order, apply_fill
    from pms.ledger.store import Ledger

    rs = (
        base_rs.with_updated_rule(
            "max_position_weight", {"max_position_bps": 9000, "soft_trigger_bps": 9500}
        )
        .with_updated_rule(
            "max_sector_weight", {"max_sector_bps": 9000, "soft_trigger_bps": 9500}
        )
        .with_updated_rule(
            "daily_turnover", {"max_daily_turnover_bps": 9000, "soft_trigger_bps": 9500}
        )
        .with_updated_rule(
            "min_cash_buffer", {"min_cash_bps": 100, "soft_trigger_bps": 9000}
        )
        .with_updated_rule(
            "band_equity",
            {"asset_class": "EQUITY", "min_bps": 7500, "max_bps": 9500, "soft_trigger_bps": 9800},
        )
    )
    prof = replace(
        profile,
        client_id="C_CF",
        horizon_years=10,
        risk_tolerance=5,
        max_risk_rating=5,
        max_adv_bps=9000,
        max_position_bps=9000,
        max_sector_bps=9000,
        max_daily_turnover_bps=9000,
        min_cash_bps=100,
        excluded_sectors=frozenset(),
        excluded_symbols=frozenset(),
        asset_bands=(),
    )

    ledger = Ledger("C_CF")
    live = Portfolio("C_CF", cash_minor=1_000_000)
    ledger.append(0, EventType.ACCOUNT_INIT, {"initial_cash_minor": 1_000_000})

    # Mid-run deposit required for the subsequent BUY
    dep_idx = len(ledger.events)
    ledger.append(0, EventType.CASH_FLOW, {"amount_minor": 2_000_000, "reason": "deposit"})
    live = Portfolio("C_CF", cash_minor=live.cash_minor + 2_000_000)

    # Buy ~2.25M EQ_CONS_2 (300 shares @ ~7500) -> leaves ~747k cash, equity ~75%
    o1 = Order("cf_buy1", "C_CF", "EQ_CONS_2", Side.BUY, 300)
    ledger.append(
        0,
        EventType.ORDER_PROPOSED,
        {"order_id": o1.order_id, "symbol": o1.symbol, "side": o1.side.value, "quantity": o1.quantity},
    )
    d1 = evaluate_order(live, o1, markets_by_day[0], prof, rs, instruments)
    assert d1.status.value == "ALLOW" and d1.fill is not None
    ledger.append(
        0,
        EventType.ORDER_ACCEPTED,
        {
            "order_id": o1.order_id,
            "symbol": o1.symbol,
            "side": o1.side.value,
            "quantity": o1.quantity,
            "ruleset_hash": d1.ruleset_hash,
            "in_cure_mode": d1.in_cure_mode,
        },
    )
    ledger.append(
        0,
        EventType.ORDER_FILLED,
        {
            "order_id": o1.order_id,
            "symbol": d1.fill.symbol,
            "side": d1.fill.side.value,
            "quantity": d1.fill.quantity,
            "close_price_minor": d1.fill.close_price_minor,
            "exec_price_minor": d1.fill.exec_price_minor,
            "notional_minor": d1.fill.notional_minor,
            "fee_minor": d1.fill.fee_minor,
            "cash_delta_minor": d1.fill.cash_delta_minor,
        },
    )
    live = apply_fill(live, d1.fill, 0)

    # Mid-run withdrawal of 400_000 -> leaves ~347k cash, keeping equity > 65%
    wdr_idx = len(ledger.events)
    ledger.append(1, EventType.CASH_FLOW, {"amount_minor": -400_000, "reason": "withdrawal"})
    live = Portfolio(
        "C_CF",
        cash_minor=live.cash_minor - 400_000,
        positions=live.positions,
        day_turnover_minor=live.day_turnover_minor,
        last_trade_day=live.last_trade_day,
        day_symbol_shares=live.day_symbol_shares,
        active_breaches=live.active_breaches,
    )

    # Day 1 small SELL on EQ_CONS_2 is valid under the real withdrawal (equity stays > 75%),
    # whereas negating withdrawal (+400k cash) pushes equity < 75% and selling equity worsens band_equity -> REJECT.
    o2 = Order("cf_buy2", "C_CF", "EQ_CONS_2", Side.SELL, 5)
    ledger.append(
        1,
        EventType.ORDER_PROPOSED,
        {"order_id": o2.order_id, "symbol": o2.symbol, "side": o2.side.value, "quantity": o2.quantity},
    )
    d2 = evaluate_order(live, o2, markets_by_day[1], prof, rs, instruments)
    assert d2.status.value == "ALLOW" and d2.fill is not None, d2.reasons
    ledger.append(
        1,
        EventType.ORDER_ACCEPTED,
        {
            "order_id": o2.order_id,
            "symbol": o2.symbol,
            "side": o2.side.value,
            "quantity": o2.quantity,
            "ruleset_hash": d2.ruleset_hash,
            "in_cure_mode": d2.in_cure_mode,
        },
    )
    ledger.append(
        1,
        EventType.ORDER_FILLED,
        {
            "order_id": o2.order_id,
            "symbol": d2.fill.symbol,
            "side": d2.fill.side.value,
            "quantity": d2.fill.quantity,
            "close_price_minor": d2.fill.close_price_minor,
            "exec_price_minor": d2.fill.exec_price_minor,
            "notional_minor": d2.fill.notional_minor,
            "fee_minor": d2.fill.fee_minor,
            "cash_delta_minor": d2.fill.cash_delta_minor,
        },
    )
    live = apply_fill(live, d2.fill, 1)

    genuine = audit_account(
        ledger.events,
        live,
        prof,
        instruments,
        markets_by_day=markets_by_day,
        rulesets_by_hash={rs.ruleset_hash: rs},
        initial_ruleset=rs,
    )
    assert genuine.passed is True
    assert genuine.compliance_replay_checked is True

    # Negate deposit -> fails compliance replay and replay parity
    evs_neg_dep = list(ledger.events)
    p_dep = dict(evs_neg_dep[dep_idx].payload)
    p_dep["amount_minor"] = -p_dep["amount_minor"]
    evs_neg_dep[dep_idx] = replace(evs_neg_dep[dep_idx], payload=p_dep)
    res_neg_dep = audit_account(
        _rehash_chain(evs_neg_dep),
        live,
        prof,
        instruments,
        markets_by_day=markets_by_day,
        rulesets_by_hash={rs.ruleset_hash: rs},
        initial_ruleset=rs,
    )
    assert res_neg_dep.passed is False
    assert res_neg_dep.chain_valid is True
    assert res_neg_dep.compliance_replay_valid is False
    assert res_neg_dep.replay_matches_live is False

    # Negate withdrawal -> fails replay parity and compliance replay
    evs_neg_wdr = list(ledger.events)
    p_wdr = dict(evs_neg_wdr[wdr_idx].payload)
    p_wdr["amount_minor"] = -p_wdr["amount_minor"]
    evs_neg_wdr[wdr_idx] = replace(evs_neg_wdr[wdr_idx], payload=p_wdr)
    res_neg_wdr = audit_account(
        _rehash_chain(evs_neg_wdr),
        live,
        prof,
        instruments,
        markets_by_day=markets_by_day,
        rulesets_by_hash={rs.ruleset_hash: rs},
        initial_ruleset=rs,
    )
    assert res_neg_wdr.passed is False
    assert res_neg_wdr.chain_valid is True
    assert res_neg_wdr.replay_matches_live is False
    assert res_neg_wdr.compliance_replay_valid is False


def test_ledger_j_exact_zero_cash_valid_and_zero_qty_position_invalid(completed_small_run) -> None:
    _, profile, instruments, markets_by_day, ruleset = completed_small_run
    from pms.domain.models import Position
    from pms.ledger.store import Ledger

    # 1. Exact cash == 0 at rest passes conservation (kills replayed.cash_minor < 0 -> <= 0)
    l_zero_cash = Ledger("C_ZC")
    l_zero_cash.append(0, EventType.ACCOUNT_INIT, {"initial_cash_minor": 0})
    p_zero_cash = Portfolio("C_ZC", cash_minor=0)
    res_zc = audit_account(
        l_zero_cash.events,
        p_zero_cash,
        replace(profile, min_cash_bps=0),
        instruments,
        markets_by_day=markets_by_day,
        rulesets_by_hash=None,
        initial_ruleset=ruleset,
    )
    assert res_zc.passed is True
    assert res_zc.conservation_valid is True

    # 2. Zero-quantity position in replayed state must fail conservation (kills q <= 0 -> q < 0 / or -> and)
    l_zero_qty = Ledger("C_ZQ")
    l_zero_qty.append(
        0,
        EventType.ACCOUNT_INIT,
        {
            "initial_cash_minor": 100_000,
            "initial_positions": [
                {"symbol": "EQ_CONS_2", "quantity": 0, "total_cost_minor": 0}
            ],
        },
    )
    p_zero_qty = Portfolio(
        "C_ZQ", cash_minor=100_000, positions=(("EQ_CONS_2", Position("EQ_CONS_2", 0, 0)),)
    )
    res_zq = audit_account(
        l_zero_qty.events,
        p_zero_qty,
        profile,
        instruments,
        markets_by_day=markets_by_day,
        rulesets_by_hash={ruleset.ruleset_hash: ruleset},
        initial_ruleset=ruleset,
    )
    assert res_zq.passed is False
    assert res_zq.conservation_valid is False


def test_ledger_tamper_k_ruleset_changed_unknown_hash_in_nonempty_map(completed_small_run) -> None:
    _, profile, instruments, markets_by_day, ruleset = completed_small_run
    from pms.ledger.store import Ledger

    unknown_hash = "deadbeef" * 8
    ledger = Ledger("C_RK")
    ledger.append(0, EventType.ACCOUNT_INIT, {"initial_cash_minor": 100_000})
    ledger.append(
        0,
        EventType.RULESET_CHANGED,
        {
            "old_ruleset_hash": ruleset.ruleset_hash,
            "new_ruleset_hash": unknown_hash,
            "reason": "tampered_ruleset_change",
        },
    )
    port = Portfolio("C_RK", cash_minor=100_000)

    res = audit_account(
        ledger.events,
        port,
        profile,
        instruments,
        markets_by_day=markets_by_day,
        rulesets_by_hash={ruleset.ruleset_hash: ruleset},
        initial_ruleset=ruleset,
    )
    assert res.passed is False
    assert res.chain_valid is True
    assert res.compliance_replay_checked is True
    assert res.compliance_replay_valid is False
    assert res.errors == (f"Unknown ruleset_hash {unknown_hash!r} in RULESET_CHANGED on day 0",)
