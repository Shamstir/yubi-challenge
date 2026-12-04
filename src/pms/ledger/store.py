"""Append-only hash-chained ledger, deterministic replay, and conservation audit."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from pms.compliance.gate import GateStatus, evaluate_order, inspect_portfolio
from pms.compliance.rules import RuleSet
from pms.domain.models import (
    ClientProfile,
    FillEstimate,
    Instrument,
    MarketSnapshot,
    Order,
    Portfolio,
    Position,
    Side,
    apply_fill,
)
from pms.domain.money import assert_no_floats
from pms.ledger.events import (
    GENESIS_HASH,
    EventType,
    LedgerEvent,
    canonical_json,
    compute_event_hash,
)


@dataclass(frozen=True, slots=True)
class AuditResult:
    """Result of full ledger integrity, replay, conservation, and compliance audit."""

    client_id: str
    passed: bool
    chain_valid: bool
    replay_matches_live: bool
    conservation_valid: bool
    compliance_replay_valid: bool
    compliance_replay_checked: bool
    event_count: int
    replayed_hash: str
    ledger_hash: str
    errors: tuple[str, ...] = ()


class Ledger:
    """Append-only hash-chained event store for a single client account."""

    def __init__(self, client_id: str) -> None:
        if not client_id:
            raise ValueError("client_id must be non-empty")
        self.client_id = client_id
        self._events: list[LedgerEvent] = []
        self._head_hash: str = GENESIS_HASH

    @property
    def head_hash(self) -> str:
        return self._head_hash

    @property
    def events(self) -> tuple[LedgerEvent, ...]:
        return tuple(self._events)

    def append(
        self,
        day: int,
        event_type: EventType,
        payload: dict[str, Any],
    ) -> LedgerEvent:
        """Append a float-free event and extend the SHA-256 hash chain."""
        assert_no_floats(payload, f"append[{event_type.value}]")
        # Deep copy via canonical JSON round-trip so external payload mutations cannot alter history
        frozen_payload = _copy_canonical(payload)
        seq = len(self._events)
        prev_hash = self._head_hash
        ev_hash = compute_event_hash(
            seq=seq,
            day=day,
            client_id=self.client_id,
            event_type=event_type,
            payload=frozen_payload,
            prev_hash=prev_hash,
        )
        ev = LedgerEvent(
            seq=seq,
            day=day,
            client_id=self.client_id,
            event_type=event_type,
            payload=frozen_payload,
            prev_hash=prev_hash,
            event_hash=ev_hash,
        )
        self._events.append(ev)
        self._head_hash = ev_hash
        return ev

    def ledger_digest(self) -> str:
        """Return canonical digest of the entire ledger head + event count."""
        raw = canonical_json({"count": len(self._events), "head_hash": self._head_hash})
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _copy_canonical(payload: dict[str, Any]) -> dict[str, Any]:
    import json

    return json.loads(canonical_json(payload))


def verify_hash_chain(events: Sequence[LedgerEvent]) -> tuple[bool, str | None]:
    """Verify sequential numbering and SHA-256 hash linkage across all events."""
    expected_prev = GENESIS_HASH
    for idx, ev in enumerate(events):
        if ev.seq != idx:
            return False, f"Sequence gap at index {idx}: got seq={ev.seq}"
        if ev.prev_hash != expected_prev:
            return False, f"Broken prev_hash at seq={idx}"
        recomputed = compute_event_hash(
            seq=ev.seq,
            day=ev.day,
            client_id=ev.client_id,
            event_type=ev.event_type,
            payload=ev.payload,
            prev_hash=ev.prev_hash,
        )
        if ev.event_hash != recomputed:
            return False, f"Tampered event_hash at seq={idx}"
        expected_prev = ev.event_hash
    return True, None


def replay_ledger(events: Sequence[LedgerEvent], client_id: str) -> Portfolio:
    """Reconstruct Portfolio state strictly by replaying ledger events."""
    portfolio: Portfolio | None = None
    for ev in events:
        if ev.client_id != client_id:
            raise ValueError(f"Event client_id mismatch: {ev.client_id} != {client_id}")
        p = ev.payload
        if ev.event_type == EventType.ACCOUNT_INIT:
            if portfolio is not None:
                raise ValueError("Duplicate ACCOUNT_INIT event")
            init_pos = tuple(
                sorted(
                    (
                        item["symbol"],
                        Position(
                            symbol=item["symbol"],
                            quantity=item["quantity"],
                            total_cost_minor=item["total_cost_minor"],
                        ),
                    )
                    for item in p.get("initial_positions", [])
                )
            )
            portfolio = Portfolio(
                client_id=client_id,
                cash_minor=p["initial_cash_minor"],
                positions=init_pos,
            )
        elif ev.event_type == EventType.CASH_FLOW:
            if portfolio is None:
                raise ValueError("CASH_FLOW before ACCOUNT_INIT")
            portfolio = Portfolio(
                client_id=portfolio.client_id,
                cash_minor=portfolio.cash_minor + p["amount_minor"],
                positions=portfolio.positions,
                day_turnover_minor=portfolio.day_turnover_minor,
                last_trade_day=portfolio.last_trade_day,
                day_symbol_shares=portfolio.day_symbol_shares,
                active_breaches=portfolio.active_breaches,
            )
        elif ev.event_type == EventType.ORDER_FILLED:
            if portfolio is None:
                raise ValueError("ORDER_FILLED before ACCOUNT_INIT")
            fill = FillEstimate(
                symbol=p["symbol"],
                side=Side(p["side"]),
                quantity=p["quantity"],
                close_price_minor=p["close_price_minor"],
                exec_price_minor=p["exec_price_minor"],
                notional_minor=p["notional_minor"],
                fee_minor=p["fee_minor"],
                cash_delta_minor=p["cash_delta_minor"],
            )
            portfolio = apply_fill(portfolio, fill, ev.day)
        elif ev.event_type == EventType.PASSIVE_DRIFT:
            if portfolio is None:
                raise ValueError("PASSIVE_DRIFT before ACCOUNT_INIT")
            breaches = dict(portfolio.active_breaches)
            start_day = p["breach_start_day"]
            for rule_id in p["breached_rules"]:
                if rule_id not in breaches:
                    breaches[rule_id] = start_day
            portfolio = portfolio.with_active_breaches(breaches)
        elif ev.event_type == EventType.DRIFT_CURED:
            if portfolio is None:
                raise ValueError("DRIFT_CURED before ACCOUNT_INIT")
            breaches = dict(portfolio.active_breaches)
            for rule_id in p["cured_rules"]:
                breaches.pop(rule_id, None)
            portfolio = portfolio.with_active_breaches(breaches)
        # MARK_TO_MARKET, RULESET_CHANGED, ORDER_PROPOSED, ORDER_REJECTED, ORDER_ACCEPTED
        # do not mutate Portfolio balances/positions.
    if portfolio is None:
        raise ValueError("Ledger contains no ACCOUNT_INIT event")
    return portfolio


def audit_account(
    events: Sequence[LedgerEvent],
    live_portfolio: Portfolio,
    profile: ClientProfile,
    instruments: Mapping[str, Instrument],
    markets_by_day: Mapping[int, MarketSnapshot] | None = None,
    rulesets_by_hash: Mapping[str, RuleSet] | None = None,
    initial_ruleset: RuleSet | None = None,
) -> AuditResult:
    """Run full independent replay, conservation, hash-chain, and compliance audit."""
    failures: list[str] = []
    client_id = live_portfolio.client_id

    chain_ok, chain_err = verify_hash_chain(events)
    if not chain_ok:
        failures.append(chain_err or "Hash chain verification failed")

    replayed: Portfolio | None = None
    replay_ok = False
    replayed_hash = ""
    try:
        replayed = replay_ledger(events, client_id)
        replayed_hash = replayed.state_hash()
        replay_ok = replayed_hash == live_portfolio.state_hash()
        if not replay_ok:
            failures.append(
                f"Replay hash mismatch: replayed={replayed_hash} live={live_portfolio.state_hash()}"
            )
    except Exception as exc:
        failures.append(f"Replay failed: {exc}")

    # Conservation check: cash and shares reconcile exactly to init + cash_flows + fills
    conservation_ok = False
    if replayed is not None:
        expected_cash = 0
        expected_shares: dict[str, int] = {}
        accepted_hashes: dict[str, str] = {}
        fill_accepted_ok = True
        for ev in events:
            p = ev.payload
            if ev.event_type == EventType.ACCOUNT_INIT:
                expected_cash += p["initial_cash_minor"]
                for item in p.get("initial_positions", []):
                    sym = item["symbol"]
                    expected_shares[sym] = expected_shares.get(sym, 0) + item["quantity"]
            elif ev.event_type == EventType.CASH_FLOW:
                expected_cash += p["amount_minor"]
            elif ev.event_type == EventType.ORDER_ACCEPTED:
                accepted_hashes[p["order_id"]] = p["ruleset_hash"]
            elif ev.event_type == EventType.ORDER_FILLED:
                oid = p["order_id"]
                if oid not in accepted_hashes:
                    failures.append(f"ORDER_FILLED without ORDER_ACCEPTED for {oid}")
                    fill_accepted_ok = False
                expected_cash += p["cash_delta_minor"]
                sym = p["symbol"]
                delta_qty = p["quantity"] if p["side"] == Side.BUY.value else -p["quantity"]
                new_q = expected_shares.get(sym, 0) + delta_qty
                if new_q == 0:
                    expected_shares.pop(sym, None)
                else:
                    expected_shares[sym] = new_q

        actual_shares = {sym: pos.quantity for sym, pos in replayed.positions}
        if expected_cash != replayed.cash_minor:
            failures.append(
                f"Cash conservation failure: expected={expected_cash} actual={replayed.cash_minor}"
            )
        elif expected_shares != actual_shares:
            failures.append(
                f"Position conservation failure: expected={expected_shares} actual={actual_shares}"
            )
        elif any(q <= 0 for q in actual_shares.values()) or replayed.cash_minor < 0:
            failures.append("Negative cash or non-positive position detected in final state")
        else:
            conservation_ok = fill_accepted_ok

    # Fail-closed compliance re-verification on replayed ledger using market prices
    if not markets_by_day or (initial_ruleset is None and not rulesets_by_hash):
        compliance_checked = False
        compliance_ok = False
        failures.append(
            "Missing markets_by_day or ruleset inputs for fail-closed compliance replay audit"
        )
    else:
        compliance_checked = True
        compliance_ok = True
        try:
            sim_port: Portfolio | None = None
            active_ruleset = initial_ruleset
            proposed_meta: dict[str, dict[str, Any]] = {}
            accepted_decisions: dict[str, Any] = {}
            for ev in events:
                p = ev.payload
                if ev.event_type == EventType.ACCOUNT_INIT:
                    init_pos = tuple(
                        sorted(
                            (
                                item["symbol"],
                                Position(
                                    symbol=item["symbol"],
                                    quantity=item["quantity"],
                                    total_cost_minor=item["total_cost_minor"],
                                ),
                            )
                            for item in p.get("initial_positions", [])
                        )
                    )
                    sim_port = Portfolio(
                        client_id=client_id,
                        cash_minor=p["initial_cash_minor"],
                        positions=init_pos,
                    )
                elif ev.event_type == EventType.CASH_FLOW and sim_port is not None:
                    sim_port = Portfolio(
                        client_id=sim_port.client_id,
                        cash_minor=sim_port.cash_minor + p["amount_minor"],
                        positions=sim_port.positions,
                        day_turnover_minor=sim_port.day_turnover_minor,
                        last_trade_day=sim_port.last_trade_day,
                        day_symbol_shares=sim_port.day_symbol_shares,
                        active_breaches=sim_port.active_breaches,
                    )
                elif ev.event_type == EventType.RULESET_CHANGED:
                    new_hash = p["new_ruleset_hash"]
                    if not rulesets_by_hash or new_hash not in rulesets_by_hash:
                        failures.append(
                            f"Unknown ruleset_hash {new_hash!r} in RULESET_CHANGED on day {ev.day}"
                        )
                        compliance_ok = False
                    else:
                        active_ruleset = rulesets_by_hash[new_hash]
                elif ev.event_type == EventType.ORDER_PROPOSED:
                    proposed_meta[p["order_id"]] = p
                elif ev.event_type == EventType.ORDER_ACCEPTED and sim_port is not None:
                    oid = p["order_id"]
                    rhash = p["ruleset_hash"]
                    if active_ruleset is None:
                        failures.append(f"Missing active ruleset for ORDER_ACCEPTED {oid}")
                        compliance_ok = False
                        continue
                    if rhash != active_ruleset.ruleset_hash:
                        failures.append(
                            f"Mismatched/unknown ruleset_hash {rhash!r} != active {active_ruleset.ruleset_hash!r} for {oid}"
                        )
                        compliance_ok = False
                        continue
                    if rulesets_by_hash is not None and rhash not in rulesets_by_hash:
                        failures.append(
                            f"Unknown ruleset_hash {rhash!r} not in rulesets_by_hash for {oid}"
                        )
                        compliance_ok = False
                        continue
                    snap = markets_by_day[ev.day]
                    meta = proposed_meta.get(oid, {})
                    order = Order(
                        order_id=oid,
                        client_id=client_id,
                        symbol=p["symbol"],
                        side=Side(p["side"]),
                        quantity=p["quantity"],
                        limit_price_minor=meta.get("limit_price_minor"),
                    )
                    decision = evaluate_order(
                        sim_port, order, snap, profile, active_ruleset, instruments
                    )
                    if decision.status != GateStatus.ALLOW:
                        failures.append(
                            f"Replay compliance rejected accepted order {oid} on day {ev.day}: {decision.reasons}"
                        )
                        compliance_ok = False
                    else:
                        accepted_decisions[oid] = decision
                elif ev.event_type == EventType.ORDER_FILLED and sim_port is not None:
                    oid = p["order_id"]
                    decision = accepted_decisions.pop(oid, None)
                    if decision is None:
                        failures.append(
                            f"Compliance replay: ORDER_FILLED without valid ORDER_ACCEPTED for {oid} on day {ev.day}"
                        )
                        compliance_ok = False
                        continue
                    logged_fill = FillEstimate(
                        symbol=p["symbol"],
                        side=Side(p["side"]),
                        quantity=p["quantity"],
                        close_price_minor=p["close_price_minor"],
                        exec_price_minor=p["exec_price_minor"],
                        notional_minor=p["notional_minor"],
                        fee_minor=p["fee_minor"],
                        cash_delta_minor=p["cash_delta_minor"],
                    )
                    if logged_fill != decision.fill:
                        failures.append(
                            f"ORDER_FILLED fill mismatch for {oid} on day {ev.day}: logged={logged_fill} gate={decision.fill}"
                        )
                        compliance_ok = False
                        continue
                    assert decision.post_trade_portfolio is not None
                    sim_port = decision.post_trade_portfolio
            if sim_port is not None and active_ruleset is not None:
                last_day = max(markets_by_day)
                inspect_portfolio(
                    sim_port, markets_by_day[last_day], profile, active_ruleset, instruments
                )
        except Exception as exc:
            failures.append(f"Compliance replay audit exception: {exc}")
            compliance_ok = False

    head = events[-1].event_hash if events else GENESIS_HASH
    return AuditResult(
        client_id=client_id,
        passed=not failures,
        chain_valid=chain_ok,
        replay_matches_live=replay_ok,
        conservation_valid=conservation_ok,
        compliance_replay_valid=compliance_ok,
        compliance_replay_checked=compliance_checked,
        event_count=len(events),
        replayed_hash=replayed_hash,
        ledger_hash=head,
        errors=tuple(failures),
    )
