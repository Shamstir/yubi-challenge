"""Unit tests for hash-chained Ledger, replay parity, conservation, and audit."""

from __future__ import annotations

from dataclasses import replace

import pytest

from pms.compliance.gate import GateStatus, evaluate_order
from pms.compliance.rules import RuleSet
from pms.domain.models import Order, Portfolio, Side, apply_fill
from pms.ledger.events import EventType
from pms.ledger.store import Ledger, audit_account, replay_ledger, verify_hash_chain


def test_ledger_hash_chain_replay_and_audit(
    ruleset: RuleSet, instruments, default_market, moderate_profile
) -> None:
    ledger = Ledger("C001")
    live = Portfolio(client_id="C001", cash_minor=10_000_000)
    ledger.append(0, EventType.ACCOUNT_INIT, {"initial_cash_minor": 10_000_000})

    # Cash flow deposit
    ledger.append(0, EventType.CASH_FLOW, {"amount_minor": 500_000, "reason": "topup"})
    live = Portfolio(client_id="C001", cash_minor=live.cash_minor + 500_000)

    # Buy a clean position within all limits (<= 14% of 10.5M = 1.47M -> 60 * 21_000 = 1.26M)
    # Note: moderate profile requires EQUITY >= 35%, BOND >= 20%, so first buy is tested
    # under a temporary ruleset or clean order; let's test direct compliant transition:
    relaxed_rs = ruleset.with_updated_rule(
        "band_equity",
        {"asset_class": "EQUITY", "min_bps": 0, "max_bps": 8500, "soft_trigger_bps": 9000},
    ).with_updated_rule(
        "band_bond",
        {"asset_class": "BOND", "min_bps": 0, "max_bps": 8500, "soft_trigger_bps": 9000},
    )
    prof_relaxed = replace(
        moderate_profile,
        asset_bands=(),
    )
    ledger.append(
        0,
        EventType.RULESET_CHANGED,
        {
            "old_ruleset_hash": ruleset.ruleset_hash,
            "new_ruleset_hash": relaxed_rs.ruleset_hash,
            "reason": "initial_funding_ramp",
        },
    )

    order = Order("ord_1", "C001", "EQ_HLTH_1", Side.BUY, 50)
    ledger.append(
        0,
        EventType.ORDER_PROPOSED,
        {
            "order_id": order.order_id,
            "symbol": order.symbol,
            "side": order.side.value,
            "quantity": order.quantity,
            "source_agent": "test",
            "reason": "test_buy",
        },
    )
    dec = evaluate_order(live, order, default_market, prof_relaxed, relaxed_rs, instruments)
    assert dec.status == GateStatus.ALLOW
    assert dec.fill is not None

    ledger.append(
        0,
        EventType.ORDER_ACCEPTED,
        {
            "order_id": order.order_id,
            "symbol": order.symbol,
            "side": order.side.value,
            "quantity": order.quantity,
            "ruleset_hash": dec.ruleset_hash,
            "in_cure_mode": dec.in_cure_mode,
        },
    )
    ledger.append(
        0,
        EventType.ORDER_FILLED,
        {
            "order_id": order.order_id,
            "symbol": dec.fill.symbol,
            "side": dec.fill.side.value,
            "quantity": dec.fill.quantity,
            "close_price_minor": dec.fill.close_price_minor,
            "exec_price_minor": dec.fill.exec_price_minor,
            "notional_minor": dec.fill.notional_minor,
            "fee_minor": dec.fill.fee_minor,
            "cash_delta_minor": dec.fill.cash_delta_minor,
        },
    )
    live = apply_fill(live, dec.fill, day=0)

    # Minimal MARK_TO_MARKET payload
    mtm_payload = {"nav_minor": live.nav_minor(default_market.prices_minor), "cash_minor": live.cash_minor}
    ledger.append(0, EventType.MARK_TO_MARKET, mtm_payload)
    assert set(mtm_payload) == {"nav_minor", "cash_minor"}

    audit = audit_account(
        ledger.events,
        live,
        prof_relaxed,
        instruments,
        markets_by_day={0: default_market},
        rulesets_by_hash={
            ruleset.ruleset_hash: ruleset,
            relaxed_rs.ruleset_hash: relaxed_rs,
        },
        initial_ruleset=ruleset,
    )
    assert audit.passed, audit.errors
    assert audit.chain_valid
    assert audit.replay_matches_live
    assert audit.conservation_valid
    assert audit.compliance_replay_valid


def test_ledger_tamper_detected() -> None:
    ledger = Ledger("C001")
    ledger.append(0, EventType.ACCOUNT_INIT, {"initial_cash_minor": 1_000_000})
    ledger.append(0, EventType.CASH_FLOW, {"amount_minor": 100_000, "reason": "add"})

    evs = list(ledger.events)
    tampered = replace(evs[1], payload={"amount_minor": 999_999, "reason": "add"})
    ok, err = verify_hash_chain([evs[0], tampered])
    assert not ok
    assert err is not None


def test_ledger_rejects_float_payload() -> None:
    ledger = Ledger("C001")
    with pytest.raises(TypeError):
        ledger.append(0, EventType.ACCOUNT_INIT, {"initial_cash_minor": 100.5})
