"""Immutable hash-chained ledger event definitions."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from typing import Any

from pms.domain.money import assert_no_floats, is_strict_int

GENESIS_HASH: str = "0" * 64


class EventType(str, Enum):
    """Canonical event types in the append-only portfolio ledger."""

    ACCOUNT_INIT = "ACCOUNT_INIT"
    CASH_FLOW = "CASH_FLOW"
    RULESET_CHANGED = "RULESET_CHANGED"
    MARK_TO_MARKET = "MARK_TO_MARKET"
    PASSIVE_DRIFT = "PASSIVE_DRIFT"
    DRIFT_CURED = "DRIFT_CURED"
    UNCURABLE_POSITION = "UNCURABLE_POSITION"
    ORDER_PROPOSED = "ORDER_PROPOSED"
    ORDER_REJECTED = "ORDER_REJECTED"
    ORDER_ACCEPTED = "ORDER_ACCEPTED"
    ORDER_FILLED = "ORDER_FILLED"


def canonical_json(data: Any) -> str:
    """Serialize float-free data into canonical deterministic JSON."""
    assert_no_floats(data, "ledger_payload")
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def compute_event_hash(
    seq: int,
    day: int,
    client_id: str,
    event_type: EventType,
    payload: dict[str, Any],
    prev_hash: str,
) -> str:
    """Compute SHA-256 hash chaining this event to prev_hash."""
    body = canonical_json(
        {
            "seq": seq,
            "day": day,
            "client_id": client_id,
            "event_type": event_type.value,
            "payload": payload,
            "prev_hash": prev_hash,
        }
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class LedgerEvent:
    """Immutable hash-chained ledger record."""

    seq: int
    day: int
    client_id: str
    event_type: EventType
    payload: dict[str, Any]
    prev_hash: str
    event_hash: str

    def __post_init__(self) -> None:
        if not is_strict_int(self.seq) or self.seq < 0:
            raise ValueError(f"Invalid seq: {self.seq!r}")
        if not is_strict_int(self.day) or self.day < 0:
            raise ValueError(f"Invalid day: {self.day!r}")
        if not self.client_id:
            raise ValueError("client_id must be non-empty")
        if not isinstance(self.event_type, EventType):
            raise TypeError("event_type must be EventType")
        assert_no_floats(self.payload, f"event[{self.seq}].payload")

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "day": self.day,
            "client_id": self.client_id,
            "event_type": self.event_type.value,
            "payload": self.payload,
            "prev_hash": self.prev_hash,
            "event_hash": self.event_hash,
        }
