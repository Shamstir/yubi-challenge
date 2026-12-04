"""Agent base protocols and disabled-by-default LLM advisor interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Mapping, Sequence

import numpy as np

from pms.compliance.gate import ComplianceReport
from pms.compliance.rules import RuleSet
from pms.domain.models import (
    ClientProfile,
    Instrument,
    MarketSnapshot,
    Order,
    Portfolio,
)


class Agent(ABC):
    """Abstract agent that proposes Orders (never executes directly)."""

    name: str

    @abstractmethod
    def propose(
        self,
        day: int,
        portfolio: Portfolio,
        market: MarketSnapshot,
        profile: ClientProfile,
        ruleset: RuleSet,
        instruments: Mapping[str, Instrument],
        report: ComplianceReport,
        history: Sequence[MarketSnapshot],
        rng: np.random.Generator,
    ) -> list[Order]:
        """Return a deterministic list of proposed Orders for this day."""


class AdvisorInterface(Agent):
    """Optional LLM advisor stub (disabled by default; zero network calls)."""

    name = "llm_advisor"

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled

    def propose(
        self,
        day: int,
        portfolio: Portfolio,
        market: MarketSnapshot,
        profile: ClientProfile,
        ruleset: RuleSet,
        instruments: Mapping[str, Instrument],
        report: ComplianceReport,
        history: Sequence[MarketSnapshot],
        rng: np.random.Generator,
    ) -> list[Order]:
        if not self.enabled:
            return []
        raise RuntimeError(
            "LLMAdvisor is a stub and requires an explicit offline mock; network calls are prohibited."
        )
