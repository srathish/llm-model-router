"""The router facade tying classification, policy, ledger and shadow together."""

from __future__ import annotations

from dataclasses import dataclass

from .classify import Difficulty
from .client import LLMResponse
from .ledger import Ledger
from .policy import Decision, TierConfig
from .request import Request
from .shadow import ShadowSampler


@dataclass(frozen=True)
class ExecutionResult:
    request: Request
    difficulty: Difficulty
    decision: Decision
    response: LLMResponse


class Router:
    """Route requests to a tier, then optionally execute, meter and verify."""

    def __init__(
        self,
        *,
        tiers: TierConfig,
        classifier,
        client,
        ledger: Ledger | None = None,
        shadow: ShadowSampler | None = None,
    ) -> None:
        self.tiers = tiers
        self.classifier = classifier
        self.client = client
        self.ledger = ledger
        self.shadow = shadow

    def classify(self, request: Request) -> Difficulty:
        return self.classifier.score(request)

    def route(self, request: Request) -> Decision:
        return self.tiers.decide(request, self.classify(request))

    def execute(self, request: Request) -> ExecutionResult:
        difficulty = self.classify(request)
        decision = self.tiers.decide(request, difficulty)
        response = self.client.complete(
            request.prompt, model=decision.model, system=request.system
        )
        if self.ledger is not None:
            self.ledger.record(
                model=decision.model,
                tier=decision.tier,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
            )
        if self.shadow is not None:
            self.shadow.consider(request, decision, response.text)
        return ExecutionResult(request, difficulty, decision, response)
