"""Routing policy: map a difficulty score to a model tier, with overrides."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .classify import Difficulty, demands_json_schema, looks_like_greeting
from .request import Request
from .text import estimate_tokens


@dataclass(frozen=True)
class Tier:
    name: str
    model: str
    max_score: float
    max_input_tokens: int


@dataclass(frozen=True)
class Decision:
    model: str
    tier: str
    score: float
    rationale: str


class TierConfig:
    """Tiers (ascending by capability) plus override toggles from JSON."""

    def __init__(self, tiers: list[Tier], overrides: dict[str, bool]) -> None:
        self.tiers = sorted(tiers, key=lambda tier: tier.max_score)
        self.overrides = overrides

    @classmethod
    def load(cls, path: str | Path) -> "TierConfig":
        data = json.loads(Path(path).read_text())
        tiers = [
            Tier(
                name=str(entry["name"]),
                model=str(entry["model"]),
                max_score=float(entry["max_score"]),
                max_input_tokens=int(entry["max_input_tokens"]),
            )
            for entry in data["tiers"]
        ]
        return cls(tiers, dict(data.get("overrides", {})))

    @property
    def bottom(self) -> Tier:
        return self.tiers[0]

    @property
    def top(self) -> Tier:
        return self.tiers[-1]

    def _tier_for_score(self, score: float) -> Tier:
        for tier in self.tiers:
            if score <= tier.max_score:
                return tier
        return self.top

    def _tier_for_tokens(self, tokens: int) -> Tier:
        for tier in self.tiers:
            if tokens <= tier.max_input_tokens:
                return tier
        return self.top

    def _pin(self, tier: Tier, score: float, reason: str) -> Decision:
        return Decision(tier.model, tier.name, score, f"{reason} -> {tier.name} tier")

    def decide(self, request: Request, difficulty: Difficulty) -> Decision:
        score = difficulty.score

        # Capability-guard overrides win first: better to overspend than to
        # hand tool use or strict-schema output to an under-powered model.
        if self.overrides.get("force_large_on_tools") and request.tools:
            return self._pin(self.top, score, "tool use requested")
        if self.overrides.get("force_large_on_json_schema") and demands_json_schema(request):
            return self._pin(self.top, score, "strict JSON-schema output demanded")

        # Cost-saving override: a genuine greeting (low score) goes to the
        # cheapest tier. Gated on score so "hey, prove this theorem" is safe.
        if (
            self.overrides.get("force_small_on_greeting")
            and looks_like_greeting(request)
            and score <= self.bottom.max_score
        ):
            return self._pin(self.bottom, score, "greeting detected")

        by_score = self._tier_for_score(score)
        tokens = estimate_tokens(request.text)
        by_tokens = self._tier_for_tokens(tokens)

        # Take whichever tier is higher: the score's tier, or the smallest tier
        # whose input budget fits the request.
        chosen = max(
            (by_score, by_tokens),
            key=lambda tier: self.tiers.index(tier),
        )
        if chosen is by_score:
            rationale = f"difficulty {score:.2f} routes to {chosen.name} tier"
        else:
            rationale = (
                f"difficulty {score:.2f} suggests {by_score.name}, but "
                f"~{tokens} input tokens require {chosen.name} tier"
            )
        return Decision(chosen.model, chosen.name, score, rationale)
