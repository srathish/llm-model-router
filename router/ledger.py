"""Cost accounting: per-tier spend and savings vs an all-premium baseline."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class TierUsage:
    tier: str
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0


class PriceBook:
    """Per-model token pricing plus the model used for the baseline."""

    def __init__(self, models: dict[str, dict[str, float]], baseline_model: str) -> None:
        self.models = models
        self.baseline_model = baseline_model

    @classmethod
    def load(cls, path: str | Path) -> "PriceBook":
        data = json.loads(Path(path).read_text())
        return cls(dict(data["models"]), str(data["baseline_model"]))

    def cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        rate = self.models[model]
        return (
            input_tokens / 1_000_000 * rate["input"]
            + output_tokens / 1_000_000 * rate["output"]
        )


class Ledger:
    """Running spend, keyed by tier, with an all-premium comparison."""

    def __init__(self, prices: PriceBook) -> None:
        self.prices = prices
        self.requests = 0
        self.actual_cost = 0.0
        self.baseline_cost = 0.0
        self._by_tier: dict[str, TierUsage] = {}

    def record(
        self,
        *,
        model: str,
        tier: str,
        input_tokens: int,
        output_tokens: int,
    ) -> None:
        usage = self._by_tier.setdefault(tier, TierUsage(tier))
        usage.requests += 1
        usage.input_tokens += input_tokens
        usage.output_tokens += output_tokens

        actual = self.prices.cost(model, input_tokens, output_tokens)
        usage.cost += actual
        self.actual_cost += actual
        # What the same tokens would have cost on the premium baseline model.
        self.baseline_cost += self.prices.cost(
            self.prices.baseline_model, input_tokens, output_tokens
        )
        self.requests += 1

    def usage_for(self, tier: str) -> TierUsage:
        return self._by_tier.get(tier, TierUsage(tier))

    @property
    def savings(self) -> float:
        return self.baseline_cost - self.actual_cost

    @property
    def savings_pct(self) -> float:
        if self.baseline_cost == 0:
            return 0.0
        return self.savings / self.baseline_cost * 100.0
