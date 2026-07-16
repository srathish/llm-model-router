"""Shadow quality sampling.

Routing to a cheaper tier is a bet that the cheap model is good enough. Shadow
sampling verifies that bet: it re-runs a seeded fraction of cheap/mid-tier
traffic on the premium model and measures how often the answers disagree. It is
sampled (not every request) so the verification cost stays a small fraction of
the savings.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Optional

from .policy import Decision
from .request import Request
from .text import tokenize

Judge = Callable[[Request, str, str], bool]


def jaccard_similarity(a: str, b: str) -> float:
    """Token-set Jaccard overlap in [0, 1]."""
    set_a, set_b = set(tokenize(a)), set(tokenize(b))
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


@dataclass
class CategoryStat:
    category: str
    sampled: int = 0
    disagreements: int = 0

    @property
    def disagreement_rate(self) -> float:
        return self.disagreements / self.sampled if self.sampled else 0.0


@dataclass(frozen=True)
class ShadowResult:
    sampled: bool
    agreed: Optional[bool] = None
    similarity: Optional[float] = None


class ShadowSampler:
    """Seeded sampler comparing cheap answers against the premium model."""

    def __init__(
        self,
        *,
        client,
        premium_model: str,
        premium_tier: str,
        sample_rate: float = 0.3,
        threshold: float = 0.6,
        seed: int = 1234,
        judge: Judge | None = None,
    ) -> None:
        self.client = client
        self.premium_model = premium_model
        self.premium_tier = premium_tier
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.judge = judge
        self._rng = random.Random(seed)
        self.eligible = 0
        self.sampled = 0
        self.disagreements = 0
        self._by_category: dict[str, CategoryStat] = {}

    def consider(
        self, request: Request, decision: Decision, primary_text: str
    ) -> ShadowResult | None:
        """Maybe shadow-sample this request. Returns None if not eligible."""
        if decision.tier == self.premium_tier:
            # Already on the premium model; there is nothing cheaper to verify.
            return None
        self.eligible += 1
        # Draw once per eligible request so the sampled set is fully seeded.
        if self._rng.random() >= self.sample_rate:
            return ShadowResult(sampled=False)

        self.sampled += 1
        premium = self.client.complete(
            request.prompt, model=self.premium_model, system=request.system
        )
        similarity = jaccard_similarity(primary_text, premium.text)
        agreed = self._agree(request, primary_text, premium.text, similarity)

        stat = self._by_category.setdefault(
            request.category, CategoryStat(request.category)
        )
        stat.sampled += 1
        if not agreed:
            self.disagreements += 1
            stat.disagreements += 1
        return ShadowResult(sampled=True, agreed=agreed, similarity=similarity)

    def _agree(
        self, request: Request, primary: str, premium: str, similarity: float
    ) -> bool:
        if similarity >= self.threshold:
            return True
        # The cheap heuristic flagged a mismatch; consult the optional judge
        # (e.g. an LLM-as-judge) for a second opinion before counting it.
        if self.judge is not None:
            return self.judge(request, primary, premium)
        return False

    @property
    def disagreement_rate(self) -> float:
        return self.disagreements / self.sampled if self.sampled else 0.0

    def categories(self) -> list[CategoryStat]:
        return [self._by_category[key] for key in sorted(self._by_category)]
