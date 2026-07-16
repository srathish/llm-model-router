"""A difficulty-aware, cost-optimizing router for LLM traffic."""

from .classify import Difficulty, HeuristicClassifier, LLMClassifier
from .client import AnthropicClient, LLMResponse, MockClient
from .ledger import Ledger, PriceBook, TierUsage
from .policy import Decision, Tier, TierConfig
from .request import Request
from .router import ExecutionResult, Router
from .shadow import CategoryStat, ShadowResult, ShadowSampler, jaccard_similarity

__all__ = [
    "AnthropicClient",
    "CategoryStat",
    "Decision",
    "Difficulty",
    "ExecutionResult",
    "HeuristicClassifier",
    "LLMClassifier",
    "LLMResponse",
    "Ledger",
    "MockClient",
    "PriceBook",
    "Request",
    "Router",
    "ShadowResult",
    "ShadowSampler",
    "Tier",
    "TierConfig",
    "TierUsage",
    "jaccard_similarity",
]
