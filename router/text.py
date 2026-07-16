"""Small text helpers shared across the router package."""

from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9']+")


def tokenize(text: str | None) -> list[str]:
    """Lower-case word tokens, used for cue matching and similarity."""
    if not text:
        return []
    return _WORD.findall(text.lower())


def estimate_tokens(text: str | None) -> int:
    """Cheap offline token estimate (~4 characters per token).

    Good enough for tier token-budget guards; real accounting uses the token
    counts returned by the API in ``LLMResponse``.
    """
    if not text:
        return 0
    return max(1, len(text) // 4)
