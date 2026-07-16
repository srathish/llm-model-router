"""LLM client: a thin wrapper over the ``anthropic`` SDK plus an offline mock.

Every demo and test runs through :class:`MockClient`, so the project needs no
API key to exercise. :class:`AnthropicClient` is the real path; it imports the
SDK lazily so importing this module never requires ``anthropic`` to be present.
"""

from __future__ import annotations

import hashlib
import os
import random
from dataclasses import dataclass

from .text import estimate_tokens

ANTHROPIC_MODEL_ENV = "ANTHROPIC_MODEL"
ANTHROPIC_KEY_ENV = "ANTHROPIC_API_KEY"


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response shape shared by both clients."""

    text: str
    model: str
    input_tokens: int
    output_tokens: int


class AnthropicClient:
    """Thin wrapper around ``anthropic.Anthropic``.

    - ``ANTHROPIC_MODEL`` (or an explicit ``model_override``) overrides the
      per-request model chosen by the router.
    - A missing ``ANTHROPIC_API_KEY`` raises a friendly error pointing at
      ``--mock`` rather than a deep SDK stack trace.
    """

    name = "anthropic"

    def __init__(self, model_override: str | None = None, max_tokens: int = 1024) -> None:
        self._model_override = model_override or os.environ.get(ANTHROPIC_MODEL_ENV)
        self._max_tokens = max_tokens
        self._client = None  # lazily constructed

    def _ensure_client(self):
        if self._client is not None:
            return self._client
        if not os.environ.get(ANTHROPIC_KEY_ENV):
            raise RuntimeError(
                f"{ANTHROPIC_KEY_ENV} is not set. Export your key, or re-run with "
                "--mock to use the offline MockClient (no key required)."
            )
        try:
            import anthropic  # imported lazily so the package works without it
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "The 'anthropic' package is required for live calls. "
                "Install it with: pip install -r requirements.txt"
            ) from exc
        self._client = anthropic.Anthropic()
        return self._client

    def complete(
        self,
        prompt: str,
        *,
        model: str,
        system: str | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        client = self._ensure_client()
        chosen = self._model_override or model
        kwargs: dict = {
            "model": chosen,
            "max_tokens": max_tokens or self._max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            kwargs["system"] = system
        message = client.messages.create(**kwargs)
        text = "".join(block.text for block in message.content if block.type == "text")
        return LLMResponse(
            text=text,
            model=message.model,
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
        )


_VOCAB = (
    "context depends constraints tradeoff latency cost quality routing model "
    "tier heuristic classifier premium baseline savings tokens accuracy verify "
    "sample shadow compare evaluate decision confidence threshold budget"
).split()


def _hash(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest()[:12], 16)


def _mock_answer(model: str, prompt: str) -> str:
    """Deterministic pseudo-answer.

    Cheaper and premium models return the same base answer for most prompts and
    diverge on a deterministic subset, which gives the shadow sampler a
    realistic, reproducible disagreement rate to measure.
    """
    base = random.Random(_hash(prompt))
    words = [base.choice(_VOCAB) for _ in range(8 + base.randint(0, 6))]
    combined = _hash(f"{model}|{prompt}")
    if combined % 100 < 30:  # this model elaborates further on this prompt
        tail = random.Random(combined)
        words.extend(tail.choice(_VOCAB) for _ in range(tail.randint(4, 10)))
    return " ".join(words)


def _mock_difficulty(prompt: str) -> str:
    """A stable 0..1 estimate for classifier-style prompts (see MockClient)."""
    body = prompt.split("REQUEST:", 1)[-1]
    return f"{(_hash(body) % 1000) / 1000.0:.2f}"


class MockClient:
    """Offline, deterministic client. Zero API keys, fully seeded output."""

    name = "mock"

    def complete(
        self,
        prompt: str,
        *,
        model: str,
        system: str | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        if "reply with only the number" in prompt.lower():
            text = _mock_difficulty(prompt)
        else:
            text = _mock_answer(model, prompt)
        input_tokens = estimate_tokens(system) + estimate_tokens(prompt)
        output_tokens = 150 + _hash(f"{model}|out|{prompt}") % 350
        return LLMResponse(
            text=text,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
