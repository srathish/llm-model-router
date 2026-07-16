"""Difficulty classification.

Two interchangeable classifiers behind one ``score(request) -> Difficulty``
interface:

- :class:`HeuristicClassifier` — a transparent, zero-cost signal blend. This is
  the default: it needs no network call, is deterministic, and its per-signal
  breakdown is auditable.
- :class:`LLMClassifier` — an optional model-backed scorer for cases where the
  heuristic is too blunt. It is mockable through the same client interface.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .request import Request
from .text import tokenize

_CODE_FENCE = re.compile(r"```")
_CODE_HINTS = re.compile(r"(def |class |import |function |=>|;|\{|\}|</|/>|</>)")
_NUMBER = re.compile(r"[01](?:\.\d+)?|0?\.\d+")

_REASONING_CUES = (
    "step by step", "step-by-step", "explain why", "reason", "prove", "derive",
    "compare", "trade-off", "tradeoff", "analyze", "analyse", "justify",
    "walk through", "think through", "why does", "how would", "pros and cons",
)
_FORMAT_CUES = (
    "json", "schema", "valid json", "yaml", "csv", "table", "markdown table",
    "return only", "output format", "strict format", "xml", "bullet list",
)
_DOMAIN_CUES = (
    "kubernetes", "regex", "concurrency", "cryptograph", "theorem",
    "differential", "compiler", "quantum", "distributed", "algorithm", "proof",
    "optimization", "recursion", "generics", "tensor", "async", "race condition",
)
_GREETING_WORDS = {"hi", "hello", "hey", "yo", "thanks", "sup", "howdy"}
_GREETING_PHRASES = (
    "thank you", "good morning", "good afternoon", "good evening",
    "how are you", "what's up",
)
_SCHEMA_CUES = (
    "json schema", "schema compliance", "valid json", "must be valid json",
    "conform to the schema", "strict json", "respond in json", "return json",
    "output json", "json object", "matches the schema",
)

LENGTH_SATURATION = 350  # word count at which the length signal maxes out
WEIGHTS = {
    "length": 0.25,
    "code": 0.20,
    "reasoning": 0.25,
    "format": 0.15,
    "domain": 0.15,
}


@dataclass(frozen=True)
class Difficulty:
    """A difficulty score in [0, 1] with its per-signal breakdown."""

    score: float
    signals: dict[str, float]

    def top_signal(self) -> str:
        if not self.signals:
            return "none"
        return max(self.signals, key=lambda k: self.signals[k])


def _count_hits(text: str, cues: tuple[str, ...]) -> int:
    return sum(1 for cue in cues if cue in text)


def _length_score(request: Request) -> float:
    return min(1.0, len(tokenize(request.prompt)) / LENGTH_SATURATION)


def _code_score(request: Request) -> float:
    if _CODE_FENCE.search(request.prompt):
        return 1.0
    return min(1.0, len(_CODE_HINTS.findall(request.prompt)) / 4.0)


def _reasoning_score(request: Request) -> float:
    return min(1.0, _count_hits(request.prompt.lower(), _REASONING_CUES) / 2.0)


def _format_score(request: Request) -> float:
    text = f"{request.prompt} {request.system or ''}".lower()
    return min(1.0, _count_hits(text, _FORMAT_CUES) / 2.0)


def _domain_score(request: Request) -> float:
    return min(1.0, _count_hits(request.prompt.lower(), _DOMAIN_CUES) / 2.0)


_SIGNAL_FUNCS = {
    "length": _length_score,
    "code": _code_score,
    "reasoning": _reasoning_score,
    "format": _format_score,
    "domain": _domain_score,
}


class HeuristicClassifier:
    """Weighted blend of five cheap, explainable signals."""

    name = "heuristic"

    def score(self, request: Request) -> Difficulty:
        signals = {name: func(request) for name, func in _SIGNAL_FUNCS.items()}
        total = sum(WEIGHTS[name] * value for name, value in signals.items())
        return Difficulty(
            score=round(total, 4),
            signals={name: round(value, 4) for name, value in signals.items()},
        )


_LLM_PROMPT = (
    "You are a request-difficulty classifier for an LLM router. Rate how much "
    "model capability the request needs, from 0.0 (trivial: greetings, tiny "
    "lookups) to 1.0 (expert reasoning, hard code, multi-step proofs). Reply "
    "with only the number.\n\nREQUEST:\n{prompt}"
)


def _parse_score(text: str, default: float = 0.5) -> float:
    match = _NUMBER.search(text.strip())
    if not match:
        return default
    try:
        return float(match.group(0))
    except ValueError:  # pragma: no cover - regex already guarantees a float
        return default


class LLMClassifier:
    """Optional model-backed classifier behind the same interface."""

    name = "llm"

    def __init__(self, client, model: str) -> None:
        self._client = client
        self._model = model

    def score(self, request: Request) -> Difficulty:
        response = self._client.complete(
            _LLM_PROMPT.format(prompt=request.prompt),
            model=self._model,
            system=None,
            max_tokens=16,
        )
        value = min(1.0, max(0.0, _parse_score(response.text)))
        return Difficulty(score=round(value, 4), signals={"llm": round(value, 4)})


def looks_like_greeting(request: Request) -> bool:
    text = request.prompt.strip().lower().rstrip("!.?")
    words = tokenize(text)
    if not words or len(words) > 6:
        return False
    if words[0] in _GREETING_WORDS:
        return True
    return any(text.startswith(phrase) for phrase in _GREETING_PHRASES)


def demands_json_schema(request: Request) -> bool:
    text = f"{request.system or ''} {request.prompt}".lower()
    return any(cue in text for cue in _SCHEMA_CUES)
