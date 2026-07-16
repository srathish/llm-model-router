"""The unit of traffic the router reasons about."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Request:
    """A single inbound request.

    ``tools`` marks that the caller wants tool use; ``category`` is an optional
    label carried through to the shadow-quality breakdown.
    """

    prompt: str
    system: str | None = None
    tools: bool = False
    category: str = "uncategorized"
    id: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Request":
        return cls(
            prompt=str(data.get("prompt", "")),
            system=data.get("system"),
            tools=bool(data.get("tools", False)),
            category=str(data.get("category", "uncategorized")),
            id=str(data.get("id", "")),
        )

    @property
    def text(self) -> str:
        """System prompt and user prompt joined, for token estimation."""
        return f"{self.system}\n{self.prompt}" if self.system else self.prompt
