"""Cost from token counts and a (fictitious) price table."""

from __future__ import annotations

from bakeoff.config import Price

CONVERSATIONS_PROJECTED = 1000


def call_cost(input_tokens: int, output_tokens: int, price: Price) -> float:
    return (
        input_tokens * price.input_per_million + output_tokens * price.output_per_million
    ) / 1_000_000


def projected_cost(cost_per_case: float, conversations: int = CONVERSATIONS_PROJECTED) -> float:
    """Assumes one conversation is one case (one question, plus a tool round trip if used)."""
    return cost_per_case * conversations
