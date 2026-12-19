"""Mock LLM. No network, no API key, no cost.

Simulates two model tiers so the fixed agent can demonstrate model routing:
simple steps go to the small model, synthesis stays on the large model.
Prices are illustrative mock numbers in USD per 1M tokens, used only to show
the shape of a cost comparison. They must not be quoted as real pricing in
any submission.
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class MockModel:
    name: str
    tier: str  # "small" | "large"
    base_latency_ms: float
    price_in_usd_per_1m: float  # mock, illustrative only
    price_out_usd_per_1m: float  # mock, illustrative only


SMALL = MockModel("mock-small-1", "small", 180.0, 0.15, 0.60)
LARGE = MockModel("mock-large-1", "large", 950.0, 2.50, 10.00)


def count_tokens(text: str) -> int:
    """Rough offline token estimate (~4 chars/token)."""
    return max(1, len(text) // 4)


@dataclass
class ModelResult:
    text: str
    tokens_in: int
    tokens_out: int
    latency_ms: float
    est_cost_usd: float
    response_model: str = ""  # provider-reported model, if it returns one


class MockLLM:
    def __init__(self, seed: int = 42) -> None:
        self._rng = random.Random(seed)

    def complete(self, model: MockModel, step: str, prompt: str) -> ModelResult:
        tokens_in = count_tokens(prompt)
        # Deterministic-ish canned outputs per step.
        outputs = {
            "plan": "Plan: 1) search sources 2) fetch details 3) compute 4) summarise.",
            "classify": "category=research; difficulty=low",
            "summarise": (
                "Summary: three sources agree on the trend; the fetched detail "
                "confirms the figure; the computed ratio is 0.42."
            ),
        }
        text = outputs.get(step, f"[{step}] done.")
        tokens_out = count_tokens(text)
        jitter = self._rng.uniform(0.9, 1.1)
        latency = model.base_latency_ms * jitter + tokens_in * 0.05
        cost = (
            tokens_in * model.price_in_usd_per_1m
            + tokens_out * model.price_out_usd_per_1m
        ) / 1_000_000
        return ModelResult(text, tokens_in, tokens_out, round(latency, 1), cost)
