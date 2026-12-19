"""Real LLM via OpenRouter (OpenAI-compatible), stdlib only.

Key comes from OPENROUTER_API_KEY at runtime; never stored in the repo.
Default model is the free router ($0/token, rate-limited), so a run costs
$0 USD. Every call is booked into a JSON cost ledger and refused once the
cumulative spend would exceed the hard cap (default $5 USD).
"""

from __future__ import annotations

import json
import os
import time
import subprocess
from pathlib import Path

from .mock_model import ModelResult, MockModel

API_URL = "https://openrouter.ai/api/v1/chat/completions"
HARD_CAP_USD = 5.0
# Routing tiers: both default to the free router; override per tier via env.
SMALL = MockModel(os.environ.get("TRACE_DOCTOR_MODEL_SMALL", "openrouter/free"),
                  "small", 0.0, 0.0, 0.0)
LARGE = MockModel(os.environ.get("TRACE_DOCTOR_MODEL_LARGE", "openrouter/free"),
                  "large", 0.0, 0.0, 0.0)


class CostCapExceeded(RuntimeError):
    pass


class RealLLM:
    provider = "openrouter"

    def __init__(self, ledger_path: Path | None = None,
                 cap_usd: float = HARD_CAP_USD) -> None:
        self.api_key = os.environ.get("OPENROUTER_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY not set")
        self.cap_usd = min(cap_usd, HARD_CAP_USD)
        self.ledger_path = ledger_path or (
            Path(__file__).resolve().parent.parent / "traces" / "cost_ledger.json")
        self.spent_usd = self._load_spent()

    def _load_spent(self) -> float:
        try:
            return float(json.loads(self.ledger_path.read_text())["spent_usd"])
        except Exception:
            return 0.0

    def _book(self, cost: float, model: str, step: str) -> None:
        self.spent_usd = round(self.spent_usd + cost, 6)
        if self.spent_usd > self.cap_usd:
            raise CostCapExceeded(
                f"spend ${self.spent_usd} USD exceeds cap ${self.cap_usd} USD")
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.ledger_path.write_text(json.dumps({
            "spent_usd": self.spent_usd, "cap_usd": self.cap_usd,
            "last": {"model": model, "step": step, "cost_usd": cost},
        }, indent=2))

    def complete(self, model: MockModel, step: str, prompt: str) -> ModelResult:
        if self.spent_usd >= self.cap_usd:
            raise CostCapExceeded("cost cap reached before call")
        body = json.dumps({
            "model": model.name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 300,
            "usage": {"include": True},
        }).encode()
        started = time.monotonic()
        out = subprocess.run(
            ["curl", "-sS", "--max-time", "120", API_URL,
             "-H", f"Authorization: Bearer {self.api_key}",
             "-H", "Content-Type: application/json",
             "--data-binary", "@-"],
            input=body, capture_output=True, timeout=130)
        if out.returncode != 0:
            raise RuntimeError(out.stderr.decode()[:200])
        payload = json.loads(out.stdout)
        latency = (time.monotonic() - started) * 1000
        usage = payload.get("usage") or {}
        cost = float(usage.get("cost") or 0.0)
        self._book(cost, model.name, step)
        text = payload["choices"][0]["message"]["content"] or ""
        return ModelResult(
            text=text,
            tokens_in=int(usage.get("prompt_tokens") or 0),
            tokens_out=int(usage.get("completion_tokens") or 0),
            latency_ms=round(latency, 1),
            est_cost_usd=cost,
            response_model=str(payload.get("model") or ""),
        )
