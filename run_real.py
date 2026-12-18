"""Run broken + fixed against real Sentry and a real model.

Needs at runtime (never in the repo):
  SENTRY_DSN          from the Sentry project (or ~/.config/trace-doctor/sentry_dsn, mode 600)
  OPENROUTER_API_KEY  free-tier key is enough (default model openrouter/free, $0 USD)

Hard cost cap $5 USD cumulative, booked in traces/cost_ledger.json.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from trace_doctor import JsonlSink, ResearchAgent, SentrySink, Tracer  # noqa: E402
from trace_doctor.real_model import LARGE, SMALL, RealLLM  # noqa: E402

QUESTION = "How do agent traces expose wasted tokens?"


def load_dsn() -> None:
    if os.environ.get("SENTRY_DSN"):
        return
    path = Path.home() / ".config" / "trace-doctor" / "sentry_dsn"
    if path.exists():
        os.environ["SENTRY_DSN"] = path.read_text().strip()


def main() -> int:
    load_dsn()
    if not os.environ.get("SENTRY_DSN"):
        print("SENTRY_DSN missing: create the Sentry project first.")
        return 2
    if not os.environ.get("OPENROUTER_API_KEY"):
        print("OPENROUTER_API_KEY missing: create a free OpenRouter key first.")
        return 2
    llm = RealLLM()
    out = {}
    for mode in ("broken", "fixed"):
        sink = SentrySink()
        jsonl = JsonlSink(Path(__file__).parent / "traces" / f"real-{mode}.jsonl")
        tracer = Tracer(sinks=[sink, jsonl])
        result = ResearchAgent(mode, tracer, llm=llm, small=SMALL, large=LARGE).run(QUESTION)
        jsonl.close()
        sink.flush()
        out[mode] = {**result.summary, "cost_usd": result.est_cost_usd,
                     "sentry_transactions_sent": sink.sent_transactions}
        print(mode, json.dumps(out[mode]))
    print("cumulative spent USD:", llm.spent_usd, "cap USD:", llm.cap_usd)
    (Path(__file__).parent / "traces" / "real-comparison.json").write_text(
        json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
