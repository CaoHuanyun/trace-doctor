"""CLI: python -m trace_doctor --demo broken|fixed [--live].

Without --live: offline mock run, no keys, no cost, writes
traces/<mode>.jsonl. With --live: real model calls via OpenRouter
(OPENROUTER_API_KEY required, $5 USD cumulative hard cap via the cost
ledger) and, if SENTRY_DSN is set, real Sentry spans; writes
traces/live-<mode>.jsonl so submitted evidence files are never
overwritten.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import JsonlSink, ResearchAgent, SentrySink, Tracer

QUESTION = "How do agent traces expose wasted tokens and broken tool calls?"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="trace_doctor")
    p.add_argument("--demo", choices=["broken", "fixed"], required=True)
    p.add_argument("--live", action="store_true",
                   help="real model calls (needs OPENROUTER_API_KEY; "
                        "SENTRY_DSN optional, $5 USD cost cap)")
    a = p.parse_args(argv)

    kwargs: dict = {}
    if a.live:
        if not os.environ.get("OPENROUTER_API_KEY"):
            print("OPENROUTER_API_KEY missing: --live needs a (free) "
                  "OpenRouter key; omit --live for the offline demo.",
                  file=sys.stderr)
            return 2
        from .real_model import LARGE, SMALL, RealLLM
        kwargs = {"llm": RealLLM(), "small": SMALL, "large": LARGE}

    out = f"traces/live-{a.demo}.jsonl" if a.live else f"traces/{a.demo}.jsonl"
    sink = JsonlSink(out)
    sentry = SentrySink()
    tracer = Tracer(sinks=[sink, sentry])
    try:
        result = ResearchAgent(a.demo, tracer, **kwargs).run(QUESTION)
    finally:
        sink.close()
    print(json.dumps(result.summary, indent=2))
    print(result.answer)
    print(sentry.describe())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
