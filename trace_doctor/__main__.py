"""CLI: python -m trace_doctor --demo broken|fixed [--live]."""
from __future__ import annotations
import argparse, json
from . import JsonlSink, ResearchAgent, SentrySink, Tracer
QUESTION = "How do agent traces expose wasted tokens and broken tool calls?"
def main() -> None:
    p = argparse.ArgumentParser(prog="trace_doctor")
    p.add_argument("--demo", choices=["broken", "fixed"], required=True)
    p.add_argument("--live", action="store_true", help="real model calls (needs OPENROUTER_API_KEY; see run_real.py)")
    a = p.parse_args()
    if a.live:
        raise SystemExit("Live runs: use run_real.py (cost-capped, needs SENTRY_DSN + OPENROUTER_API_KEY).")
    sink = JsonlSink(f"traces/{a.demo}.jsonl"); sentry = SentrySink()
    tracer = Tracer(sinks=[sink, sentry])
    try: result = ResearchAgent(a.demo, tracer).run(QUESTION)
    finally: sink.close()
    print(json.dumps(result.summary, indent=2)); print(result.answer); print(sentry.describe())
if __name__ == "__main__": main()
