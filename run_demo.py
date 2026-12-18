#!/usr/bin/env python3
"""Run Trace Doctor in broken and fixed mode and compare the traces.

Offline, standard library only, no keys, no cost. Writes:
  traces/broken.jsonl   structured trace events for the "before" run
  traces/fixed.jsonl    structured trace events for the "after" run
  traces/comparison.json  side-by-side summary metrics
and prints a comparison table. All numbers are mock/simulated.
"""

from __future__ import annotations

import json
from pathlib import Path

from trace_doctor import JsonlSink, ResearchAgent, SentrySink, Tracer

QUESTION = "How do agent traces expose wasted tokens and broken tool calls?"
HERE = Path(__file__).resolve().parent


def run_mode(mode: str) -> dict:
    sink = JsonlSink(HERE / "traces" / f"{mode}.jsonl")
    sentry = SentrySink()  # sends only if SENTRY_DSN + sentry_sdk present
    tracer = Tracer(sinks=[sink, sentry])
    try:
        result = ResearchAgent(mode, tracer).run(QUESTION)
    finally:
        sink.close()
    summary = dict(result.summary)
    summary["est_cost_usd_mock"] = result.est_cost_usd
    summary["answer"] = result.answer
    summary["sentry_sink"] = sentry.describe()
    return summary


def main() -> None:
    broken = run_mode("broken")
    fixed = run_mode("fixed")
    comparison = {"question": QUESTION, "broken": broken, "fixed": fixed}
    out = HERE / "traces" / "comparison.json"
    out.write_text(json.dumps(comparison, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")

    rows = [
        ("model calls", "model_calls"),
        ("tool calls", "tool_calls"),
        ("failed tool calls", "failed_tool_calls"),
        ("tokens in", "tokens_in"),
        ("tokens out", "tokens_out"),
        ("tokens total", "tokens_total"),
        ("latency ms (simulated)", "latency_ms_total"),
        ("est. cost USD (mock prices)", "est_cost_usd_mock"),
    ]
    print(f"Question: {QUESTION}\n")
    print(f"{'metric':<32}{'broken':>14}{'fixed':>14}")
    print("-" * 60)
    for label, key in rows:
        print(f"{label:<32}{broken[key]:>14}{fixed[key]:>14}")
    saved = broken["tokens_total"] - fixed["tokens_total"]
    pct = saved / broken["tokens_total"] * 100 if broken["tokens_total"] else 0
    print(f"\nToken saving: {saved} tokens ({pct:.1f}% fewer, mock run)")
    print(f"Traces: traces/broken.jsonl, traces/fixed.jsonl, {out.name}")
    print(broken["sentry_sink"])


if __name__ == "__main__":
    main()
