# Trace Doctor

A small research agent, built twice — once with three classic agent faults
left in, once with exactly those faults fixed — and traced end to end with
Sentry Agent Tracing so each fault is visible, provable, and measurable.

The three faults:

| Fault | Broken version | Fixed version |
|---|---|---|
| Broken tool call | `fetch_source` retries a malformed `htp://` URL unchanged, 5 times, all failing | URL scheme validated and repaired before the call; retry cap 2 with backoff; succeeds once |
| Wasted tokens | Retrieved context chunks pasted into the summarise prompt three times | Context deduplicated before prompt assembly |
| Model-tier labels | Plan/classify labelled "large" tier in code | Labels corrected to "small"; in the submitted real run both tiers pointed at the same `openrouter/free` route, so no routing saving was demonstrated (see Limitations) |

## Real run (live model, live Sentry)

Both versions ran against a live model through OpenRouter
(`openrouter/free`, $0 USD) and sent one Sentry transaction each
(`traces/real-comparison.json`):

| Metric | Broken | Fixed | Change |
|---|---:|---:|---:|
| Events | 11 | 7 | −4 |
| Tool calls | 7 | 3 | −4 |
| Failed tool calls | 5 | 0 | −5 |
| Tokens in | 248 | 149 | −39.9% |
| Tokens out | 900 | 807 | −10.3% |
| Tokens total | 1,148 | 956 | **−16.7%** |
| Latency (sum of spans) | 16,054.5 ms | 31,264.0 ms | +94.7% (free-route latency noise; see note) |
| Cost | $0 USD | $0 USD | — |

Latency note: the fixed run's summed span latency was higher in this pair.
Both runs used a free model route where per-call latency swings widely, and
with three model calls per run a single slow response dominates the sum.
The structural wins — four fewer tool calls, zero failures, 16.7% fewer
tokens — are what the traces prove regardless of that noise.

## Run it

Offline demo (standard library only, no keys, no cost; numbers are
mock/simulated and labelled as such):

```bash
python3 run_demo.py
python3 -m trace_doctor --demo broken   # or --demo fixed; add --live
                                        # with OPENROUTER_API_KEY for real calls
python3 -m unittest discover -s tests -v   # 17 tests
```

Real run against Sentry + a live model (free tiers are enough):

```bash
pip install -r requirements.txt
SENTRY_DSN=<your-sentry-dsn> OPENROUTER_API_KEY=<your-key> python3 run_real.py
```

`run_real.py` refuses to run without both credentials, books every model
call's cost into `traces/cost_ledger.json`, and hard-refuses cumulative
spend above $5 USD. The default model is the free OpenRouter route
($0 USD); override per tier with `TRACE_DOCTOR_MODEL_SMALL` /
`TRACE_DOCTOR_MODEL_LARGE`.

## How the tracing works

Manual instrumentation with `sentry-sdk` 3.1.0, following Sentry's AI agent
span conventions. One root span per run, children for every model and tool
call:

| Span | `sentry.op` | Key attributes |
|---|---|---|
| Agent run | `gen_ai.invoke_agent` | `gen_ai.agent.name`, `gen_ai.operation.name` |
| Model call | `gen_ai.chat` | `gen_ai.provider.name`, `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.usage.total_tokens`, `gen_ai.usage.cost`; `gen_ai.response.model` only when the provider reports one (not in the submitted run) |
| Tool call | `gen_ai.execute_tool` | `gen_ai.tool.name`, `error.type` on failure |

Without `SENTRY_DSN` (or without `sentry_sdk` installed) the Sentry sink
stays disabled and events are written to local JSONL only — nothing phones
home by default.

## Limitations of the submitted run (audit, 2026-12-18)

- **Routing was a label, not a price difference, in the real run.** Both
  tiers default to the same `openrouter/free` route, so
  `gen_ai.request.model` is identical on every span. (The
  `trace_doctor.model_tier` evidence attribute was added after that
  run was sent, so the submitted spans do not carry it either.)
  Routing savings are
  therefore not measured by this pair — set `TRACE_DOCTOR_MODEL_SMALL` /
  `TRACE_DOCTOR_MODEL_LARGE` to genuinely different models to measure it.
- **Tools are local stand-ins.** `search_sources` / `fetch_source` /
  `compute_ratio` do no network I/O (`example.invalid` is never fetched)
  and report simulated fixed latencies (40/120/260/15 ms). Model calls
  and Sentry spans are real; tool behaviour is scripted to reproduce the
  fault deterministically.
- **One pair of runs, output capped.** `max_tokens=300` capped five of
  six model outputs, so the output-token difference is mostly model
  verbosity; of the 99 input tokens saved, 89 are the summarise dedup
  (194 → 105) and 10 are plan-prompt tokenisation variance on the free
  router (27 → 17, same prompt). Treat −16.7% as a single-sample
  observation, not a benchmark.
- `run_real.py` also needs the `curl` binary on PATH (stdlib-only HTTP
  via subprocess).

## Layout

- `trace_doctor/agent.py` — `ResearchAgent(mode="broken"|"fixed")`, six-step pipeline
- `trace_doctor/tracing.py` — trace events, JSONL sink, Sentry sink, span mapping
- `trace_doctor/tools.py` — local tools (search / fetch / compute)
- `trace_doctor/mock_model.py` — offline mock model tiers for the demo
- `trace_doctor/real_model.py` — live model client with the $5 USD cost cap
- `run_demo.py` — offline broken-vs-fixed comparison
- `run_real.py` — live broken-vs-fixed run into Sentry
- `tests/test_trace_doctor.py` — 17 stdlib unittests
- `traces/` — JSONL events and comparison summaries (mock and real)

## License

MIT — see `LICENSE`.
