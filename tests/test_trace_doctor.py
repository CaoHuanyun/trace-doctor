"""Stdlib unittest suite: python3 -m unittest discover -s tests -v"""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trace_doctor import JsonlSink, ResearchAgent, SentrySink, Tracer, sentry_span  # noqa: E402

QUESTION = "How do agent traces expose wasted tokens?"


def run(mode):
    tracer = Tracer()
    result = ResearchAgent(mode, tracer).run(QUESTION)
    return tracer, result


class TestTraceDoctor(unittest.TestCase):
    def test_broken_mode_has_broken_tool_calls(self):
        tracer, result = run("broken")
        self.assertEqual(result.summary["failed_tool_calls"], 5)
        errors = [e for e in tracer.events if e.status == "error"]
        self.assertTrue(all(e.attributes.get("broken_tool_call") for e in errors))
        self.assertTrue(all(e.name == "fetch_source" for e in errors))

    def test_fixed_mode_has_no_failed_tool_calls(self):
        _, result = run("fixed")
        self.assertEqual(result.summary["failed_tool_calls"], 0)

    def test_fixed_mode_uses_fewer_tokens_and_less_latency(self):
        _, broken = run("broken")
        _, fixed = run("fixed")
        self.assertLess(fixed.summary["tokens_total"], broken.summary["tokens_total"])
        self.assertLess(
            fixed.summary["latency_ms_total"], broken.summary["latency_ms_total"]
        )
        self.assertLess(fixed.est_cost_usd, broken.est_cost_usd)

    def test_trace_schema_has_model_and_tool_events_with_tokens(self):
        tracer, _ = run("fixed")
        types = {e.event_type for e in tracer.events}
        self.assertEqual(types, {"model_call", "tool_call", "agent_step"})
        model_events = [e for e in tracer.events if e.event_type == "model_call"]
        self.assertTrue(all(e.tokens_in > 0 and e.tokens_out > 0 for e in model_events))
        self.assertTrue(all(e.latency_ms > 0 for e in tracer.events))
        # Every event serialises to JSON (JSONL sink contract).
        for e in tracer.events:
            json.dumps(e.to_dict())

    def test_fixed_mode_routes_simple_steps_to_small_model(self):
        tracer, _ = run("fixed")
        tiers = {
            e.attributes["step"]: e.attributes["model_tier"]
            for e in tracer.events
            if e.event_type == "model_call"
        }
        self.assertEqual(tiers["classify"], "small")
        self.assertEqual(tiers["summarise"], "large")

    def test_root_span_parents_every_child(self):
        tracer, _ = run("fixed")
        roots = [e for e in tracer.events if e.event_type == "agent_step"]
        self.assertEqual(len(roots), 1)
        children = [e for e in tracer.events if e.event_type != "agent_step"]
        self.assertTrue(all(e.parent_span_id == roots[0].span_id for e in children))
        # Summary must not double-count the root's totals.
        self.assertEqual(tracer.summary()["tokens_total"],
                         sum(e.tokens_in + e.tokens_out for e in children))

    def test_jsonl_round_trip_keeps_parent_links(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            sink = JsonlSink(path)
            tracer = Tracer(sinks=[sink])
            ResearchAgent("fixed", tracer).run(QUESTION)
            sink.close()
            rows = [json.loads(line) for line in path.read_text().splitlines()]
        root = next(r for r in rows if r["event_type"] == "agent_step")
        self.assertTrue(all(r["parent_span_id"] == root["span_id"]
                            for r in rows if r["event_type"] != "agent_step"))

    def test_sentry_span_mapping_matches_official_shape(self):
        tracer, _ = run("broken")
        spans = [sentry_span(e) for e in tracer.events]
        ops = {sp["op"] for sp in spans}
        self.assertEqual(ops, {"gen_ai.invoke_agent", "gen_ai.chat",
                               "gen_ai.execute_tool"})
        chat = next(sp for sp in spans if sp["op"] == "gen_ai.chat")
        self.assertEqual(chat["attributes"]["gen_ai.operation.name"], "chat")
        self.assertIn("gen_ai.request.model", chat["attributes"])
        self.assertIn("gen_ai.usage.input_tokens", chat["attributes"])
        failed = [sp for sp in spans if sp["status"] == "error"]
        self.assertEqual(len(failed), 5)
        self.assertTrue(all(sp["attributes"]["error.type"] == "ToolError"
                            for sp in failed))
        self.assertTrue(all(sp["name"].startswith("execute_tool ")
                            for sp in failed))

    def test_broken_answer_admits_missing_detail(self):
        _, broken = run("broken")
        _, fixed = run("fixed")
        self.assertIn("detail missing", broken.answer)
        self.assertNotIn("detail missing", fixed.answer)

    def test_dedup_attributes_tell_the_token_story(self):
        tracer, _ = run("fixed")
        summarise = [e for e in tracer.events
                     if e.attributes.get("step") == "summarise"][0]
        self.assertTrue(summarise.attributes["deduplicated"])
        self.assertEqual(summarise.attributes["duplicate_chunks_avoided"], 6)
        tracer, _ = run("broken")
        summarise = [e for e in tracer.events
                     if e.attributes.get("step") == "summarise"][0]
        self.assertEqual(summarise.attributes["context_chunks"], 9)

    def test_invalid_mode_rejected_and_runs_deterministic(self):
        with self.assertRaises(ValueError):
            ResearchAgent("sideways", Tracer())
        with self.assertRaises(ValueError):
            ResearchAgent("fixed", Tracer()).run("   ")
        _, a = run("broken")
        _, b = run("broken")
        for key in ("tool_calls", "failed_tool_calls", "tokens_total",
                    "latency_ms_total"):
            self.assertEqual(a.summary[key], b.summary[key])

    def test_dedup_and_root_offset_reach_jsonl_sink(self):
        # Regression (2026-12-18 audit): dedup attrs and root t_offset
        # were mutated after record(), so sinks never saw them.
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            sink = JsonlSink(path)
            ResearchAgent("fixed", Tracer(sinks=[sink])).run(QUESTION)
            sink.close()
            rows = [json.loads(l) for l in path.read_text().splitlines()]
        summarise = next(r for r in rows if r["name"] == "llm.summarise")
        self.assertTrue(summarise["attributes"]["deduplicated"])
        self.assertEqual(summarise["attributes"]["duplicate_chunks_avoided"], 6)
        root = next(r for r in rows if r["event_type"] == "agent_step")
        self.assertEqual(root["t_offset_ms"], 0.0)

    def test_sentry_span_forwards_evidence_attributes(self):
        tracer, _ = run("broken")
        failed = [sentry_span(e) for e in tracer.events if e.status == "error"]
        self.assertTrue(all(
            sp["attributes"]["trace_doctor.url"].startswith("htp://")
            for sp in failed))
        self.assertEqual(
            [sp["attributes"]["trace_doctor.attempt"] for sp in failed],
            [1, 2, 3, 4, 5])
        chat = [sentry_span(e) for e in tracer.events
                if e.event_type == "model_call"]
        self.assertTrue(all("trace_doctor.model_tier" in sp["attributes"]
                            for sp in chat))
        # response.model must not be fabricated from the request model.
        self.assertTrue(all("gen_ai.response.model" not in sp["attributes"]
                            for sp in chat))

    def test_span_cost_and_response_model_only_when_reported(self):
        tracer, _ = run("fixed")
        chat = [sentry_span(e) for e in tracer.events
                if e.event_type == "model_call"]
        # Cost is forwarded from the recorded estimate (mock prices here).
        self.assertTrue(all("gen_ai.usage.cost" in sp["attributes"]
                            for sp in chat))
        # Mock provider reports no response model: attribute stays absent.
        self.assertTrue(all("gen_ai.response.model" not in sp["attributes"]
                            for sp in chat))

    def test_cli_live_without_key_refuses(self):
        import os
        from unittest.mock import patch
        from trace_doctor.__main__ import main
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(main(["--demo", "broken", "--live"]), 2)

    def test_sentry_sink_is_inert_without_env(self):
        sink = SentrySink()
        # No DSN is configured in this repo; forwarding must stay stubbed.
        self.assertIn("SentrySink", sink.describe())


if __name__ == "__main__":
    unittest.main()


class _FakeSpan:
    """Mimics sentry-sdk 3.x Span: attributes dict, status, end()."""
    def __init__(self, log, name, attributes=None, parent_span=None,
                 start_timestamp=None):
        self.log, self.name = log, name
        self.data = dict(attributes or {})
        self.op = self.data.get("sentry.op")
        self.status = "ok"
    def __enter__(self): return self
    def __exit__(self, *a):
        self.log.append((self.op, self.name, self.status, dict(self.data)))
    def set_attribute(self, k, v): self.data[k] = v
    def end(self, end_timestamp=None): pass


class _FakeSDK:
    def __init__(self): self.log, self.inited = [], False
    def init(self, **kw): self.inited = True; assert kw["traces_sample_rate"] == 1.0
    def start_span(self, name, attributes=None, parent_span=None,
                   start_timestamp=None):
        return _FakeSpan(self.log, name, attributes, parent_span, start_timestamp)
    def flush(self, timeout=None): pass


class TestRealSentrySink(unittest.TestCase):
    def test_sends_one_transaction_with_children(self):
        import os
        os.environ["SENTRY_DSN"] = "https://example.invalid/1"
        try:
            sdk = _FakeSDK()
            sink = SentrySink(sdk=sdk)
            self.assertTrue(sink.enabled)
            ResearchAgent("broken", Tracer(sinks=[sink])).run(QUESTION)
            self.assertEqual(sink.sent_transactions, 1)
            ops = [row[0] for row in sdk.log]
            self.assertEqual(ops.count("gen_ai.chat"), 3)
            self.assertEqual(ops.count("gen_ai.execute_tool"), 7)
            self.assertIn("gen_ai.invoke_agent", ops)
            failed = [r for r in sdk.log if r[2] == "error"]
            self.assertEqual(len(failed), 5)
            chat = next(r for r in sdk.log if r[0] == "gen_ai.chat")
            self.assertIn("gen_ai.usage.input_tokens", chat[3])
        finally:
            del os.environ["SENTRY_DSN"]
