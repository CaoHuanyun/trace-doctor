"""Trace Doctor research agent, in two modes over identical mock parts.

broken mode (the "before" trace):
  1. Broken tool call loop - fetch_source is called with a malformed URL
     ("htp://...") and retried unchanged 5 times before giving up.
  2. Wasted tokens - every retrieved chunk is stuffed into the summarise
     prompt 3 times.
  3. No model routing - even the trivial classify step uses the large model.

fixed mode (the "after" trace):
  1. Tool arguments are validated (and the scheme repaired) before calling;
     retries are capped at 2 with simulated backoff.
  2. Context chunks are deduplicated before prompting.
  3. Simple steps route to the small model; synthesis stays large.

Both modes emit the same structured trace schema, so their summaries are
directly comparable - that comparison is the story for the DEV post.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from . import tools
from .mock_model import LARGE as MOCK_LARGE
from .mock_model import SMALL as MOCK_SMALL
from .mock_model import MockLLM, MockModel
from .tracing import Tracer

BROKEN_URL = "htp://example.invalid/report"  # malformed scheme, on purpose
FIXED_URL = "https://example.invalid/report"
BROKEN_MAX_ATTEMPTS = 5  # effectively unbounded retrying of the same bad call
FIXED_MAX_ATTEMPTS = 2
FIXED_BACKOFF_MS = 100.0  # simulated; no real sleeping


@dataclass
class AgentResult:
    mode: str
    answer: str
    summary: dict
    est_cost_usd: float


class ResearchAgent:
    def __init__(self, mode: str, tracer: Tracer, llm=None,
                 small: MockModel = MOCK_SMALL, large: MockModel = MOCK_LARGE) -> None:
        if mode not in ("broken", "fixed"):
            raise ValueError(f"unknown mode: {mode!r}")
        self.mode = mode
        self.tracer = tracer
        self.llm = llm or MockLLM()
        self.small, self.large = small, large
        self.provider = getattr(self.llm, "provider", "mock")
        self._cost_usd = 0.0
        self._root_span_id = uuid.uuid4().hex[:12]

    # -- helpers ---------------------------------------------------------
    def _model_call(self, step: str, prompt: str, model: MockModel,
                    extra_attributes: dict | None = None) -> str:
        result = self.llm.complete(model, step, prompt)
        self._cost_usd += result.est_cost_usd
        self.tracer.record(
            "model_call",
            f"llm.{step}",
            "ok",
            result.latency_ms,
            tokens_in=result.tokens_in,
            tokens_out=result.tokens_out,
            parent_span_id=self._root_span_id,
            attributes={
                "model": model.name,
                "model_tier": model.tier,
                "step": step,
                "est_cost_usd": round(result.est_cost_usd, 6),
                "provider": self.provider,
                "mock": self.provider == "mock",
                **({"response_model": result.response_model}
                   if result.response_model else {}),
                **(extra_attributes or {}),
            },
        )
        return result.text

    def _tool_call(self, name: str, fn, *args, attempt: int = 1, **attrs) -> str:
        try:
            result = fn(*args)
        except tools.ToolError as exc:
            self.tracer.record(
                "tool_call",
                name,
                "error",
                40.0,
                attempt=attempt,
                parent_span_id=self._root_span_id,
                attributes={"error": str(exc), "error_type": type(exc).__name__,
                            "broken_tool_call": True, **attrs},
            )
            raise
        self.tracer.record(
            "tool_call",
            name,
            "ok",
            result.latency_ms,
            attempt=attempt,
            parent_span_id=self._root_span_id,
            attributes=attrs,
        )
        return result.output

    def _route(self, step: str) -> MockModel:
        if self.mode == "fixed" and step in ("plan", "classify"):
            return self.small
        return self.large

    # -- main flow -------------------------------------------------------
    def run(self, question: str) -> AgentResult:
        if not question.strip():
            raise ValueError("question must not be empty")
        self._model_call("plan", f"Question: {question}\nMake a research plan.",
                         self._route("plan"))
        self._model_call("classify", f"Classify: {question}", self._route("classify"))

        search_output = self._tool_call("search_sources", tools.search_sources, question)
        chunks = search_output.split("\n")

        detail = self._fetch_detail()
        ratio = self._tool_call("compute_ratio", tools.compute_ratio, 42.0, 100.0)

        if self.mode == "broken":
            context_chunks = chunks * 3  # duplicate stuffing -> wasted tokens
            dedup_note = {"context_chunks": len(context_chunks), "deduplicated": False}
        else:
            context_chunks = list(dict.fromkeys(chunks))  # dedupe, keep order
            dedup_note = {
                "context_chunks": len(context_chunks),
                "deduplicated": True,
                # Chunks the broken mode would have stuffed in triplicate.
                "duplicate_chunks_avoided": len(chunks) * 2,
            }

        prompt = (
            "Summarise the research.\nContext:\n"
            + "\n".join(context_chunks)
            + f"\nDetail: {detail}\nComputed: {ratio}"
        )
        # Dedup evidence must be on the span at record time: sinks write
        # on emit, so updating attributes afterwards never reached
        # JSONL or Sentry (audit 2026-12-18).
        answer = self._model_call("summarise", prompt, self.large,
                                  extra_attributes=dedup_note)
        if detail.startswith("(fetch failed"):
            # The broken run never got the detail; its answer must say so
            # instead of reading identically to the fixed run's.
            answer += " [detail missing: fetch_source never succeeded]"

        child_latency = sum(e.latency_ms for e in self.tracer.events)
        root = self.tracer.record(
            "agent_step", "invoke_agent Trace Doctor", "ok", child_latency,
            tokens_in=sum(e.tokens_in for e in self.tracer.events),
            tokens_out=sum(e.tokens_out for e in self.tracer.events),
            attributes={"mode": self.mode, "mock": self.provider == "mock"},
            span_id=self._root_span_id,  # children already point here
            t_offset_ms=0.0,  # root covers whole run; set at record time
            # (post-record mutation never reached the sinks)
        )

        summary = self.tracer.summary()
        summary["mode"] = self.mode
        return AgentResult(self.mode, answer, summary, round(self._cost_usd, 6))

    def _fetch_detail(self) -> str:
        if self.mode == "broken":
            # Same malformed argument retried unchanged: classic broken loop.
            for attempt in range(1, BROKEN_MAX_ATTEMPTS + 1):
                try:
                    return self._tool_call(
                        "fetch_source", tools.fetch_source, BROKEN_URL,
                        attempt=attempt, url=BROKEN_URL, validated=False,
                    )
                except tools.ToolError:
                    continue
            return "(fetch failed after repeated broken tool calls)"
        # Fixed: validate/repair the argument first, cap retries, back off.
        url = BROKEN_URL.replace("htp://", "https://", 1)
        for attempt in range(1, FIXED_MAX_ATTEMPTS + 1):
            try:
                return self._tool_call(
                    "fetch_source", tools.fetch_source, url,
                    attempt=attempt, url=url, validated=True,
                    backoff_ms=FIXED_BACKOFF_MS * (attempt - 1),
                )
            except tools.ToolError:
                continue
        return "(fetch failed)"
