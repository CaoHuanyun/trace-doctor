"""Structured trace events for Trace Doctor.

Local-first: events are plain dataclasses serialised to JSONL so the demo
runs offline with the standard library only.

Sentry integration
------------------
`SentrySink` sends one transaction per run when BOTH the `SENTRY_DSN`
environment variable is set at runtime and `sentry_sdk` is installed;
otherwise it stays disabled and only the local JSONL is written. It never
contains a DSN or any secret. The span mapping (`sentry_span`) follows the
official Sentry Agent Tracing manual-instrumentation docs (checked
2026-12-18): a `gen_ai.invoke_agent` root span with `gen_ai.chat` /
`gen_ai.execute_tool` children, carrying `gen_ai.operation.name`,
`gen_ai.provider.name`, `gen_ai.request.model`,
`gen_ai.usage.input_tokens` / `gen_ai.usage.output_tokens`,
`gen_ai.tool.name`, `gen_ai.agent.name` and `error.type` on failure.
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class TraceEvent:
    """One structured span-like event (model call, tool call, or note)."""

    trace_id: str
    span_id: str
    parent_span_id: Optional[str]
    event_type: str  # "model_call" | "tool_call" | "agent_step"
    name: str
    status: str  # "ok" | "error"
    latency_ms: float
    tokens_in: int = 0
    tokens_out: int = 0
    attempt: int = 1
    attributes: dict[str, Any] = field(default_factory=dict)
    # Milliseconds since the trace started (simulated clock, deterministic).
    t_offset_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class JsonlSink:
    """Writes trace events to a local JSONL file, one event per line."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("w", encoding="utf-8")

    def emit(self, event: TraceEvent) -> None:
        self._fh.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


class SentrySink:
    """Real Sentry Agent Tracing sink (approved 2026-12-18).

    Buffers one run's events; when the root agent_step arrives it sends one
    transaction: gen_ai.invoke_agent root with gen_ai.chat /
    gen_ai.execute_tool children, timestamps from each event's offset.
    DSN comes from SENTRY_DSN env at runtime, never from the repo.
    """

    def __init__(self, sdk: Any = None) -> None:
        self.dsn_present = bool(os.environ.get("SENTRY_DSN"))
        if sdk is None:
            try:
                import sentry_sdk as sdk  # type: ignore
            except ImportError:
                sdk = None
        self.sdk = sdk
        self.sdk_present = sdk is not None
        self.enabled = self.dsn_present and self.sdk_present
        self._buffer: list[TraceEvent] = []
        self.sent_transactions = 0
        if self.enabled:
            self.sdk.init(
                dsn=os.environ["SENTRY_DSN"],
                traces_sample_rate=1.0,
            )

    def emit(self, event: TraceEvent) -> None:
        if not self.enabled:
            return
        if event.event_type != "agent_step":
            self._buffer.append(event)
            return
        self._send(event, self._buffer)
        self._buffer = []

    def _send(self, root: TraceEvent, children: list[TraceEvent]) -> None:
        # sentry-sdk 3.x: start_span(name, attributes, parent_span,
        # start_timestamp); op goes in attributes["sentry.op"], data via
        # set_attribute, status via span.status, finish via end().
        import datetime

        base = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(
            milliseconds=root.latency_ms)
        root_span = sentry_span(root)
        root_attrs = {"sentry.op": root_span["op"], **root_span["attributes"]}
        if root.attributes.get("mode"):
            root_attrs["trace_doctor.mode"] = str(root.attributes["mode"])
        with self.sdk.start_span(
            name=root_span["name"], attributes=root_attrs,
            parent_span=None, start_timestamp=base,
        ) as txn:
            for child in children:
                shape = sentry_span(child)
                start = base + datetime.timedelta(milliseconds=child.t_offset_ms)
                with self.sdk.start_span(
                    name=shape["name"],
                    attributes={"sentry.op": shape["op"], **shape["attributes"]},
                    parent_span=txn, start_timestamp=start,
                ) as span:
                    span.status = shape["status"]
                    span.end(end_timestamp=start + datetime.timedelta(
                        milliseconds=child.latency_ms))
            txn.status = root_span["status"]
            txn.end(end_timestamp=base + datetime.timedelta(
                milliseconds=root.latency_ms))
        self.sent_transactions += 1

    def flush(self, timeout: float = 10.0) -> None:
        if self.enabled:
            self.sdk.flush(timeout=timeout)

    def describe(self) -> str:
        if self.enabled:
            return "SentrySink: real sending enabled (DSN env + sentry_sdk)."
        missing = []
        if not self.dsn_present:
            missing.append("SENTRY_DSN env var not set")
        if not self.sdk_present:
            missing.append("sentry_sdk not installed")
        return "SentrySink disabled (" + "; ".join(missing) + "); local JSONL only."


class Tracer:
    """Collects events for one agent run on a simulated, deterministic clock."""

    def __init__(self, sinks: Optional[list] = None) -> None:
        self.trace_id = uuid.uuid4().hex[:16]
        self.events: list[TraceEvent] = []
        self.sinks = sinks or []
        self._clock_ms = 0.0

    def record(
        self,
        event_type: str,
        name: str,
        status: str,
        latency_ms: float,
        tokens_in: int = 0,
        tokens_out: int = 0,
        attempt: int = 1,
        parent_span_id: Optional[str] = None,
        attributes: Optional[dict[str, Any]] = None,
        span_id: Optional[str] = None,
        t_offset_ms: Optional[float] = None,
    ) -> TraceEvent:
        event = TraceEvent(
            trace_id=self.trace_id,
            span_id=span_id or uuid.uuid4().hex[:12],
            parent_span_id=parent_span_id,
            event_type=event_type,
            name=name,
            status=status,
            latency_ms=round(latency_ms, 1),
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            attempt=attempt,
            attributes=attributes or {},
            t_offset_ms=round(self._clock_ms if t_offset_ms is None else t_offset_ms, 1),
        )
        self._clock_ms += latency_ms
        self.events.append(event)
        for sink in self.sinks:
            sink.emit(event)
        return event

    def summary(self) -> dict[str, Any]:
        model_calls = [e for e in self.events if e.event_type == "model_call"]
        tool_calls = [e for e in self.events if e.event_type == "tool_call"]
        failed_tools = [e for e in tool_calls if e.status == "error"]
        return {
            "trace_id": self.trace_id,
            "events": len(self.events),
            "model_calls": len(model_calls),
            "tool_calls": len(tool_calls),
            "failed_tool_calls": len(failed_tools),
            # Root span carries run totals for Sentry; exclude it here so
            # summary tokens count each model call once.
            "tokens_in": sum(e.tokens_in for e in model_calls),
            "tokens_out": sum(e.tokens_out for e in model_calls),
            "tokens_total": sum(e.tokens_in + e.tokens_out for e in model_calls),
            # Root agent_step spans cover the whole run; counting them here
            # would double-count every child, so latency sums children only.
            "latency_ms_total": round(
                sum(e.latency_ms for e in self.events if e.event_type != "agent_step"), 1
            ),
        }


AGENT_NAME = "Trace Doctor"


def sentry_span(event: TraceEvent) -> dict[str, Any]:
    """Map one TraceEvent to the Sentry Agent Tracing span shape.

    Pure function, no SDK, no network: this is the exact op/name/attribute
    set handed to sentry_sdk by SentrySink. Attribute names per official
    Sentry manual-instrumentation docs (checked 2026-12-18).
    gen_ai.response.model is set only when the provider reports one;
    the submitted 2026-12-18 run predates that capture, so its spans
    carry request.model only (see README Limitations).
    """
    attrs: dict[str, Any] = {"gen_ai.agent.name": AGENT_NAME}
    if event.event_type == "agent_step":
        op, operation = "gen_ai.invoke_agent", "invoke_agent"
        name = f"invoke_agent {AGENT_NAME}"
        attrs["gen_ai.usage.input_tokens"] = event.tokens_in
        attrs["gen_ai.usage.output_tokens"] = event.tokens_out
        attrs["gen_ai.usage.total_tokens"] = event.tokens_in + event.tokens_out
    elif event.event_type == "model_call":
        op, operation = "gen_ai.chat", "chat"
        model = str(event.attributes.get("model", "unknown"))
        name = f"chat {model}"
        attrs.update({
            "gen_ai.provider.name": str(event.attributes.get("provider", "mock")),
            "gen_ai.request.model": model,
            "gen_ai.usage.input_tokens": event.tokens_in,
            "gen_ai.usage.output_tokens": event.tokens_out,
            "gen_ai.usage.total_tokens": event.tokens_in + event.tokens_out,
        })
        if event.attributes.get("response_model"):
            attrs["gen_ai.response.model"] = str(event.attributes["response_model"])
        if "est_cost_usd" in event.attributes:
            attrs["gen_ai.usage.cost"] = float(event.attributes["est_cost_usd"])
    elif event.event_type == "tool_call":
        op, operation = "gen_ai.execute_tool", "execute_tool"
        name = f"execute_tool {event.name}"
        attrs["gen_ai.tool.name"] = event.name
    else:
        raise ValueError(f"unknown event_type: {event.event_type!r}")
    attrs["gen_ai.operation.name"] = operation
    # Forward the evidence attributes the post relies on (step/tier/dedup/
    # tool argument) under a namespaced prefix; without this they existed
    # only in local JSONL and Sentry showed "No input for this span".
    for key in ("step", "model_tier", "context_chunks", "deduplicated",
                "duplicate_chunks_avoided", "url", "validated",
                "broken_tool_call", "error"):
        if key in event.attributes:
            attrs[f"trace_doctor.{key}"] = event.attributes[key]
    if event.event_type == "tool_call":
        attrs["trace_doctor.attempt"] = event.attempt
    if event.status == "error":
        attrs["error.type"] = str(event.attributes.get("error_type", "ToolError"))
    return {
        "op": op,
        "name": name,
        "status": "error" if event.status == "error" else "ok",
        "attributes": attrs,
    }
