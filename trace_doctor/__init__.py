"""Trace Doctor: local prototype for the Sentry Agent Tracing Challenge."""

from .agent import AgentResult, ResearchAgent
from .tracing import JsonlSink, SentrySink, TraceEvent, Tracer, sentry_span

__all__ = [
    "AgentResult",
    "ResearchAgent",
    "JsonlSink",
    "SentrySink",
    "TraceEvent",
    "Tracer",
    "sentry_span",
]
