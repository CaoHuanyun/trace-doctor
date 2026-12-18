"""Local mock tools. No network access of any kind.

`fetch_source` is the intentionally breakable tool: it rejects malformed
URLs, which is how the "broken" agent produces broken tool calls when it
retries the same bad argument without validating it.
"""

from __future__ import annotations

from dataclasses import dataclass


class ToolError(Exception):
    pass


@dataclass
class ToolResult:
    output: str
    latency_ms: float


# Three unique source chunks. The broken agent stuffs each into context
# three times (see agent.py); the fixed agent deduplicates them.
SOURCE_CHUNKS = [
    "Source A: Agent tracing records model calls, tool calls and token usage per run.",
    "Source B: Broken tool calls and retry loops are a common source of wasted tokens.",
    "Source C: Deduplicating retrieved context cuts input tokens without losing facts.",
]


def search_sources(query: str) -> ToolResult:
    if not query.strip():
        raise ToolError("empty query")
    return ToolResult(output="\n".join(SOURCE_CHUNKS), latency_ms=120.0)


def fetch_source(url: str) -> ToolResult:
    if not (url.startswith("https://") or url.startswith("http://")):
        raise ToolError(f"invalid URL scheme: {url!r}")
    return ToolResult(
        output="Fetched detail: confirmed figure = 42 units, ratio = 0.42.",
        latency_ms=260.0,
    )


def compute_ratio(numerator: float, denominator: float) -> ToolResult:
    if denominator == 0:
        raise ToolError("division by zero")
    return ToolResult(output=f"ratio={numerator / denominator:.2f}", latency_ms=15.0)
