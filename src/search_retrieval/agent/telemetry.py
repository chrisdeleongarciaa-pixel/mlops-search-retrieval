"""OpenTelemetry setup and span helpers. Without the SDK installed every helper is a no-op.

Span names follow the OpenTelemetry GenAI agent conventions (development status; the pinned
version is recorded in `SEMCONV`): `invoke_agent` for a run, `chat` for a model call and
`execute_tool` for a tool call (the MCP SDK emits the server side of the latter). Prompt and
completion text is recorded only when `capture_content` is on, which the conventions treat as
opt-in because it can carry sensitive data.
"""

from contextlib import contextmanager
import os


SEMCONV = "gen-ai semantic conventions, development, as of semantic-conventions-genai 2e994c6"
AGENT_NAME = "scisearch-agent"

try:
    from opentelemetry import trace as _trace
except ImportError:  # pragma: no cover - the agent lock installs it
    _trace = None


def tracer():
    return _trace.get_tracer("search_retrieval.agent") if _trace else None


@contextmanager
def span(name: str, attributes: dict | None = None):
    """A span in the current trace, or nothing when OpenTelemetry is absent."""
    current = tracer()
    if current is None:
        yield None
        return
    with current.start_as_current_span(name, attributes={k: v for k, v in (attributes or {}).items()
                                                         if v is not None}) as item:
        yield item


def event(name: str, attributes: dict | None = None) -> None:
    """Record a guardrail intervention or another decision on the current span."""
    if _trace is None:
        return
    _trace.get_current_span().add_event(name, {k: v for k, v in (attributes or {}).items() if v is not None})


def capture_content() -> bool:
    return os.environ.get("AGENT_CAPTURE_CONTENT", "0") == "1"


def configure(service_name: str, endpoint: str | None = None) -> bool:
    """Export spans over OTLP/HTTP (Phoenix accepts it at /v1/traces) and instrument LangGraph."""
    endpoint = endpoint or os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
    if not endpoint or _trace is None:
        return False
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    _trace.set_tracer_provider(provider)
    try:
        from openinference.instrumentation.langchain import LangChainInstrumentor

        LangChainInstrumentor().instrument(tracer_provider=provider)
    except ImportError:
        pass
    return True
