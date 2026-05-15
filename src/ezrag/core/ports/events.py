"""EventSink port, typed event contracts, and core sink implementations."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(slots=True, kw_only=True)
class EventContext:
    """Context shared across all events in a single pipeline run."""

    correlation_id: str
    pipeline: str
    emit_stream_tokens: bool = False


@dataclass(slots=True, kw_only=True)
class RagEvent:
    """Structured, typed event emitted by RAG pipelines."""

    name: str
    correlation_id: str
    pipeline: str
    step: str | None = None
    error: str | None = None
    ts: float = field(default_factory=time.time)
    payload: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class EventSink(Protocol):
    async def emit(self, event: RagEvent) -> None: ...


class EventEmitter:
    """Helper that creates RagEvent instances and forwards them to a sink."""

    def __init__(self, sink: EventSink, context: EventContext) -> None:
        self._sink = sink
        self._context = context

    async def emit(
        self,
        name: str,
        *,
        step: str | None = None,
        error: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        event = RagEvent(
            name=name,
            correlation_id=self._context.correlation_id,
            pipeline=self._context.pipeline,
            step=step,
            error=error,
            payload=payload or {},
        )
        await self._sink.emit(event)


class SafeEventSink:
    """Wraps an EventSink and swallows any exceptions raised during emit."""

    def __init__(self, sink: EventSink) -> None:
        self._sink = sink

    async def emit(self, event: RagEvent) -> None:
        try:
            await self._sink.emit(event)
        except Exception:  # noqa: BLE001
            pass


class NoopEventSink:
    """No-op event sink — swallows all events without side effects."""

    async def emit(self, event: RagEvent) -> None:  # noqa: ARG002
        pass
