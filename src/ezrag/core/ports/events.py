"""EventSink port and NoopEventSink implementation."""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class EventSink(Protocol):
    async def emit(self, event: str, payload: dict[str, Any] | None = None) -> None: ...


class NoopEventSink:
    """No-op event sink — swallows all events without side effects."""

    async def emit(self, event: str, payload: dict[str, Any] | None = None) -> None:  # noqa: ARG002
        pass
