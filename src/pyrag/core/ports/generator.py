"""GeneratorPort and StreamingGeneratorPort protocol definitions."""
from __future__ import annotations

from typing import AsyncIterator, Protocol, runtime_checkable


@runtime_checkable
class GeneratorPort(Protocol):
    async def generate(self, query: str, context: list[str]) -> str: ...


@runtime_checkable
class StreamingGeneratorPort(Protocol):
    async def generate_stream(self, query: str, context: list[str]) -> AsyncIterator[str]: ...
