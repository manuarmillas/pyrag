"""GeneratorPort protocol definition."""
from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class GeneratorPort(Protocol):
    async def generate(self, query: str, context: list[str]) -> str: ...
