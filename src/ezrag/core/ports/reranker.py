"""RerankerPort protocol definition."""
from __future__ import annotations

from typing import Any, Mapping, Protocol, TypeVar, runtime_checkable

from ezrag.core.models import SearchResult

M = TypeVar("M", bound=Mapping[str, Any])


@runtime_checkable
class RerankerPort(Protocol):
    async def rerank(self, query: str, results: list[SearchResult[Any]]) -> list[SearchResult[Any]]: ...
