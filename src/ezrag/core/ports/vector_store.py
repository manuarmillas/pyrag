"""VectorStorePort protocol definition."""
from __future__ import annotations

from typing import Any, Mapping, Protocol, Sequence, TypeVar, runtime_checkable

from ezrag.core.models import MetadataFilter, SearchResult, Vector, VectorValues

M = TypeVar("M", bound=Mapping[str, Any])


@runtime_checkable
class VectorStorePort(Protocol[M]):  # type: ignore[misc]
    async def upsert(self, vectors: Sequence[Vector[M]]) -> None: ...

    async def search(
        self,
        vector: VectorValues,
        *,
        top_k: int = 5,
        namespace: str | None = None,
        filter: MetadataFilter | None = None,
    ) -> list[SearchResult[M]]: ...
