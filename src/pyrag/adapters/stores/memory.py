"""InMemoryVectorStore: in-memory cosine-similarity vector store."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence, TypeVar

from pyrag.core.models import MetadataFilter, SearchResult, Vector, VectorValues

M = TypeVar("M", bound=Mapping[str, Any])


def _cosine_similarity(a: VectorValues, b: VectorValues) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class InMemoryVectorStore(Mapping[str, Any]):
    """In-memory vector store. Each instance is isolated (ephemeral)."""

    def __init__(self) -> None:
        self._store: list[Vector[Any]] = []

    async def upsert(self, vectors: Sequence[Vector[Any]]) -> None:
        ids = {v.id for v in vectors}
        self._store = [v for v in self._store if v.id not in ids]
        self._store.extend(vectors)

    async def search(
        self,
        vector: VectorValues,
        *,
        top_k: int = 5,
        namespace: str | None = None,
        filter: MetadataFilter | None = None,
    ) -> list[SearchResult[Any]]:
        candidates = self._store
        if namespace is not None:
            candidates = [v for v in candidates if v.namespace == namespace]
        if filter is not None:
            candidates = [
                v for v in candidates
                if all(v.metadata.get(k) == val for k, val in filter.items())
            ]

        scored = [
            (v, _cosine_similarity(vector, v.values))
            for v in candidates
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        top = scored[:top_k]

        return [
            SearchResult(
                id=v.id,
                score=score,
                content=v.content,
                metadata=v.metadata,
                document_id=v.document_id,
                chunk_index=v.chunk_index,
                namespace=v.namespace,
            )
            for v, score in top
        ]

    # Mapping protocol required by Generic[M] — minimal impl
    def __getitem__(self, key: str) -> Any:
        raise KeyError(key)

    def __iter__(self):  # type: ignore[override]
        return iter([])

    def __len__(self) -> int:
        return len(self._store)
