"""EmbeddingPort protocol definition."""
from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

from pyrag.core.models import VectorValues


@runtime_checkable
class EmbeddingPort(Protocol):
    async def embed_documents(self, texts: Sequence[str]) -> list[VectorValues]: ...

    async def embed_query(self, text: str) -> VectorValues: ...
