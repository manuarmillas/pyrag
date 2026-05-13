"""Shared retrieval helper used by QueryPipeline and GeneratePipeline."""
from __future__ import annotations

from typing import Any

from pyrag.core.errors import EmbeddingError, VectorStoreError
from pyrag.core.models import SearchResult
from pyrag.core.ports.embeddings import EmbeddingPort
from pyrag.core.ports.reranker import RerankerPort
from pyrag.core.ports.vector_store import VectorStorePort


async def retrieve_context(
    embedder: EmbeddingPort,
    store: VectorStorePort[Any],
    reranker: RerankerPort | None,
    text: str,
    top_k: int,
    namespace: str | None = None,
) -> list[SearchResult[Any]]:
    """Embed, search, and optionally rerank. Translates adapter errors to domain errors."""
    try:
        query_vector = await embedder.embed_query(text)
    except Exception as exc:
        raise EmbeddingError(f"Query embedding failed: {exc}") from exc

    try:
        results = await store.search(query_vector, top_k=top_k, namespace=namespace)
    except Exception as exc:
        raise VectorStoreError(f"Store search failed: {exc}") from exc

    if reranker is not None:
        results = await reranker.rerank(text, results)

    return results
