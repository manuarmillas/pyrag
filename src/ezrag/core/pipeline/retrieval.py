"""Shared retrieval helper used by QueryPipeline and GeneratePipeline."""
from __future__ import annotations

from typing import Any

from ezrag.core.errors import EmbeddingError, VectorStoreError
from ezrag.core.models import SearchResult
from ezrag.core.ports.embeddings import EmbeddingPort
from ezrag.core.ports.events import EventContext, EventEmitter, EventSink, NoopEventSink
from ezrag.core.ports.reranker import RerankerPort
from ezrag.core.ports.vector_store import VectorStorePort


async def retrieve_context(
    embedder: EmbeddingPort,
    store: VectorStorePort[Any],
    reranker: RerankerPort | None,
    text: str,
    top_k: int,
    namespace: str | None = None,
    event_sink: EventSink | None = None,
    event_context: EventContext | None = None,
) -> list[SearchResult[Any]]:
    """Embed, search, and optionally rerank. Translates adapter errors to domain errors."""
    _sink: EventSink = event_sink or NoopEventSink()
    _ctx: EventContext = event_context or EventContext(
        correlation_id="noop", pipeline="retrieval"
    )
    emitter = EventEmitter(sink=_sink, context=_ctx)

    try:
        query_vector = await embedder.embed_query(text)
    except Exception as exc:
        raise EmbeddingError(f"Query embedding failed: {exc}") from exc

    await emitter.emit("retrieval.embedded", payload={"top_k": top_k})

    try:
        results = await store.search(query_vector, top_k=top_k, namespace=namespace)
    except Exception as exc:
        await emitter.emit("retrieval.failed", error=str(exc))
        raise VectorStoreError(f"Store search failed: {exc}") from exc

    await emitter.emit(
        "retrieval.store_queried",
        payload={"result_count": len(results), "namespace": namespace},
    )

    if reranker is not None:
        results = await reranker.rerank(text, results)

    await emitter.emit("retrieval.completed", payload={"result_count": len(results)})

    return results
