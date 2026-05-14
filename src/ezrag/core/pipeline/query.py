"""QueryPipeline: orchestrates embed + search with optional rerank. Generation is NOT part of query."""
from __future__ import annotations

from typing import Any

from ezrag.core.models import QueryResult
from ezrag.core.pipeline.retrieval import retrieve_context
from ezrag.core.ports.embeddings import EmbeddingPort
from ezrag.core.ports.events import EventSink, NoopEventSink
from ezrag.core.ports.reranker import RerankerPort
from ezrag.core.ports.vector_store import VectorStorePort
from ezrag.core.validation import validate_query, validate_top_k


class QueryPipeline:
    def __init__(
        self,
        embedder: EmbeddingPort,
        store: VectorStorePort[Any],
        event_sink: EventSink | None = None,
        reranker: RerankerPort | None = None,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._events: EventSink = event_sink or NoopEventSink()
        self._reranker = reranker

    async def run(
        self,
        text: str,
        top_k: int = 5,
        namespace: str | None = None,
    ) -> QueryResult[Any]:
        validate_query(text)
        validate_top_k(top_k)

        await self._events.emit("query.started", {"text": text, "top_k": top_k})

        results = await retrieve_context(
            embedder=self._embedder,
            store=self._store,
            reranker=self._reranker,
            text=text,
            top_k=top_k,
            namespace=namespace,
        )

        await self._events.emit("query.completed", {"result_count": len(results)})

        return QueryResult(query=text, results=results, namespace=namespace, generated_answer=None)
