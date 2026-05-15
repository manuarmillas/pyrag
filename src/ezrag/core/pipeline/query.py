"""QueryPipeline: orchestrates embed + search with optional rerank. Generation is NOT part of query."""
from __future__ import annotations

import uuid
from typing import Any

from ezrag.core.models import QueryResult
from ezrag.core.pipeline.retrieval import retrieve_context
from ezrag.core.ports.embeddings import EmbeddingPort
from ezrag.core.ports.events import EventContext, EventEmitter, EventSink, NoopEventSink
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

        ctx = EventContext(correlation_id=str(uuid.uuid4()), pipeline="query")
        emitter = EventEmitter(sink=self._events, context=ctx)

        await emitter.emit("query.started", payload={"text_length": len(text), "top_k": top_k})

        try:
            results = await retrieve_context(
                embedder=self._embedder,
                store=self._store,
                reranker=self._reranker,
                text=text,
                top_k=top_k,
                namespace=namespace,
                event_sink=self._events,
                event_context=ctx,
            )
        except Exception as exc:
            await emitter.emit("query.failed", error=str(exc))
            raise

        await emitter.emit("query.completed", payload={"result_count": len(results)})

        return QueryResult(query=text, results=results, namespace=namespace, generated_answer=None)
