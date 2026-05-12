"""QueryPipeline: orchestrates embed + search with optional rerank/generate."""
from __future__ import annotations

from typing import Any

from pyrag.core.errors import EmbeddingError, VectorStoreError
from pyrag.core.models import QueryResult
from pyrag.core.ports.embeddings import EmbeddingPort
from pyrag.core.ports.events import EventSink, NoopEventSink
from pyrag.core.ports.generator import GeneratorPort
from pyrag.core.ports.reranker import RerankerPort
from pyrag.core.ports.vector_store import VectorStorePort
from pyrag.core.validation import validate_query, validate_top_k


class QueryPipeline:
    def __init__(
        self,
        embedder: EmbeddingPort,
        store: VectorStorePort[Any],
        event_sink: EventSink | None = None,
        reranker: RerankerPort | None = None,
        generator: GeneratorPort | None = None,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._events: EventSink = event_sink or NoopEventSink()
        self._reranker = reranker
        self._generator = generator

    async def run(
        self,
        text: str,
        top_k: int = 5,
        namespace: str | None = None,
    ) -> QueryResult[Any]:
        validate_query(text)
        validate_top_k(top_k)

        await self._events.emit("query.started", {"text": text, "top_k": top_k})

        try:
            query_vector = await self._embedder.embed_query(text)
        except Exception as exc:
            raise EmbeddingError(f"Query embedding failed: {exc}") from exc

        try:
            results = await self._store.search(query_vector, top_k=top_k, namespace=namespace)
        except Exception as exc:
            raise VectorStoreError(f"Store search failed: {exc}") from exc

        if self._reranker is not None:
            results = await self._reranker.rerank(text, results)

        answer: str | None = None
        if self._generator is not None:
            context = [r.content for r in results]
            answer = await self._generator.generate(text, context)

        await self._events.emit("query.completed", {"result_count": len(results)})

        return QueryResult(query=text, results=results, namespace=namespace, generated_answer=answer)
