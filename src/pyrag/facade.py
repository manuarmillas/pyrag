"""RAGClient: public facade wiring ingest and query pipelines."""
from __future__ import annotations

from typing import Any, Sequence

from pyrag.adapters.embeddings.fake import FakeEmbedder
from pyrag.adapters.stores.memory import InMemoryVectorStore
from pyrag.core.models import Document, QueryResult
from pyrag.core.pipeline.ingest import IngestPipeline
from pyrag.core.pipeline.query import QueryPipeline
from pyrag.core.ports.embeddings import EmbeddingPort
from pyrag.core.ports.events import EventSink, NoopEventSink
from pyrag.core.ports.generator import GeneratorPort
from pyrag.core.ports.reranker import RerankerPort
from pyrag.core.ports.vector_store import VectorStorePort


class RAGClient:
    """Primary facade for pyrag SDK. Defaults to local in-memory adapters."""

    def __init__(
        self,
        *,
        embedder: EmbeddingPort | None = None,
        store: VectorStorePort[Any] | None = None,
        event_sink: EventSink | None = None,
        reranker: RerankerPort | None = None,
        generator: GeneratorPort | None = None,
    ) -> None:
        _embedder: EmbeddingPort = embedder or FakeEmbedder()
        _store: VectorStorePort[Any] = store or InMemoryVectorStore()
        _events: EventSink = event_sink or NoopEventSink()

        self._ingest = IngestPipeline(
            embedder=_embedder,
            store=_store,
            event_sink=_events,
        )
        self._query = QueryPipeline(
            embedder=_embedder,
            store=_store,
            event_sink=_events,
            reranker=reranker,
            generator=generator,
        )

    async def ingest(
        self,
        documents: Sequence[Document[Any]],
        namespace: str | None = None,
    ) -> None:
        await self._ingest.run(documents, namespace=namespace)

    async def query(
        self,
        text: str,
        top_k: int = 5,
        namespace: str | None = None,
    ) -> QueryResult[Any]:
        return await self._query.run(text, top_k=top_k, namespace=namespace)
