"""RAGClient: public facade wiring ingest, query, and generate pipelines."""
from __future__ import annotations

from typing import Any, AsyncIterator, Sequence

from ezrag.adapters.embeddings.fake import LocalEmbedder
from ezrag.adapters.stores.memory import InMemoryVectorStore
from ezrag.core.models import Document, QueryResult, GenerateResult
from ezrag.core.pipeline.ingest import IngestPipeline
from ezrag.core.pipeline.query import QueryPipeline
from ezrag.core.pipeline.generate import GeneratePipeline
from ezrag.core.pipeline.generate_stream import GenerateStreamPipeline
from ezrag.core.ports.chunker import ChunkerPort
from ezrag.core.ports.embeddings import EmbeddingPort
from ezrag.core.ports.events import EventSink, NoopEventSink, SafeEventSink
from ezrag.core.ports.generator import GeneratorPort
from ezrag.core.ports.reranker import RerankerPort
from ezrag.core.ports.vector_store import VectorStorePort


class RAGClient:
    """Primary facade for ezrag SDK. Defaults to local in-memory adapters."""

    def __init__(
        self,
        *,
        embedder: EmbeddingPort | None = None,
        store: VectorStorePort[Any] | None = None,
        event_sink: EventSink | None = None,
        reranker: RerankerPort | None = None,
        generator: GeneratorPort | None = None,
        chunker: ChunkerPort | None = None,
    ) -> None:
        _embedder: EmbeddingPort = embedder or LocalEmbedder()
        _store: VectorStorePort[Any] = store or InMemoryVectorStore()
        _raw_sink: EventSink = event_sink or NoopEventSink()
        _events: EventSink = SafeEventSink(_raw_sink)

        self._ingest = IngestPipeline(
            embedder=_embedder,
            store=_store,
            event_sink=_events,
            chunker=chunker,
        )
        self._query = QueryPipeline(
            embedder=_embedder,
            store=_store,
            event_sink=_events,
            reranker=reranker,
        )
        self._generate = GeneratePipeline(
            embedder=_embedder,
            store=_store,
            event_sink=_events,
            reranker=reranker,
            generator=generator,
        )
        self._generate_stream = GenerateStreamPipeline(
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

    async def generate(
        self,
        text: str,
        top_k: int = 5,
        namespace: str | None = None,
    ) -> GenerateResult[Any]:
        return await self._generate.run(text, top_k=top_k, namespace=namespace)

    async def generate_stream(
        self,
        text: str,
        top_k: int = 5,
        namespace: str | None = None,
    ) -> AsyncIterator[str]:
        return await self._generate_stream.run(text, top_k=top_k, namespace=namespace)


def rag(
    *,
    embedder: EmbeddingPort | None = None,
    store: VectorStorePort[Any] | None = None,
    event_sink: EventSink | None = None,
    reranker: RerankerPort | None = None,
    generator: GeneratorPort | None = None,
    chunker: ChunkerPort | None = None,
) -> RAGClient:
    """Factory function that creates and returns a configured RAGClient.

    All parameters are keyword-only and mirror RAGClient.__init__ exactly.
    """
    return RAGClient(
        embedder=embedder,
        store=store,
        event_sink=event_sink,
        reranker=reranker,
        generator=generator,
        chunker=chunker,
    )
