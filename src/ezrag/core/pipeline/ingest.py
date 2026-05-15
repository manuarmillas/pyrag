"""IngestPipeline: orchestrates chunk + embed + store for a list of documents."""
from __future__ import annotations

import uuid
from typing import Any, Sequence

from ezrag.core.errors import EmbeddingError, VectorStoreError
from ezrag.core.models import Chunk, Document, Vector
from ezrag.core.ports.chunker import ChunkerPort
from ezrag.core.ports.embeddings import EmbeddingPort
from ezrag.core.ports.events import EventContext, EventEmitter, EventSink, NoopEventSink
from ezrag.core.ports.vector_store import VectorStorePort
from ezrag.core.validation import validate_chunk, validate_document


class _DefaultPassthrough:
    """Core-owned passthrough: one chunk per document, no adapter import."""

    def chunk(self, document: Document[Any]) -> Sequence[Chunk[Any]]:
        from ezrag.core.models import Chunk as _Chunk

        document_id = document.id or str(uuid.uuid4())
        content = document.content
        metadata = dict(document.metadata) if document.metadata is not None else {}
        return [
            _Chunk(
                content=content,
                id=f"{document_id}:chunk:0",
                document_id=document_id,
                chunk_index=0,
                start_char=0,
                end_char=len(content),
                metadata=metadata,  # type: ignore[arg-type]
            )
        ]


class IngestPipeline:
    def __init__(
        self,
        embedder: EmbeddingPort,
        store: VectorStorePort[Any],
        event_sink: EventSink | None = None,
        chunker: ChunkerPort | None = None,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._events: EventSink = event_sink or NoopEventSink()
        self._chunker: ChunkerPort = chunker or _DefaultPassthrough()  # type: ignore[assignment]

    async def run(
        self,
        documents: Sequence[Document[Any]],
        namespace: str | None = None,
    ) -> None:
        correlation_id = str(uuid.uuid4())
        ctx = EventContext(correlation_id=correlation_id, pipeline="ingest")
        emitter = EventEmitter(sink=self._events, context=ctx)

        await emitter.emit("ingest.started", payload={"count": len(documents)})

        for doc in documents:
            validate_document(doc)

        # Assign document IDs before chunking so all chunks share the same ID
        docs_with_ids: list[Document[Any]] = []
        for doc in documents:
            if doc.id is None:
                import dataclasses

                doc = dataclasses.replace(doc, id=str(uuid.uuid4()))
            docs_with_ids.append(doc)

        # Chunk all documents
        all_chunks: list[Chunk[Any]] = []
        for doc in docs_with_ids:
            chunks = list(self._chunker.chunk(doc))
            for chunk in chunks:
                validate_chunk(chunk)
            all_chunks.extend(chunks)

        await emitter.emit("ingest.chunked", payload={"chunk_count": len(all_chunks)})

        # Embed chunk contents
        texts = [chunk.content for chunk in all_chunks]
        try:
            embeddings = await self._embedder.embed_documents(texts)
        except Exception as exc:
            await emitter.emit("ingest.failed", error=f"Embedding failed: {exc}")
            raise EmbeddingError(f"Embedding failed: {exc}") from exc

        await emitter.emit("ingest.embedding_completed", payload={"chunk_count": len(all_chunks)})

        vectors: list[Vector[Any]] = []
        for chunk, values in zip(all_chunks, embeddings):
            vec = Vector(
                id=chunk.id,
                values=values,
                content=chunk.content,
                metadata=chunk.metadata or {},
                document_id=chunk.document_id,
                chunk_index=chunk.chunk_index,
                namespace=namespace,
            )
            vectors.append(vec)

        try:
            await self._store.upsert(vectors)
        except Exception as exc:
            await emitter.emit("ingest.failed", error=f"Store upsert failed: {exc}")
            raise VectorStoreError(f"Store upsert failed: {exc}") from exc

        await emitter.emit("ingest.completed", payload={"count": len(vectors)})
