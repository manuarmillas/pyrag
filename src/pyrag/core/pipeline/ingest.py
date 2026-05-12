"""IngestPipeline: orchestrates embed + store for a list of documents."""
from __future__ import annotations

import uuid
from typing import Any, Sequence

from pyrag.core.errors import EmbeddingError, VectorStoreError
from pyrag.core.models import Document, Vector
from pyrag.core.ports.embeddings import EmbeddingPort
from pyrag.core.ports.events import EventSink, NoopEventSink
from pyrag.core.ports.vector_store import VectorStorePort
from pyrag.core.validation import validate_document


class IngestPipeline:
    def __init__(
        self,
        embedder: EmbeddingPort,
        store: VectorStorePort[Any],
        event_sink: EventSink | None = None,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._events: EventSink = event_sink or NoopEventSink()

    async def run(
        self,
        documents: Sequence[Document[Any]],
        namespace: str | None = None,
    ) -> None:
        await self._events.emit("ingest.started", {"count": len(documents)})

        for doc in documents:
            validate_document(doc)

        texts = [doc.content for doc in documents]
        try:
            embeddings = await self._embedder.embed_documents(texts)
        except Exception as exc:
            raise EmbeddingError(f"Embedding failed: {exc}") from exc

        vectors: list[Vector[Any]] = []
        for doc, values in zip(documents, embeddings):
            vec = Vector(
                id=str(uuid.uuid4()),
                values=values,
                content=doc.content,
                metadata=doc.metadata or {},
                document_id=doc.id or str(uuid.uuid4()),
                chunk_index=0,
                namespace=namespace,
            )
            vectors.append(vec)

        try:
            await self._store.upsert(vectors)
        except Exception as exc:
            raise VectorStoreError(f"Store upsert failed: {exc}") from exc

        await self._events.emit("ingest.completed", {"count": len(vectors)})
