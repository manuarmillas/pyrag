"""Task 3.1 RED: RAGClient.ingest() integration tests."""
from __future__ import annotations

from typing import Sequence

import pytest


@pytest.mark.asyncio
async def test_ingest_stores_documents_in_memory_store() -> None:
    from pyrag import RAGClient
    from pyrag.core.models import Document

    client = RAGClient()
    docs = [Document(content="The sky is blue.", id="d1")]
    await client.ingest(docs)

    # verify via query that the chunk was stored
    result = await client.query("sky", top_k=1)
    assert len(result.results) == 1
    assert "sky" in result.results[0].content.lower() or result.results[0].document_id == "d1"


@pytest.mark.asyncio
async def test_ingest_namespace_propagates_to_store() -> None:
    from pyrag import RAGClient
    from pyrag.core.models import Document

    client = RAGClient()
    docs = [Document(content="Namespace test doc.", id="d2")]
    await client.ingest(docs, namespace="ns-test")

    result = await client.query("test", top_k=5, namespace="ns-test")
    assert len(result.results) >= 1
    assert all(r.namespace == "ns-test" for r in result.results)


@pytest.mark.asyncio
async def test_ingest_emits_lifecycle_events() -> None:
    from pyrag import RAGClient
    from pyrag.core.models import Document

    events: list[str] = []

    class RecordingSink:
        async def emit(self, event: str, payload=None) -> None:
            events.append(event)

    client = RAGClient(event_sink=RecordingSink())
    docs = [Document(content="Event tracking doc.", id="d3")]
    await client.ingest(docs)

    assert "ingest.started" in events
    assert "ingest.completed" in events


@pytest.mark.asyncio
async def test_ingest_empty_document_raises_validation_error() -> None:
    from pyrag import RAGClient, ValidationError
    from pyrag.core.models import Document

    client = RAGClient()
    with pytest.raises(ValidationError):
        await client.ingest([Document(content="")])


@pytest.mark.asyncio
async def test_ingest_raises_vector_store_error_wraps_any_adapter_exception() -> None:
    """Triangulation: any exception from the store adapter is wrapped as VectorStoreError."""
    from pyrag import VectorStoreError
    from pyrag.core.models import Document, Vector, VectorValues
    from pyrag.core.pipeline.ingest import IngestPipeline
    from pyrag.core.ports.embeddings import EmbeddingPort
    from pyrag.core.ports.vector_store import VectorStorePort

    class FakeEmbedder(EmbeddingPort):
        async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
            return [[0.5] for _ in texts]

        async def embed_query(self, text: str) -> list[float]:
            return [0.5]

    class BrokenStore(VectorStorePort):
        async def upsert(self, vectors: Sequence[Vector]) -> None:
            raise ValueError("Unexpected payload shape")

        async def search(
            self,
            vector: VectorValues,
            *,
            top_k: int = 5,
            namespace: str | None = None,
            filter=None,
        ) -> list:
            return []

    pipeline = IngestPipeline(embedder=FakeEmbedder(), store=BrokenStore())
    docs = [Document(content="Another document.", id="fail-doc-2")]

    with pytest.raises(VectorStoreError):
        await pipeline.run(docs)


@pytest.mark.asyncio
async def test_ingest_raises_vector_store_error_when_store_upsert_fails() -> None:
    """Spec: Pipeline Error Handling → Adapter Failure during Ingestion.

    GIVEN a failing VectorStore adapter
    WHEN IngestPipeline.run() attempts to store documents
    THEN the pipeline MUST catch the adapter error
    AND raise a standard pyrag domain exception (VectorStoreError)
    """
    from pyrag import VectorStoreError
    from pyrag.core.models import Document, Vector, VectorValues
    from pyrag.core.pipeline.ingest import IngestPipeline
    from pyrag.core.ports.embeddings import EmbeddingPort
    from pyrag.core.ports.vector_store import VectorStorePort

    class FakeEmbedder(EmbeddingPort):
        async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
            return [[0.1, 0.2] for _ in texts]

        async def embed_query(self, text: str) -> list[float]:
            return [0.1, 0.2]

    class FailingStore(VectorStorePort):
        async def upsert(self, vectors: Sequence[Vector]) -> None:
            raise RuntimeError("DB connection refused")

        async def search(
            self,
            vector: VectorValues,
            *,
            top_k: int = 5,
            namespace: str | None = None,
            filter=None,
        ) -> list:
            return []

    pipeline = IngestPipeline(embedder=FakeEmbedder(), store=FailingStore())
    docs = [Document(content="Some document text.", id="fail-doc")]

    with pytest.raises(VectorStoreError) as exc_info:
        await pipeline.run(docs)

    assert "Store upsert failed" in str(exc_info.value)


@pytest.mark.asyncio
async def test_ingest_multiple_documents() -> None:
    from pyrag import RAGClient
    from pyrag.core.models import Document

    client = RAGClient()
    docs = [
        Document(content="First document about cats.", id="doc-a"),
        Document(content="Second document about dogs.", id="doc-b"),
    ]
    await client.ingest(docs)

    result = await client.query("cats", top_k=5)
    assert len(result.results) >= 1
